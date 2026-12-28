"""(Ported from an earlier branch; the collective now comes from ``parallel/collectives.py``.)

Parameter sharding across the data-parallel replicas of a (dp, tp) mesh -- the FSDP idea, written for this
repo's hand-built Neuron training (torch_xla graphs, ``parallel/tp.py`` shards, the trainer's own AdamW).

Why: with tensor parallelism alone every rank keeps its 1/tp of the big Linears together with the gradient and the
two AdamW moments (4 float32 copies). At tp = 32 that leaves ~5 GB of a 24 GB NeuronCore for activations (one
example per forward) and uses 32 of the 64 cores. Here the tp-shard of every big Linear is cut once more, by rows,
over the ``dp`` replicas:

    stored on rank (d, t)     rows d of dp of shard t: weight, gradient, AdamW moments     (1 / (dp * tp) of the model)
    forward of a block        weight = gather over the dp group       (alive only inside that block's graph)
    backward of a block       gradient of the gathered weight -> mean over the dp group -> this rank's rows

so the persistent memory per core no longer depends on tp, each replica runs its OWN examples (dp x batch examples
per optimiser step), and with per-block graphs (``sync_blocks`` + ``grad_checkpoint``) only one block's full
weights exist at a time. Small tensors (biases, norms, modulation tables, embedders, heads) stay replicated; the
trainer averages their gradients over the dp group (``mean_grads``).

Collective: "reduce" builds the gather from the one collective the Neuron training already uses (all-reduce of the
rows placed in a zero tensor); "gather" uses ``xm.all_gather`` / ``xm.reduce_scatter`` (less traffic, Neuron only).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import torch

from .collectives import all_reduce_many as _all_reduce_many
from .collectives import all_reduce_raw as _all_reduce_raw

OPTS = {"collective": "reduce"}


def _xla_groups(group) -> Optional[list]:
    if isinstance(group, tuple) and group[0] == "replicas" and not isinstance(group[1], int):
        return [list(g) for g in group[1]]
    return None


def _gather_raw(shard: torch.Tensor, onehot: torch.Tensor, dp: int, group) -> torch.Tensor:
    """(n / dp, ...) rows of this replica -> the full (n, ...) tensor, identical on every rank of the dp group.
    ``onehot`` (dp,) marks the replica: a TENSOR, so that the graph is the same on every replica (one compile)."""
    groups = _xla_groups(group)
    if OPTS["collective"] == "gather" and groups is not None:
        import torch_xla.core.xla_model as xm  # noqa: PLC0415
        return xm.all_gather(shard, dim=0, groups=groups, pin_layout=False)
    placed = onehot.to(shard.dtype).view(dp, *([1] * shard.dim())) * shard.unsqueeze(0)      # (dp, n / dp, ...)
    return _all_reduce_raw(placed.reshape(dp * shard.shape[0], *shard.shape[1:]), group)


def _reduce_rows(g: torch.Tensor, onehot: torch.Tensor, dp: int, group) -> torch.Tensor:
    """Gradient of the gathered tensor on this replica -> mean over the replicas, this rank's rows."""
    groups = _xla_groups(group)
    if OPTS["collective"] == "gather" and groups is not None:
        import torch_xla.core.xla_model as xm  # noqa: PLC0415
        return xm.reduce_scatter(xm.REDUCE_SUM, g, scale=1.0 / dp, scatter_dim=0, shard_count=dp, groups=groups, pin_layout=False)
    total = _all_reduce_raw(g, group).view(dp, g.shape[0] // dp, *g.shape[1:])
    return (total * onehot.to(g.dtype).view(dp, *([1] * (g.dim())))).sum(0) * (1.0 / dp)


class _GatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, shard, onehot, dp, group):
        ctx.onehot, ctx.dp, ctx.group = onehot, dp, group
        return _gather_raw(shard, onehot, dp, group)

    @staticmethod
    def backward(ctx, g):
        return _reduce_rows(g, ctx.onehot, ctx.dp, ctx.group), None, None, None


def _gather_many_raw(shards, onehot: torch.Tensor, dp: int, group) -> list:
    """`_gather_raw` of several tensors with ONE collective (an all-reduce over the tuple of placed tensors)."""
    placed = [(onehot.to(s.dtype).view(dp, *([1] * s.dim())) * s.unsqueeze(0)).reshape(dp * s.shape[0], *s.shape[1:])
              for s in shards]
    return _all_reduce_many(placed, group)


class _GatherManyFn(torch.autograd.Function):
    """``_GatherFn`` for SEVERAL tensors at once: one collective in the forward, one in the backward (the gradients
    of all the gathered tensors reduced together). Per tensor the operations are those of ``_GatherFn`` — nothing
    is concatenated: a first version that gathered one flat vector of all the rows and sliced it gave graphs the
    Neuron compiler could not finish (the backward of every slice pads to the whole vector)."""

    @staticmethod
    def forward(ctx, onehot, dp, group, *shards):
        ctx.onehot, ctx.dp, ctx.group = onehot, dp, group
        return tuple(_gather_many_raw(shards, onehot, dp, group))

    @staticmethod
    def backward(ctx, *gs):
        dp, onehot = ctx.dp, ctx.onehot
        totals = iter(_all_reduce_many([g for g in gs if g is not None], ctx.group))
        out = []
        for g in gs:
            if g is None:
                out.append(None)
                continue
            total = next(totals).view(dp, g.shape[0] // dp, *g.shape[1:])
            out.append((total * onehot.to(g.dtype).view(dp, *([1] * g.dim()))).sum(0) * (1.0 / dp))
        return (None, None, None, *out)


class _GatherFlatFn(torch.autograd.Function):
    """All dp-sharded weights of a block through ONE ``all_gather_into_tensor`` (forward) and ONE
    ``reduce_scatter_tensor`` (backward) of ``torch.distributed`` — the form of FSDP, for the native Neuron backend
    (and gloo): this replica's rows of all the weights travel as one flat vector, the result is cut back into
    contiguous full weights. Runs EAGERLY, outside the compiled block (``gathered`` is entered around it)."""

    @staticmethod
    def forward(ctx, dp, group, *shards):
        ctx.dp, ctx.group, ctx.shapes = dp, group, [s.shape for s in shards]
        return tuple(_gather_flat_raw(shards, dp, group))

    @staticmethod
    def backward(ctx, *gs):
        import torch.distributed as dist  # noqa: PLC0415

        dp, ref = ctx.dp, next(g for g in gs if g is not None)
        cols = [(ref.new_zeros(dp, shape.numel()) if g is None else g.reshape(dp, -1)) for g, shape in zip(gs, ctx.shapes)]
        flat = torch.cat(cols, dim=1).reshape(-1)                 # [the rows of replica 0 | replica 1 | ...]
        mine = flat.new_empty(flat.numel() // dp)
        dist.reduce_scatter_tensor(mine, flat, op=dist.ReduceOp.SUM, group=ctx.group)
        mine = mine * (1.0 / dp)
        out, offset = [], 0
        for g, shape in zip(gs, ctx.shapes):
            n = shape.numel()
            out.append(None if g is None else mine[offset:offset + n].reshape(shape))
            offset += n
        return (None, None, *out)


def _gather_flat_raw(shards, dp: int, group) -> list:
    import torch.distributed as dist  # noqa: PLC0415

    flat = torch.cat([s.reshape(-1) for s in shards])
    full = flat.new_empty(dp * flat.numel())
    dist.all_gather_into_tensor(full, flat, group=group)
    full = full.view(dp, -1)
    out, offset = [], 0
    for s in shards:
        n = s.numel()
        out.append(full[:, offset:offset + n].reshape(dp * s.shape[0], *s.shape[1:]).contiguous())
        offset += n
    return out


class gathered:
    """``with gathered(block): block(...)`` — every dp-sharded Linear inside ``block`` computes with a weight that
    was gathered together with all the others of the block in ONE collective (and one more in the backward),
    instead of one collective per Linear and use. Why: on the tp16 x dp4 mesh an LTX block gathers 36 weights
    (62 collectives in its forward graph, 130 in its backward graph; run_0001, 2026-11-25: 12.9 s per step, almost
    all of it collectives). Same numbers as the per-Linear gather. A no-op without dp-sharded weights and with
    the "gather" collective."""

    def __init__(self, module, enabled: bool = True):
        mods = module.__dict__.get("_dp_mods")
        if mods is None:
            mods = [m for m in module.modules() if getattr(m, "dp", None) is not None and hasattr(m, "dp_onehot")]
            object.__setattr__(module, "_dp_mods", mods)
        self.mods = mods if enabled and OPTS["collective"] in ("reduce", "flat") else []

    def __enter__(self):
        mods = self.mods
        if not mods:
            return self
        _, dp, group = mods[0].dp
        shards = [m.weight for m in mods]
        grad = torch.is_grad_enabled() and any(w.requires_grad for w in shards)
        if OPTS["collective"] == "flat":                   # torch.distributed all_gather / reduce_scatter
            full = _GatherFlatFn.apply(dp, group, *shards) if grad else _gather_flat_raw(shards, dp, group)
        elif grad:
            full = _GatherManyFn.apply(mods[0].dp_onehot, dp, group, *shards)
        else:
            full = _gather_many_raw(shards, mods[0].dp_onehot, dp, group)
        for m, w in zip(mods, full):
            object.__setattr__(m, "_full", w)
        return self

    def __exit__(self, *exc):
        for m in self.mods:
            object.__setattr__(m, "_full", None)
        return False


def full_weight(module) -> torch.Tensor:
    """The weight a sharded Linear computes with: ``module.weight`` itself, or (after ``shard_rows``) the gather of
    the replicas' rows with the mean-reduce backward — taken from the enclosing ``gathered`` context if there is
    one."""
    weight = module.weight
    if module.dp is None:
        return weight
    pre = module._full                                     # set by an enclosing `gathered` (class default: None)
    if pre is not None:
        return pre
    _, dp, group = module.dp
    if weight.requires_grad and torch.is_grad_enabled():
        return _GatherFn.apply(weight, module.dp_onehot, dp, group)
    return _gather_raw(weight, module.dp_onehot, dp, group)


def shard_rows(module, d: int, dp: int, group) -> None:
    """Cut ``module.weight`` (a ``ShardedLinear`` / ``RowParallelLinear`` of ``parallel/tp.py``) down to the rows of
    replica ``d`` in place."""
    w = module.weight.data
    if w.shape[0] % dp:
        raise ValueError(f"{type(module).__name__} weight with {w.shape[0]} rows is not divisible by dp={dp}")
    k = w.shape[0] // dp
    module.weight = torch.nn.Parameter(w[d * k:(d + 1) * k].clone().contiguous(), requires_grad=module.weight.requires_grad)
    onehot = torch.zeros(dp, dtype=w.dtype)
    onehot[d] = 1.0
    module.register_buffer("dp_onehot", onehot, persistent=False)        # moves with the module, not in checkpoints
    module.dp = (d, dp, group)


def mean_grads(params: Sequence[torch.nn.Parameter], dp: int, group, small: int = 1 << 20) -> None:
    """Replace the gradient of every parameter that is REPLICATED over the dp group by its mean over the replicas
    (each replica saw its own examples). Tensors of ``small`` elements or more are reduced as they are (one
    collective each, no copy); the many small ones travel together in one flat tensor."""
    todo: List[torch.nn.Parameter] = [p for p in params if p.grad is not None]
    bucket = [p for p in todo if p.numel() < small]
    for p in todo:
        if p.numel() >= small:
            p.grad = _all_reduce_raw(p.grad, group) * (1.0 / dp)
    if bucket:
        flat = _all_reduce_raw(torch.cat([p.grad.reshape(-1) for p in bucket]), group) * (1.0 / dp)
        offset = 0
        for p in bucket:
            n = p.numel()
            p.grad = flat[offset:offset + n].reshape(p.shape).to(p.grad.dtype)
            offset += n


def mean_tensors(tensors: Sequence[torch.Tensor], n: int, group, small: int = 1 << 20) -> None:
    """In place: every tensor becomes its mean over the ``n`` ranks of ``group`` (tensors that are meant to be equal
    on those ranks: afterwards they are, exactly). Large tensors one collective each, the small ones together."""
    bucket = [t for t in tensors if t.numel() < small]
    for t in tensors:
        if t.numel() >= small:
            t.copy_((_all_reduce_raw(t.float(), group) * (1.0 / n)).to(t.dtype))
    if bucket:
        flat = _all_reduce_raw(torch.cat([t.float().reshape(-1) for t in bucket]), group) * (1.0 / n)
        offset = 0
        for t in bucket:
            k = t.numel()
            t.copy_(flat[offset:offset + k].reshape(t.shape).to(t.dtype))
            offset += k


def dp_sharded_names(model) -> set:
    """Names of the parameters stored as dp rows (``shard_rows``)."""
    out = set()
    for mname, module in model.named_modules():
        if getattr(module, "dp", None) is not None:
            out.add(f"{mname}.weight" if mname else "weight")
    return out


__all__ = ["OPTS", "full_weight", "shard_rows", "mean_grads", "mean_tensors", "dp_sharded_names"]
