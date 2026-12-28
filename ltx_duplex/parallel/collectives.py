"""The collectives of the tensor-parallel / data-parallel code, with the gradient rule each use needs.

A `group` is: `None` (a group of one: identity), a `torch.distributed` process group (gloo on the CPU, the xla
backend's world under torchrun), or the marker `("replicas", n | [[ranks], ...])` on Neuron — torch_xla then emits
one all-reduce with explicit XLA replica groups, so no sub-process-group has to exist (`parallel/mesh.py`).

Three gradient rules (all three are the plain collective when nothing requires a gradient, i.e. at inference):

    all_reduce_sum(x)      y = sum_r x_r is REPLICATED and feeds replicated computation: the incoming gradient is
                           already the full dL/dy on every rank -> backward = identity. (Row-parallel Linear.)
    all_reduce_shared(x)   y = sum_r x_r is replicated but feeds each rank's own SHARD of the computation: every rank
                           only holds its shard's share of dL/dy -> backward = all-reduce. (The sum of squares of
                           the head-sharded q / k RMSNorm.)
    tp_fan_out(x)          identity on a replicated activation that enters a rank-local shard (a column-sharded
                           Linear): the true gradient is the sum of the shards' shares -> backward = all-reduce.
"""

from __future__ import annotations

import torch


def all_reduce_raw(x: torch.Tensor, group) -> torch.Tensor:
    if group is None:
        return x
    if isinstance(group, tuple) and group[0] == "replicas":
        import torch_xla.core.xla_model as xm  # noqa: PLC0415
        groups = [list(range(group[1]))] if isinstance(group[1], int) else [list(g) for g in group[1]]
        return xm.all_reduce(xm.REDUCE_SUM, x, groups=groups, pin_layout=False)
    from torch.distributed._functional_collectives import all_reduce  # noqa: PLC0415
    return all_reduce(x, "sum", group)


def all_reduce_many(xs, group) -> list:
    """`all_reduce_raw` of several tensors in ONE collective (new tensors; on Neuron one all-reduce over the tuple)."""
    xs = list(xs)
    if group is None or not xs:
        return xs
    if isinstance(group, tuple) and group[0] == "replicas":
        import torch_xla.core.xla_model as xm  # noqa: PLC0415
        groups = [list(range(group[1]))] if isinstance(group[1], int) else [list(g) for g in group[1]]
        xs = [x.clone() for x in xs]                      # the list form of xm.all_reduce works in place
        xm.all_reduce(xm.REDUCE_SUM, xs, groups=groups, pin_layout=False)
        return xs
    from torch.distributed._functional_collectives import all_reduce  # noqa: PLC0415
    return [all_reduce(x, "sum", group) for x in xs]


class _ReduceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        return all_reduce_raw(x, group)

    @staticmethod
    def backward(ctx, g):
        return g, None


class _SharedReduceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return all_reduce_raw(x, group)

    @staticmethod
    def backward(ctx, g):
        return all_reduce_raw(g, ctx.group), None


class _FanOutFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return all_reduce_raw(g, ctx.group), None


def all_reduce_sum(x: torch.Tensor, group) -> torch.Tensor:
    if group is not None and x.requires_grad:
        return _ReduceFn.apply(x, group)
    return all_reduce_raw(x, group)


def all_reduce_shared(x: torch.Tensor, group) -> torch.Tensor:
    if group is not None and x.requires_grad:
        return _SharedReduceFn.apply(x, group)
    return all_reduce_raw(x, group)


def tp_fan_out(x: torch.Tensor, group) -> torch.Tensor:
    if group is None or not x.requires_grad:
        return x
    return _FanOutFn.apply(x, group)


__all__ = ["all_reduce_raw", "all_reduce_sum", "all_reduce_shared", "tp_fan_out"]
