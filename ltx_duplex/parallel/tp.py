"""Tensor parallelism for `AVDiT` — Megatron-style, per block, by attention heads; forward AND backward.

Each of the `world` ranks keeps `heads // world` heads of every attention (q / k / v / gate projections
column-sharded by head, the output projection row-sharded + all-reduce) and `1/world` of every feed-forward hidden
dim (up-projection column-sharded, down-projection row-sharded + all-reduce). Everything else (patchify
projections, AdaLN, tables, output heads, text context) is replicated. The q / k RMSNorm normalises over the FULL
inner dim, so its sum of squares is all-reduced (`TPRMSNorm`); RoPE tables are built for all heads and sliced to the
rank's heads (`AVDiT.rope`).

    model = AVDiT(cfg)                          # full, replicated weights (host RAM)
    shard_av_dit(model, rank, world, group)     # in place: this rank's shard
    shard_av_dit_dp(model, d, dp, dp_group)     # training on a (dp, tp) mesh: keep rows d of dp of every big weight

Training (2026-11-24, the rules of an earlier branch's `parallel/tp.py` carried over): every rank runs the
same forward on the same example and computes the same replicated loss. Gradients are exact because
  * a replicated activation entering a shard is marked with `tp_fan_out` (backward = all-reduce): once per attention
    for the query input and once for the key/value input (`Attention.fan_in`), once per feed-forward;
  * the row-parallel all-reduce has an identity backward, the RMSNorm sum of squares an all-reduce backward
    (`parallel/collectives.py`).
After `loss.backward()` a rank-local parameter (`local_parameter_names`) holds its exact local gradient and every
replicated parameter the full gradient, identical on all ranks — nothing has to be synchronised afterwards (every
parameter inside the sharded region is itself sharded; the earlier model's per-head RMSNorm weight was the exception there).

Data parallelism (`parallel/fsdp.py`): the weight of every big sharded Linear is stored as rows d of dp and gathered
inside the forward; the tiny gate projection (`heads // world` rows) stays whole on every replica.

Collectives run on the group given to `shard_av_dit`: a `torch.distributed` group (gloo on the CPU, the xla
backend's world on Neuron) or a `("replicas", ...)` marker of `parallel/mesh.py`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..model.av_dit import AVDiT
from ..model.transformer.attention import Attention
from ..model.transformer.block import StreamParams
from .collectives import all_reduce_shared, all_reduce_sum, tp_fan_out
from .fsdp import full_weight, shard_rows


class ShardedLinear(nn.Module):
    """Column-sharded Linear: this rank's rows of W and of the bias. `fan`: mark the (replicated) input with
    `tp_fan_out` here; the Linears of an attention leave that to `Attention.fan_in` (one all-reduce for q, k, v
    and the gate instead of four)."""

    _full = None          # the gathered weight while inside `fsdp.gathered` (a plain attribute, not a buffer)

    def __init__(self, weight_local: torch.Tensor, bias_local: torch.Tensor | None, group=None, fan: bool = True,
                 dp_rows: bool = True):
        super().__init__()
        self.weight = nn.Parameter(weight_local)
        self.bias = None if bias_local is None else nn.Parameter(bias_local)
        self.group, self.fan, self.dp_rows = group, fan, dp_rows
        self.dp = None                                   # (d, dp, group) once `shard_av_dit_dp` cut the weight by rows

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fan:
            x = tp_fan_out(x, self.group)
        return F.linear(x, full_weight(self), self.bias)


class RowParallelLinear(nn.Module):
    """Linear over a column-sharded input: y = all_reduce(x_local @ W_local^T) + b (the bias is replicated)."""

    _full = None          # the gathered weight while inside `fsdp.gathered` (a plain attribute, not a buffer)

    def __init__(self, weight_local: torch.Tensor, bias: torch.Tensor | None, group):
        super().__init__()
        self.weight = nn.Parameter(weight_local)
        self.bias = None if bias is None else nn.Parameter(bias)
        self.group, self.dp_rows = group, True
        self.dp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = all_reduce_sum(F.linear(x, full_weight(self)), self.group)
        return y if self.bias is None else y + self.bias


class TPRMSNorm(nn.Module):
    """RMSNorm whose last dim is head-sharded across ranks: global RMS via one all-reduce."""

    def __init__(self, full_dim: int, eps: float, weight_local: torch.Tensor, group):
        super().__init__()
        self.full_dim, self.eps, self.group = full_dim, eps, group
        self.weight = nn.Parameter(weight_local)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x if x.dtype == torch.float64 else x.float()          # (float64 only in the parity gates)
        ssq = all_reduce_shared((xf ** 2).sum(dim=-1, keepdim=True), self.group)
        rstd = torch.rsqrt(ssq / self.full_dim + self.eps).to(x.dtype)
        return x * rstd * self.weight


def _col(lin: nn.Linear, rank: int, world: int, group=None, fan: bool = True, dp_rows: bool = True) -> ShardedLinear:
    """Slice the OUTPUT features of a Linear for this rank."""
    n = lin.weight.shape[0] // world
    w = lin.weight.data[rank * n:(rank + 1) * n].clone()
    b = None if lin.bias is None else lin.bias.data[rank * n:(rank + 1) * n].clone()
    return ShardedLinear(w, b, group, fan, dp_rows)


def _row(lin: nn.Linear, rank: int, world: int, group) -> RowParallelLinear:
    """Slice the INPUT features of a Linear for this rank, all-reduce the output."""
    n = lin.weight.shape[1] // world
    w = lin.weight.data[:, rank * n:(rank + 1) * n].clone()
    b = None if lin.bias is None else lin.bias.data.clone()
    return RowParallelLinear(w, b, group)


def _shard_attention(attn: Attention, rank: int, world: int, group) -> None:
    if attn.heads % world:
        raise ValueError(f"{attn.heads} heads not divisible by tp={world}")
    hpr = attn.heads // world
    attn.to_q, attn.to_k, attn.to_v = (_col(l, rank, world, group, fan=False) for l in (attn.to_q, attn.to_k, attn.to_v))
    if attn.to_gate_logits is not None:
        attn.to_gate_logits = _col(attn.to_gate_logits, rank, world, group, fan=False, dp_rows=False)
    attn.to_out = nn.Sequential(_row(attn.to_out[0], rank, world, group), nn.Identity())
    full = attn.inner
    for name in ("q_norm", "k_norm"):
        norm = getattr(attn, name)
        n = full // world
        setattr(attn, name, TPRMSNorm(full, norm.eps, norm.weight.data[rank * n:(rank + 1) * n].clone(), group))
    attn.heads, attn.inner = hpr, hpr * attn.head_dim
    attn.fan_in = (lambda x, _g=group: tp_fan_out(x, _g)) if group is not None else None


def _shard_stream(p: StreamParams, rank: int, world: int, group) -> None:
    _shard_attention(p.attn1, rank, world, group)
    _shard_attention(p.attn2, rank, world, group)
    p.ff.net[0].proj = _col(p.ff.net[0].proj, rank, world, group)
    p.ff.net[2] = _row(p.ff.net[2], rank, world, group)


def shard_av_dit(model: AVDiT, rank: int, world: int, group, force: bool = False) -> AVDiT:
    """Shard every block of a fully-materialised (or meta) `AVDiT` in place for `rank`. world 1 = no-op unless
    `force` (the big Linears become the sharded classes with one shard, which `shard_av_dit_dp` needs)."""
    if world == 1 and not force:
        return model
    for block in model.blocks:
        _shard_stream(block.video, rank, world, group)
        _shard_stream(block.audio, rank, world, group)
        _shard_attention(block.audio_to_video_attn, rank, world, group)
        _shard_attention(block.video_to_audio_attn, rank, world, group)
    model.tp = (rank, world)
    return model


def shard_av_dit_dp(model: AVDiT, d: int, dp: int, group) -> AVDiT:
    """Second cut, over the `dp` data-parallel replicas (`parallel/fsdp.py`): the weight of every big sharded Linear
    of a model already cut by `shard_av_dit` (`force=True` at tp = 1) keeps the rows of replica `d`. dp 1 = no-op."""
    if dp == 1:
        return model
    n = 0
    for module in model.modules():
        if isinstance(module, (ShardedLinear, RowParallelLinear)) and module.dp_rows:
            shard_rows(module, d, dp, group)
            n += 1
    if not n:
        raise ValueError("shard_av_dit_dp needs a model cut by shard_av_dit(..., force=True)")
    model.replica = (d, dp)
    return model


def is_local(name: str, module: nn.Module) -> bool:
    """True for a parameter that holds only this rank's shard."""
    if isinstance(module, ShardedLinear):
        return True
    return isinstance(module, (RowParallelLinear, TPRMSNorm)) and name == "weight"


def local_parameter_names(model: nn.Module) -> set:
    """Names of the rank-local parameters of a sharded model; every other parameter is replicated on all ranks."""
    out = set()
    for mname, module in model.named_modules():
        for pname, _ in module.named_parameters(recurse=False):
            if is_local(pname, module):
                out.add(f"{mname}.{pname}" if mname else pname)
    return out


def slice_heads(pe: tuple[torch.Tensor, torch.Tensor], rank: int, world: int):
    """(cos, sin) (B, H, T, dh/2) -> this rank's heads, contiguous."""
    cos, sin = pe
    h = cos.shape[1] // world
    return cos[:, rank * h:(rank + 1) * h].contiguous(), sin[:, rank * h:(rank + 1) * h].contiguous()


__all__ = ["shard_av_dit", "shard_av_dit_dp", "ShardedLinear", "RowParallelLinear", "TPRMSNorm", "all_reduce_sum",
           "local_parameter_names", "is_local", "slice_heads"]
