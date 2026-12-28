"""Build ONE rank's shard of `AVDiT` without ever holding the full model in host RAM.

The model is constructed on the meta device (shapes only), cut for this rank (`shard_av_dit`, `shard_av_dit_dp`),
and every parameter is then read from the source as exactly the slice this rank keeps:

    load_av_dit_shard(release.safetensors, t, tp, group, d, dp, dp_group)    the LTX release file, read lazily
                                                                             (safetensors `get_slice`)
    materialize(model, state)                                                any state dict of this rank's shapes
                                                                             (a training checkpoint, `load_rank`)
Per rank this costs 1 / (tp * dp) of the big weights plus the small replicated tensors. The cuts are those of
`parallel/tp.py` (`duplex/checkpoint.py: kind`): "col" = rows of this rank, "row" = columns of this rank; a
dp-sharded weight additionally keeps rows d of dp of what is left.
"""

from __future__ import annotations

import torch
from torch import nn

from ..model.av_dit import AVDiT, AVDiTConfig
from .fsdp import dp_sharded_names
from .tp import shard_av_dit, shard_av_dit_dp


def meta_shard(cfg: AVDiTConfig, rank: int, world: int, group, d: int = 0, dp: int = 1, dp_group=None) -> AVDiT:
    """This rank's module tree with meta (shape-only) parameters."""
    with torch.device("meta"):
        model = AVDiT(cfg)
    shard_av_dit(model, rank, world, group, force=dp > 1)
    shard_av_dit_dp(model, d, dp, dp_group)
    return model


def _set(model: nn.Module, name: str, value: torch.Tensor) -> None:
    mod_name, _, pname = name.rpartition(".")
    mod = model.get_submodule(mod_name) if mod_name else model
    old = mod._parameters[pname]
    if tuple(old.shape) != tuple(value.shape):
        raise ValueError(f"{name}: source {tuple(value.shape)} vs this rank's shape {tuple(old.shape)}")
    mod._parameters[pname] = nn.Parameter(value.contiguous(), requires_grad=old.requires_grad)


def materialize(model: nn.Module, state: dict, dtype: torch.dtype | None = None, prefix: str = "") -> nn.Module:
    """Replace every (meta) parameter of `model` by `state[prefix + name]`."""
    for name, _ in list(model.named_parameters()):
        v = state[prefix + name]
        _set(model, name, v.to(dtype) if dtype is not None else v)
    return model


def load_av_dit_shard(path: str, rank: int, world: int, group, d: int = 0, dp: int = 1, dp_group=None,
                      dtype: torch.dtype = torch.float32, cfg: AVDiTConfig | None = None) -> AVDiT:
    from safetensors import safe_open

    from ..duplex.checkpoint import kind
    from ..weights.ltx_checkpoint import map_dit_key, read_config

    cfg = AVDiTConfig.from_checkpoint_config(read_config(path)["transformer"]) if cfg is None else cfg
    model = meta_shard(cfg, rank, world, group, d, dp, dp_group)
    rows = dp_sharded_names(model) if dp > 1 else set()
    with safe_open(path, framework="pt", device="cpu") as f:
        source = {ours: key for key in f.keys() if (ours := map_dit_key(key)) is not None}
        for name, _ in list(model.named_parameters()):
            if name not in source:
                raise KeyError(f"AVDiT parameter {name} not in {path}")
            sl = f.get_slice(source[name])
            shape, kd = sl.get_shape(), kind(name)
            if kd is None:
                t = sl[:]
            elif kd == "col":
                n = shape[0] // world
                a, b = rank * n, (rank + 1) * n
                if name in rows:
                    k = n // dp
                    a, b = a + d * k, a + (d + 1) * k
                t = sl[a:b]
            else:
                n = shape[1] // world
                k = shape[0] // dp if name in rows else shape[0]
                r0 = d * k if name in rows else 0
                t = sl[r0:r0 + k, rank * n:(rank + 1) * n]
            _set(model, name, t.to(dtype))
    return model


__all__ = ["meta_shard", "materialize", "load_av_dit_shard"]
