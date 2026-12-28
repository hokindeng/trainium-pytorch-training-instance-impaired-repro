"""Timestep conditioning (PixArt-alpha AdaLN-single, as LTX-2.3 uses it).

    AdaLNSingle(dim, n)(t) -> (modulation (N, n * dim), embedded (N, dim))

`t` is a flat vector of scaled timesteps (sigma * 1000), one per token or one
per sample. The 256-d sinusoid (cos first) goes through a 2-layer MLP to
`dim`; the modulation head emits `n` (shift, scale, gate...) vectors that the
blocks add to their learned per-block tables.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def timestep_sinusoid(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    """(N,) -> (N, dim), [cos | sin] halves (flip_sin_to_cos=True, shift 0)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    ang = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


class TimestepEmbedder(nn.Module):
    """`emb.timestep_embedder.linear_{1,2}` in the checkpoint."""

    def __init__(self, dim: int, sinusoid_dim: int = 256):
        super().__init__()
        self.linear_1 = nn.Linear(sinusoid_dim, dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(s)))


class _Emb(nn.Module):
    """Container matching the `emb.` key prefix."""

    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(dim)

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.timestep_embedder(timestep_sinusoid(t).to(dtype))


class AdaLNSingle(nn.Module):
    def __init__(self, dim: int, n_params: int):
        super().__init__()
        self.emb = _Emb(dim)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, n_params * dim, bias=True)

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.emb(t.flatten(), dtype)
        return self.linear(self.silu(embedded)), embedded
