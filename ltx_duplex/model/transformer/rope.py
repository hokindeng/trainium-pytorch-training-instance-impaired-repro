"""Rotary position embedding in the LTX-2.3 "split" form.

Positions arrive as per-token [start, end) bounds, (B, n_axes, T, 2), in
physical units (seconds for time, pixels for height/width). Each axis is
evaluated at the midpoint of its bounds, normalised by `max_pos[axis]` to a
fraction, mapped to [-1, 1], and multiplied by a per-axis bank of
`dim // (2 * n_axes)` geometric frequencies (1 .. theta, times pi/2). The
resulting (B, T, n_axes * n_freq) angles are front-padded with zero angles up
to `dim // 2`, split across heads, and applied as

    out = [x1 * cos - x2 * sin,  x2 * cos + x1 * sin]

where x1 / x2 are the first / second half of each head's channels (the "split"
layout: NOT interleaved pairs). The rotation is computed out of place
(two products + a cat) so it lowers cleanly on Neuron.

`rope_freqs` is linear in position, so a constant shift of every position
(the rolling window of the streaming session) is a pure phase change —
attention scores depend only on relative positions.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch


@functools.lru_cache(maxsize=8)
def _freq_bank(theta: float, n_axes: int, dim: int, float64: bool) -> torch.Tensor:
    """`dim // (2 * n_axes)` angles per unit position, geometric from 1 to
    theta, scaled by pi/2. The checkpoint's `frequencies_precision` selects
    the float64 (numpy) or float32 (torch linspace) construction — they
    differ in the last bits, so this is a config value, not a choice."""
    n = dim // (2 * n_axes)
    if float64:
        exps = np.linspace(0.0, 1.0, n, dtype=np.float64)          # log_theta(1)..log_theta(theta)
        bank = np.power(theta, exps) * math.pi / 2
        return torch.tensor(bank, dtype=torch.float32)
    exps = torch.linspace(math.log(1, theta), math.log(theta, theta), n, dtype=torch.float32)
    return (theta ** exps).to(torch.float32) * math.pi / 2


def rope_freqs(
    positions: torch.Tensor,
    dim: int,
    heads: int,
    max_pos: list[float] | tuple[float, ...],
    theta: float = 10000.0,
    float64_bank: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """positions (B, n_axes, T, 2) bounds -> (cos, sin), each (B, H, T, dim//H//2).

    `dim` is the attention inner dim (heads * head_dim) the rotation is
    applied to. The midpoint of each token's bounds is used."""
    if positions.ndim != 4 or positions.shape[-1] != 2:
        raise ValueError(f"positions must be (B, n_axes, T, 2), got {tuple(positions.shape)}")
    n_axes = positions.shape[1]
    if n_axes != len(max_pos):
        raise ValueError(f"{n_axes} position axes but max_pos has {len(max_pos)} entries")
    mid = (positions[..., 0] + positions[..., 1]) / 2.0                 # (B, n_axes, T)
    scale = torch.tensor(list(max_pos), dtype=mid.dtype, device=mid.device).view(1, n_axes, 1)
    frac = (mid / scale).transpose(1, 2)                                 # (B, T, n_axes) in [0, 1]
    bank = _freq_bank(float(theta), n_axes, dim, float64_bank).to(mid.device)   # (n_freq,)
    # (B, T, n_axes, n_freq) -> (B, T, n_freq, n_axes) -> (B, T, n_freq * n_axes)
    angles = (bank * (frac.unsqueeze(-1) * 2 - 1)).transpose(-1, -2).flatten(2)
    cos, sin = angles.cos(), angles.sin()
    pad = dim // 2 - angles.shape[-1]
    if pad:
        cos = torch.cat([torch.ones_like(cos[..., :pad]), cos], dim=-1)
        sin = torch.cat([torch.zeros_like(sin[..., :pad]), sin], dim=-1)
    b, t = cos.shape[:2]
    cos = cos.view(b, t, heads, -1).transpose(1, 2)                      # (B, H, T, dh/2)
    sin = sin.view(b, t, heads, -1).transpose(1, 2)
    return cos.to(dtype), sin.to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, H, T, dh), cos/sin (B|1, H, T, dh//2) -> rotated x (split layout)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
