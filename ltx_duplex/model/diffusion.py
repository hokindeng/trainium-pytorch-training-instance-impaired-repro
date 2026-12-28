"""Flow-matching primitives (stateless).

Linear path x_sigma = (1 - sigma) x0 + sigma * noise, sigma in [0, 1]; the
model emits the velocity v = noise - x0, so x0 = x_sigma - sigma * v and an
Euler step is x <- x + v * (sigma_next - sigma).

`sigma` may be a scalar, (B,), or per-token (B, T) — per-token is how clean
condition tokens (sigma 0) coexist with noisy ones in one sequence.
"""

from __future__ import annotations

import math

import torch


def _bcast(sigma, x: torch.Tensor) -> torch.Tensor:
    if not isinstance(sigma, torch.Tensor):
        return torch.as_tensor(sigma, dtype=x.dtype, device=x.device)
    s = sigma.to(device=x.device, dtype=x.dtype)
    if s.ndim == 1:
        s = s.view(-1, *([1] * (x.ndim - 1)))
    elif s.ndim == 2:
        s = s.unsqueeze(-1)
    return s


def to_denoised(x_sigma: torch.Tensor, velocity: torch.Tensor, sigma) -> torch.Tensor:
    return x_sigma - velocity * _bcast(sigma, x_sigma)


def to_velocity(x_sigma: torch.Tensor, x0: torch.Tensor, sigma) -> torch.Tensor:
    return (x_sigma - x0) / _bcast(sigma, x_sigma).clamp_min(1e-8)


def add_noise(x0: torch.Tensor, noise: torch.Tensor, sigma) -> torch.Tensor:
    s = _bcast(sigma, x0)
    return (1 - s) * x0 + s * noise


def euler_step(x: torch.Tensor, velocity: torch.Tensor, sigma, sigma_next) -> torch.Tensor:
    """fp32 arithmetic, result in x's dtype (keep the sampler state fp32)."""
    xf = x.float()
    dt = _bcast(sigma_next, xf) - _bcast(sigma, xf)
    return (xf + velocity.float() * dt).to(x.dtype)


def ltx_sigmas(steps: int, num_tokens: int, base_shift: float = 0.95, max_shift: float = 2.05,
               stretch: bool = True, terminal: float = 0.1, device=None) -> torch.Tensor:
    """The LTX-2 schedule: descending [1 .. 0], steps + 1 values, with a
    token-count-dependent time shift and a terminal stretch."""
    x1, x2 = 1024, 4096
    mm = (max_shift - base_shift) / (x2 - x1)
    shift = num_tokens * mm + (base_shift - mm * x1)
    s = torch.linspace(1.0, 0.0, steps + 1, device=device)
    s = torch.where(s != 0, math.exp(shift) / (math.exp(shift) + (1.0 / s - 1.0)), s)
    if stretch:
        nz = s != 0
        one_minus = 1.0 - s[nz]
        s[nz] = 1.0 - one_minus * ((1.0 - terminal) / one_minus[-1])
    return s.to(torch.float32)
