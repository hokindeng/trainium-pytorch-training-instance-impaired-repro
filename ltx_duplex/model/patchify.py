"""Latent grids <-> token sequences, and the physical per-token positions
the RoPE consumes.

Video latent (B, C, F, H, W), patch 1 on every axis: tokens are (f, h, w)
row-major, width fastest. Positions are [start, end) bounds per axis in
pixel space (VAE scale 8 x 32 x 32), the first latent frame covering a single
pixel frame (causal VAE), and time divided by fps -> seconds.

Audio latent (B, C, T, M) (C=8 channels x M=16 mel-latent bins = 128 per
token) from the LTX audio VAE: 16 kHz, mel hop 160 (100 frames/s), x4
temporal compression -> 25 latent frames/s. Positions are [start, end)
seconds, shifted for the causal receptive field: latent i covers mel frames
[4i + 1 - 4, 4i + 1 + ... ) clipped at 0.

One 320 ms chunk = 1 video latent frame (8 pixel frames @ 25 fps) = 8 audio
latent frames.
"""

from __future__ import annotations

import torch
from einops import rearrange

VIDEO_VAE_SCALE = (8, 32, 32)            # time, height, width
AUDIO_SAMPLE_RATE = 16000
AUDIO_MEL_HOP = 160
AUDIO_LATENT_DOWNSAMPLE = 4
AUDIO_LATENTS_PER_SECOND = AUDIO_SAMPLE_RATE / AUDIO_MEL_HOP / AUDIO_LATENT_DOWNSAMPLE   # 25.0


# ----------------------------------------------------------------- video
def patchify_video(latent: torch.Tensor) -> torch.Tensor:
    return rearrange(latent, "b c f h w -> b (f h w) c")


def unpatchify_video(tokens: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    return rearrange(tokens, "b (f h w) c -> b c f h w", f=f, h=h, w=w)


def video_positions(
    f: int, h: int, w: int, batch: int = 1, fps: float = 25.0,
    frame_offset: int = 0, device=None, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """(B, 3, F*H*W, 2) bounds: [seconds, px, px]. `frame_offset` shifts the
    latent frame index (the chunk's place in the stream); the causal
    first-frame fix applies to absolute latent frame 0 only."""
    g = torch.meshgrid(
        torch.arange(f, device=device) + frame_offset,
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij",
    )
    start = torch.stack(g).flatten(1).to(dtype)                         # (3, T)
    bounds = torch.stack([start, start + 1], dim=-1)                     # (3, T, 2)
    scale = torch.tensor(VIDEO_VAE_SCALE, device=device, dtype=dtype).view(3, 1, 1)
    px = bounds * scale
    px[0] = (px[0] + 1 - VIDEO_VAE_SCALE[0]).clamp(min=0) / fps
    return px.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()


# ----------------------------------------------------------------- audio
def patchify_audio(latent: torch.Tensor) -> torch.Tensor:
    return rearrange(latent, "b c t m -> b t (c m)")


def unpatchify_audio(tokens: torch.Tensor, channels: int, mel_bins: int) -> torch.Tensor:
    return rearrange(tokens, "b t (c m) -> b c t m", c=channels, m=mel_bins)


def _audio_seconds(idx: torch.Tensor) -> torch.Tensor:
    mel = idx * AUDIO_LATENT_DOWNSAMPLE
    mel = (mel + 1 - AUDIO_LATENT_DOWNSAMPLE).clamp(min=0)
    return mel * AUDIO_MEL_HOP / AUDIO_SAMPLE_RATE


def audio_positions(
    t: int, batch: int = 1, frame_offset: int = 0, device=None, dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """(B, 1, T, 2) bounds in seconds for latent frames [offset, offset + t)."""
    idx = torch.arange(frame_offset, frame_offset + t, device=device, dtype=dtype)
    bounds = torch.stack([_audio_seconds(idx), _audio_seconds(idx + 1)], dim=-1)   # (T, 2)
    return bounds.view(1, 1, t, 2).expand(batch, -1, -1, -1).contiguous()
