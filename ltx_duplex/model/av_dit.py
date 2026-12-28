"""The LTX-2.3 dual-stream diffusion transformer (video 48 x 4096, audio
48 x 2048, coupled every block by audio<->video cross-attention).

    AVDiT(cfg)(video: StreamInput | None, audio: StreamInput | None)
        -> (video velocity (B, Tv, Cv) | None, audio velocity (B, Ta, Ca) | None)

Both streams are velocity-parameterised flow-matching heads
(v = noise - x0) over the per-token sigma in `timesteps` — a token with
sigma 0 is a clean condition token (the "frozen audio" of the a2v mode, the
clean history of the streaming session).

Positions are physical: (B, 3, T, 2) [seconds, px, px] bounds for video,
(B, 1, T, 2) seconds for audio; see `model/patchify.py`. The audio-video
cross-attention rotates both sides with a shared time-only RoPE so the two
streams align in seconds.

Text enters per stream through `context` (already projected by the Gemma
connector to the stream's context dim). It is optional here: with
`context=None` the text cross-attention is skipped entirely (an *untrained*
configuration — use the encoded empty prompt for "no text").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from .transformer.adaln import AdaLNSingle
from .transformer.block import AVBlock, BlockInput
from .transformer.rope import rope_freqs


@dataclass
class StreamInput:
    tokens: torch.Tensor                      # (B, T, Cin) patchified latents
    timesteps: torch.Tensor                   # (B, T) or (B,) sigma per token
    sigma: torch.Tensor                       # (B,) or (B, n_chunks): sigma per sample / per equal-sized chunk
                                              # (prompt K/V AdaLN and the AV cross-attention gates)
    positions: torch.Tensor                   # (B, n_axes, T, 2) bounds
    context: torch.Tensor | None = None       # (B, L, Dctx)
    context_mask: torch.Tensor | None = None  # (B, L) in {0, 1}; None = all valid
    self_mask: torch.Tensor | None = None     # (B, T, T) in [0, 1], or bool (B|1, 1, T, T); None = full
    cross_mask: torch.Tensor | None = None    # bool (B|1, 1, T, T_other): this stream's queries over the other's keys
    # `duplex/` layout: tokens [:split] = stored history, tokens [split:] = the forward in progress. `sigma` is then
    # (B, 2) = [history sigma, current sigma], only the current tokens query the other stream (`cross_mask` is
    # (B|1, 1, T - split, T_other)) and their AV gate follows the other stream's CURRENT sigma.
    split: int | None = None
    extra: torch.Tensor | None = None         # (B|1, T, D) added to the projected tokens (role embeddings)


@dataclass
class StreamConfig:
    dim: int
    heads: int
    head_dim: int
    in_channels: int
    out_channels: int
    context_dim: int
    max_pos: tuple[float, ...]


@dataclass
class AVDiTConfig:
    video: StreamConfig = field(default_factory=lambda: StreamConfig(4096, 32, 128, 128, 128, 4096, (20, 2048, 2048)))
    audio: StreamConfig = field(default_factory=lambda: StreamConfig(2048, 32, 64, 128, 128, 2048, (20,)))
    layers: int = 48
    eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_float64: bool = True              # checkpoint `frequencies_precision: float64`
    timestep_scale: float = 1000.0
    av_ca_timestep_scale: float = 1000.0
    gated_attention: bool = True
    attention_backend: str = "sdpa"

    @classmethod
    def from_checkpoint_config(cls, t: dict) -> "AVDiTConfig":
        """`t` = the `transformer` section of the checkpoint's embedded config."""
        if not t.get("cross_attention_adaln", False) or not t.get("use_audio_video_cross_attention", False):
            raise ValueError("ltx_duplex implements the LTX-2.3 AV geometry (cross-attention AdaLN + AV cross-attention)")
        return cls(
            video=StreamConfig(
                t["num_attention_heads"] * t["attention_head_dim"], t["num_attention_heads"], t["attention_head_dim"],
                t["in_channels"], t["out_channels"], t["cross_attention_dim"], tuple(t["positional_embedding_max_pos"])),
            audio=StreamConfig(
                t["audio_num_attention_heads"] * t["audio_attention_head_dim"], t["audio_num_attention_heads"],
                t["audio_attention_head_dim"], t.get("audio_in_channels", 128), t["audio_out_channels"],
                t["audio_cross_attention_dim"], tuple(t["audio_positional_embedding_max_pos"])),
            layers=t["num_layers"], eps=t["norm_eps"], rope_theta=t["positional_embedding_theta"],
            rope_float64=t.get("frequencies_precision") == "float64",
            timestep_scale=float(t["timestep_scale_multiplier"]),
            av_ca_timestep_scale=float(t.get("av_ca_timestep_scale_multiplier", 1)),
            gated_attention=bool(t.get("apply_gated_attention", False)),
        )


class _Head(nn.Module):
    """Output head: AdaLN (2 rows) -> LayerNorm (no affine) -> Linear."""

    def __init__(self, dim: int, out_channels: int, eps: float):
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.empty(2, dim))
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)
        self.proj_out = nn.Linear(dim, out_channels)

    def forward(self, x: torch.Tensor, embedded: torch.Tensor) -> torch.Tensor:
        vals = self.scale_shift_table[None, None].to(x.dtype) + embedded[:, :, None]   # (B, T|1, 2, D)
        shift, scale = vals[:, :, 0], vals[:, :, 1]
        return self.proj_out(self.norm_out(x) * (1 + scale) + shift)


class AVDiT(nn.Module):
    def __init__(self, cfg: AVDiTConfig):
        super().__init__()
        self.cfg = cfg
        v, a = cfg.video, cfg.audio
        if a.context_dim != a.dim or v.context_dim != v.dim:
            # The text context is viewed to the stream's inner dim before cross-attention
            # (ltx_core `_prepare_context`), and `audio_cross_attention_dim` doubles as the
            # a2v/v2a RoPE dim: both context dims must equal their stream dims (4096 / 2048).
            raise ValueError("context_dim must equal the stream dim for both video and audio")
        # video stream
        self.patchify_proj = nn.Linear(v.in_channels, v.dim)
        self.adaln_single = AdaLNSingle(v.dim, 9)
        self.prompt_adaln_single = AdaLNSingle(v.dim, 2)
        self.video_head = _Head(v.dim, v.out_channels, cfg.eps)
        # audio stream
        self.audio_patchify_proj = nn.Linear(a.in_channels, a.dim)
        self.audio_adaln_single = AdaLNSingle(a.dim, 9)
        self.audio_prompt_adaln_single = AdaLNSingle(a.dim, 2)
        self.audio_head = _Head(a.dim, a.out_channels, cfg.eps)
        # audio-video cross-attention conditioning
        self.av_ca_video_scale_shift_adaln_single = AdaLNSingle(v.dim, 4)
        self.av_ca_audio_scale_shift_adaln_single = AdaLNSingle(a.dim, 4)
        self.av_ca_a2v_gate_adaln_single = AdaLNSingle(v.dim, 1)
        self.av_ca_v2a_gate_adaln_single = AdaLNSingle(a.dim, 1)
        self.cross_max_pos = max(v.max_pos[0], a.max_pos[0])
        self.blocks = nn.ModuleList([
            AVBlock(v.dim, v.heads, v.head_dim, v.context_dim, a.dim, a.heads, a.head_dim, a.context_dim,
                    eps=cfg.eps, gated=cfg.gated_attention, backend=cfg.attention_backend)
            for _ in range(cfg.layers)
        ])
        self.grad_checkpointing = False
        self.tp = (0, 1)   # (rank, world) once `parallel.tp.shard_av_dit` has sharded the heads

    def rope(self, positions, dim, heads, max_pos, dtype):
        """RoPE tables for `heads` (the FULL head count), sliced to this rank's heads under TP."""
        cfg = self.cfg
        # Built on the host: the tables depend only on the (small) positions, and feeding them as
        # graph inputs keeps sin/cos out of the compiled graph (neuronx-cc 2.22 fails on the
        # streaming layout's sine: NCC_ITEN404, 2026-11-04).
        # Positions may live on the host (streaming) or on the model's device (dense forward); the
        # tables always go where the weights are. Under TP the slice happens on the host too, so the
        # graph receives the final (B, H_local, T, dh/2) tables as plain inputs (an in-graph slice is
        # lazy: materialised after the first step, which splits step 0 and steps >= 1 into two graphs).
        dev = next(self.parameters()).device
        cos, sin = rope_freqs(positions.detach().cpu(), dim, heads, max_pos, cfg.rope_theta, cfg.rope_float64, dtype)
        rank, world = self.tp
        if world > 1:
            h = heads // world
            cos, sin = cos[:, rank * h:(rank + 1) * h].contiguous(), sin[:, rank * h:(rank + 1) * h].contiguous()
        return cos.to(dev), sin.to(dev)

    def local_heads(self, stream: str) -> int:
        heads = (self.cfg.video if stream == "video" else self.cfg.audio).heads
        return heads // self.tp[1]

    # ---- input preparation -------------------------------------------------
    def _timestep(self, adaln: AdaLNSingle, t: torch.Tensor, batch: int, dtype: torch.dtype):
        mod, emb = adaln(t * self.cfg.timestep_scale, dtype)
        return mod.view(batch, -1, mod.shape[-1]), emb.view(batch, -1, emb.shape[-1])

    @staticmethod
    def _context_bias(mask: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
        if mask is None or torch.is_floating_point(mask):
            return mask
        return ((mask - 1).to(dtype) * torch.finfo(dtype).max).view(mask.shape[0], 1, 1, mask.shape[-1])

    @staticmethod
    def _self_bias(mask: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
        """(B, T, T) in [0, 1] -> additive log-space bias (B, 1, T, T); bool passes through."""
        if mask is None or mask.dtype == torch.bool:
            return mask
        finfo = torch.finfo(dtype)
        bias = torch.full_like(mask, finfo.min, dtype=dtype)
        pos = mask > 0
        bias[pos] = torch.log(mask[pos].clamp(min=finfo.tiny)).to(dtype)
        return bias.unsqueeze(1)

    def prepare(self, s: StreamInput, other: StreamInput | None, stream: str) -> BlockInput:
        cfg = self.cfg
        if stream == "video":
            sc, proj, adaln, p_adaln = cfg.video, self.patchify_proj, self.adaln_single, self.prompt_adaln_single
            ss_adaln, gate_adaln = self.av_ca_video_scale_shift_adaln_single, self.av_ca_a2v_gate_adaln_single
        else:
            sc, proj, adaln, p_adaln = cfg.audio, self.audio_patchify_proj, self.audio_adaln_single, self.audio_prompt_adaln_single
            ss_adaln, gate_adaln = self.av_ca_audio_scale_shift_adaln_single, self.av_ca_v2a_gate_adaln_single
        x = proj(s.tokens)
        if s.extra is not None:
            x = x + s.extra.to(x.dtype)
        b, t, dtype = x.shape[0], x.shape[1], x.dtype
        ts, emb = self._timestep(adaln, s.timesteps, b, dtype)
        prompt_ts, _ = self._timestep(p_adaln, s.sigma, b, dtype)        # (B, n_chunks|1, 2D)
        pe = self.rope(s.positions, sc.dim, sc.heads, sc.max_pos, dtype)
        context = None if s.context is None else s.context.view(b, -1, sc.context_dim)
        inp = BlockInput(
            x=x, ts=ts, prompt_ts=prompt_ts, pe=pe, context=context,
            context_bias=self._context_bias(s.context_mask, dtype) if context is not None else None,
            self_mask=self._self_bias(s.self_mask, dtype), cross_mask=s.cross_mask, embedded=emb, split=s.split,
        )
        if other is not None:
            # time-only RoPE at the a2v/v2a geometry (audio heads x audio head_dim)
            inp.cross_pe = self.rope(s.positions[:, :1], cfg.audio.dim, cfg.audio.heads, (self.cross_max_pos,), dtype)
            inp.cross_ss, _ = self._timestep(ss_adaln, s.timesteps, b, dtype)
            av_factor = cfg.av_ca_timestep_scale / cfg.timestep_scale
            other_sigma = other.sigma if s.split is None else other.sigma[:, 1]     # split: the other's current sigma
            gate, _ = self._timestep(gate_adaln, other_sigma * av_factor, b, dtype)   # (B, n_chunks|1, D)
            n = gate.shape[1]
            if n > 1:
                if t % n:
                    raise ValueError(f"{t} tokens not divisible into {n} equal chunks")
                gate = gate.repeat_interleave(t // n, dim=1)                        # per token
            inp.cross_gate = gate
        return inp

    # ---- forward ---------------------------------------------------------------
    def run_blocks(self, video: BlockInput | None, audio: BlockInput | None):
        for block in self.blocks:
            if self.grad_checkpointing and self.training:
                vx, ax = torch.utils.checkpoint.checkpoint(block, video, audio, use_reentrant=False)
            else:
                vx, ax = block(video, audio)
            if video is not None:
                video.x = vx
            if audio is not None:
                audio.x = ax
        return video, audio

    def heads_out(self, v: BlockInput | None, a: BlockInput | None):
        v_out = self.video_head(v.x, v.embedded) if v is not None else None
        a_out = self.audio_head(a.x, a.embedded) if a is not None else None
        return v_out, a_out

    def forward(self, video: StreamInput | None, audio: StreamInput | None):
        v = self.prepare(video, audio, "video") if video is not None else None
        a = self.prepare(audio, video, "audio") if audio is not None else None
        v, a = self.run_blocks(v, a)
        return self.heads_out(v, a)

    # ---- streaming: one chunk against the KV cache ---------------------------------
    def run_blocks_cached(self, video: BlockInput, audio: BlockInput | None, caches: list, write: bool):
        for block, cache in zip(self.blocks, caches):
            video.x, ax = block.forward_cached(video, audio, cache, write)
            if audio is not None:
                audio.x = ax
        return video, audio

    def run_blocks_static(self, video: BlockInput, audio: BlockInput | None, caches: list,
                          n_valid: torch.Tensor, slot: torch.Tensor, write: bool):
        for block, cache in zip(self.blocks, caches):
            video.x, ax = block.forward_static(video, audio, cache, n_valid, slot, write)
            if audio is not None:
                audio.x = ax
        return video, audio

    def forward_cached(self, video: StreamInput, audio: StreamInput | None, caches: list, write: bool,
                       video_kv_pe=None, audio_kv_pe=None, video_cross_kv_pe=None, audio_cross_kv_pe=None,
                       n_valid: torch.Tensor | None = None, slot: torch.Tensor | None = None):
        """`video` / `audio` hold ONE chunk; `caches` is one `BlockCache` per block
        (see `inference/streaming.py`, which builds the `*_kv_pe` RoPE tables over
        [history | current]). With `n_valid` (a device tensor) and `slot` the caches
        are `StaticBlockCache`s and the fixed-shape path runs."""
        v = self.prepare(video, audio, "video")
        v.kv_pe, v.cross_kv_pe = video_kv_pe, video_cross_kv_pe
        a = None
        if audio is not None:
            a = self.prepare(audio, video, "audio")
            a.kv_pe, a.cross_kv_pe = audio_kv_pe, audio_cross_kv_pe
        if n_valid is None:
            v, a = self.run_blocks_cached(v, a, caches, write)
        else:
            v, a = self.run_blocks_static(v, a, caches, n_valid, slot, write)
        return self.heads_out(v, a)
