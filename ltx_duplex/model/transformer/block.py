"""One LTX-2.3 dual-stream block.

Per stream (video / audio), in this order:
    self-attention        AdaLN slots 0:3 (shift, scale, gate)
    text cross-attention  AdaLN slots 6:9 on the queries, prompt table on K/V
    [audio <-> video cross-attention, both directions from the same snapshot]
    feed-forward          AdaLN slots 3:6

Every AdaLN value = learned per-block table row + the stream's timestep
modulation (per token or per sample). The audio-video cross-attention has its
own 5-row tables: rows 0:2 modulate this stream when it is the QUERY side
(a2v for video, v2a for audio), rows 2:4 when it is the KEY side, row 4 is the
output gate, driven by the OTHER stream's sigma.

`BlockInput` is prepared once per forward by `AVDiT` and shared by all blocks;
the block only reads it (and advances `x`). Everything is (B, T, D).

Two forwards share the parameters:
  * `forward(video, audio)`            dense — the sequence is whole; optional
    masks on self-attention (`self_mask`) and on the AV cross-attention
    (`cross_mask`: video's masks a2v, audio's masks v2a) express the packed
    block-causal layout used for teacher-forcing training.
  * `forward_cached(video, audio, cache, write)`   streaming — the inputs are
    ONE chunk; every sequence-wide attention (self, a2v, v2a) reads the keys
    and values of the past chunks from `cache` (stored pre-RoPE, rotated here
    with `kv_pe` / `cross_kv_pe` over [history | current]) and, when `write`
    is set, appends the current chunk's. Text cross-attention is never cached.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .attention import Attention
from .feed_forward import FeedForward
from .rope import apply_rope

PE = tuple[torch.Tensor, torch.Tensor]


@dataclass
class BlockInput:
    x: torch.Tensor                                   # (B, T, D)
    ts: torch.Tensor                                  # (B, T|1, 9*D) timestep modulation
    prompt_ts: torch.Tensor                           # (B, n_chunks|1, 2*D) text K/V modulation per chunk
    pe: PE                                            # self-attention RoPE (cos, sin) of these tokens
    context: torch.Tensor | None = None               # (B, L, Dctx) text tokens
    context_bias: torch.Tensor | None = None          # additive (B, 1, 1, L) or None
    self_mask: torch.Tensor | None = None             # bool / additive, broadcast to (B, H, T, T)
    cross_pe: PE | None = None                        # 1-axis RoPE for a2v / v2a (these tokens)
    cross_ss: torch.Tensor | None = None              # (B, T|1, 4*D)
    cross_gate: torch.Tensor | None = None            # (B, T|1, D) from the other stream's per-chunk sigma
    cross_mask: torch.Tensor | None = None            # dense only: mask for this stream's queries in the AV cross-attn
    embedded: torch.Tensor | None = None              # (B, T|1, D) timestep embedding for the output head
    # history / current split (dense only, `duplex/`): tokens [:split] are stored history, tokens [split:] belong to
    # the forward in progress. `prompt_ts` then has two rows (history sigma, current sigma) and only the current
    # tokens are QUERIES of the AV cross-attention (`cross_mask` is (.., T - split, T_other)).
    split: int | None = None
    # streaming only: RoPE over [cached history | current] for the keys
    kv_pe: PE | None = None                           # self-attention keys
    cross_kv_pe: PE | None = None                     # this stream's tokens as KEYS of the AV cross-attn


@dataclass
class BlockCache:
    """Pre-RoPE keys / values of the past chunks, one list per attention."""
    v_k: list = field(default_factory=list)       # video self-attn   (B, Hv, Tc, dhv)
    v_v: list = field(default_factory=list)
    a_k: list = field(default_factory=list)       # audio self-attn   (B, Ha, Ta, dha)
    a_v: list = field(default_factory=list)
    a2v_k: list = field(default_factory=list)     # audio hidden as keys of a2v (B, Ha, Ta, dha)
    a2v_v: list = field(default_factory=list)
    v2a_k: list = field(default_factory=list)     # video hidden as keys of v2a (B, Ha, Tc, dha)
    v2a_v: list = field(default_factory=list)

    _LISTS = ("v_k", "v_v", "a_k", "a_v", "a2v_k", "a2v_v", "v2a_k", "v2a_v")

    def truncate(self, n_chunks: int) -> None:
        """Keep the first `n_chunks` chunks."""
        for name in self._LISTS:
            del getattr(self, name)[n_chunks:]

    def truncate_front(self, n_chunks: int) -> None:
        """Drop the oldest `n_chunks` chunks (rolling window eviction)."""
        for name in self._LISTS:
            del getattr(self, name)[:n_chunks]


class StaticBlockCache:
    """Fixed-shape variant for XLA / Neuron: every attention's keys and values of
    `slots` chunks live in preallocated buffers (B, H, slots*Tc, dh); filled
    slots are selected by a key mask built from a device tensor `n_valid`, so the
    compiled graph is the same at every chunk. Absolute positions only
    (slot i = chunk i)."""

    NAMES = ("v", "a", "a2v", "v2a")

    def __init__(self, slots: int, batch: int, tc_video: int, tc_audio: int,
                 video_heads: int, video_head_dim: int, audio_heads: int, audio_head_dim: int,
                 device=None, dtype: torch.dtype = torch.float32):
        geo = {"v": (video_heads, tc_video, video_head_dim), "a": (audio_heads, tc_audio, audio_head_dim),
               "a2v": (audio_heads, tc_audio, audio_head_dim), "v2a": (audio_heads, tc_video, audio_head_dim)}
        self.slots, self.tc = slots, {k: g[1] for k, g in geo.items()}
        for name, (h, tc, dh) in geo.items():
            # Built on the host and transferred: graph DATA from the first chunk on (a device-side
            # `zeros` is a constant in chunk 0's graph and a parameter afterwards -> two compiles).
            setattr(self, name + "_k", torch.zeros(batch, h, slots * tc, dh, dtype=dtype).to(device))
            setattr(self, name + "_v", torch.zeros(batch, h, slots * tc, dh, dtype=dtype).to(device))

    def write(self, name: str, slot: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Place (k, v) of the current chunk into slot `slot` (a 0-dim device tensor).
        A masked select over the whole buffer rather than `index_copy_`: the XLA lowering
        of index_copy produced a scatter the Neuron verifier rejects (NCC_EVRF031,
        2026-11-04), and a select is one static graph for every slot value."""
        tc = self.tc[name]
        sel = (torch.arange(self.slots * tc, device=k.device) // tc == slot).view(1, 1, -1, 1)
        for attr, src in ((name + "_k", k), (name + "_v", v)):
            buf = getattr(self, attr)
            setattr(self, attr, torch.where(sel, src.repeat(1, 1, self.slots, 1), buf))

    def key_mask(self, name: str, n_valid: torch.Tensor, device) -> torch.Tensor:
        """bool (1, 1, 1, slots*tc + tc): filled slots and the current chunk."""
        tc = self.tc[name]
        j = torch.arange(self.slots * tc + tc, device=device)
        return ((j < n_valid * tc) | (j >= self.slots * tc)).view(1, 1, 1, -1)


def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def _rows(table: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
    """The rows of an AdaLN table (n, D), each (D,), taken with a one-hot mask and a sum instead of indexing.
    Why: the backward of indexing / unbinding the PARAMETER assembles its gradient by concatenating rows, and
    neuronx-cc 2.22 fails on that concatenate inside a block's backward graph (NCC_IBIR243 "Access pattern out of
    bounds" on the (n, D) gradient, tiny device smoke 2026-11-24). Mask-and-sum has a multiply as its backward."""
    n = table.shape[0]
    eye = torch.eye(n, dtype=dtype, device=table.device)
    t = table.to(dtype)
    return [(t * eye[i][:, None]).sum(0) for i in range(n)]


def _ada(table: torch.Tensor, ts: torch.Tensor, sl: slice) -> tuple[torch.Tensor, ...]:
    """table (n, D) + ts (B, T|1, n*D) -> the rows in `sl`, each (B, T|1, D)."""
    b, t, _ = ts.shape
    n, d = table.shape
    rows, mods = _rows(table, ts.dtype), ts.view(b, t, n, d).unbind(2)
    return tuple(rows[i][None, None] + mods[i] for i in range(n)[sl])


def _attend_cached(attn: Attention, q_in: torch.Tensor, kv_in: torch.Tensor, q_pe: PE, kv_pe: PE,
                   k_hist: list, v_hist: list, write: bool) -> torch.Tensor:
    """q_in (B, Tq, Dq) current queries; kv_in (B, Tc, Dk) current keys/values;
    k_hist / v_hist the cached pre-RoPE history (appended to when `write`)."""
    q = apply_rope(attn.q_pre_rope(q_in), *q_pe)
    k_cur, v_cur = attn.k_pre_rope(kv_in), attn.v_heads(kv_in)
    k = apply_rope(torch.cat(k_hist + [k_cur], dim=2), *kv_pe)
    v = torch.cat(v_hist + [v_cur], dim=2)
    if write:
        k_hist.append(k_cur)
        v_hist.append(v_cur)
    return attn.to_out(attn.gate(q_in, attn.merge(attn.attend(q, k, v, None))))


def _attend_static(attn: Attention, q_in: torch.Tensor, kv_in: torch.Tensor, q_pe: PE, kv_pe: PE,
                   cache: StaticBlockCache, name: str, n_valid: torch.Tensor, slot: torch.Tensor, write: bool) -> torch.Tensor:
    """Fixed-shape counterpart of `_attend_cached`: keys = [all slots | current], masked to the filled ones."""
    q = apply_rope(attn.q_pre_rope(q_in), *q_pe)
    k_cur, v_cur = attn.k_pre_rope(kv_in), attn.v_heads(kv_in)
    k = apply_rope(torch.cat([getattr(cache, name + "_k"), k_cur], dim=2), *kv_pe)
    v = torch.cat([getattr(cache, name + "_v"), v_cur], dim=2)
    out = attn.attend(q, k, v, cache.key_mask(name, n_valid, q.device))
    if write:
        cache.write(name, slot, k_cur, v_cur)
    return attn.to_out(attn.gate(q_in, attn.merge(out)))


class StreamParams(nn.Module):
    """The per-stream parameters of one block (video or audio)."""

    def __init__(self, dim: int, heads: int, head_dim: int, context_dim: int, eps: float, gated: bool, backend: str):
        super().__init__()
        self.attn1 = Attention(dim, heads, head_dim, eps=eps, gated=gated, backend=backend)
        self.attn2 = Attention(dim, heads, head_dim, context_dim=context_dim, eps=eps, gated=gated, backend=backend)
        self.ff = FeedForward(dim)
        self.scale_shift_table = nn.Parameter(torch.empty(9, dim))
        self.prompt_scale_shift_table = nn.Parameter(torch.empty(2, dim))


class AVBlock(nn.Module):
    def __init__(
        self,
        video_dim: int, video_heads: int, video_head_dim: int, video_context_dim: int,
        audio_dim: int, audio_heads: int, audio_head_dim: int, audio_context_dim: int,
        eps: float = 1e-6, gated: bool = True, backend: str = "sdpa",
    ):
        super().__init__()
        self.eps = eps
        self.video = StreamParams(video_dim, video_heads, video_head_dim, video_context_dim, eps, gated, backend)
        self.audio = StreamParams(audio_dim, audio_heads, audio_head_dim, audio_context_dim, eps, gated, backend)
        # Q: video, K/V: audio — and the reverse. Both run audio's head geometry.
        self.audio_to_video_attn = Attention(video_dim, audio_heads, audio_head_dim, context_dim=audio_dim,
                                             eps=eps, gated=gated, backend=backend)
        self.video_to_audio_attn = Attention(audio_dim, audio_heads, audio_head_dim, context_dim=video_dim,
                                             eps=eps, gated=gated, backend=backend)
        self.scale_shift_table_a2v_ca_video = nn.Parameter(torch.empty(5, video_dim))
        self.scale_shift_table_a2v_ca_audio = nn.Parameter(torch.empty(5, audio_dim))

    # ---- shared pieces ------------------------------------------------------
    def _self_in(self, p: StreamParams, s: BlockInput):
        shift, scale, gate = _ada(p.scale_shift_table, s.ts, slice(0, 3))
        return rms_norm(s.x, self.eps) * (1 + scale) + shift, gate

    def _text(self, p: StreamParams, x: torch.Tensor, s: BlockInput) -> torch.Tensor:
        if s.context is None:
            return x
        xn = rms_norm(x, self.eps)
        shift_q, scale_q, gate_c = _ada(p.scale_shift_table, s.ts, slice(6, 9))
        shift_kv, scale_kv = _ada(p.prompt_scale_shift_table, s.prompt_ts, slice(0, 2))   # (B, n, D)
        q_in = xn * (1 + scale_q) + shift_q
        n = shift_kv.shape[1]
        if n == 1:
            kv_in = s.context * (1 + scale_kv) + shift_kv
            return x + p.attn2(q_in, context=kv_in, mask=s.context_bias) * gate_c
        if s.split is not None:
            # history tokens read the text K/V modulated by the history sigma, current tokens by the current one
            kv_in = s.context[:, None] * (1 + scale_kv[:, :, None]) + shift_kv[:, :, None]   # (B, 2, L, D)
            parts = [(q_in[:, :s.split], kv_in[:, 0]), (q_in[:, s.split:], kv_in[:, 1])]
            out = torch.cat([p.attn2(q, context=kv, mask=s.context_bias) for q, kv in parts if q.shape[1]], dim=1)
            return x + out * gate_c
        # Per-chunk prompt modulation (packed teacher-forcing layout): chunk j's queries see
        # the text K/V modulated by chunk j's sigma. Equal-sized chunks -> one batched call.
        b, t, d = q_in.shape
        tc = t // n
        kv_in = s.context[:, None] * (1 + scale_kv[:, :, None]) + shift_kv[:, :, None]   # (B, n, L, D)
        bias = None if s.context_bias is None else s.context_bias.repeat_interleave(n, dim=0)
        out = p.attn2(q_in.reshape(b * n, tc, d), context=kv_in.reshape(b * n, -1, d), mask=bias)
        return x + out.view(b, t, d) * gate_c

    def _av_ada(self, table: torch.Tensor, s: BlockInput, sl: slice):
        rows = _rows(table, s.cross_ss.dtype)                            # 4 modulation rows + the gate row
        b, t, _ = s.cross_ss.shape
        mods = s.cross_ss.view(b, t, 4, table.shape[1]).unbind(2)
        scale, shift = (rows[i][None, None] + mods[i] for i in range(4)[sl])
        return scale, shift, rows[4][None, None] + s.cross_gate

    def _av_inputs(self, vx_pre: torch.Tensor, ax_pre: torch.Tensor, video: BlockInput, audio: BlockInput):
        """The modulated query/key inputs of both AV directions and their gates."""
        tv, ta = self.scale_shift_table_a2v_ca_video, self.scale_shift_table_a2v_ca_audio
        sc_v, sh_v, gate_a2v = self._av_ada(tv, video, slice(0, 2))
        sc_a, sh_a, _ = self._av_ada(ta, audio, slice(0, 2))
        sc_a2, sh_a2, gate_v2a = self._av_ada(ta, audio, slice(2, 4))
        sc_v2, sh_v2, _ = self._av_ada(tv, video, slice(2, 4))
        vn, an = rms_norm(vx_pre, self.eps), rms_norm(ax_pre, self.eps)
        a2v_q, a2v_kv = vn * (1 + sc_v) + sh_v, an * (1 + sc_a) + sh_a
        v2a_q, v2a_kv = an * (1 + sc_a2) + sh_a2, vn * (1 + sc_v2) + sh_v2
        return a2v_q, a2v_kv, gate_a2v, v2a_q, v2a_kv, gate_v2a

    def _ff(self, p: StreamParams, x: torch.Tensor, ts: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = _ada(p.scale_shift_table, ts, slice(3, 6))
        return x + p.ff(rms_norm(x, self.eps) * (1 + scale) + shift) * gate

    # ---- dense forward ------------------------------------------------------
    def forward(self, video: BlockInput | None, audio: BlockInput | None):
        vx = ax = None
        if video is not None:
            h, gate = self._self_in(self.video, video)
            vx = video.x + self.video.attn1(h, mask=video.self_mask, pe=video.pe) * gate
            vx = self._text(self.video, vx, video)
        if audio is not None:
            h, gate = self._self_in(self.audio, audio)
            ax = audio.x + self.audio.attn1(h, mask=audio.self_mask, pe=audio.pe) * gate
            ax = self._text(self.audio, ax, audio)
        if video is not None and audio is not None and video.cross_pe is not None:
            a2v_q, a2v_kv, g_a2v, v2a_q, v2a_kv, g_v2a = self._av_inputs(vx, ax, video, audio)
            if video.split is None:
                vx = vx + self.audio_to_video_attn(a2v_q, context=a2v_kv, mask=video.cross_mask,
                                                   pe=video.cross_pe, k_pe=audio.cross_pe) * g_a2v
                ax = ax + self.video_to_audio_attn(v2a_q, context=v2a_kv, mask=audio.cross_mask,
                                                   pe=audio.cross_pe, k_pe=video.cross_pe) * g_v2a
            else:
                # only the current tokens are queries; every token of the other stream is a candidate key
                nv, na = video.split, audio.split
                tail = lambda pe, n: (pe[0][:, :, n:], pe[1][:, :, n:])
                cur = lambda g, n: g if g.shape[1] == 1 else g[:, n:]
                dv = self.audio_to_video_attn(a2v_q[:, nv:], context=a2v_kv, mask=video.cross_mask,
                                              pe=tail(video.cross_pe, nv), k_pe=audio.cross_pe) * cur(g_a2v, nv)
                da = self.video_to_audio_attn(v2a_q[:, na:], context=v2a_kv, mask=audio.cross_mask,
                                              pe=tail(audio.cross_pe, na), k_pe=video.cross_pe) * cur(g_v2a, na)
                vx = torch.cat([vx[:, :nv], vx[:, nv:] + dv], dim=1)
                ax = torch.cat([ax[:, :na], ax[:, na:] + da], dim=1)
        if video is not None:
            vx = self._ff(self.video, vx, video.ts)
        if audio is not None:
            ax = self._ff(self.audio, ax, audio.ts)
        return vx, ax

    # ---- streaming forward (one chunk + cache) ------------------------------
    def forward_cached(self, video: BlockInput, audio: BlockInput | None, cache: BlockCache, write: bool):
        h, gate = self._self_in(self.video, video)
        vx = video.x + _attend_cached(self.video.attn1, h, h, video.pe, video.kv_pe, cache.v_k, cache.v_v, write) * gate
        vx = self._text(self.video, vx, video)
        if audio is None:
            return self._ff(self.video, vx, video.ts), None
        h, gate = self._self_in(self.audio, audio)
        ax = audio.x + _attend_cached(self.audio.attn1, h, h, audio.pe, audio.kv_pe, cache.a_k, cache.a_v, write) * gate
        ax = self._text(self.audio, ax, audio)
        a2v_q, a2v_kv, g_a2v, v2a_q, v2a_kv, g_v2a = self._av_inputs(vx, ax, video, audio)
        vx = vx + _attend_cached(self.audio_to_video_attn, a2v_q, a2v_kv, video.cross_pe, audio.cross_kv_pe,
                                 cache.a2v_k, cache.a2v_v, write) * g_a2v
        ax = ax + _attend_cached(self.video_to_audio_attn, v2a_q, v2a_kv, audio.cross_pe, video.cross_kv_pe,
                                 cache.v2a_k, cache.v2a_v, write) * g_v2a
        return self._ff(self.video, vx, video.ts), self._ff(self.audio, ax, audio.ts)

    def forward_static(self, video: BlockInput, audio: BlockInput | None, cache: StaticBlockCache,
                       n_valid: torch.Tensor, slot: torch.Tensor, write: bool):
        """`forward_cached` with a `StaticBlockCache` (fixed shapes for XLA)."""
        h, gate = self._self_in(self.video, video)
        vx = video.x + _attend_static(self.video.attn1, h, h, video.pe, video.kv_pe, cache, "v", n_valid, slot, write) * gate
        vx = self._text(self.video, vx, video)
        if audio is None:
            return self._ff(self.video, vx, video.ts), None
        h, gate = self._self_in(self.audio, audio)
        ax = audio.x + _attend_static(self.audio.attn1, h, h, audio.pe, audio.kv_pe, cache, "a", n_valid, slot, write) * gate
        ax = self._text(self.audio, ax, audio)
        a2v_q, a2v_kv, g_a2v, v2a_q, v2a_kv, g_v2a = self._av_inputs(vx, ax, video, audio)
        vx = vx + _attend_static(self.audio_to_video_attn, a2v_q, a2v_kv, video.cross_pe, audio.cross_kv_pe,
                                 cache, "a2v", n_valid, slot, write) * g_a2v
        ax = ax + _attend_static(self.video_to_audio_attn, v2a_q, v2a_kv, audio.cross_pe, video.cross_kv_pe,
                                 cache, "v2a", n_valid, slot, write) * g_v2a
        return self._ff(self.video, vx, video.ts), self._ff(self.audio, ax, audio.ts)
