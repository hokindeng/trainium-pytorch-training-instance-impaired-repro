"""The packed sequence of ONE chunk of the duplex (camera + microphone in, video + speech out) model.

A chunk = 320 ms: chunk 0 is the camera's first frame (1 pixel frame = video latent frame 0), chunk k >= 1 is video
latent frame k (pixel frames 8k-7 .. 8k) and the audio latent frames 8k-7 .. 8k of the same 320 ms (25 /s). Chunk 0
is GIVEN, not generated (LTX's image conditioning: the output starts as the input), and has no audio.

    video stream   [ first frame | chunk k-1 (clean)        || noisy chunk k | camera chunk k ]
    audio stream   [ user speech, chunks k-S+1 .. k | own audio, chunks k-H .. k-1 (clean) || noisy audio of chunk k ]
                     \\______________ stored history, sigma 0 ______________________________/  \\__ the forward in progress __/

Attention (the rules of an earlier branch's `model/visibility.py`, carried over):
    video self   current tokens (noisy + camera) see each other, the first frame and chunk k-1;
                 a history frame sees only itself (so its states depend on nothing else: cacheable)
    audio self   the noisy audio sees itself, its own earlier audio (H chunks) and the user speech (<= `speech_window`
                 chunks back); the own-audio history tokens see each other; a user-speech token sees user speech
                 only, at or before its own chunk (computed once per chunk: cacheable)
    a2v          queries = the current video tokens; keys = user speech, own audio history, the noisy audio
    v2a          queries = the noisy audio;          keys = every video token of the pack
    text         every token reads its stream's text context (the session's initial text)
Camera tokens and user-speech tokens are clean INPUT tokens: they get sigma 0 as their timestep like the history, and
a learned role embedding (`duplex/model.py`) tells them apart from the model's own clean output at the same position.

TEXT-OUTPUT model (`output="text"`, 2026-12-23): video in, speech in -> edited video + TEXT out, no speech output:

    video stream   [ reference | chunk k-1 (clean) | input video chunk k || noisy chunk k ]
    audio stream   [ user speech, chunks k-S+1 .. k                      || text window   ]

    one way      only the noisy chunk reads the noisy chunk. Every clean token (input video, text, speech, history)
                 has states that do not depend on the noise or on sigma, so a chunk is: run the clean part once,
                 write its words, then denoise the picture against fixed keys / values (a cache can hold them)
    text         reads the user speech up to its chunk, the earlier text and — for the words of chunk k — the
                 reference, chunk k-1 and the input video of chunk k (older words: the reference only)
    noisy video  reads all valid clean video, the user speech and every word written so far, chunk k's included
                 (`ChunkLayout.text_bias` < 0 damps that new path at the start of a run)
    reference    chunk `ref` of the output: 0 = the given first frame; after an edit has taken effect, an edited
                 frame (`reference_chunk`), so that the unedited first frame does not pull the picture back

Static shapes: every example has the same token counts; a slot whose chunk does not exist (k - 1 < 1, speech before
chunk 1, ...) carries zeros and is switched off in the masks (it keeps itself as its only key, so no attention row is
empty). Everything here is built on the host.

Positions: "absolute" (frame k at k; sessions up to the 20 s RoPE range) or ("max", N) — every time index shifted
by max(0, k - N), the first frame kept at 0 (the earlier model's server rule).

Resolution buckets: a run may train on packs of several frame sizes (h x w; everything else of the geometry is the
same). Each size is its own `DuplexGeometry`; a `ChunkLayout` remembers the one it was built for and the model takes
its token counts from the layout (`duplex/model.py`), so the size is a property of the BATCH, not of the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model.patchify import audio_positions, video_positions


@dataclass(frozen=True)
class DuplexGeometry:
    h: int                         # video latent rows / columns of one frame
    w: int
    audio_frames: int = 8          # audio latent frames per chunk
    history: int = 1               # clean video chunks before k (besides the first frame)
    voice_history: int = 8         # chunks of the model's own earlier audio in the pack
    speech_slots: int = 31         # chunks of user speech in the pack (k - slots + 1 .. k)
    speech_window: int = 63        # user speech is heard at most this many chunks back
    fps: float = 25.0
    positions: object = "absolute"  # or ("max", N)
    text_per_chunk: int = 0        # text slots per chunk (`duplex/text_stream.py`); 0 = no text stream
    text_window: int = 0           # chunks of text slots in the pack (k - window + 1 .. k)
    output: str = "speech"         # "speech" (video + speech out) | "text" (video + text out; see the module docstring)

    def __post_init__(self):
        if self.output not in ("speech", "text"):
            raise ValueError(f"output must be 'speech' or 'text', got {self.output!r}")
        if self.output == "text" and (self.voice_history or not self.text_tokens or self.text_window < 2):
            raise ValueError("output='text' needs voice_history 0, text_per_chunk > 0 and text_window >= 2")

    @property
    def text_out(self) -> bool:
        return self.output == "text"

    @property
    def text_ahead(self) -> int:
        """Text position p predicts slot  text_per_chunk * k - text_tokens + text_ahead + p. 1 in the text-output model:
        its last position holds chunk k's last word as INPUT, for the picture to read."""
        return int(self.text_out)

    @property
    def text_new(self) -> int:
        """The position that predicts chunk k's first word."""
        return self.text_tokens - self.text_per_chunk - self.text_ahead

    @property
    def text_tokens(self) -> int:
        """Text positions of the pack, between the audio history and the noisy audio (0 = none)."""
        return self.text_per_chunk * self.text_window

    @property
    def audio_noisy(self) -> int:
        """Index of the first noisy audio token of the audio stream."""
        return self.audio_split + self.text_tokens

    @property
    def tv(self) -> int:
        return self.h * self.w

    @property
    def video_split(self) -> int:
        """Tokens before it are clean history (sigma 0, no queries of a2v). Text output: the input video is among them."""
        return (1 + self.history + int(self.text_out)) * self.tv

    @property
    def video_tokens(self) -> int:
        return (3 + self.history) * self.tv

    @property
    def audio_split(self) -> int:
        return (self.speech_slots + self.voice_history) * self.audio_frames

    @property
    def audio_tokens(self) -> int:
        return self.audio_split + self.text_tokens + (0 if self.text_out else self.audio_frames)

    def shift(self, k: int) -> int:
        if self.positions == "absolute":
            return 0
        mode, n = self.positions
        if mode != "max":
            raise ValueError(f"unknown positions mode {self.positions!r}")
        return max(0, k - int(n))

    # ---- which chunk sits in which slot ------------------------------------------------
    def video_history_chunks(self, k: int) -> list[int]:
        """Chunks of the history slots after the first frame; < 1 = empty slot."""
        return list(range(k - self.history, k))

    def speech_chunks(self, k: int) -> list[int]:
        return list(range(k - self.speech_slots + 1, k + 1))

    def voice_chunks(self, k: int) -> list[int]:
        return list(range(k - self.voice_history, k))

    @property
    def name(self) -> str:
        """The frame size as text ("15x26"): how logs and checkpoints name a resolution bucket."""
        return f"{self.h}x{self.w}"


@dataclass
class ChunkLayout:
    """Host-built positions and masks of a batch of chunks (one `k` per example)."""
    video_positions: torch.Tensor      # (B, 3, Tv, 2)
    audio_positions: torch.Tensor      # (B, 1, Ta, 2)
    video_self_mask: torch.Tensor      # bool (B, 1, Tv, Tv)
    audio_self_mask: torch.Tensor      # bool (B, 1, Ta, Ta)
    a2v_mask: torch.Tensor             # bool (B, 1, 2*tv, Ta)   current video queries over audio keys
    v2a_mask: torch.Tensor             # bool (B, 1, W + ta, Tv) current audio-stream queries (text, noisy audio) over video keys
    video_valid: torch.Tensor          # bool (B, 1 + history)   the history slots that hold a chunk
    speech_valid: torch.Tensor         # bool (B, speech_slots)
    voice_valid: torch.Tensor          # bool (B, voice_history)
    text_bias: float = 0.0             # text output: added to the attention scores noisy video -> text (0 = plain attention)
    geo: DuplexGeometry | None = None  # the geometry the layout was built for: `DuplexDiT.forward` reads its token
    #                                    counts from here, so one model runs packs of several frame sizes (the
    #                                    resolution buckets of a run); None = the model's own geometry


def _expand(m: torch.Tensor, tq: int, tk: int) -> torch.Tensor:
    """Segment-level bool (Sq, Sk) -> token-level (Sq*tq, Sk*tk)."""
    return m.repeat_interleave(tq, 0).repeat_interleave(tk, 1)


def _one(geo: DuplexGeometry, k: int):
    if k < 1:
        raise ValueError("chunk 0 (the first frame) is given, not generated: k must be >= 1")
    tv, ta, sh = geo.tv, geo.audio_frames, geo.shift(k)
    # ---- video: segments [first frame, history..., noisy k, camera k]
    hist = [0] + geo.video_history_chunks(k)
    v_valid = torch.tensor([True] + [c >= 1 for c in hist[1:]])
    nh = len(hist)
    vm = torch.eye(nh + 2, dtype=torch.bool)                 # every segment sees itself
    vm[nh:, nh:] = True                                      # noisy <-> camera
    vm[nh:, :nh] = v_valid                                   # current sees the valid history
    frames = [max(c - sh, 0) if ok else 0 for c, ok in zip(hist, v_valid.tolist())] + [k - sh, k - sh]
    vpos = torch.cat([video_positions(1, geo.h, geo.w, 1, geo.fps, frame_offset=f) for f in frames], dim=2)
    # ---- audio: segments [user speech slots..., own audio slots..., noisy k]
    sp, vo = geo.speech_chunks(k), geo.voice_chunks(k)
    s_valid, o_valid = torch.tensor([c >= 1 for c in sp]), torch.tensor([c >= 1 for c in vo])
    ns, no = len(sp), len(vo)
    spc = torch.tensor(sp)
    heard = s_valid & (k - spc <= geo.speech_window)         # user speech the current chunk hears
    am = torch.eye(ns + no + 1, dtype=torch.bool)
    d = spc[:, None] - spc[None, :]
    am[:ns, :ns] |= (d >= 0) & (d <= geo.speech_window) & s_valid[:, None] & s_valid[None, :]
    am[ns:ns + no, ns:ns + no] |= o_valid[:, None] & o_valid[None, :]
    am[-1, :ns], am[-1, ns:ns + no] = heard, o_valid
    apos = torch.cat([audio_positions(ta, 1, frame_offset=8 * (c - sh) - 7) for c in sp + vo + [k]], dim=2)
    # ---- audio <-> video
    a2v = torch.cat([heard, o_valid, torch.tensor([True])])[None].expand(2, -1)     # (noisy, camera) x audio segments
    v2a = torch.cat([v_valid, torch.tensor([True, True])])[None]                    # noisy audio x video segments
    vm_t, am_t, a2v_t, v2a_t = _expand(vm, tv, tv), _expand(am, ta, ta), _expand(a2v, tv, ta), _expand(v2a, ta, tv)
    if geo.text_tokens:
        apos, am_t, a2v_t, v2a_t = _with_text(geo, k, sh, apos, am_t, a2v_t, v2a_t, spc, heard, s_valid, o_valid, v_valid)
    return vpos, apos, vm_t, am_t, a2v_t, v2a_t, v_valid, s_valid, o_valid


def _with_text(geo: DuplexGeometry, k: int, sh: int, apos, am, a2v, v2a, spc, heard, s_valid, o_valid, v_valid):
    """Insert the W text positions between the audio history and the noisy audio (`duplex/text_stream.py`).
    Position p predicts slot n k - W + p, a slot of chunk c_p; it is valid when that slot exists (c_p >= 1).

        text row      earlier valid text positions and itself (causal); the user speech at or before c_p (within the
                      speech window); the model's own audio before c_p. Never the noisy audio (it still feels the
                      noise through the video tokens it reads: a token is sampled at a fixed early Euler step).
        noisy audio   as before + the valid text positions up to the first one of chunk k (the positions whose
                      input token is known before chunk k is sampled)
        history rows  unchanged (they see no text: their states stay cacheable)
        a2v           the video does not read the text positions
        v2a           a text position of chunk k reads the video like the noisy audio; an older one only the first
                      frame (the frames of its own chunk are not in the pack)
    """
    ta, tv, n, W = geo.audio_frames, geo.tv, geo.text_per_chunk, geo.text_tokens
    ns, no = geo.speech_slots, geo.voice_history
    nh = (ns + no) * ta
    slot = n * k - W + torch.arange(W)                        # the slot each position predicts
    valid = slot >= 0
    cp = torch.div(slot, n, rounding_mode="floor") + 1        # its chunk (valid: >= 1)
    total = nh + W + ta
    old = torch.cat([torch.arange(nh), torch.arange(nh + W, total)])
    full = torch.zeros(total, total, dtype=torch.bool)
    full[old[:, None], old[None, :]] = am
    tx = slice(nh, nh + W)
    full[tx, tx] = (torch.tril(torch.ones(W, W, dtype=torch.bool)) & valid[:, None] & valid[None, :]) | torch.eye(W, dtype=torch.bool)
    d = cp[:, None] - spc[None, :]                            # (W, ns)
    sees_speech = (d >= 0) & (d <= geo.speech_window) & s_valid[None, :] & valid[:, None]
    voc = torch.tensor(geo.voice_chunks(k))
    sees_voice = (voc[None, :] < cp[:, None]) & o_valid[None, :] & valid[:, None]
    full[tx, :ns * ta] = sees_speech.repeat_interleave(ta, 1)
    full[tx, ns * ta:nh] = sees_voice.repeat_interleave(ta, 1)
    known = valid & (torch.arange(W) <= W - n)                # inputs known before chunk k is sampled
    full[nh + W:, tx] = known[None, :]
    # positions (seconds): the n positions of a chunk spread over its 8 audio frames
    j = slot - n * (cp - 1)
    frame = 8 * (cp - sh) - 7 + torch.div(j * ta, n, rounding_mode="floor")
    tpos = torch.cat([audio_positions(1, 1, frame_offset=int(f)) for f in frame.tolist()], dim=2)
    apos = torch.cat([apos[:, :, :nh], tpos, apos[:, :, nh:]], dim=2)
    a2v = torch.cat([a2v[:, :nh], torch.zeros(a2v.shape[0], W, dtype=torch.bool), a2v[:, nh:]], dim=1)
    first_only = torch.zeros(1, v2a.shape[1], dtype=torch.bool)
    first_only[:, :tv] = True
    cur = (cp == k) & valid
    v2a_text = torch.where(cur[:, None], v2a[:1].expand(W, -1), first_only.expand(W, -1))
    return apos, full, a2v, torch.cat([v2a_text, v2a], dim=0)


def _one_text(geo: DuplexGeometry, k: int, ref: int = 0):
    """The pack of the text-output model (module docstring). `ref`: the chunk of the output the reference slot holds."""
    if k < 1:
        raise ValueError("chunk 0 (the first frame) is given, not generated: k must be >= 1")
    if not 0 <= ref < k:
        raise ValueError(f"the reference of chunk {k} must be an earlier chunk, got {ref}")
    tv, ta, n, W, sh = geo.tv, geo.audio_frames, geo.text_per_chunk, geo.text_tokens, geo.shift(k)
    # ---- video: segments [reference, history..., input k, noisy k]
    hist = [ref] + geo.video_history_chunks(k)
    v_valid = torch.tensor([True] + [c >= 1 for c in hist[1:]])
    nh = len(hist)
    vm = torch.eye(nh + 2, dtype=torch.bool)
    vm[nh:, :nh] = v_valid                                   # input video and noisy chunk see the valid history
    vm[nh + 1, nh] = True                                    # the noisy chunk sees the input video, not the reverse
    frames = [max(c - sh, 0) if ok else 0 for c, ok in zip(hist, v_valid.tolist())] + [k - sh, k - sh]
    vpos = torch.cat([video_positions(1, geo.h, geo.w, 1, geo.fps, frame_offset=f) for f in frames], dim=2)
    # ---- audio: [user speech slots | W text positions]
    sp = geo.speech_chunks(k)
    spc = torch.tensor(sp)
    s_valid = spc >= 1
    heard = s_valid & (k - spc <= geo.speech_window)
    ns, na = len(sp), len(sp) * ta
    d = spc[:, None] - spc[None, :]
    sm = torch.eye(ns, dtype=torch.bool) | ((d >= 0) & (d <= geo.speech_window) & s_valid[:, None] & s_valid[None, :])
    slot = n * k - W + geo.text_ahead + torch.arange(W)      # the slot each position predicts
    valid = slot >= 0
    cp = (torch.div(slot, n, rounding_mode="floor") + 1).clamp(max=k)   # its chunk; the last position belongs to chunk k
    am = torch.zeros(na + W, na + W, dtype=torch.bool)
    am[:na, :na] = _expand(sm, ta, ta)
    am[na:, na:] = (torch.tril(torch.ones(W, W, dtype=torch.bool)) & valid[:, None] & valid[None, :]) | torch.eye(W, dtype=torch.bool)
    d = cp[:, None] - spc[None, :]
    am[na:, :na] = ((d >= 0) & (d <= geo.speech_window) & s_valid[None, :] & valid[:, None]).repeat_interleave(ta, 1)
    j = slot - n * (cp - 1)                                  # 0 .. n - 1; n at the last position (the end of chunk k)
    frame = 8 * (cp - sh) - 7 + torch.div(j * ta, n, rounding_mode="floor").clamp(max=ta - 1)
    apos = [audio_positions(ta, 1, frame_offset=8 * (c - sh) - 7) for c in sp]
    apos = torch.cat(apos + [audio_positions(1, 1, frame_offset=int(f)) for f in frame.tolist()], dim=2)
    # ---- audio <-> video
    a2v = torch.cat([heard.repeat_interleave(ta), valid])[None].expand(tv, -1).clone()
    now = torch.cat([v_valid, torch.tensor([True, False])]).repeat_interleave(tv)       # everything but the noisy chunk
    ref_only = torch.arange((nh + 2) * tv) < tv
    v2a = torch.where(((cp == k) & valid)[:, None], now[None], ref_only[None])
    return vpos, apos, _expand(vm, tv, tv), am, a2v, v2a, v_valid, s_valid, torch.zeros(0, dtype=torch.bool)


def edited_share(source: torch.Tensor, output: torch.Tensor, thr: float = 0.25) -> torch.Tensor:
    """(...,) share of a frame's tokens that differ from the input video: mean squared difference of the latents
    (..., tv, C) above `thr`."""
    return ((output.float() - source.float()).pow(2).mean(dim=-1) > thr).float().mean(dim=-1)


def reference_chunk(shares, k: int, share: float = 0.005) -> int:
    """The chunk whose OUTPUT frame is the reference of chunk k: the one after the last chunk at which an edit started
    (`shares[c]` = `edited_share` of chunk c, index 0 unused, rising above `share`), 0 (the first frame) before any
    edit. Uses chunks < k only, so training (ground truth) and rollout (the model's own output) apply the same rule. An
    edit that vanishes keeps its reference: the edited object may only have left the picture."""
    ref = 0
    for c in range(1, k - 1):                                # start at c, reference c + 1 <= k - 1
        if float(shares[c]) > share and (c == 1 or not float(shares[c - 1]) > share):
            ref = c + 1
    return ref


def chunk_layout(geo: DuplexGeometry, ks, refs=None, text_bias: float = 0.0) -> ChunkLayout:
    """`ks`: the chunk index of every example of the batch; `refs` (text output): the chunk of its reference frame."""
    if geo.text_out:
        refs = [0] * len(ks) if refs is None else refs
        parts = [_one_text(geo, int(k), int(r)) for k, r in zip(ks, refs)]
    else:
        parts = [_one(geo, int(k)) for k in ks]
    cat = lambda i: torch.cat([p[i] for p in parts], dim=0)
    stack = lambda i: torch.stack([p[i] for p in parts])
    return ChunkLayout(cat(0), cat(1), stack(2)[:, None], stack(3)[:, None], stack(4)[:, None], stack(5)[:, None],
                       stack(6), stack(7), stack(8), float(text_bias), geo)


def pack_layout(geo: DuplexGeometry, b, text_bias: float = 0.0) -> ChunkLayout:
    """The layout of a `ChunkBatch` (its chunk indices and, with text output, its reference chunks)."""
    return chunk_layout(geo, b.k.tolist(), None if b.ref is None else b.ref.tolist(), text_bias)


__all__ = ["DuplexGeometry", "ChunkLayout", "chunk_layout", "pack_layout", "edited_share", "reference_chunk"]
