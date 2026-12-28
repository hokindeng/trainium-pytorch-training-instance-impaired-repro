"""`DuplexDiT`: the LTX-2.3 dual-stream DiT run on the packed chunk of `duplex/layout.py`.

Nothing of the LTX model is replaced. Added parameters: two role vectors (zero at the start, so the first forward is
the release model's) — `input_video_role` on the input-video tokens of the video stream (`ChunkBatch.camera`: any
input video — a camera, a screen recording — not only a camera) and `input_speech_role` on the user-speech tokens of
the audio stream: both are clean input tokens that share their position with a token of the model's own output (the
noisy frame; the model's earlier audio of the same chunk). Checkpoints written before 2026-12-13 name them
`camera_role` / `speech_role`; `checkpoint.LEGACY_KEYS` maps the old names on load.

    forward(batch, x_video, sigma_video, x_audio, sigma_audio) -> (video velocity (B, h*w, C), audio velocity (B, ta, C))
                                                                  [+ text logits (B, W, V) with a text stream]

Text stream (branch transfusion-duplex, `duplex/text_stream.py`): with `geo.text_tokens` > 0 the audio stream carries W
text positions between its history and the noisy audio. Their tokens enter through `text_embed` (a one-hot matmul,
added like a role embedding), they run through every block as clean audio-stream tokens (timestep 0, causal among
themselves, `layout._with_text`), and `text_head` reads the next token's logits from their last hidden states. Two more
parameters (V x 2048 each), both replicated; nothing of the LTX blocks changes.

Text-output model (`geo.output == "text"`, `duplex/layout.py`): no noisy audio and no voice history; `x_audio` and
`sigma_audio` are ignored (None) and the audio velocity is None. The audio stream (user speech + text) is a clean stream:
it runs at sigma 0, its cross-attention gates included — LTX's own audio-to-video setting (frozen audio) — so its
states, and those of the clean video tokens, are the same at every denoising step.

`x_video` / `x_audio` are the noisy tokens of chunk k; everything else in `ChunkBatch` is clean. History tokens run at
sigma 0 (timestep, text K/V modulation), the current tokens of a stream at that stream's sigma — the camera tokens
are clean tokens (timestep 0) inside the forward in progress, as LTX conditions on a clean latent.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import torch
from torch import nn

from ..model.av_dit import AVDiT, StreamInput
from ..parallel.fsdp import gathered
from .layout import ChunkLayout, DuplexGeometry, pack_layout

BLOCKED = -1e4      # additive form of "may not attend" (finite in bf16; exp of it is 0 in the fp32 softmax)


@dataclass
class ChunkBatch:
    """Clean tokens of a batch of chunks (normalised latents, patchified). Empty slots hold zeros."""
    k: torch.Tensor                       # (B,) long, chunk index >= 1
    first: torch.Tensor                   # (B, tv, C)            the first frame (chunk 0)
    past: torch.Tensor                    # (B, history, tv, C)   chunks k-history .. k-1 of the OUTPUT video
    camera: torch.Tensor                  # (B, tv, C)            chunk k of the INPUT video
    speech: torch.Tensor                  # (B, speech_slots, ta, Ca)   user speech, chunks k-S+1 .. k
    voice_past: torch.Tensor              # (B, voice_history, ta, Ca)  the model's own audio, chunks k-H .. k-1
    video_context: torch.Tensor           # (B, L, Dv) text context of the video stream
    audio_context: torch.Tensor           # (B, L, Da)
    video_context_mask: torch.Tensor | None = None
    audio_context_mask: torch.Tensor | None = None
    target: torch.Tensor | None = None    # (B, tv, C)    chunk k of the output video   (training)
    voice: torch.Tensor | None = None     # (B, ta, Ca)   chunk k of the output audio   (training)
    edit: torch.Tensor | None = None      # (B, tv) 1.0 on the tokens the edit changes  (training: loss weight, logging)
    ref: torch.Tensor | None = None       # (B,) long: the output chunk `first` holds (text output; None = 0, the first frame)
    # the text stream (`duplex/text_stream.py`; None = a model without one): one-hot rows, dense floats
    text_in: torch.Tensor | None = None       # (B, W, V) the input token of every text position
    text_target: torch.Tensor | None = None   # (B, W, V) the token each position predicts times its loss weight (training)

    def to(self, device=None, dtype=None) -> "ChunkBatch":
        def f(v):
            if v is None:
                return None
            return v.to(device=device, dtype=dtype if v.is_floating_point() else None)
        return ChunkBatch(**{x.name: f(getattr(self, x.name)) for x in fields(self)})


class _Checkpoint(torch.autograd.Function):
    """Gradient checkpointing of one block (ported from an earlier branch, `model/dit.py`): `fn(*inputs)`
    runs without a graph in the forward (only the inputs are kept) and is recomputed with a graph in the backward.
    The block's parameters are passed after the `n` inputs so that they receive gradients. (`torch.utils.checkpoint`
    cannot be used on the Neuron device: its non-reentrant path looks up a `torch.xla` module.)"""

    @staticmethod
    def forward(ctx, fn, n, *tensors):
        ctx.fn, ctx.n, ctx.tensors = fn, n, tensors
        with torch.no_grad():
            out = fn(*tensors[:n])
        return tuple(out)

    @staticmethod
    def backward(ctx, *grad_out):
        n = ctx.n
        inputs = [t.detach().requires_grad_(True) for t in ctx.tensors[:n]]
        params = list(ctx.tensors[n:])
        with torch.enable_grad():
            out = ctx.fn(*inputs)
        pairs = [(o, g) for o, g in zip(out, grad_out) if g is not None]
        grads = torch.autograd.grad([o for o, _ in pairs], inputs + params, [g for _, g in pairs], allow_unused=True)
        ctx.tensors = None
        return (None, None) + tuple(grads)


_MOD = ("ts", "prompt_ts", "cross_ss", "cross_gate")      # the per-forward modulation tensors a block reads


def _statics(s) -> list:
    """The tensors of a stream that are the same for every block of a forward (arguments of the compiled core)."""
    return [s.pe[0], s.pe[1], s.context, s.context_bias, s.self_mask, s.cross_pe[0], s.cross_pe[1], s.cross_mask]


def _make_core(block, split_v, split_a):
    """One block as a function of TENSORS only — what `torch.compile` gets on the native Neuron backend (one graph
    per block and pass instead of one launch per operator). The splits are Python ints fixed for a frame size."""
    from ..model.transformer.block import BlockInput        # noqa: PLC0415

    def core(vx, ax, vts, vpt, vcs, vcg, ats, apt, acs, acg,
             vcos, vsin, vctx, vcb, vsm, vccos, vcsin, vcm, acos, asin, actx, acb, asm, accos, acsin, acm):
        vv = BlockInput(x=vx, ts=vts, prompt_ts=vpt, pe=(vcos, vsin), context=vctx, context_bias=vcb, self_mask=vsm,
                        cross_pe=(vccos, vcsin), cross_ss=vcs, cross_gate=vcg, cross_mask=vcm, split=split_v)
        aa = BlockInput(x=ax, ts=ats, prompt_ts=apt, pe=(acos, asin), context=actx, context_bias=acb, self_mask=asm,
                        cross_pe=(accos, acsin), cross_ss=acs, cross_gate=acg, cross_mask=acm, split=split_a)
        return block(vv, aa)

    return core


class DuplexDiT(nn.Module):
    def __init__(self, dit: AVDiT, geo: DuplexGeometry, text_vocab: int = 0):
        super().__init__()
        self.dit, self.geo = dit, geo
        self.input_video_role = nn.Parameter(torch.zeros(dit.cfg.video.dim))
        self.input_speech_role = nn.Parameter(torch.zeros(dit.cfg.audio.dim))
        # the text stream (Transfusion): `text_embed` turns a token into an audio-stream token, `text_head` reads the
        # next token from the audio stream's last hidden state. The embedding is drawn from a fixed seed (the same on
        # every rank of a mesh), the head starts at zero (uniform logits). Both are replicated parameters.
        self.text_vocab = int(text_vocab)
        if self.text_vocab:
            g = torch.Generator().manual_seed(20261220)
            self.text_embed = nn.Parameter(torch.randn(self.text_vocab, dit.cfg.audio.dim, generator=g) * 0.02)
            self.text_head = nn.Parameter(torch.zeros(self.text_vocab, dit.cfg.audio.dim))
        self.fuse_gather = True       # one collective per block for all its dp-sharded weights (`parallel.fsdp.gathered`)
        # a torch.compile backend ("" = off): the native Neuron backend ("neuron") runs every block as one compiled
        # graph per pass; "aot_eager" = the same tracing on the CPU (gates). The gather of the dp-sharded weights
        # stays OUTSIDE the compiled function (eager, like FSDP's hooks).
        self.compile_blocks = ""

    def text_to_host(self) -> None:
        """Keep `text_embed` / `text_head` (V x D) on the CPU, whatever device the blocks are on: word lookup, logits, their
        gradients and update run there, the device sees (B, W, D) activations only. Call after `model.to(device)`."""
        for name in ("text_embed", "text_head"):
            p = getattr(self, name)
            setattr(self, name, nn.Parameter(p.detach().cpu().clone(), requires_grad=p.requires_grad))

    def inputs(self, b: ChunkBatch, x_video, sigma_video, x_audio, sigma_audio, layout: ChunkLayout | None = None):
        """The two `StreamInput`s of the packed chunk. `sigma_*`: (B,) host or device tensors."""
        lay = pack_layout(self.geo, b) if layout is None else layout
        geo = lay.geo or self.geo                             # the batch's frame size (a resolution bucket of the run)
        dev, n, tv, ta, tout = x_video.device, x_video.shape[0], geo.tv, geo.audio_frames, geo.text_out
        zero = torch.zeros(n, device=dev)
        sv = sigma_video.to(dev).float().reshape(n)
        sa = zero if tout else sigma_audio.to(dev).float().reshape(n)

        def stream(total, noisy: slice, sigma, role, role_slice: slice):
            ts = torch.zeros(n, total, device=dev)
            ts[:, noisy] = sigma[:, None]
            flag = torch.zeros(1, total, 1, device=dev, dtype=role.dtype)
            flag[:, role_slice] = 1
            return ts, torch.stack([zero, sigma], dim=1), flag * role

        vt = torch.cat([b.first, b.past.flatten(1, 2)] + ([b.camera, x_video] if tout else [x_video, b.camera]), dim=1)
        vs, as_, an, nt = geo.video_split, geo.audio_split, geo.audio_noisy, geo.text_tokens
        hist = [b.speech.flatten(1, 2)] + ([] if tout else [b.voice_past.flatten(1, 2)])
        blank = b.speech
        # text positions: no latent (zeros through the patchify projection = its bias), the token enters as `extra`
        at = torch.cat(hist + ([blank.new_zeros(n, nt, blank.shape[-1])] if nt else [])
                       + ([] if tout else [x_audio]), dim=1)
        vts, vsig, vextra = stream(geo.video_tokens, slice(vs, vs + tv), sv, self.input_video_role,
                                   slice(vs - tv, vs) if tout else slice(vs + tv, geo.video_tokens))
        ats, asig, aextra = stream(geo.audio_tokens, slice(an, geo.audio_tokens), sa, self.input_speech_role,
                                   slice(0, geo.speech_slots * ta))
        if nt:
            if b.text_in is None or not self.text_vocab:
                raise ValueError("the geometry has a text stream: the batch needs `text_in` and the model `text_vocab`")
            te = self.text_embed                              # on the host with `text_to_host`: only (B, W, D) travels
            emb = (b.text_in.to(te.device, te.dtype) @ te).to(dev)                        # (B, W, D): one-hot matmul
            pad = lambda t: emb.new_zeros(n, t, emb.shape[-1])
            aextra = aextra + torch.cat([pad(as_), emb] + ([] if tout else [pad(ta)]), dim=1)
        a2v = lay.a2v_mask.to(dev)
        if tout:                                              # additive, always: the ramp of the text path changes no graph
            a2v = torch.where(a2v, 0.0, BLOCKED).to(x_video.dtype)
            a2v = torch.cat([a2v[..., :as_], a2v[..., as_:] + lay.text_bias], dim=-1)
        video = StreamInput(vt, vts, vsig, lay.video_positions, b.video_context, b.video_context_mask,
                            lay.video_self_mask.to(dev), a2v, split=geo.video_split, extra=vextra)
        audio = StreamInput(at, ats, asig, lay.audio_positions, b.audio_context, b.audio_context_mask,
                            lay.audio_self_mask.to(dev), lay.v2a_mask.to(dev), split=geo.audio_split, extra=aextra)
        return video, audio

    def _core(self, block, split_v, split_a):
        """The compiled core of `block` for packs with these splits (made once per block AND frame size: the splits
        are constants of the graph, so every resolution bucket of a run has its own set of graphs, all of them kept —
        switching buckets is a lookup here plus Dynamo's shape guards, nothing is compiled or loaded again)."""
        cores = block.__dict__.get("_core_compiled")
        if cores is None:
            cores = {}
            object.__setattr__(block, "_core_compiled", cores)
        core = cores.get((split_v, split_a))
        if core is None:
            # every block has its own closure but ONE code object, and runs with and without a graph: Dynamo's
            # default limit of 8 entries per code object would leave most blocks uncompiled, silently (the earlier
            # native runs of 2026-11-23). Entries = blocks x 2 graphs x frame sizes seen so far.
            import torch._dynamo as _dynamo                 # noqa: PLC0415

            need = 4 * len(self.dit.blocks) * (len(cores) + 1) + 16
            for name in ("recompile_limit", "cache_size_limit"):
                if hasattr(_dynamo.config, name):
                    setattr(_dynamo.config, name, max(getattr(_dynamo.config, name), need))
            for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
                if hasattr(_dynamo.config, name):
                    setattr(_dynamo.config, name, max(getattr(_dynamo.config, name), 4 * need))
            core = torch.compile(_make_core(block, split_v, split_a), backend=self.compile_blocks, dynamic=False)
            cores[(split_v, split_a)] = core
        return core

    def run_blocks(self, v, a, sync=None, sync_every: int = 1, checkpoint: bool = False):
        """`AVDiT.run_blocks` with the training options of an earlier branch: `checkpoint` = per-block gradient
        checkpointing (activation memory of one block; with dp-sharded weights only one block's gathered weights are
        alive at a time), `sync` (e.g. `xm.mark_step`) = a graph break after every `sync_every` blocks, in the
        forward and — through a gradient hook on the block boundary — in the backward."""
        ckpt = checkpoint and torch.is_grad_enabled()
        # The closures read everything but the tokens from copies WITHOUT tokens. `v` / `a` receive the blocks'
        # outputs, whose graph node holds the closure: a closure over `v` is a reference cycle, and the step's
        # per-token modulation tensors (0.57 GB per core at 900 + 568 tokens) then live until Python's cycle
        # collector runs — on the device, every step until the core was full.
        v0, a0 = (replace(v, x=None), replace(a, x=None)) if ckpt else (None, None)
        compiled = bool(self.compile_blocks)
        statics = _statics(v) + _statics(a) if compiled else None
        for i, block in enumerate(self.dit.blocks):
            mods = [getattr(s, name) for s in (v, a) for name in _MOD]
            if compiled:
                core = self._core(block, v.split, a.split)
                if ckpt:
                    def fn(vx, ax, *mod, _b=block, _c=core):
                        with gathered(_b, self.fuse_gather):
                            return _c(vx, ax, *mod, *statics)
                    params = [p for p in block.parameters() if p.requires_grad]
                    v.x, a.x = _Checkpoint.apply(fn, 2 + len(mods), v.x, a.x, *mods, *params)
                else:
                    with gathered(block, self.fuse_gather):
                        v.x, a.x = core(v.x, a.x, *mods, *statics)
            elif ckpt:
                def fn(vx, ax, *mod, _b=block):
                    vv = replace(v0, x=vx, **dict(zip(_MOD, mod[:4])))
                    aa = replace(a0, x=ax, **dict(zip(_MOD, mod[4:])))
                    with gathered(_b, self.fuse_gather):
                        return _b(vv, aa)
                params = [p for p in block.parameters() if p.requires_grad]
                v.x, a.x = _Checkpoint.apply(fn, 2 + len(mods), v.x, a.x, *mods, *params)
            else:
                with gathered(block, self.fuse_gather):
                    v.x, a.x = block(v, a)
            if sync is not None and (i + 1) % max(1, sync_every) == 0:
                sync()
                if v.x.requires_grad:
                    v.x.register_hook(lambda g, _sync=sync: _sync())
        return v, a

    def forward(self, b: ChunkBatch, x_video, sigma_video, x_audio, sigma_audio, layout: ChunkLayout | None = None,
                sync=None, sync_every: int = 1, checkpoint: bool = False):
        dit = self.dit
        if layout is None:
            layout = pack_layout(self.geo, b)
        geo = layout.geo or self.geo
        video, audio = self.inputs(b, x_video, sigma_video, x_audio, sigma_audio, layout)
        # the gate of v2a is driven by the OTHER stream's sigma: 0 for text, which reads clean video only
        seen = replace(video, sigma=torch.zeros_like(video.sigma)) if geo.text_out else video
        v, a = dit.prepare(video, audio, "video"), dit.prepare(audio, seen, "audio")
        if sync is None and not checkpoint and not self.compile_blocks:
            v, a = dit.run_blocks(v, a)
        else:
            v, a = self.run_blocks(v, a, sync, sync_every, checkpoint)
        sv, sa, an = geo.video_split, geo.audio_split, geo.audio_noisy
        vel_v = dit.video_head(v.x[:, sv:sv + geo.tv], v.embedded[:, sv:sv + geo.tv])
        vel_a = None if geo.text_out else dit.audio_head(a.x[:, an:], a.embedded[:, an:])
        if not geo.text_tokens:
            return vel_v, vel_a
        h = a.x[:, sa:an]                                     # the text positions' last hidden states
        hf = h.float()
        h = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(h.dtype)
        # F.linear, not `h @ head.t()`: that runs a (V, D) transpose of its own on the device, twice per step, the second
        # one just before the last block's cross-chip collectives (Trn2: DMA transposes next to collectives can hang it)
        if getattr(self, "head_transpose", False):
            return vel_v, vel_a, h @ self.text_head.to(h.dtype).t()
        return vel_v, vel_a, torch.nn.functional.linear(h.to(self.text_head.device), self.text_head.to(h.dtype))      # logits (B, W, V)


__all__ = ["ChunkBatch", "DuplexDiT"]
