"""Flow-matching loss of one packed chunk, and the sampler of one chunk (the same forward).

Training: sigma per example for each stream, x_sigma = (1 - sigma) x0 + sigma eps, target velocity eps - x0, mean
squared error over the noisy tokens of the stream; total = video + `audio_weight` * audio. The history in the batch
is the ground truth (teacher forcing). With a text stream (`duplex/text_stream.py`): + `text_weight` * the
cross-entropy of the next text token (the Transfusion objective: one forward, LM loss on the discrete tokens and
flow matching on the continuous ones).

Sampling (`sample_chunk`): Euler from noise over a sigma schedule, both streams on the same schedule (as LTX does);
the batch holds what the stream has produced so far.
"""

from __future__ import annotations

import torch

from ..model.diffusion import add_noise, euler_step
from .layout import pack_layout
from .model import ChunkBatch, DuplexDiT


def chunk_loss(model: DuplexDiT, b: ChunkBatch, sigma_video: torch.Tensor, sigma_audio: torch.Tensor,
               noise_video: torch.Tensor, noise_audio: torch.Tensor, audio_weight: float = 1.0, layout=None,
               x_video: torch.Tensor | None = None, x_audio: torch.Tensor | None = None, edit_weight: float = 1.0,
               text_weight: float = 0.0, **forward_kw):
    """Returns (loss, {"video", "audio", "edit", "rest"}). Noise and sigmas come from the caller (host generator).
    With `b.edit` (the tokens the edit changes) the video error is split into "edit" and "rest" (0 where a chunk has
    no such token) and, with `edit_weight` > 1, the edited tokens weigh that much more: sum(w err) / sum(w),
    w = 1 + (edit_weight - 1) edit — the rule of an earlier branch. "video" stays the plain mean.
    `x_video` / `x_audio`: the noisy tokens when the caller mixed them already (the trainer mixes on the host);
    `forward_kw`: `sync`, `sync_every`, `checkpoint` of `DuplexDiT.forward`."""
    xv = add_noise(b.target, noise_video, sigma_video) if x_video is None else x_video
    speaks = b.voice is not None                           # a text-output model has no audio to denoise
    xa = add_noise(b.voice, noise_audio, sigma_audio) if x_audio is None and speaks else x_audio
    out = model(b, xv, sigma_video, xa, sigma_audio, layout, **forward_kw)
    vel_v, vel_a = out[0], out[1]
    f = lambda t: t if t.dtype == torch.float64 else t.float()        # (float64 only in the parity gates)
    err = (f(vel_v) - f(noise_video - b.target)).pow(2).mean(dim=-1)                    # (B, tv)
    mse_v = err.mean()
    mse_a = (f(vel_a) - f(noise_audio - b.voice)).pow(2).mean() if speaks else torch.zeros_like(mse_v)
    parts = {"video": mse_v.detach(), "audio": mse_a.detach()}
    if b.edit is not None:
        m = b.edit.to(err.dtype)
        parts["edit"] = ((err * m).sum() / m.sum().clamp_min(1.0)).detach()
        parts["rest"] = ((err * (1.0 - m)).sum() / (1.0 - m).sum().clamp_min(1.0)).detach()
        w = 1.0 + (edit_weight - 1.0) * m
        loss_v = (err * w).sum() / w.sum()
    else:
        parts["edit"], parts["rest"] = torch.zeros_like(parts["video"]), parts["video"]
        loss_v = mse_v
    loss = loss_v + audio_weight * mse_a
    if len(out) > 2 and b.text_target is not None:
        # the text stream: cross-entropy of the next token, as a product of the (weighted) one-hot targets with the
        # log-probabilities. "text" = the weighted mean over all targets, "text_word" = over the word targets only
        # (id >= 1: everything but PAD)
        logp = torch.log_softmax(f(out[2]), dim=-1)
        tgt = f(b.text_target.to(logp.device))
        ce = -(tgt * logp).sum() / tgt.sum().clamp_min(1.0)
        tw = tgt[..., 1:]
        parts["text"] = ce.detach().to(loss.device)
        parts["text_word"] = (-(tw * logp[..., 1:]).sum() / tw.sum().clamp_min(1.0)).detach().to(loss.device)
        loss = loss + (text_weight * ce).to(loss.device)
    return loss, parts


@torch.no_grad()
def write_words(model: DuplexDiT, b: ChunkBatch, x_video: torch.Tensor, geo=None, pick=None, sync=None) -> list:
    """Text output, phase 1 of a chunk: its `text_per_chunk` tokens, one forward each (greedy unless `pick(logits (V,))
    -> int` is given), written into `b.text_in` for the picture to read. `x_video` only fills the noisy slot: no clean
    token reads it."""
    g = geo or model.geo
    layout, one, out = pack_layout(g, b), torch.ones(b.k.shape[0]), []
    if b.k.shape[0] != 1:
        raise ValueError("write_words samples one session at a time")
    for j in range(g.text_per_chunk):
        kw = {} if sync is None else dict(sync=sync, sync_every=1)
        logits = model(b, x_video, one, None, None, layout, **kw)[2][0, g.text_new + j].float()
        tok = int(logits.argmax()) if pick is None else int(pick(logits))
        out.append(tok)
        row = torch.zeros(1, b.text_in.shape[-1])
        row[0, tok] = 1.0
        p = g.text_new + j + 1                                # the next position reads this token
        t = b.text_in.detach().cpu().clone()
        t[0, p] = row[0].to(t.dtype)
        b.text_in = t.to(b.text_in.device, b.text_in.dtype)
    return out


@torch.no_grad()
def sample_chunk(model: DuplexDiT, b: ChunkBatch, sigmas: torch.Tensor, noise_video: torch.Tensor,
                 noise_audio: torch.Tensor, geo=None):
    """Clean (video tokens (B, tv, C), audio tokens (B, ta, Ca)) of chunk `b.k`. `geo`: the pack's geometry when it
    is not the model's default (another frame size). Text output: `noise_audio` None -> (video, None); call
    `write_words` first."""
    layout = pack_layout(geo or model.geo, b)
    xv, xa, n = noise_video, noise_audio, noise_video.shape[0]
    for i in range(len(sigmas) - 1):
        s, s_next = sigmas[i].reshape(1).expand(n), sigmas[i + 1].reshape(1).expand(n)
        vel_v, vel_a = model(b, xv, s, xa, s, layout)[:2]
        xv, xa = euler_step(xv, vel_v, s, s_next), None if vel_a is None else euler_step(xa, vel_a, s, s_next)
    return xv, xa


__all__ = ["chunk_loss", "write_words", "sample_chunk"]
