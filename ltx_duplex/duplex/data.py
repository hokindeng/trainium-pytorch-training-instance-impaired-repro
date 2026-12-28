"""What the trainer needs from a dataset, and a synthetic one for the gates.

A dataset is any object with
    __len__()                        number of training examples (one example = one chunk of one clip)
    example(i) -> ChunkBatch         batch 1, FIXED shapes (`duplex/model.py`; empty slots hold zeros, `target` and
                                     `voice` set), on the host
    reseed(d)            (optional)  replica d's own stream for whatever the dataset draws itself (augmentation)
    geo                  (optional)  the `DuplexGeometry` of its examples (default: the model's)
    probe(i)             (optional)  example i WITHOUT touching the dataset's random streams (the trainer's bucket
                                     warm-up; default `example`, right for a dataset that draws nothing itself)
`collate` stacks examples into one batch. The clean history in an example is the ground truth (teacher forcing).

Resolution buckets: `BucketedData` holds one such dataset per frame size; the trainer draws a bucket per step and the
examples of that step from the bucket's dataset (`duplex/trainer.py`).
"""

from __future__ import annotations

from dataclasses import fields
from typing import List

import torch

from .layout import DuplexGeometry, chunk_layout
from .model import ChunkBatch


def collate(items: List[ChunkBatch]) -> ChunkBatch:
    def cat(name):
        vals = [getattr(b, name) for b in items]
        return None if vals[0] is None else torch.cat(vals, dim=0)
    return ChunkBatch(**{f.name: cat(f.name) for f in fields(ChunkBatch)})


class SyntheticChunks:
    """Seeded random examples with the shapes of the real ones: example i is a fixed function of (seed, i)."""

    def __init__(self, geo: DuplexGeometry, video_channels: int, audio_channels: int, video_context_dim: int,
                 audio_context_dim: int, text_len: int = 8, n: int = 64, max_chunk: int = 31, seed: int = 0,
                 text_vocab: int = 0):
        self.geo, self.n, self.max_chunk, self.seed, self.text_vocab = geo, n, max_chunk, seed, text_vocab
        self.dims = (video_channels, audio_channels, video_context_dim, audio_context_dim, text_len)

    def __len__(self) -> int:
        return self.n

    def example(self, i: int) -> ChunkBatch:
        g, (cv, ca, dv, da, length) = self.geo, self.dims
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + i)
        r = lambda *shape: torch.randn(*shape, generator=gen)
        k = 1 + int(torch.randint(self.max_chunk, (1,), generator=gen))
        ref = int(torch.randint(k, (1,), generator=gen)) if g.text_out else 0
        lay = chunk_layout(g, [k], [ref])
        tv, ta = g.tv, g.audio_frames
        text = (None, None)
        if g.text_tokens:
            # a clip of random words: slot s holds 3 + (7 s + i) % (V - 3), so the next token follows from the last
            from .text_stream import text_fields             # noqa: PLC0415
            slots = [3 + (7 * s + i) % (self.text_vocab - 3) for s in range(g.text_per_chunk * (self.max_chunk + 1))]
            text = text_fields(slots, k, g.text_per_chunk, g.text_tokens, self.text_vocab, ahead=g.text_ahead)
        return ChunkBatch(
            text_in=text[0], text_target=text[1], ref=torch.tensor([ref]) if g.text_out else None,
            k=torch.tensor([k]), first=r(1, tv, cv),
            past=r(1, g.history, tv, cv) * lay.video_valid[:, 1:, None, None],
            camera=r(1, tv, cv),
            speech=r(1, g.speech_slots, ta, ca) * lay.speech_valid[:, :, None, None],
            voice_past=r(1, g.voice_history, ta, ca) * lay.voice_valid[:, :, None, None],
            video_context=r(1, length, dv), audio_context=r(1, length, da),
            video_context_mask=torch.ones(1, length, dtype=torch.long), audio_context_mask=torch.ones(1, length, dtype=torch.long),
            target=r(1, tv, cv), voice=None if g.text_out else r(1, ta, ca))


class BucketedData:
    """The datasets of a run with several resolution buckets, one per bucket (each with its own `geo`)."""

    def __init__(self, buckets):
        self.buckets = list(buckets)

    def __len__(self) -> int:
        return sum(len(b) for b in self.buckets)

    def example(self, i: int) -> ChunkBatch:
        for b in self.buckets:                               # the buckets one after the other (not used by the trainer)
            if i < len(b):
                return b.example(i)
            i -= len(b)
        raise IndexError(i)

    def reseed(self, replica: int) -> None:
        for b in self.buckets:
            if hasattr(b, "reseed"):
                b.reseed(replica)


__all__ = ["collate", "SyntheticChunks", "BucketedData"]
