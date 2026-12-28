"""The TEXT stream of the Transfusion-style duplex model: the words the model speaks, as discrete tokens in the same
transformer that denoises its video and audio (branch `transfusion-duplex`, 2026-12-20).

One sequence, two objectives (Transfusion, Zhou et al. 2024): the text tokens are predicted autoregressively
(cross-entropy on the next token), the audio / video latents of the chunk by flow matching; both read each other
through the transformer's attention. Here the text lives in the AUDIO stream of the packed chunk (`duplex/layout.py`),
between the clean history and the noisy audio:

    audio stream   [ user speech | own audio history || text window (W tokens) | noisy audio of chunk k ]

Slots: every 320 ms chunk has `per_chunk` text slots (default 2). Slot s = per_chunk * (c - 1) + j is the j-th slot of
chunk c >= 1. A slot holds a word or PAD ("no word now"); the words of an utterance are spread over its time range,
shifted `lead` chunks EARLIER than the audio that speaks them (the text leads the audio, so the audio of chunk k can
read every word it is about to say).

Window of chunk k (W = per_chunk * window chunks): position p predicts slot  per_chunk * k - W + p  and holds the token
of the slot before it as input (BOS before the first slot). The last `per_chunk` positions predict chunk k's own slots.
Sampling: token j of chunk k is read at Euler step j of the chunk (its input, the token before it, is known by then);
the noisy audio never reads the last per_chunk - 1 positions, whose inputs are not known at step 0 — so training
(teacher forcing) and sampling are the same forward.

Text-OUTPUT model (`DuplexGeometry.output = "text"`): the text is what the user reads, no speech follows it. An
utterance is an EVENT, `<start> words ... <end>`; PAD = silence; `<cancel>` withdraws the utterance in progress (the user
interrupted). The words are not early (`lead` 0), the window is one position longer to the right (`ahead` = 1: its last
input is chunk k's last word, for the picture to read) and chunk k's words are written BEFORE its picture is denoised.
`TextEvents` turns the tokens into what an interface shows.

Vocabulary: word level (lower-case words; ids 0 PAD, 1 BOS, 2 UNK, then the words by frequency). The training speech is
templated (16,639 distinct texts in 82,917 samples), a few thousand words cover it; a sub-word tokenizer can replace
this file's `words` / `Vocab` without touching the model.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

PAD, BOS, UNK = 0, 1, 2
CONTROL = ("<start>", "<end>", "<cancel>")                    # ids 3, 4, 5 of a vocabulary built with `control=True`
START, END, CANCEL = 3, 4, 5
PUNCT = (".", ",", "?", "!")                                  # tokens of their own, like a word; other marks are dropped
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,?!](?=[\s\"'\u201d\u2019)\]]|$)")      # a mark ends a word: not the dots of "1.5" or "..."


def words(text: str) -> List[str]:
    """Lower-case words and `PUNCT` marks of a text (digits kept, other marks dropped): the unit of the text stream."""
    return _WORD.findall((text or "").lower().replace("\u2019", "'"))


def join(tokens: Iterable[str]) -> str:
    """Words and marks as text: a mark follows its word without a space."""
    out = ""
    for t in tokens:
        out += t if t in PUNCT or not out else " " + t
    return out


class Vocab:
    def __init__(self, vocab: Sequence[str]):
        self.words = list(vocab)                              # index = id - 3
        self.ids = {w: i + 3 for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words) + 3

    @classmethod
    def build(cls, texts: Iterable[str], size: int, control: bool = False) -> "Vocab":
        """The most frequent words of `texts`, `size` ids in all (ties by spelling, so the result is reproducible).
        `control`: with the three control tokens (text output)."""
        count = Counter(w for t in texts for w in words(t))
        first = list(CONTROL) if control else []
        room = max(0, size - 3 - len(first))
        return cls(first + [w for w, _ in sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:room]])

    @property
    def control(self) -> bool:
        return tuple(self.words[:3]) == CONTROL

    def encode(self, text: str) -> List[int]:
        return [self.ids.get(w, UNK) for w in words(text) if w in self.ids or w not in PUNCT]      # a table without marks: as before

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i >= 3:
                out.append(self.words[i - 3] if i - 3 < len(self.words) else "<unk>")
            elif i == UNK:
                out.append("<unk>")
        return join(out)


def slots_from_events(events: Sequence[dict], vocab: Vocab, chunks: int, per_chunk: int = 2, lead: int = 2,
                      chunk_ms: float = 320.0) -> torch.Tensor:
    """(per_chunk * chunks,) long: the slot tokens of one clip. `events`: [{"text": str, "ms": [start, end] | {"start", "end"}}, ...]
    (the assistant's utterances with their time range in the clip). The words of an utterance are spread evenly over
    its range, `lead` chunks early; a word whose slot is taken moves to the next free one (words are never dropped
    while a slot is left, and never reordered). With a control vocabulary an utterance is `<start> words <end>`."""
    n = per_chunk * chunks
    out = torch.full((n,), PAD, dtype=torch.long)
    slot_ms = chunk_ms / per_chunk
    free = 0
    rng = lambda ms: (float(ms["start"]), float(ms["end"])) if isinstance(ms, dict) else (float(ms[0]), float(ms[1]))
    for e in sorted((e for e in events if e.get("text") and e.get("ms")), key=lambda e: rng(e["ms"])[0]):
        ids = vocab.encode(e["text"])
        if vocab.control and ids:
            ids = [START] + ids + [END]
        t0, t1 = rng(e["ms"])
        for j, tok in enumerate(ids):
            t = t0 + (t1 - t0) * j / max(1, len(ids)) - lead * chunk_ms
            s = max(free, int(max(t, 0.0) // slot_ms))
            if s >= n:
                break
            out[s] = tok
            free = s + 1
    return out


def window(slots: Sequence[int], k: int, per_chunk: int, tokens: int, ahead: int = 0):
    """The text window of chunk k from a clip's slot tokens (`slots[s]`, a list or tensor; slots beyond its end are
    not known yet = PAD as input, no target). Returns (input ids (W,), target ids (W,), valid (W,) bool): position p
    predicts slot per_chunk * k - W + ahead + p; valid = that slot exists (>= 0), belongs to a chunk <= k (the last
    `ahead` positions only carry an input) and its token is known."""
    n = len(slots)
    first = per_chunk * k - tokens + ahead                   # the slot position 0 predicts
    inp, tgt = torch.full((tokens,), PAD, dtype=torch.long), torch.full((tokens,), PAD, dtype=torch.long)
    valid = torch.zeros(tokens, dtype=torch.bool)
    for p in range(tokens):
        s = first + p
        if s < 0:
            continue
        inp[p] = BOS if s == 0 else (int(slots[s - 1]) if s - 1 < n else PAD)
        if s < min(n, per_chunk * k):
            tgt[p], valid[p] = int(slots[s]), True
    return inp, tgt, valid


def one_hot(ids: torch.Tensor, vocab: int, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(..., W) long -> (..., W, V) float one-hot rows, each scaled by `weight` (..., W) (0 = no row). Dense floats:
    the model reads the tokens with a matmul and the loss is a product with the log-probabilities, so no index
    operator (embedding / gather / scatter) is part of a device graph."""
    out = torch.nn.functional.one_hot(ids.clamp(0, vocab - 1), vocab).float()
    return out if weight is None else out * weight[..., None].float()


def text_fields(slots: Sequence[int], k: int, per_chunk: int, tokens: int, vocab: int, pad_weight: float = 1.0,
                targets: bool = True, ahead: int = 0, old_weight: float = 1.0):
    """(`ChunkBatch.text_in` (1, W, V), `ChunkBatch.text_target` (1, W, V) | None) of chunk k. A target row is the
    one-hot of the slot's token times its loss weight: 1 for a word, `pad_weight` for PAD, 0 where there is no target; the
    slots of chunks before k (which do not see the picture of their own time) times `old_weight`."""
    inp, tgt, valid = window(slots, k, per_chunk, tokens, ahead)
    if not targets:
        return one_hot(inp, vocab)[None], None
    w = valid.float() * torch.where(tgt == PAD, torch.tensor(float(pad_weight)), torch.tensor(1.0))
    if old_weight != 1.0:
        slot = per_chunk * k - tokens + ahead + torch.arange(tokens)
        w = torch.where(slot < per_chunk * (k - 1), w * old_weight, w)
    return one_hot(inp, vocab)[None], one_hot(tgt, vocab, w)[None]


class TextEvents:
    """The token stream of a text-output session as utterances an interface can show while they are written:
    `feed(tokens)` (a chunk's tokens) returns the changes, ("begin" | "delta" | "ready" | "cancel", utterance id, text so
    far); `items` keeps every utterance as {"text", "state": "open" | "ready" | "cancelled", "chunk"}. Tokens that break
    the grammar are repaired: a word without <start> opens an utterance, <start> inside one closes it first."""

    def __init__(self, vocab: Vocab):
        self.vocab, self.items, self.chunk = vocab, [], 0

    def _open(self):
        return self.items[-1] if self.items and self.items[-1]["state"] == "open" else None

    def _close(self, state: str, kind: str, out: list) -> None:
        it = self._open()
        if it is not None:
            it["state"] = state
            out.append((kind, len(self.items) - 1, it["text"]))

    def feed(self, tokens: Iterable[int]) -> List[Tuple[str, int, str]]:
        self.chunk += 1
        out: list = []
        for t in (int(t) for t in tokens):
            if t in (PAD, BOS):
                continue
            if t == END:
                self._close("ready", "ready", out)
            elif t == CANCEL:
                self._close("cancelled", "cancel", out)
            else:
                if t == START:
                    self._close("ready", "ready", out)
                if self._open() is None:
                    self.items.append({"text": "", "state": "open", "chunk": self.chunk})
                    out.append(("begin", len(self.items) - 1, ""))
                if t != START:
                    it = self._open()
                    it["text"] = join([x for x in (it["text"], self.vocab.decode([t])) if x])
                    out.append(("delta", len(self.items) - 1, it["text"]))
        return out


def load_speech_text(path: str) -> Dict:
    """A file written by the builder tool: {"vocab": [words], "per_chunk": n, "lead": L, "slots": {sample: (S,) long}}."""
    d = torch.load(path)
    d["vocab_obj"] = Vocab(d["vocab"])
    return d


__all__ = ["PAD", "BOS", "UNK", "START", "END", "CANCEL", "CONTROL", "TextEvents", "PUNCT", "words", "join", "Vocab", "slots_from_events", "window", "one_hot", "text_fields", "load_speech_text"]
