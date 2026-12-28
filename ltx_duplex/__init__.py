"""ltx_duplex — a standalone LTX-2.3 dual-stream (video + audio) diffusion
transformer with chunk-streaming, voice-steerable inference.

Layout:
    model/transformer/   rope, attention, AdaLN, feed-forward, the AV block
    model/av_dit.py      the dual-stream DiT (patchify -> blocks -> heads)
    model/patchify.py    latent grid <-> tokens, per-token positions
    model/diffusion.py   flow-matching primitives (sigmas, noising, Euler)
    parallel/            tensor-parallel and data-parallel sharding, collectives
    duplex/              the training method this reproducer runs (duplex/train.py)
"""

__version__ = "0.1.0"
