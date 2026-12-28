"""The duplex method: camera + microphone in, edited video + speech out, one 320 ms chunk at a time, with the
earlier branch's history handling (first frame + previous chunk for the video, 8 chunks of its own audio) on the
LTX-2.3 dual-stream DiT. Self-contained: it uses `model/` and leaves `inference/streaming.py` (the full-history
KV-cache method of 2026-11-04) untouched."""
