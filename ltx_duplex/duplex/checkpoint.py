"""Checkpoints of a (dp, tp) training run of `DuplexDiT` (the scheme of an earlier branch, LTX keys).

One safetensors file per rank plus `meta.json`:
    shard_{d * tp + t:02d}.safetensors    rank (d, t). Every rank: its ROWS of the dp-sharded weights. Replica 0 also:
                                          its tp-local tensors. Rank 0 of replica 0 also: every replicated tensor.
    meta.json                             step, world (= tp), dp, the AVDiT config, the geometry, the training config
    optim_XX.pt  (only with save_optimizer)   this rank's AdamW moments and host RNG streams (exact resume)

`merge_shards` reassembles the full `DuplexDiT` state dict (`dit.<AVDiT key>`, `input_video_role`,
`input_speech_role`; older checkpoints' `camera_role` / `speech_role` are renamed on load, `LEGACY_KEYS`) —
the inverse of the cuts of `parallel/tp.py`:
    *.to_q / to_k / to_v / to_gate_logits .{weight,bias}, *.q_norm / k_norm .weight, *.ff.net.0.proj.{weight,bias}   rows
    *.to_out.0.weight, *.ff.net.2.weight                                                                           columns
`load_rank` gives rank (d, t) its own state from a checkpoint written with the same (dp, tp).
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

import torch

from ..parallel.fsdp import dp_sharded_names
from ..parallel.tp import local_parameter_names

_COL = re.compile(r"\.(to_q|to_k|to_v|to_gate_logits)\.(weight|bias)$|\.(q_norm|k_norm)\.weight$|\.ff\.net\.0\.proj\.(weight|bias)$")
_ROW = re.compile(r"\.to_out\.0\.weight$|\.ff\.net\.2\.weight$")

# role vectors renamed 2026-12-13 (they tag the input video / input speech, whatever the input is): old -> new
LEGACY_KEYS = {"camera_role": "input_video_role", "speech_role": "input_speech_role"}


def legacy_names(keys):
    """`keys` (a list of names, or a state dict) with the pre-2026-12-13 role names replaced by the current ones."""
    if isinstance(keys, dict):
        return {LEGACY_KEYS.get(k, k): v for k, v in keys.items()}
    return [LEGACY_KEYS.get(k, k) for k in keys]


def kind(key: str) -> Optional[str]:
    """"col" (cut along dim 0 by rank), "row" (cut along dim 1 by rank) or None (replicated)."""
    if "blocks." not in key:
        return None
    if _COL.search(key):
        return "col"
    if _ROW.search(key):
        return "row"
    return None


def _topology(model):
    dit = getattr(model, "dit", model)
    return getattr(dit, "tp", (0, 1)), getattr(dit, "replica", (0, 1))


def save_shard(model, out_dir: str, *, step: int, extra: Optional[dict] = None, dtype=None) -> str:
    """Write this rank's part of the checkpoint (call on every rank). `dtype` casts floating tensors (e.g. bf16)."""
    from safetensors.torch import save_file

    (rank, world), (d, dp) = _topology(model)
    os.makedirs(out_dir, exist_ok=True)
    local = local_parameter_names(model) if world > 1 or dp > 1 else set()
    rows = dp_sharded_names(model) if dp > 1 else set()
    state = {}
    for k, v in model.state_dict().items():
        if k not in rows and (d != 0 or (k not in local and rank != 0)):
            continue                                        # replica 0 keeps the tp-local tensors, its rank 0 the replicated ones
        v = v.detach().to("cpu")
        state[k] = (v.to(dtype) if dtype is not None and v.is_floating_point() else v).contiguous()
    path = os.path.join(out_dir, f"shard_{d * world + rank:02d}.safetensors")
    save_file(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    if rank == 0 and d == 0:
        meta = dict(step=int(step), world=int(world), dp=int(dp), **(extra or {}))
        with open(os.path.join(out_dir, "meta.json.tmp"), "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(os.path.join(out_dir, "meta.json.tmp"), os.path.join(out_dir, "meta.json"))
    return path


def save_fingerprints(model, out_dir: str) -> str:
    """Write `fingerprint_XX.json` of this rank (call on every rank next to `save_shard`): for every tensor that is
    held by more than one rank — replicated on all ranks, or tp-local and replicated over the dp replicas —
    [L2 norm, two fixed random projections]. Only replica 0 (rank 0) stores those tensors; the fingerprints of the
    other copies measure how far the copies have drifted apart WITHOUT a device graph (plain device -> host copies):
    |projection_a - projection_b| / norm ~ |a - b| / |a|. `kind`: "all" (replicated on every rank) or "dp"."""
    import zlib

    (rank, world), (d, dp) = _topology(model)
    local = local_parameter_names(model) if world > 1 or dp > 1 else set()
    rows = dp_sharded_names(model) if dp > 1 else set()
    out = {}
    for k, v in model.state_dict().items():
        if k in rows or not v.is_floating_point():
            continue
        t = v.detach().to("cpu").double().reshape(-1)
        g = torch.Generator().manual_seed(zlib.crc32(k.encode()))
        proj = [float(torch.dot(t, torch.randn(t.numel(), generator=g, dtype=torch.float64))) for _ in range(2)]
        out[k] = dict(kind="dp" if k in local else "all", norm=float(t.norm()), proj=proj)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"fingerprint_{d * world + rank:02d}.json")
    with open(path + ".part", "w") as f:
        json.dump(dict(rank=rank, world=world, d=d, dp=dp, tensors=out), f)
    os.replace(path + ".part", path)
    return path


def fingerprint_spread(ckpt_dir: str) -> dict:
    """From the `fingerprint_XX.json` of a checkpoint: the largest relative deviation between the copies of a tensor,
    {"all": (value, tensor name), "dp": (value, tensor name), "files": n}. "all": every rank against rank 0 of
    replica 0; "dp": every replica against replica 0 of the same tp rank. 0 = the copies are identical."""
    files = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("fingerprint_") and f.endswith(".json"))
    fps = {}
    for f in files:
        with open(os.path.join(ckpt_dir, f)) as fh:
            x = json.load(fh)
        fps[(x["d"], x["rank"])] = x["tensors"]
    worst = {"all": (0.0, ""), "dp": (0.0, "")}
    for (d, r), tensors in fps.items():
        for k, t in tensors.items():
            ref = fps.get((0, 0) if t["kind"] == "all" else (0, r), {}).get(k)
            if ref is None or ref is t:
                continue
            dev = max(abs(a - b) for a, b in zip(t["proj"], ref["proj"])) / max(ref["norm"], 1e-30)
            if dev > worst[t["kind"]][0]:
                worst[t["kind"]] = (dev, f"{k} (replica {d}, rank {r})")
    return dict(worst, files=len(files))


def load_meta(ckpt_dir: str) -> dict:
    with open(os.path.join(ckpt_dir, "meta.json")) as f:
        return json.load(f)


def merge_shards(ckpt_dir: str) -> Dict[str, torch.Tensor]:
    """Full state dict (unsharded keys / shapes) from a checkpoint directory."""
    from safetensors.torch import load_file

    meta = load_meta(ckpt_dir)
    world, dp = meta["world"], meta.get("dp", 1)
    shards = [load_file(os.path.join(ckpt_dir, f"shard_{r:02d}.safetensors")) for r in range(world)]
    for d in range(1, dp):                                  # the rows of the other replicas, appended below replica 0's
        for t in range(world):
            for k, v in load_file(os.path.join(ckpt_dir, f"shard_{d * world + t:02d}.safetensors")).items():
                shards[t][k] = torch.cat([shards[t][k], v], dim=0)
    if world == 1:
        return legacy_names(shards[0])
    full = {}
    for key, v0 in shards[0].items():
        kd = kind(key)
        full[key] = v0 if kd is None else torch.cat([s[key] for s in shards], dim=1 if kd == "row" else 0)
    return legacy_names(full)


def load_rank(ckpt_dir: str, rank: int, like: Optional[Dict[str, torch.Tensor]] = None, d: int = 0,
              new: tuple = ()) -> Dict[str, torch.Tensor]:
    """The state dict of rank `rank` of replica `d` of a checkpoint written with the same (dp, tp): its own shard
    file, the tp-local tensors of replica 0 and the replicated tensors (rank 0 of replica 0). `like` (the rank's
    current state dict, possibly on the meta device) gives dtypes and checks shapes; a key of `new` that the checkpoint
    does not hold keeps the value of `like` (the text stream's tensors when a run without one is continued with one)."""
    from safetensors.torch import load_file

    world = load_meta(ckpt_dir)["world"]
    state = dict(load_file(os.path.join(ckpt_dir, f"shard_{d * world + rank:02d}.safetensors")))
    for other in ([rank] if d else []) + ([0] if rank or d else []):
        for k, v in load_file(os.path.join(ckpt_dir, f"shard_{other:02d}.safetensors")).items():
            state.setdefault(k, v)
    state = legacy_names(state)
    if like is not None:
        for k, v in like.items():
            if k not in state and k in new:
                state[k] = v                                # a tensor the checkpoint's model did not have: as built
                continue
            if k not in state:
                raise KeyError(f"{k} not in checkpoint {ckpt_dir}")
            if state[k].shape != v.shape:
                raise ValueError(f"{k}: checkpoint {tuple(state[k].shape)} vs model {tuple(v.shape)}")
            state[k] = state[k].to(v.dtype)
    return state


__all__ = ["save_shard", "save_fingerprints", "fingerprint_spread", "merge_shards", "load_rank", "load_meta", "kind", "LEGACY_KEYS",
           "legacy_names"]
