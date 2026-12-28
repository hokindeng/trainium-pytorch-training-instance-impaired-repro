"""Entry point of a duplex training run (the launch conventions of an earlier branch).

    python -m ltx_duplex.duplex.train --config run.yaml                                        # one process, CPU (tp = dp = 1)
    torchrun --nproc_per_node 4  -m ltx_duplex.duplex.train --config run.yaml                  # (dp, tp) mesh, gloo, CPU
    torchrun --nproc_per_node 64 -m ltx_duplex.duplex.train --config run.yaml --device xla     # tp16 x dp4 on Neuron

With `buckets` in the config the run trains on packs of several frame sizes (`duplex/trainer.py`): one dataset per
bucket, one bucket per step, every bucket's graphs warmed up before the first step.

Processes = `tp * dp` of the config; rank r is shard t = r % tp of replica d = r // tp. Every rank builds only its
own shard (`parallel/shard_loader.py`: the release file is read slice by slice, never the full model), casts it to
the training dtype and moves it to the device. `--cores` (Neuron) pins rank r to the r-th listed NeuronCore: it must
be set before `torch_xla` is imported, which is why the device imports are inside `main`.
"""

from __future__ import annotations

import argparse
import importlib
import os
import time

import torch


def expand_cores(spec: str):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def tiny_config(backend: str = "sdpa", scale: int = 1):
    """The random model of the gates: video 16 = 2 heads x 8, audio 8 = 2 heads x 4, 3 layers. `scale` multiplies the
    head dims ("small" = 4: video 64, audio 32 — a device smoke whose widths are not the degenerate 16 / 8)."""
    from ..model.av_dit import AVDiTConfig, StreamConfig

    v, a = 8 * scale, 4 * scale
    return AVDiTConfig(video=StreamConfig(2 * v, 2, v, 6, 6, 2 * v, (20, 2048, 2048)),
                       audio=StreamConfig(2 * a, 2, a, 5, 5, 2 * a, (20,)), layers=3, attention_backend=backend)


def build_model(cfg, mesh, group, dp_group, log):
    """This rank's `DuplexDiT` on the CPU: shard t of replica d."""
    from ..model.av_dit import AVDiT, AVDiTConfig, StreamConfig
    from ..parallel.shard_loader import load_av_dit_shard, materialize, meta_shard
    from ..parallel.tp import shard_av_dit, shard_av_dit_dp
    from .model import DuplexDiT

    t, tp, d, dp = mesh.t, mesh.tp, mesh.d, mesh.dp
    geo = cfg.geometry()
    vocab = cfg.text_vocab if cfg.text_per_chunk else 0       # > 0: the model has a text stream (duplex/text_stream.py)
    if cfg.resume:
        from .checkpoint import load_meta, load_rank

        meta = load_meta(cfg.resume)
        if meta["world"] != tp or meta.get("dp", 1) != dp:
            raise SystemExit(f"checkpoint {cfg.resume} is tp={meta['world']} dp={meta.get('dp', 1)}, this run tp={tp} dp={dp}")
        mc = meta["model_config"]
        mcfg = AVDiTConfig(**{**mc, "video": StreamConfig(**mc["video"]), "audio": StreamConfig(**mc["audio"])})
        mcfg.video.max_pos, mcfg.audio.max_pos = tuple(mcfg.video.max_pos), tuple(mcfg.audio.max_pos)
        mcfg.attention_backend = cfg.attention_backend
        model = DuplexDiT(meta_shard(mcfg, t, tp, group, d, dp, dp_group), geo, vocab)
        # a checkpoint written without a text stream: the text stream's two tensors keep their start values
        materialize(model, load_rank(cfg.resume, t, like=model.state_dict(), d=d,
                                     new=("text_embed", "text_head") if vocab else ()))
        # the weights are the same for every frame size: a checkpoint of other buckets (or of none) is accepted
        was = [f"{g['h']}x{g['w']}" for g in meta.get("buckets") or [meta.get("geometry") or {"h": "?", "w": "?"}]]
        now = [g.name for g in cfg.geometries()]
        log(f"loaded shard {t}/{tp} (replica {d}/{dp}) of checkpoint {cfg.resume}, step {meta['step']}"
            + ("" if was == now else f"; its frame sizes were {was}, this run's are {now}"))
        return model
    if cfg.model == "random":
        import json

        mc = json.load(open(cfg.model_config))
        mcfg = AVDiTConfig(**{**mc, "video": StreamConfig(**mc["video"]), "audio": StreamConfig(**mc["audio"])})
        mcfg.video.max_pos, mcfg.audio.max_pos = tuple(mcfg.video.max_pos), tuple(mcfg.audio.max_pos)
        mcfg.attention_backend = cfg.attention_backend
        model = DuplexDiT(meta_shard(mcfg, t, tp, group, d, dp, dp_group), geo, vocab)
        state = {}
        for i, (name, p) in enumerate(model.named_parameters()):
            shape = tuple(p.shape)
            if not p.is_meta:
                state[name] = p.detach()
            elif p.ndim >= 2:
                state[name] = torch.randn(shape, generator=torch.Generator().manual_seed(cfg.seed * 1_000_003 + i)) * 0.02
            else:
                state[name] = torch.ones(shape) if name.endswith("weight") else torch.zeros(shape)
        materialize(model, state)
        log(f"random weights for shard {t}/{tp} (replica {d}/{dp}), sizes from {cfg.model_config}")
        return model
    if cfg.model in ("tiny", "small"):
        torch.manual_seed(cfg.seed)                         # every rank builds the same full model, then cuts it
        dit = AVDiT(tiny_config(cfg.attention_backend, 4 if cfg.model == "small" else 1))
        with torch.no_grad():
            for p in dit.parameters():
                p.normal_(std=0.2)
        shard_av_dit(dit, t, tp, group, force=dp > 1)
        shard_av_dit_dp(dit, d, dp, dp_group)
        return DuplexDiT(dit, geo, vocab)
    from ..weights.ltx_checkpoint import read_config

    mcfg = AVDiTConfig.from_checkpoint_config(read_config(cfg.weights)["transformer"])
    mcfg.attention_backend = cfg.attention_backend
    dit = load_av_dit_shard(cfg.weights, t, tp, group, d, dp, dp_group, dtype=getattr(torch, cfg.dtype), cfg=mcfg)
    log(f"loaded shard {t}/{tp} (replica {d}/{dp}) of {cfg.weights}")
    return DuplexDiT(dit, geo, vocab)


def build_dataset(cfg, geo, model_cfg, replica: int):
    """The run's dataset; with `buckets` in the config a `BucketedData` (one dataset per frame size)."""
    if cfg.dataset == "synthetic":
        from .data import BucketedData, SyntheticChunks

        v, a = model_cfg.video, model_cfg.audio
        make = lambda g, n, seed: SyntheticChunks(g, v.in_channels, a.in_channels, v.context_dim, a.context_dim,  # noqa: E731
                                                  cfg.text_len, n, seed=seed,
                                                  **{"text_vocab": cfg.text_vocab if cfg.text_per_chunk else 0, **cfg.dataset_kwargs})
        if not cfg.buckets:
            return make(geo, cfg.synthetic_examples, cfg.seed)
        # bucket b: its own examples (seed + 101 b), `examples` of them (default `synthetic_examples`)
        return BucketedData([make(g, int(spec.get("examples", cfg.synthetic_examples)), cfg.seed + 101 * b)
                             for b, (spec, g) in enumerate(zip(cfg.bucket_specs(), cfg.geometries()))])
    module, _, factory = cfg.dataset.partition(":")
    data = getattr(importlib.import_module(module), factory)(cfg, geo, model_cfg, replica)
    if replica and hasattr(data, "reseed"):
        data.reseed(replica)                                # replica d: its own augmentation draws
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "xla", "neuron"],
                    help="xla = torch_xla graphs; neuron = the native PyTorch backend (device 'neuron'; run inside the "
                         "TorchNeuron container, rank r runs on NeuronCore r — do not set NEURON_RT_VISIBLE_CORES)")
    ap.add_argument("--cores", default=None, help="Neuron: NeuronCores for ranks 0..N-1, e.g. 0-63")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if a.device == "xla" and a.cores:
        cores = expand_cores(a.cores)
        if len(cores) < world:
            raise SystemExit(f"--cores lists {len(cores)} cores for {world} ranks")
        os.environ["NEURON_RT_VISIBLE_CORES"] = str(cores[rank])
    sync = None
    if a.device == "xla":
        import torch_xla.core.xla_model as xm                       # noqa: PLC0415
        import torch_xla.distributed.xla_backend                    # noqa: F401, PLC0415

        device, sync = xm.xla_device(), xm.mark_step
    elif a.device == "neuron":
        import torch_neuronx                                        # noqa: F401, PLC0415  (registers the device and the c10d backend)

        device = torch.device("neuron")
    else:
        device = torch.device("cpu")
    from ..parallel import fsdp
    from ..parallel.mesh import Mesh, build_groups
    from .config import TrainConfig
    from .trainer import Trainer

    cfg = TrainConfig.from_yaml(a.config, steps=a.steps, out_dir=a.out_dir, resume=a.resume)
    if world != cfg.tp * cfg.dp:
        raise SystemExit(f"{world} processes, but the config asks for tp={cfg.tp} x dp={cfg.dp} = {cfg.tp * cfg.dp}")
    mesh = Mesh(rank, cfg.dp, cfg.tp)                                # replica d = rank // tp, shard t = rank % tp
    group = dp_group = world_group = None
    if world > 1:
        import torch.distributed as dist                            # noqa: PLC0415

        backend = "xla" if a.device == "xla" else "gloo"
        if a.device == "neuron":
            # a rank's first use of a graph compiles it: the ranks do not arrive at a collective together, and the
            # sub-groups made by new_group take the MODULE default timeout (30 min), not the world group's
            import datetime                                         # noqa: PLC0415
            import torch.distributed.distributed_c10d as c10d       # noqa: PLC0415

            c10d.default_pg_timeout = datetime.timedelta(hours=6)
            dist.init_process_group("neuron", timeout=datetime.timedelta(hours=6))
        else:
            dist.init_process_group(backend)
        if cfg.dp == 1:
            group = dist.group.WORLD
        else:
            group, dp_group, world_group = build_groups(mesh, backend)
    fsdp.OPTS["collective"] = cfg.dp_collective

    log = lambda s: print(f"[rank {rank}] {time.strftime('%H:%M:%S')} {s}", flush=True)
    t0 = time.time()
    model = build_model(cfg, mesh, group, dp_group, log)
    data = build_dataset(cfg, model.geo, model.dit.cfg, mesh.d)
    model.fuse_gather = cfg.fuse_gather
    model.head_transpose = cfg.text_head_transpose
    if cfg.attn_pad_heads:
        from ..model.transformer.attention import Attention

        padded = 0
        for m in model.modules():
            if isinstance(m, Attention) and m.head_dim == 64 and m.heads < cfg.attn_pad_heads:
                m.pad_heads, m.key_chunk = cfg.attn_pad_heads, cfg.attn_key_chunk
                padded += 1
        log(f"attention work-around: {padded} modules with {cfg.attn_pad_heads} heads, key pieces of {cfg.attn_key_chunk}")
    model.compile_blocks = cfg.compile_blocks or ("neuron" if a.device == "neuron" else "")
    if model.compile_blocks in ("off", "none"):
        model.compile_blocks = ""
    model.to(getattr(torch, cfg.dtype)).to(device)
    if cfg.text_on_host and model.text_vocab:
        if cfg.resync_every or cfg.dp_check:
            raise SystemExit("text_on_host needs resync_every: 0 and dp_check: 0")
        model.text_to_host()
    if sync is not None:
        sync()
    n = sum(p.numel() for p in model.parameters())
    sizes = ", ".join(f"{g.name}: {len(b)}" for g, b in zip(cfg.geometries(), getattr(data, "buckets", [])))
    log(f"model on {device} in {time.time() - t0:.0f}s: {n / 1e9:.3f}B parameters on this rank (tp={mesh.tp}, dp={cfg.dp}), "
        f"{len(data)} examples{f' in buckets {sizes}' if sizes else ''}, trainable={cfg.trainable}")
    trainer = Trainer(model, data, cfg, group=group, device=device, sync=sync, log=log if rank == 0 else (lambda s: None),
                      dp_group=dp_group, world_group=world_group)
    if cfg.resume:
        trainer.load_state(cfg.resume)
    if not cfg.eval_only:
        trainer.fit()
    log(f"DONE step {trainer.step} in {time.time() - t0:.0f}s -> {cfg.out_dir}")
    if world > 1:
        import torch.distributed as dist                            # noqa: PLC0415

        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
