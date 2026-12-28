"""The training loop of the duplex method: full-parameter fine-tuning, one chunk per example, on a (dp, tp) mesh.
Ported from an earlier branch (`training/trainer.py`); the mesh rules are the same.

Tensor parallelism (`parallel/tp.py`): every rank of a replica runs the SAME loop on the same examples (the example
order, sigma and noise come from seeded host generators), holds 1/tp of every big Linear with its own gradient and
AdamW state, and keeps the replicated parameters identical by construction (same gradient, same update).

With `dp` replicas (`parallel/mesh.py` + `parallel/fsdp.py`) every replica draws its OWN examples and noise
(`dp * accumulate * batch` examples per optimiser step), the weight of every big Linear is stored as rows d of dp
(gathered inside each block, its gradient mean-reduced back to the rows), and the gradients of everything else are
averaged over the replicas, so all ranks again apply the same update.

    rank-local tensors      exact local gradient
    replicated tensors      full gradient on every rank (the fan-out rule of `parallel/collectives.py`)
    global grad norm        sqrt(all_reduce(sum local^2) + sum replicated^2)
    with dp replicas        rows (dp-sharded): mean over the replicas, this rank's rows (backward of the gather);
                            everything else: mean over the replicas (`mean_grads`)

Resolution buckets (`buckets` of the config; a dataset with `.buckets`, see `duplex/data.py`): the run trains on
packs of several frame sizes. Every optimiser step is of ONE bucket for all replicas — drawn from a seeded stream that
every rank shares, in proportion to the buckets' example counts (or their `weight`) — and each replica draws its
examples from that bucket's own queue. One bucket per step, not one per replica: a step lasts as long as its slowest
replica, so a step that mixes sizes costs the largest one's time for all of them. Each bucket has its own set of
graphs (`DuplexDiT._core`); `warm_up` runs every bucket once before the first step so that all of them are compiled
and loaded while the run is still young. A run with one bucket draws nothing from the bucket stream: it is, number
for number, the run this code made before buckets existed.

Neuron (torch_xla) rules the loop follows so that EVERY step is the same graph: fixed shapes (the dataset pads; the
layout of `duplex/layout.py` switches slots off in host-built masks), noise mixed on the host, sigma / masks / RoPE
tables shipped as data, the per-step scalars of AdamW shipped as one small tensor (`torch.optim.AdamW` would bake
them in as constants and recompile every step), nothing read back (`float()`) before `sync` (`xm.mark_step`).
`xm.mark_step` only SUBMITS a graph (also with `wait=True`: on the Neuron device the host goes on while the core
still executes). The step's last graph (the AdamW update of the last block) feeds nothing that is read back, so the
host would start the next step — and release the gradients that graph reads — while it still runs: `_drain` reads
one updated value back, which blocks until the core has finished everything submitted.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from dataclasses import replace
from typing import Sequence, Callable, Dict, List, Optional

import torch

from ..model.diffusion import add_noise
from ..parallel.collectives import all_reduce_sum
from ..parallel.fsdp import dp_sharded_names, full_weight, mean_grads, mean_tensors
from ..parallel.tp import local_parameter_names
from .checkpoint import legacy_names, save_fingerprints, save_shard
from .config import TrainConfig
from .data import collate
from .layout import pack_layout
from .step import chunk_loss

ROLE_NAMES = ("input_video_role", "input_speech_role")   # the parameters of trainable: roles
TEXT_NAMES = ("text_embed", "text_head")                 # the text stream's own tensors (lr x `text_lr_mult`)


def set_trainable(model, mode: str, freeze: Sequence[str] = ()) -> List[torch.nn.Parameter]:
    """`freeze`: substrings of parameter names that stay fixed whatever the mode (config `freeze`)."""
    if mode not in ("all", "roles"):
        raise ValueError(f"trainable must be 'all' or 'roles', got {mode!r}")
    for name, p in model.named_parameters():
        on = mode == "all" or name in ROLE_NAMES
        p.requires_grad_(on and not any(f in name for f in freeze))
    return [p for p in model.parameters() if p.requires_grad]


def sample_sigma(cfg: TrainConfig, n: int, tokens: int, gen: torch.Generator) -> torch.Tensor:
    """(n,) noise levels on the host. "shifted_logit_normal" = ltx_trainer `ShiftedLogitNormalTimestepSampler`
    (LTX-2 c3a7efb): sigmoid(N(shift(tokens), std)) stretched between its 0.5th and 99.9th percentile, reflected at
    eps, with `sigma_uniform_prob` of the draws uniform in [eps, 1]."""
    if cfg.sigma_mode == "list":
        s = torch.tensor(cfg.sigmas, dtype=torch.float32)
        return s[torch.randint(len(s), (n,), generator=gen)]
    eps = cfg.sigma_eps
    if cfg.sigma_mode == "uniform":
        return (1 - eps) * torch.rand(n, generator=gen) + eps
    if cfg.sigma_mode != "shifted_logit_normal":
        raise ValueError(f"unknown sigma_mode {cfg.sigma_mode!r}")
    m = (2.05 - 0.95) / (4096 - 1024)
    mu = m * tokens + (0.95 - m * 1024)
    x = torch.sigmoid(torch.randn(n, generator=gen) * cfg.sigma_std + mu)
    hi, lo = torch.sigmoid(torch.tensor(mu + 3.0902 * cfg.sigma_std)), torch.sigmoid(torch.tensor(mu - 2.5758 * cfg.sigma_std))
    x = (x - lo) / (hi - lo)
    x = torch.where(x >= eps, x, 2 * eps - x).clamp(0, 1)
    uniform = (1 - eps) * torch.rand(n, generator=gen) + eps
    return torch.where(torch.rand(n, generator=gen) > cfg.sigma_uniform_prob, x, uniform)


class Trainer:
    def __init__(self, model, dataset, cfg: TrainConfig, *, group=None, device="cpu",
                 sync: Optional[Callable[[], None]] = None, log: Optional[Callable[[str], None]] = None,
                 dp_group=None, world_group=None):
        """`model`: a `DuplexDiT` whose `dit` was cut by `parallel/tp.py`. `group`: the tensor-parallel group of this
        rank; with replicas also `dp_group` (the ranks holding the same shard) and `world_group` (every rank)."""
        self.model, self.data, self.cfg = model, dataset, cfg
        self.rank, self.world = getattr(model.dit, "tp", (0, 1))
        self.d, self.dp = getattr(model.dit, "replica", (0, 1))
        self.main = self.rank == 0 and self.d == 0             # the one rank that writes logs / bookkeeping files
        self.group, self.dp_group, self.world_group = group, dp_group, world_group
        self.device, self.sync = device, sync
        native = getattr(device, "type", "") == "neuron"
        # multi-tensor ("foreach") kernels for the update and the gradient norm: on the native Neuron backend every
        # operator call is a launch, and a loop over ~4,000 tensors costs ~10 launches each
        self._foreach = native if cfg.foreach is None else bool(cfg.foreach)
        self._host_group, self._norm_checks = None, 3
        if native and self.dp > 1:
            import torch.distributed as dist                # noqa: PLC0415
            self._host_group = dist.new_group(backend="gloo")
        self._text_group, self._dev_type = None, torch.device(device).type
        if (cfg.text_grad_host or cfg.text_on_host) and self.dp > 1:
            import torch.distributed as dist                # noqa: PLC0415
            groups = [dist.new_group([d * self.world + t for d in range(self.dp)], backend="gloo") for t in range(self.world)]
            self._text_group = groups[self.rank]
        self._prof, self._prof_t = {}, 0.0                     # cfg.profile_steps: wall time per phase
        self.log = log or (lambda s: print(s, flush=True))
        # text output: the audio output head is not part of the forward
        self.params = set_trainable(model, cfg.trainable, list(cfg.freeze) + (["dit.audio_head"] if model.geo.text_out else []))
        local = local_parameter_names(model) if self.world > 1 or self.dp > 1 else set()
        rows = dp_sharded_names(model) if self.dp > 1 else set()
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self._lr_mult = [float(cfg.text_lr_mult) if n in TEXT_NAMES else 1.0 for n in self.names]
        self._text_params = [p for n, p in named if n in TEXT_NAMES]
        self._text = bool(model.geo.text_tokens)               # a text stream: its loss is logged too
        self.row_params = [p for n, p in named if n in rows]                     # dp-sharded: this rank's rows
        self.local_params = [p for n, p in named if n in local and n not in rows]
        self.shared_params = [p for n, p in named if n not in local]
        # parameter index where each group of `sync_blocks` blocks starts (graph breaks of the update)
        starts, seen = set(), set()
        for i, (n, _) in enumerate(named):
            if n.startswith("dit.blocks."):
                b = int(n.split(".")[2]) // max(1, cfg.sync_blocks)
                if b not in seen:
                    seen.add(b)
                    starts.add(i)
        self._block_starts = starts
        index = {id(p): i for i, p in enumerate(self.params)}
        self._shared_idx = [index[id(p)] for p in self.shared_params]
        self._local_idx = [index[id(p)] for p in self.local_params]
        # dp_check: tensors that must be IDENTICAL on several ranks (see `replica_spread`); also for tp alone
        self._check = None
        if (self.dp > 1 or self.world > 1) and cfg.dp_check:
            fam = lambda n: re.sub(r"^dit\.blocks\.\d+\.", "blocks.", n)          # one entry per kind of tensor
            kinds: Dict[str, list] = {}
            for n, p in named:
                if n not in local:
                    kinds.setdefault(fam(n), []).append(p)
            self._check_names = sorted(kinds)
            shared = [[ps[0], ps[len(ps) // 2], ps[-1]] if len(ps) > 3 else ps for ps in (kinds[k] for k in self._check_names)]
            lo = [p for n, p in named if n in local and n not in rows]
            gathered = [mod for mod in model.modules() if getattr(mod, "dp", None) is not None and hasattr(mod, "dp_onehot")]
            self._check = (shared, lo[:1] + lo[-1:], gathered[:1] + gathered[-1:])
        # AdamW first / second moments: zeros made on the HOST and shipped as data. `torch.zeros_like(p)` on the
        # Neuron device is a constant of the first graph that runs (GBs of constants kept loaded for the whole
        # run, and a step-1-only variant of the graphs that read them).
        if cfg.master and (not self._foreach or self.dp > 1 or cfg.resync_every):
            raise ValueError("master needs foreach, dp = 1 and resync_every = 0")
        self.master = [p.detach().cpu().float().to(p.device) for p in self.params] if cfg.master else None
        zeros = lambda p: torch.zeros(p.shape, dtype=torch.float32 if cfg.master else p.dtype).to(p.device)
        self.m = [zeros(p) for p in self.params]
        self.v = [zeros(p) for p in self.params]
        self.step = 0
        self.start_step = 0                                    # the step at which the moments were zero (warmup and bias
        #                                                        correction count from it; kept over an exact resume)
        self.dtype = next(model.parameters()).dtype
        self.geo = model.geo
        # resolution buckets: one dataset and one geometry each (a plain dataset = one bucket of the model's geometry)
        self.buckets = list(getattr(dataset, "buckets", None) or [dataset])
        self.geos = [getattr(b, "geo", None) or model.geo for b in self.buckets]
        specs = cfg.bucket_specs()
        weight = [float(specs[i].get("weight", len(b)) if len(specs) == len(self.buckets) else len(b))
                  for i, b in enumerate(self.buckets)]
        self._bucket_w = torch.tensor(weight, dtype=torch.float64)
        # host randomness: the example ORDER (one queue per bucket) and the bucket of a step come from streams shared
        # by every rank; sigma and noise are per replica (identical on the tp ranks of a replica; replica 0 = the
        # streams of a run without dp)
        self._order = torch.Generator().manual_seed(cfg.seed)
        self._bucket_gen = torch.Generator().manual_seed(cfg.seed + 2)
        self._noise = torch.Generator().manual_seed(cfg.seed + 1 + 7919 * self.d)
        self._queues: List[List[int]] = [[] for _ in self.buckets]
        self.history: List[Dict] = []

    # ------------------------------------------------------------------ deterministic host randomness
    @property
    def _queue(self) -> List[int]:
        return self._queues[0]                               # the queue of a run with one bucket

    def _pop(self, bucket: int = 0) -> int:
        q = self._queues[bucket]
        if not q:
            q[:] = torch.randperm(len(self.buckets[bucket]), generator=self._order).tolist()
        return q.pop()

    def _indices(self, bucket: int = 0) -> List[int]:
        """This rank's examples of the next forward: `dp * batch` are drawn for the mesh, replica d takes its
        `batch`. (No same-chunk grouping as on an earlier branch: masks, positions and sigma are per-example DATA
        of the graph here, so every replica runs the same graph whatever its chunk index.)"""
        b = self.cfg.batch
        group = [self._pop(bucket) for _ in range(self.dp * b)]
        return group[self.d * b:(self.d + 1) * b]

    def _pick_bucket(self) -> int:
        """The bucket of the next optimiser step (the same on every rank). One bucket: no draw."""
        if len(self.buckets) == 1:
            return 0
        return int(torch.multinomial(self._bucket_w, 1, generator=self._bucket_gen))

    def _draw(self, batch, geo=None):
        """(sigma_video, sigma_audio, noise_video, noise_audio) of this replica's forward, on the host."""
        n, cfg = batch.target.shape[0], self.cfg
        tokens = cfg.sigma_tokens or (geo or self.geo).tv
        sv = sample_sigma(cfg, n, tokens, self._noise)
        sa = sample_sigma(cfg, n, tokens, self._noise) if cfg.independent_sigma else sv.clone()
        ev = torch.randn(batch.target.shape, generator=self._noise)
        return sv, sa, ev, None if batch.voice is None else torch.randn(batch.voice.shape, generator=self._noise)

    # ------------------------------------------------------------------ one optimiser step
    def grad_norm(self) -> torch.Tensor:
        wide = lambda g: g if g.dtype == torch.float64 else g.float()
        sq = lambda ps: sum((wide(p.grad).pow(2).sum() for p in ps if p.grad is not None), torch.zeros((), device=self.device))
        if self._foreach:
            def sq(ps):                                        # one multi-tensor norm instead of 3 launches per tensor
                gs = [p.grad for p in ps if p.grad is not None and p.device.type == self._dev_type]
                out = wide(torch.stack(torch._foreach_norm(gs))).pow(2).sum() if gs else torch.zeros((), device=self.device)
                here = [p.grad for p in ps if p.grad is not None and p.device.type != self._dev_type]      # text_on_host
                return out + sum(wide(g).pow(2).sum() for g in here).to(self.device) if here else out
        local = sq(self.local_params)
        if self.dp > 1 and self._host_group is not None:
            # native Neuron: the two numbers are summed on the host, which spares a 64-rank device collective. (The absurd norms
            # of 2026-12-25 were real gradients of the square frames, not this sum: the first steps log both.)
            import torch.distributed as dist                # noqa: PLC0415
            mine = torch.stack([sq(self.row_params), local / self.dp, sq(self.shared_params)]).cpu().double()
            every = mine[:2].clone()
            dist.all_reduce(every, group=self._host_group)
            total = float(every.sum() + mine[2]) ** 0.5
            if self._norm_checks > 0:                         # the first steps: what the device's collective says
                self._norm_checks -= 1
                both = all_reduce_sum(torch.stack([sq(self.row_params), local / self.dp]), self.world_group).cpu().tolist()
                self.log(f"grad norm {total:.5g} (host sum of rows {float(every[0]):.4g}, local {float(every[1]):.4g}; device collective {both[0]:.4g}, {both[1]:.4g})")
            return torch.tensor(total, dtype=torch.float32).to(self.device)
        if self.dp > 1:
            # rows partition the big weights over ALL ranks; the tp-local tensors are equal on the dp replicas
            both = all_reduce_sum(torch.stack([sq(self.row_params), local / self.dp]), self.world_group)
            local = both.sum()
        elif self.world > 1:
            local = all_reduce_sum(local.reshape(1), self.group)[0]
        return (local + sq(self.shared_params)).sqrt()

    def _report_grads(self, top: int = 12) -> None:
        """Every rank prints its largest gradients by parameter (host copies): which tensor made the norm absurd."""
        rows = []
        for n, p in zip(self.names, self.params):
            if p.grad is not None:
                g = p.grad.detach().cpu().float()
                rows.append((float(g.norm()) if bool(torch.isfinite(g).all()) else math.inf, n, tuple(g.shape), int((g.abs() > 1e3).sum())))
        rows.sort(key=lambda r: -r[0])
        bad = [r for r in rows if not r[0] <= self.cfg.gnorm_stop]
        print(f"GRADS rank d{self.d} t{self.rank}: {len(bad)} of {len(rows)} above the limit: "
              + "; ".join(f"{n} {tuple(sh)} norm {v:.3g} entries>1e3 {c}" for v, n, sh, c in rows[:top]), flush=True)

    def _report_norms(self) -> None:
        """The multi-tensor norm of the device against the host's, tensor by tensor, and the parts of `grad_norm`."""
        name = {id(p): n for n, p in zip(self.names, self.params)}
        out = []
        for part, ps in (("local", self.local_params), ("rows", self.row_params), ("shared", self.shared_params)):
            ps = [p for p in ps if p.grad is not None]
            if not ps:
                continue
            gs = [p.grad for p in ps]
            stacked = torch.stack(torch._foreach_norm(gs)).float()
            total = float(stacked.pow(2).sum())
            dev, host = stacked.cpu().tolist(), [float(g.detach().cpu().float().norm()) for g in gs]
            bad = [i for i in range(len(ps)) if abs(dev[i] - host[i]) > 1e-2 * max(abs(host[i]), 1e-6)]
            out.append(f"{part}: n {len(ps)} device sum {total:.4g} from the list {sum(x * x for x in dev):.4g} host {sum(x * x for x in host):.4g} wrong {len(bad)}")
            for i in bad[:4]:
                g = gs[i]
                alone = float(torch._foreach_norm([g])[0])
                plain = float(g.float().pow(2).sum().sqrt())
                flat = float(torch._foreach_norm([g.contiguous().clone()])[0])
                out.append(f"  {name[id(ps[i])]} {tuple(g.shape)} stride {g.stride()} contiguous {g.is_contiguous()} device {dev[i]:.4g} host {host[i]:.4g} alone {alone:.4g} plain {plain:.4g} cloned {flat:.4g}")
        print(f"NORMS rank d{self.d} t{self.rank}: " + " | ".join(out), flush=True)

    def replica_spread(self) -> torch.Tensor:
        """Diagnostic of a mesh (tp alone too): the largest relative deviation of a rank's copy from the mean over
        the ranks that must hold the same values — one number per KIND of replicated tensor (`_check_names`; the
        same tensor of the first / middle / last block), then [tp-local tensors replicated over the dp replicas,
        the gathered weight of a dp-sharded Linear]. All are 0 while the mesh is consistent."""
        dev = lambda p, m: (p.float() - m).abs().max() / m.abs().max().clamp_min(1e-12)
        shared, lo, gathered = self._check
        everyone = self.world_group if self.dp > 1 else self.group
        n = self.dp * self.world
        with torch.no_grad():
            a = [torch.stack([dev(p, all_reduce_sum(p.detach().float(), everyone) / n) for p in ps]).max() for ps in shared]
            zero = a[0] * 0
            b = torch.stack([dev(p, all_reduce_sum(p.detach().float(), self.dp_group) / self.dp) for p in lo]).max() if lo and self.dp > 1 else zero
            ws = [full_weight(mod).float() for mod in gathered]
            c = torch.stack([dev(w, all_reduce_sum(w, self.dp_group) / self.dp) for w in ws]).max() if ws else zero
        return torch.stack(a + [b, c])

    def resync(self) -> None:
        """Every rank adopts the mean over the ranks of each replicated tensor and of its two AdamW moments: the
        tensors replicated everywhere over the whole mesh, the tp-local ones over the dp replicas. With `sync` one
        small graph per group of `sync_blocks` blocks, each waited for (`_drain`) — the form of the update: as ONE
        graph the resync takes 4.9 GB of scratchpad on every core when it loads (run_0001, 2026-11-25)."""
        everyone = self.world_group if self.dp > 1 else self.group
        cuts = sorted(self._block_starts) if self.sync is not None and self.cfg.sync_blocks > 0 else []
        bounds = [0] + cuts + [len(self.params)]
        with torch.no_grad():
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                if hi == lo:
                    continue
                shared = [i for i in self._shared_idx if lo <= i < hi]
                local = [i for i in self._local_idx if lo <= i < hi]
                if everyone is not None and shared:
                    for seq in (self.params, self.m, self.v):
                        mean_tensors([seq[i] for i in shared], self.dp * self.world, everyone)
                if self.dp > 1 and local:
                    for seq in (self.params, self.m, self.v):
                        mean_tensors([seq[i] for i in local], self.dp, self.dp_group)
                if cuts:
                    self._drain()

    def lr_at(self, step: int) -> float:
        return self.cfg.lr * min(1.0, (step + 1 - self.start_step) / self.cfg.warmup) if self.cfg.warmup > 0 else self.cfg.lr

    def adamw(self, coef: torch.Tensor, scale: torch.Tensor) -> None:
        """One AdamW update. `coef` = device tensor [lr / bc1, 1 / bc2, lr * weight_decay]; `scale` = clip factor."""
        b1, b2 = self.cfg.betas
        if self._foreach:
            # the same update with multi-tensor kernels; the scalars travel as Python numbers (reading the clip factor
            # is the step's one synchronisation). In CHUNKS of at most `foreach_chunk` elements: the update needs one
            # temporary the size of what it updates, and with the whole model at once that is 2.9 GB on a core that
            # already holds p, grad, m and v (run_0002 attempt 1: out of device memory in step 3). The gradient is
            # scaled in place (it is not read again).
            step_size, inv_bc2, decay = (float(x) for x in coef.cpu())
            scale = float(scale)
            with torch.no_grad():
                idx = [i for i, p in enumerate(self.params) if p.grad is not None]
                chunks, cur, size = [], [], 0
                for i in idx:
                    if cur and (size + self.params[i].numel() > self.cfg.foreach_chunk
                                or self._lr_mult[i] != self._lr_mult[cur[0]]        # one learning rate and one device per call
                                or self.params[i].device != self.params[cur[0]].device):
                        chunks.append(cur)
                        cur, size = [], 0
                    cur.append(i)
                    size += self.params[i].numel()
                if cur:
                    chunks.append(cur)
                base_step = step_size
                for part in chunks:
                    step_size = base_step * self._lr_mult[part[0]]
                    ps, ms, vs = [self.params[i] for i in part], [self.m[i] for i in part], [self.v[i] for i in part]
                    gs = [p.grad for p in ps]
                    if self.master is not None:
                        ps, gs = [self.master[i] for i in part], [g.float() for g in gs]
                    if scale != 1.0:
                        torch._foreach_mul_(gs, scale)
                    torch._foreach_mul_(ms, b1)
                    torch._foreach_add_(ms, gs, alpha=1.0 - b1)
                    torch._foreach_mul_(vs, b2)
                    torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
                    den = torch._foreach_mul(vs, inv_bc2)
                    torch._foreach_sqrt_(den)
                    torch._foreach_add_(den, self.cfg.eps)
                    if decay != 0.0:
                        torch._foreach_mul_(ps, 1.0 - decay)
                    torch._foreach_addcdiv_(ps, ms, den, value=-step_size)
                    del den
                    if self.master is not None:
                        for i in part:
                            self.params[i].copy_(self.master[i])
            return
        step_size, inv_bc2, decay = coef[0], coef[1], coef[2]
        every = self.cfg.sync_blocks if self.sync is not None else 0
        blocks = 0
        with torch.no_grad():
            for i, (p, m, v) in enumerate(zip(self.params, self.m, self.v)):
                if every > 0 and i in self._block_starts:
                    # one small update graph per block (reused), not one per model. A submitted graph already owns
                    # its outputs, so updates submitted ahead of the core hold the old AND the new p / m / v: the
                    # host waits for the core every `drain_blocks` blocks.
                    blocks += 1
                    if self.cfg.drain_blocks > 0 and blocks % self.cfg.drain_blocks == 0:
                        self._drain()
                    else:
                        self.sync()
                if p.grad is None:
                    continue
                g = p.grad * scale.to(p.dtype)
                m.mul_(b1).add_(g, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                denom = (v * inv_bc2.to(v.dtype)).sqrt_().add_(self.cfg.eps)
                p.mul_(1.0 - decay.to(p.dtype))
                upd = (m / denom) * step_size.to(p.dtype)
                p.sub_(upd if self._lr_mult[i] == 1.0 else upd * self._lr_mult[i])

    def _drain(self) -> None:
        """A graph break, then block until the device has executed every graph submitted so far (a read-back of
        one value of the last parameter: the graphs of a core run in order)."""
        if self.sync is not None:
            self.sync()
            float(self.params[-1].detach().reshape(-1)[0])

    def _tick(self, name: Optional[str]) -> None:
        """Profiling (cfg.profile_steps): close the phase that ends here (None = start the clock)."""
        if self.step >= self.cfg.profile_steps:
            return
        if getattr(self.device, "type", "") == "neuron":
            torch.neuron.synchronize()
        elif self.sync is not None:
            self._drain()
        now = time.time()
        if name is not None:
            self._prof[name] = self._prof.get(name, 0.0) + now - self._prof_t
        self._prof_t = now

    def train_step(self) -> Dict[str, float]:
        cfg = self.cfg
        self._prof = {}
        self._tick(None)
        for p in self.params:
            p.grad = None
        stats: Dict[str, torch.Tensor] = {}
        block_sync = self.sync if cfg.sync_blocks > 0 else None
        bucket = self._pick_bucket()
        data, geo = self.buckets[bucket], self.geos[bucket]
        for _ in range(cfg.accumulate):
            batch = collate([data.example(j) for j in self._indices(bucket)])
            sv, sa, ev, ea = self._draw(batch, geo)
            xv = add_noise(batch.target, ev, sv)               # noise mixed on the host
            xa = None if ea is None else add_noise(batch.voice, ea, sa)
            layout = pack_layout(geo, batch, cfg.text_bias(self.step))
            ship = lambda t: None if t is None else t.to(self.device, self.dtype)
            self._tick("data")
            sent = batch.to(self.device, self.dtype) if not cfg.text_on_host else replace(
                replace(batch, text_in=None, text_target=None).to(self.device, self.dtype), text_in=batch.text_in, text_target=batch.text_target)
            loss, parts = chunk_loss(self.model, sent, sv.to(self.device), sa.to(self.device),
                                     ship(ev), ship(ea), cfg.audio_weight, layout, ship(xv), ship(xa),
                                     edit_weight=cfg.edit_weight, text_weight=cfg.text_weight,
                                     sync=block_sync, sync_every=max(1, cfg.sync_blocks), checkpoint=cfg.grad_checkpoint)
            self._tick("forward")
            (loss / cfg.accumulate).backward()
            self._tick("backward")
            parts["loss"] = loss.detach()
            for key, val in parts.items():
                stats[key] = stats.get(key, 0.0) + val
        keys = ["loss", "video", "audio", "edit", "rest"] + (["text", "text_word"] if self._text else [])
        if self.dp > 1:
            host = self._text_params if self._text_group is not None else []
            on_host = {id(p) for p in host}
            mean_grads([p for p in self.local_params + self.shared_params if id(p) not in on_host], self.dp, self.dp_group)
            for p in host:
                if p.grad is not None:
                    import torch.distributed as dist        # noqa: PLC0415
                    g = p.grad.detach().cpu().float().contiguous()
                    dist.all_reduce(g, group=self._text_group)
                    p.grad = g.mul_(1.0 / self.dp).to(p.grad.dtype).to(p.device)
            vec = all_reduce_sum(torch.stack([stats[k] for k in keys]), self.dp_group) / self.dp   # logged: mean over replicas
            stats = {k: vec[j] for j, k in enumerate(keys)}
            if self.sync is not None:
                self.sync()                                    # the averaging of the gradients: a graph of its own
        self._tick("grad mean")
        gnorm = self.grad_norm()
        self._tick("grad norm")
        scale = (cfg.grad_clip / (gnorm + 1e-6)).clamp(max=1.0) if cfg.grad_clip > 0 else torch.ones((), device=self.device)
        t = self.step + 1 - self.start_step
        lr = self.lr_at(self.step)
        b1, b2 = cfg.betas
        coef = torch.tensor([lr / (1.0 - b1 ** t), 1.0 / (1.0 - b2 ** t), lr * cfg.weight_decay], dtype=torch.float32)
        self.adamw(coef.to(self.device), scale)
        self._drain()                                          # the update is DONE before anything of the step is freed
        if getattr(self.device, "type", "") == "neuron":
            torch.neuron.synchronize()                         # native: the queued operators are done (bounds the memory
            #                                                    the asynchronous runtime holds ahead of the device)
        self._tick("adamw")
        if self._prof and self.main:
            self.log("profile step %d: %s  total %.2fs" % (self.step + 1, "  ".join(f"{k} {v:.2f}" for k, v in self._prof.items()), sum(self._prof.values())))
            if self.step + 1 == cfg.profile_steps:
                try:                                           # did torch.compile take every block? (2 graphs per block)
                    from torch._dynamo.utils import counters   # noqa: PLC0415
                    self.log(f"profile: compiled graphs {dict(counters['stats'])} frames {dict(counters['frames'])}")
                except Exception:                              # noqa: BLE001
                    pass
                if getattr(self.device, "type", "") == "neuron":
                    try:
                        import torch_neuronx                   # noqa: PLC0415
                        self.log(f"profile: operators that ran on the CPU instead of the device: {torch_neuronx.get_fallback_ops()}")
                    except Exception as e:                     # noqa: BLE001
                        self.log(f"profile: fallback operators not available ({e!r})")
        self.step += 1
        if cfg.resync_every and self.step % cfg.resync_every == 0 and (self.dp > 1 or self.world > 1):
            self.resync()
            self._drain()                                      # graphs of its own
        out = {k: float(stats[k]) / cfg.accumulate for k in keys}
        out.update(step=self.step, gnorm=float(gnorm), lr=lr, bucket=geo.name)
        if self._check is not None and self.step % cfg.dp_check == 0:
            spread = self.replica_spread()
            if self.sync is not None:
                self.sync()
            v = [float(x) for x in spread]
            out["spread"] = [max(v[:-2]), v[-2], v[-1]]
            out["spread_by_kind"] = {k: x for k, x in zip(self._check_names, v[:-2]) if x > 0}
        return out

    def warm_up(self) -> None:
        """One forward + backward per bucket, no update: every bucket's graphs are compiled (first launch) and loaded
        on this rank before the first optimiser step, so a bucket that does not fit shows at once and no step of
        the run waits for a compile. Leaves the run untouched: the examples are the buckets' first ones read with
        `probe` (no draw from a dataset stream), sigma and noise come from a stream of their own, the gradients are
        dropped, and neither the parameters nor the AdamW moments nor the run's host streams are read or written —
        the steps that follow are, bit for bit, those of a run without it (gate `test_duplex_two_buckets.py`)."""
        cfg, b = self.cfg, self.cfg.batch
        gen = torch.Generator().manual_seed(cfg.seed + 5 + 7919 * self.d)
        block_sync = self.sync if cfg.sync_blocks > 0 else None
        ship = lambda t: None if t is None else t.to(self.device, self.dtype)
        self.model.train()
        for data, geo in zip(self.buckets, self.geos):
            t0 = time.time()
            probe = getattr(data, "probe", data.example)
            batch = collate([probe(j % len(data)) for j in range(self.d * b, (self.d + 1) * b)])
            n, tokens = batch.target.shape[0], cfg.sigma_tokens or geo.tv
            sv = sample_sigma(cfg, n, tokens, gen)
            sa = sample_sigma(cfg, n, tokens, gen) if cfg.independent_sigma else sv.clone()
            ev = torch.randn(batch.target.shape, generator=gen)
            ea = None if batch.voice is None else torch.randn(batch.voice.shape, generator=gen)
            xv, xa = add_noise(batch.target, ev, sv), None if ea is None else add_noise(batch.voice, ea, sa)
            loss, _ = chunk_loss(self.model, batch.to(self.device, self.dtype), sv.to(self.device), sa.to(self.device),
                                 ship(ev), ship(ea), cfg.audio_weight, pack_layout(geo, batch), ship(xv),
                                 ship(xa), edit_weight=cfg.edit_weight, text_weight=cfg.text_weight, sync=block_sync,
                                 sync_every=max(1, cfg.sync_blocks), checkpoint=cfg.grad_checkpoint)
            loss.backward()
            value = float(loss.detach())                       # read back: the graphs have run
            for p in self.params:
                p.grad = None
            self._drain()
            if getattr(self.device, "type", "") == "neuron":
                torch.neuron.synchronize()
            if self.main:
                self.log(f"warm-up: bucket {geo.name} ({geo.video_tokens} + {geo.audio_tokens} tokens, {len(data)} "
                         f"examples) forward + backward in {time.time() - t0:.1f}s, loss {value:.5f}")

    # ------------------------------------------------------------------ state
    def save(self, tag: Optional[str] = None) -> str:
        from dataclasses import asdict

        cfg = self.cfg
        d = os.path.join(cfg.out_dir, "checkpoints", tag or f"step_{self.step:07d}")
        dtype = getattr(torch, cfg.save_dtype) if cfg.save_dtype else None
        extra = dict(config=cfg.to_dict(), model_config=asdict(self.model.dit.cfg), geometry=asdict(self.geo),
                     buckets=[asdict(g) for g in self.geos])       # `geometry` = the first bucket's (the default)
        save_shard(self.model, d, step=self.step, extra=extra, dtype=dtype)
        if self.dp > 1 or self.world > 1:
            save_fingerprints(self.model, d)               # how far the ranks' copies of a tensor are apart
        if cfg.save_optimizer:
            path = os.path.join(d, f"optim_{self.d * self.world + self.rank:02d}.pt")
            torch.save(dict(step=self.step, start_step=self.start_step, names=self.names,
                            data=[b.rng_state() if hasattr(b, "rng_state") else None for b in self.buckets], m=[t.detach().cpu() for t in self.m],
                            v=[t.detach().cpu() for t in self.v], queue=list(self._queue),
                            queues=[list(q) for q in self._queues], bucket_names=[g.name for g in self.geos],
                            bucket=self._bucket_gen.get_state(),
                            order=self._order.get_state(), noise=self._noise.get_state()), path + ".tmp")
            os.replace(path + ".tmp", path)
        if self.main and cfg.keep_last > 0:
            root = os.path.join(cfg.out_dir, "checkpoints")
            old = sorted(x for x in os.listdir(root) if x.startswith("step_"))[:-cfg.keep_last]
            for x in old:
                shutil.rmtree(os.path.join(root, x), ignore_errors=True)
        return d

    def load_state(self, ckpt_dir: str) -> None:
        """Resume: the step of the checkpoint and — if it holds this rank's `optim_XX.pt` — the AdamW moments, the step
        they started at (no second warmup) and the host RNG streams: example order, noise, augmentation draws (then the
        run continues exactly; otherwise the moments restart at zero, with a new warmup, and the streams at their seeds).
        A checkpoint that holds the state of SOME ranks only is refused: the ranks would continue differently. The weights are loaded when the model is built (`train.build_model`)."""
        from .checkpoint import load_meta

        self.step = self.start_step = int(load_meta(ckpt_dir)["step"])
        have = sum(os.path.exists(os.path.join(ckpt_dir, f"optim_{i:02d}.pt")) for i in range(self.dp * self.world))
        if have not in (0, self.dp * self.world):
            raise ValueError(f"{ckpt_dir}: optimizer state of {have} of {self.dp * self.world} ranks")
        path = os.path.join(ckpt_dir, f"optim_{self.d * self.world + self.rank:02d}.pt")
        if not os.path.exists(path):
            self.log(f"resume: no optimizer state in {ckpt_dir}: AdamW moments and RNG streams restart")
            return
        st = torch.load(path, map_location="cpu")
        if legacy_names(st["names"]) != self.names:
            raise ValueError("optimizer state belongs to a different parameter list")
        if st["step"] != self.step:
            raise ValueError(f"optimizer state of step {st['step']} beside weights of step {self.step}")
        self.start_step = int(st.get("start_step", 0))
        for dst, src in ((self.m, st["m"]), (self.v, st["v"])):
            for a, b in zip(dst, src):
                a.copy_(b.to(a.dtype))
        names = [g.name for g in self.geos]
        if st.get("bucket_names", names[:1]) != names:
            # the weights do not depend on the frame sizes, the example queues do: another bucket list starts them anew
            self.log(f"resume: the checkpoint's buckets {st.get('bucket_names')} are not this run's {names}: "
                     "example order and bucket stream restart")
        else:
            for q, saved in zip(self._queues, st.get("queues", [st["queue"]])):
                q[:] = list(saved)
            if "bucket" in st:
                self._bucket_gen.set_state(st["bucket"])
            self._order.set_state(st["order"])
            for b, saved in zip(self.buckets, st.get("data", [])):
                if saved is not None and hasattr(b, "set_rng_state"):
                    b.set_rng_state(saved)
        self._noise.set_state(st["noise"])
        self.log(f"resume: exact, optimizer state of step {self.step} (moments since step {self.start_step})")

    def _stop_step(self) -> Optional[int]:
        """The step named in `<out_dir>/STOP_AT_STEP` (a machine that ends at a fixed time: finish early, then the
        final checkpoint as usual), or None. Every rank reads the file at every step, so whoever writes it must name
        a step that NO rank has reached yet (current step + 100 or more): then all ranks stop together."""
        try:
            with open(os.path.join(self.cfg.out_dir, "STOP_AT_STEP")) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    # ------------------------------------------------------------------ loop
    def fit(self, steps: Optional[int] = None) -> List[Dict]:
        cfg = self.cfg
        steps = cfg.steps if steps is None else steps
        if self.main:
            os.makedirs(cfg.out_dir, exist_ok=True)
        self.model.train()
        warm = len(self.buckets) > 1 if cfg.bucket_warmup is None else cfg.bucket_warmup
        if warm and self.step < steps:
            self.warm_up()
        t0 = time.time()
        window: List[Dict] = []
        while self.step < steps:
            stop = self._stop_step()
            if stop is not None and self.step >= stop:
                self.log(f"fit: {cfg.out_dir}/STOP_AT_STEP = {stop}: stopping at step {self.step} of {steps}")
                steps = self.step
                break
            t_step = time.time()
            rec = self.train_step()
            rec["seconds"] = time.time() - t_step
            if not math.isfinite(rec["loss"]):
                raise FloatingPointError(f"non-finite loss at step {rec['step']}")
            if cfg.gnorm_stop > 0 and not rec["gnorm"] <= cfg.gnorm_stop:
                self._report_grads()
                self._report_norms()
                raise FloatingPointError(f"gradient norm {rec['gnorm']:.4g} at step {rec['step']} (gnorm_stop {cfg.gnorm_stop:g})")
            window.append(rec)
            self.history.append(rec)
            if self.main:                                      # heartbeat: the last finished step, every step
                with open(os.path.join(cfg.out_dir, "heartbeat.json.tmp"), "w") as f:
                    json.dump(dict(step=self.step, time=time.time(), loss=rec["loss"]), f)
                os.replace(os.path.join(cfg.out_dir, "heartbeat.json.tmp"), os.path.join(cfg.out_dir, "heartbeat.json"))
            if self.step % cfg.log_every == 0 or self.step == steps:
                mean = lambda k: sum(r[k] for r in window) / len(window)
                line = dict(step=self.step, loss=mean("loss"), video=mean("video"), audio=mean("audio"), edit=mean("edit"),
                            rest=mean("rest"), gnorm=mean("gnorm"),
                            lr=rec["lr"], s_per_step=(time.time() - t0) / len(window), time=time.time())
                per = ""
                if self._text:
                    line["text"], line["text_word"] = mean("text"), mean("text_word")
                    per = " | text %.4f word %.4f" % (line["text"], line["text_word"])
                if len(self.buckets) > 1:                      # the window by bucket: steps, mean loss, seconds per step
                    line["buckets"] = {}
                    for name in (g.name for g in self.geos):
                        rs = [r for r in window if r["bucket"] == name]
                        if rs:
                            line["buckets"][name] = dict(steps=len(rs), loss=sum(r["loss"] for r in rs) / len(rs),
                                                         s_per_step=sum(r["seconds"] for r in rs) / len(rs))
                    per += " | " + "  ".join("bucket %s: %d steps loss %.5f %.2f s/step" % (k, v["steps"], v["loss"], v["s_per_step"])
                                            for k, v in line["buckets"].items())
                t0, window = time.time(), []
                if "spread" in rec:
                    line["spread"], line["spread_by_kind"] = rec["spread"], rec["spread_by_kind"]
                if self.main:
                    with open(os.path.join(cfg.out_dir, "train.jsonl"), "a") as f:
                        f.write(json.dumps(line) + "\n")
                    self.log("fit: step %(step)d loss %(loss).5f video %(video).5f edit %(edit).5f rest %(rest).5f "
                             "audio %(audio).5f gnorm %(gnorm).3f "
                             "lr %(lr).2e %(s_per_step).2f s/step" % line + per
                             + (" | replica spread shared %.1e local %.1e gathered %.1e" % tuple(line["spread"]) if "spread" in line else ""))
            if cfg.save_every > 0 and self.step % cfg.save_every == 0 and self.step < steps:
                self.save()
        if cfg.save_final:
            self.save("final")
        return self.history


__all__ = ["Trainer", "set_trainable", "sample_sigma"]
