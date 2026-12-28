"""Training configuration of the duplex method (a dataclass that loads from YAML).

Topology: `tp` tensor-parallel ranks per replica x `dp` data-parallel replicas = the number of processes
(16 x 4 = the 64 NeuronCores of a trn2.48xlarge). A one-process CPU run sets tp = dp = 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Optional, Union

from .layout import DuplexGeometry


@dataclass
class TrainConfig:
    # data: "synthetic" (random tensors, gates / smoke runs) or "package.module:factory" — a callable
    # factory(cfg, geo, model_cfg, replica) returning an object with __len__ and example(i) -> ChunkBatch of batch 1
    dataset: str = "synthetic"
    data_dir: str = ""
    split: str = ""
    dataset_kwargs: Dict[str, Any] = field(default_factory=dict)
    synthetic_examples: int = 64
    text_len: int = 1024                     # tokens of the text context (LTX pads every prompt to 1024)
    # geometry of the packed chunk (duplex/layout.py)
    h: int = 15                              # video latent rows / columns of one frame (480 x 832 px at 32x)
    w: int = 26
    audio_frames: int = 8
    history: int = 1                         # clean video chunks before k besides the first frame
    voice_history: int = 8                   # chunks of the model's own earlier audio
    speech_slots: int = 31                   # chunks of user speech in the pack
    speech_window: int = 63                  # user speech is heard at most this many chunks back
    fps: float = 25.0
    positions: Union[str, List] = "absolute"   # or ["max", N]
    # text stream (Transfusion, duplex/text_stream.py): the words the model speaks as discrete tokens of the audio stream
    output: str = "speech"                   # "speech": edited video + speech | "text": edited video + text (duplex/layout.py);
                                             # "text" needs voice_history 0 and a text stream
    ref_thr: float = 0.25                     # text output: a token counts as edited above this mean squared latent difference
    ref_share: float = 0.005                  # ... and a frame when more than this share of its tokens does (reference_chunk)
    text_ramp: List[float] = field(default_factory=list)   # text output: [first step, last step, bias] — the scores noisy
                                             # video -> text start at `bias` (e.g. -8) and rise linearly to 0; empty = no ramp
    eval_cached: bool = True                 # text output: rollouts through `duplex/cached.py` (False = dense forwards)
    eval_group: int = 1                      # `eval_cached`: consecutive blocks per compiled graph
    eval_silence_bias: float = 0.0           # text output: subtracted from the logit of silence when sampling (calibrate on
                                             # held-out clips; 0 = plain arg-max)
    text_per_chunk: int = 0                  # text slots per chunk; 0 = no text stream (the model as before)
    text_window: int = 16                    # chunks of text slots in the pack
    text_vocab: int = 0                      # vocabulary size V (rows of the embedding and of the output head)
    text_weight: float = 0.05                # loss += text_weight * cross-entropy of the next token
    text_lr_mult: float = 1.0                # learning-rate factor of the two NEW tensors (text_embed, text_head): they
                                             # start from nothing, the LTX weights are fine-tuned
    # resolution buckets: the run trains on packs of several frame sizes. Each entry: {h, w} + optionally `data_dir`,
    # `split` (the bucket's own cache / split of a data set), `weight` (how often a step is of this bucket; default
    # = its number of training examples), `examples` (synthetic data), and any `dataset_kwargs` key to override for
    # this bucket. Every step is of ONE bucket for all replicas (drawn from a seeded stream every rank shares); each
    # bucket has its own set of compiled graphs, all kept loaded. Empty = one bucket: `h` / `w` / `data_dir` / `split`.
    buckets: List[Dict[str, Any]] = field(default_factory=list)
    bucket_warmup: Optional[bool] = None     # before the first step: one forward + backward per bucket WITHOUT an update,
                                             # so that every bucket's graphs are compiled and loaded at the start (a
                                             # bucket that does not fit a core fails in minute 20, not in hour 5);
                                             # changes nothing of the run. None = on with more than one bucket
    # model
    model: str = "release"                   # "release" (LTX-2.3, 18.99 B) | "tiny" | "small" (random, gates)
    weights: Optional[str] = None            # the LTX release safetensors file
    model_config: Optional[str] = None       # model: random -- a JSON file with the model's sizes; every weight is drawn at random
    text_head_transpose: bool = False        # logits as `h @ text_head.t()` (the line of the runs that failed first)
    resume: Optional[str] = None             # a checkpoint directory of THIS code with the same (tp, dp): weights, step
                                             # and, if it was saved with `save_optimizer`, the AdamW moments + RNG streams
    attention_backend: str = "sdpa"          # "sdpa" | "manual" (written out; see model/transformer/attention.py)
    dtype: str = "float32"                   # parameter / activation dtype while training
    trainable: str = "all"                   # "all" | "roles" (only the two role vectors: input_video_role, input_speech_role)
    freeze: List[str] = field(default_factory=list)   # substrings of parameter names kept fixed (e.g. "scale_shift_table")
    # objective
    sigma_mode: str = "shifted_logit_normal"  # the LTX trainer's sampler | "uniform" | "list" (one of `sigmas`)
    sigmas: List[float] = field(default_factory=lambda: [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875])
    sigma_std: float = 1.0                   # shifted_logit_normal
    sigma_uniform_prob: float = 0.1          # shifted_logit_normal: fraction of uniform draws
    sigma_eps: float = 1e-3
    sigma_tokens: Optional[int] = None       # token count that sets the shift; None = the noisy video tokens (h * w)
    independent_sigma: bool = False          # False: one sigma for both streams (LTX); True: the audio draws its own
    audio_weight: float = 1.0                # loss = video mse + audio_weight * audio mse
    edit_weight: float = 1.0                 # weight of the tokens the edit changes in the video loss (duplex/step.py)
    # optimisation
    steps: int = 1000
    lr: float = 1e-5
    warmup: int = 0
    weight_decay: float = 0.0
    betas: List[float] = field(default_factory=lambda: [0.9, 0.99])
    eps: float = 1e-8
    grad_clip: float = 1.0                   # global norm; <= 0 disables
    gnorm_stop: float = 0.0                  # > 0: the run ends with an error at a step whose gradient norm is above this or not
                                             # finite (a failing chip returns garbage; clipping hides it from the loss but the
                                             # moments keep it): a supervisor restarts from the last checkpoint
    accumulate: int = 1                      # forwards per optimiser step
    batch: int = 1                           # examples per forward and replica
    fuse_gather: bool = True                 # dp mesh: gather all dp-sharded weights of a block in ONE collective
    attn_pad_heads: int = 0                  # native tp16: every attention with fewer heads per rank than this and
                                             # 64-dim heads runs with this many (zero heads; the same function).
                                             # The compiled block graph is WRONG at 2 heads x 64 (2026-11-26); 4 = tp8's shapes
    attn_key_chunk: int = 0                  # with it: the text attention of those modules takes its keys in pieces of
                                             # this many tokens (exact merge); right up to 512, wrong at 768+
    compile_blocks: str = ""                 # torch.compile backend of the per-block core: "" = off (torch_xla, CPU), "neuron"
                                             # (native backend; the default of --device neuron), "aot_eager" (CPU gates)
    foreach: Optional[bool] = None           # multi-tensor AdamW / gradient norm (None = on for --device neuron)
    master: bool = False                     # keep fp32 copies of the TRAINED tensors, update those and round them into the
                                             # model (dtype bfloat16 with a small lr: the update of a bf16 weight rounds away);
                                             # needs `foreach`, dp = 1 and resync_every 0
    text_grad_host: bool = False             # dp mesh, native Neuron: average the gradients of text_embed / text_head over the
                                             # replicas on the HOST (gloo), not with a device collective
    text_on_host: bool = False               # text_embed / text_head live on the CPU (`DuplexDiT.text_to_host`): lookup, logits, loss,
                                             # gradient mean and AdamW of the two run there. The Neuron device then runs the operators
                                             # of the speech model only (2026-12-25: the chips died with the V x D tensors on it)
    foreach_chunk: int = 48_000_000          # elements per multi-tensor update call (its temporary is that large)
    profile_steps: int = 0                   # wall time per phase of the first N steps (the device is synchronised at
                                             # every phase boundary)
    drain_blocks: int = 8                    # Neuron: wait for the core after every N block updates (and at the step's end)
    tp: int = 16                             # tensor-parallel ranks per replica
    dp: int = 4                              # data-parallel replicas: every replica draws its own examples and the big
                                             # weights are stored as rows d of dp (parallel/fsdp.py)
    resync_every: int = 50                   # every N steps all ranks adopt the mean over the ranks of every REPLICATED
                                             # tensor and its AdamW moments (on the device the copies drift apart); 0 = off
    dp_check: int = 500                      # every N steps measure that drift (trainer.replica_spread); 0 = off
    dp_collective: str = "reduce"            # "reduce" (all-reduce only) | "gather" (xm.all_gather / reduce_scatter, torch_xla)
                                             # | "flat" (torch.distributed all_gather / reduce_scatter per block: native, gloo)
    seed: int = 0
    grad_checkpoint: bool = True             # per-block gradient checkpointing (activation memory of one block)
    sync_blocks: int = 1                     # Neuron: graph break every N blocks in forward AND backward (0 = one graph per step)
    # evaluation rollouts at the end of the run (duplex/rollout.py); empty = none
    eval_clips: List[str] = field(default_factory=list)      # sample names in `data_dir` (with buckets: in any bucket's)
    eval_modes: List[str] = field(default_factory=lambda: ["speech", "silence"])
    eval_sigmas: List[float] = field(default_factory=lambda: [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0])
    eval_chunks: Optional[int] = None        # chunks per rollout; None = the whole clip
    eval_only: bool = False                  # skip training (with `resume`): rollouts of a saved checkpoint
    # bookkeeping
    out_dir: str = "runs/run"
    log_every: int = 10
    save_every: int = 0                      # 0 = only at the end
    save_dtype: Optional[str] = "bfloat16"   # checkpoint dtype (the release file is bf16); None = as trained
    save_optimizer: bool = False             # also write this rank's AdamW moments and RNG streams (exact resume; 2x the
                                             # weights in fp32 on disk)
    keep_last: int = 1
    save_final: bool = True

    @classmethod
    def from_yaml(cls, path: str, **overrides) -> "TrainConfig":
        import yaml

        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        raw.update({k: v for k, v in overrides.items() if v is not None})
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def bucket_specs(self) -> List[Dict[str, Any]]:
        """The buckets as dicts with at least h, w, data_dir, split (one entry when `buckets` is empty)."""
        if not self.buckets:
            return [dict(h=self.h, w=self.w, data_dir=self.data_dir, split=self.split)]
        out = []
        for b in self.buckets:
            if "h" not in b or "w" not in b:
                raise ValueError(f"a bucket needs h and w, got {b!r}")
            out.append({"data_dir": self.data_dir, "split": self.split, **b, "h": int(b["h"]), "w": int(b["w"])})
        sizes = [(b["h"], b["w"]) for b in out]
        if len(set(sizes)) != len(sizes):
            raise ValueError(f"buckets must differ in h x w, got {sizes}")
        return out

    def geometries(self) -> List[DuplexGeometry]:
        """One geometry per bucket (they differ in h x w only)."""
        pos = self.positions if isinstance(self.positions, str) else (str(self.positions[0]), int(self.positions[1]))
        if self.text_per_chunk and not self.text_vocab:
            raise ValueError("text_per_chunk > 0 needs text_vocab (the vocabulary size)")
        tw = self.text_window if self.text_per_chunk else 0
        if self.text_ramp and len(self.text_ramp) != 3:
            raise ValueError(f"text_ramp is [first step, last step, bias], got {self.text_ramp}")
        return [DuplexGeometry(b["h"], b["w"], self.audio_frames, self.history, self.voice_history, self.speech_slots,
                               self.speech_window, self.fps, pos, self.text_per_chunk, tw, self.output) for b in self.bucket_specs()]

    def text_bias(self, step: int) -> float:
        """The bias of the scores noisy video -> text at an ABSOLUTE step (a restarted run continues its ramp)."""
        if not self.text_ramp:
            return 0.0
        first, last, bias = self.text_ramp
        return float(bias) * min(1.0, max(0.0, (last - step) / max(1.0, last - first)))

    def geometry(self) -> DuplexGeometry:
        """The first bucket's geometry: the model's default (packs without a layout of their own)."""
        return self.geometries()[0]

    def to_dict(self) -> dict:
        return asdict(self)


__all__ = ["TrainConfig"]
