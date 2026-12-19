"""The training loop: continued training of loop checkpoints on the engine's model files.

    trainer = LoopTrainer(TrainConfig(model_path=..., data=".../train.bin", out_dir=..., depth="uniform:1-4"))
    trainer.train()                      # or per step: train_step(), or forward_backward(...) per
                                         # micro-batch and then optimizer_step() (which finalizes FSDP)
    trainer.export_hf(out)               # an HF checkpoint the engine serves as it is

LoRA (``lora_rank`` > 0): every base parameter is fixed and the decoder layers' projections train low-rank deltas
(``train/lora.py``); exports merge them into the weights (``hf/``, served as it is) and keep them apart
(``adapter/``); resumable checkpoints hold the trainable parameters only. Under FSDP the fixed base stays out of FSDP,
held in the compute dtype where that is exact (``_fixed_outside_fsdp``), and the trainable parameters form one unit.

Precision: fp32 master weights and AdamW state, bf16 compute. On CUDA the model is always sharded with
FSDP2 (also on one GPU: one code path for mixed precision; without FSDP the parameters would be the compute
dtype, so ``fsdp=False`` is refused with a half compute dtype); on CPU it trains in float32, with FSDP2 on
a gloo group when asked (``fsdp=True``) or when several ranks run. Several ranks always shard: without
FSDP nothing would synchronise their gradients.

Parameters no rank reached in a step (an exit gate a fixed-depth loss never reads; a deeper pass's gates
in a step that stayed shallower; layers before the truncation of ``bptt_last_k``) get no update, with or
without FSDP: FSDP reduces zeros for them (ranks must issue identical reduce-scatters), and the trainer
drops those gradients again when no rank had one, so AdamW skips them as it does unsharded.

Memory: every unit stays unsharded for the whole step (bf16 parameters plus fp32 gradients, about
6 bytes per parameter on every GPU, plus the sharded fp32 master and AdamW state), and the model is built
in fp32 on every rank before sharding (4 bytes per parameter). Models up to a few billion parameters fit a
B200 / H200 comfortably; IQuest-Coder-40B does not (about 240 GB per GPU): this design does not train it.

FSDP2 and shared weights: every physical layer is its own FSDP unit, kept unsharded after forward
(``reshard_after_forward=False``) and after backward until the optimizer step, with gradient sync
deferred to one ``finalize_backward()`` per step (manual backward finalization). A looped layer runs R
times per forward (and its exits run the coda again), so per-call resharding would all-gather its
weights before every visit in forward and backward and reduce-scatter partial gradients once per visit
(Megatron #7750-style phase bugs come from exactly this re-entry); here every unit is all-gathered once
and reduce-scattered once per optimizer step, whatever the depth, and gradients of all visits (and of
all micro-batches) accumulate unsharded in fp32 first.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import itertools
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from numbers import Integral

import torch
import torch.distributed as dist
from torch import nn

from simpleloop.loop.runner import LoopRunner
from simpleloop.train.batch import BatchState, TrainAttention, TrainBatch, needs_kv_reads, resolve_kernel
from simpleloop.train.data import PackedTokens, read_manifest, tokenizer_fingerprint, tokenizer_mismatch
from simpleloop.train.depth import DepthPolicy, DepthSampler
from simpleloop.train.losses import LossContext, TeacherOutput, loss_from_spec
from simpleloop.train.lora import (DEFAULT_TARGETS, LoraConfig, apply_lora, freeze_base, merge_state, reuse_stacked,
                                   save_adapter)
from simpleloop.train.model_io import (build_model, decoder_layers, export_hf_state_dict, save_hf_checkpoint,
                                       source_name, staging_dir)
from simpleloop.train.recompute import MODES as RECOMPUTE_MODES
from simpleloop.train.recompute import CudaMemory, RecomputePlan, install_recompute
from simpleloop.utils.hf_config import load_hf_config, resolve_model_path

logger = logging.getLogger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
PEAK_TFLOPS = {10: 2250.0, 9: 989.0}  # dense bf16 per GPU by compute capability major (B200, H100/H200)


@dataclass
class TrainConfig:
    model_path: str
    out_dir: str = "train_out"
    data: str | None = None  # packed token file (train.bin), see train/data.py
    val_data: list[str] = field(default_factory=list)
    eos_id: int | None = None  # default: the data manifest's, else the checkpoint's eos_token_id
    tokens_per_micro: int = 16384  # tokens per micro-batch per rank
    max_seq_len: int = 4096  # longest packed sequence (longer documents are cut into pieces)
    # micro-batches: "stream" (consecutive token windows), "docs" (whole documents, padded: SFT data), "auto" (docs
    # when the data has a loss mask, train/data.py)
    packing: str = "auto"
    grad_accum: int = 1
    steps: int = 100
    lr: float = 3e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    schedule: str = "cosine"  # cosine | linear | constant (after warm-up)
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    grad_clip: float = 1.0
    depth: object = "default"  # DepthPolicy, or a spec (train/depth.py); "default": the checkpoint's default
    twin: bool = False  # the control run of a retrofit: looping off (depth 1), everything else unchanged
    depth_override: tuple | None = None  # (k, f): a rotating fraction f of ranks runs depth k (depth.RankOverride)
    bptt_last_k: int | None = None  # None: full backprop through the loops
    # which layer visits recompute their activations in backward (train/recompute.py): "auto" (as few as fit
    # recompute_budget x the GPU's memory, measured in the first step), "layer" (every visit), "none"
    recompute: str = "auto"
    recompute_budget: float = 0.85
    loss: object = "final"  # LossFn or a spec (train/losses.py)
    # sparse-MoE models: + coef x the router load-balancing loss over every router visit of a training forward
    # (train/losses.py: router_load_balancing_loss; Qwen3-MoE's pretraining used 0.001, its router_aux_loss_coef)
    router_aux_loss_coef: float = 0.0
    teacher: str | None = None  # frozen teacher checkpoint for distillation losses ("base": model_path)
    teacher_depth: int | None = None  # the teacher's depth (default: its checkpoint default)
    attention: str = "auto"  # training attention kernel: auto | fa4 | fa3 | sdpa
    deterministic: bool = False  # deterministic attention backward (FA4)
    # compiled RMSNorm / rope / SiLU-and-mul, Dory's nGPT ops as fused Functions, in training forwards on CUDA
    # (train/fused.py, train/ngpt.py)
    fused_ops: bool = True
    fsdp: bool | None = None  # None: on CUDA, or with several ranks
    device: str = "auto"  # auto (CUDA when available) | cpu | cuda
    dtype: str = "bfloat16"  # compute dtype (CUDA); CPU trains in float32 unless set
    max_loops: int | None = None
    kv_policy: str | None = None
    allow_untrained_loop_config: bool = False
    lr_mults: dict = field(default_factory=dict)  # {regex: lr multiplier}
    no_decay: tuple[str, ...] = ()  # regexes of >= 2-D parameters without weight decay (1-D never decay)
    freeze: list[str] = field(default_factory=list)  # regexes of parameters kept fixed
    # LoRA (train/lora.py): rank > 0 fixes every base parameter and trains low-rank deltas on the decoder layers'
    # projections (lora_targets), plus the base parameters lora_train_also's regexes name
    lora_rank: int = 0
    lora_alpha: float = 8.0  # scale alpha / rank (PEFT's default alpha)
    lora_dropout: float = 0.0
    lora_targets: tuple[str, ...] = DEFAULT_TARGETS  # checkpoint projection names, "all-linear", or aliases (qkv, ...)
    lora_rslora: bool = False  # scale alpha / sqrt(rank)
    lora_variant: str = "peft"  # peft: one delta per checkpoint projection (PEFT's); fused: one per engine module
    lora_train_also: list[str] = field(default_factory=list)
    lora_export: str = "both"  # merged (hf/) | adapter (adapter/) | both
    seed: int = 0
    save_every: int = 0  # resumable checkpoint every N steps (0: only at the end)
    keep_last: int = 2
    export_every: int = 0  # HF checkpoint every N steps (0: only at the end)
    log_every: int = 1
    eval_every: int = 0
    eval_micro_batches: int = 8  # per rank (distinct micro-batches of each held-out file, fewer if it is shorter)
    eval_depths: list[int] = field(default_factory=list)  # default: the depth policy's range
    loss_chunk: int = 8192
    peak_tflops: float | None = None  # for MFU; default by GPU
    resume: bool = True  # continue from the newest checkpoint in out_dir
    stop_after: int | None = None  # end this run at that step (the LR schedule still spans ``steps``)


class _TrainModule(nn.Module):
    """The FSDP root: one training forward (loop program + loss) per call."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.runner = LoopRunner()
        # sparse-MoE layers (models/qwen3_loop.py: SparseMoE), whose router logits a load-balancing loss reads
        self.routers = [m for m in model.modules() if hasattr(m, "router_sink")]

    def forward(self, batch: TrainBatch, num_loops: int, bptt_last_k, loss_fn, step: int, teacher, chunk: int,
                router_aux: float = 0.0):
        """``router_aux``: add that times the router load-balancing loss over every router visit under autograd
        (each looped layer's passes; the coda's layers once per exit the loss reads)."""
        sink: list | None = [] if router_aux and self.routers else None
        for m in self.routers:  # (unset before backward: recomputed visits must not append again)
            m.router_sink = sink
        # a model with gates whose activations are monitored (the retrofit's per-token / message / window gates)
        # records them during its loops: their means over the layer visits join the step's metrics
        stats = getattr(self.model, "loop_stats", None)
        try:
            with reuse_stacked():  # (a looped layer's LoRA projections stack their deltas once per forward)
                with (stats() if stats is not None else contextlib.nullcontext()) as acts:
                    states = self.runner.run_train(self.model, batch, num_loops, bptt_last_k)
                ctx = LossContext(self.model, batch, states, num_loops, step, teacher, chunk)
                loss, metrics = loss_fn(ctx)
        finally:
            for m in self.routers:
                m.router_sink = None
        self.exits_used = len(ctx._exits)  # (FLOP accounting: LM-head evaluations of this forward)
        if acts:
            metrics = {**metrics, **{k: torch.stack(v).mean() for k, v in acts.items() if v}}
        if sink:
            from simpleloop.train.losses import router_load_balancing_loss

            r = self.routers[0]
            aux = router_load_balancing_loss(sink, r.num_experts, r.top_k)
            loss = loss + router_aux * aux
            metrics = {**metrics, "router_aux": aux.detach()}
        return loss, metrics


def _gate_stat_key(name: str) -> str | None:
    """The ``gate_stats`` group of a parameter (None: not a loop gate)."""
    leaf = name.rsplit(".", 1)[-1]
    if leaf in ("loop_gate_attn", "loop_gate_mlp"):
        return "gate_" + leaf.rsplit("_", 1)[-1]
    if leaf.startswith("loop_token_gate_"):  # loop_token_gate_{attn,mlp}[_bias]
        rest = leaf[len("loop_token_gate_"):]
        return f"tgate_{rest}" if rest.endswith("_bias") else f"tgate_{rest}_w"
    if leaf.startswith("loop_window_gate"):
        return "wgate_bias" if leaf.endswith("_bias") else "wgate_w"
    if ".loop_messages." in name and leaf in ("forget_weight", "gain_weight"):
        return f"msg_{name.split('.loop_messages.')[1].split('.')[0]}_{leaf.split('_')[0]}"
    return None


def memory_stats(device: torch.device) -> CudaMemory | None:
    """The memory statistics the auto recompute plan measures with (None: none on this device)."""
    return CudaMemory(device) if device.type == "cuda" else None


def lr_at(cfg: TrainConfig, step: int) -> float:
    """Learning rate of optimizer step ``step`` (0-based): linear warm-up, then the schedule down to
    ``min_lr_ratio * lr`` at the last step."""
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "constant":
        return cfg.lr
    span = max(cfg.steps - cfg.warmup_steps, 1)
    frac = min(max(step - cfg.warmup_steps, 0) / span, 1.0)
    lo = cfg.lr * cfg.min_lr_ratio
    if cfg.schedule == "linear":
        return cfg.lr - (cfg.lr - lo) * frac
    if cfg.schedule == "cosine":
        return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * frac))
    raise ValueError(f"unknown schedule {cfg.schedule!r}")


def per_rank_compile_caches(rank: int, world: int, environ=os.environ) -> dict:
    """Give every rank its own Triton and Inductor cache directory (``<dir>/rank<r>``). Ranks compiling the
    same kernels at the same time into one cache race on its files: a rank then fails to load a kernel
    another rank is still writing ("CUDA driver error: file not found" in ``triton.compile``), which crashed
    two-rank runs at their first compiled step now and then. Returns the variables set."""
    if world <= 1:
        return {}
    defaults = {
        "TRITON_CACHE_DIR": os.path.join(os.path.expanduser("~"), ".triton", "cache"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(tempfile.gettempdir(), f"torchinductor_{os.getuid()}"),
    }
    out = {}
    for var, default in defaults.items():
        base = environ.get(var) or default
        if os.path.basename(base) != f"rank{rank}":
            environ[var] = out[var] = os.path.join(base, f"rank{rank}")
    return out


def check_parallel(world: int, fsdp: bool, compute_dtype: torch.dtype) -> None:
    """Refuse the set-ups that would not train what they claim: several ranks without FSDP (nothing would
    synchronise their gradients: each rank would step its own replica on its share of the data), and a half
    compute dtype without FSDP (the parameters and AdamW's state would be that dtype: at lr ~3e-5 most
    updates round away; FSDP keeps fp32 master weights and casts per all-gather)."""
    if world > 1 and not fsdp:
        raise ValueError(f"{world} ranks without FSDP would train unsynchronised replicas: leave fsdp on")
    if not fsdp and compute_dtype in (torch.float16, torch.bfloat16):
        raise ValueError(f"fsdp=False trains in the parameters' dtype ({compute_dtype}): keep FSDP (fp32 master "
                         "weights, also on one GPU) or use dtype float32")


def check_train_config(cfg: TrainConfig) -> None:
    """Refuse sizes and intervals the loop cannot run with, before a model is built (a max_seq_len of 0 never
    shortened a piece of a document: the packing loop did not end; a log_every of 0 divided by zero)."""
    at_least = {1: ("tokens_per_micro", "max_seq_len", "grad_accum", "log_every", "eval_micro_batches", "loss_chunk"),
                0: ("steps", "save_every", "export_every", "eval_every", "warmup_steps")}
    for low, names in at_least.items():
        for name in names:
            v = getattr(cfg, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or v < low:
                raise ValueError(f"TrainConfig.{name}={v!r}: an integer >= {low} is needed")
    if cfg.bptt_last_k is not None and cfg.bptt_last_k < 1:
        raise ValueError(f"TrainConfig.bptt_last_k={cfg.bptt_last_k}: >= 1 (None: full backprop)")
    if isinstance(cfg.lora_rank, bool) or not isinstance(cfg.lora_rank, Integral) or cfg.lora_rank < 0:
        raise ValueError(f"TrainConfig.lora_rank={cfg.lora_rank!r}: an integer >= 0 is needed (0: no LoRA)")
    if cfg.recompute not in RECOMPUTE_MODES:
        raise ValueError(f"TrainConfig.recompute={cfg.recompute!r}: {' | '.join(RECOMPUTE_MODES)}")
    b = cfg.recompute_budget
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not 0.0 < b <= 1.0:
        raise ValueError(f"TrainConfig.recompute_budget={b!r}: a fraction of the GPU's memory in (0, 1]")
    if cfg.packing not in ("auto", "stream", "docs"):
        raise ValueError(f"TrainConfig.packing={cfg.packing!r}: auto | stream | docs")
    if cfg.lora_export not in ("merged", "adapter", "both"):
        raise ValueError(f"TrainConfig.lora_export={cfg.lora_export!r}: merged | adapter | both")
    if cfg.lora_rank:
        lora_config(cfg)  # (rank, alpha, dropout and targets checked)
    elif cfg.lora_train_also:
        raise ValueError("TrainConfig.lora_train_also is for LoRA runs (lora_rank > 0)")


def lora_config(cfg: TrainConfig) -> LoraConfig | None:
    if not cfg.lora_rank:
        return None
    return LoraConfig(rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout,
                      targets=tuple(cfg.lora_targets), rslora=cfg.lora_rslora, seed=cfg.seed, variant=cfg.lora_variant)


def val_labels(paths: list[str]) -> list[str]:
    """The name of each held-out file in the logged metrics (``val_<name>_d<depth>``): its file name without the
    extension, with its directory's name in front when another file has the same name (two ``val.bin`` would
    log under one key, the second overwriting the first). The same file twice is refused."""
    real = [os.path.realpath(p) for p in paths]
    twice = sorted({p for p in real if real.count(p) > 1})
    if twice:
        raise ValueError(f"held-out file {twice[0]} is given twice")
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    names = [f"{os.path.basename(os.path.dirname(os.path.abspath(p)))}_{st}" if stems.count(st) > 1 else st
             for p, st in zip(paths, stems)]
    if len(set(names)) < len(names):
        raise ValueError(f"held-out files {list(paths)} need names that tell them apart (file or directory names)")
    return names


# what save_checkpoint writes into a checkpoint directory (torch.distributed.checkpoint's files, the trainer state)
_CKPT_FILE = re.compile(r"\.metadata|__\d+_\d+\.distcp|trainer_state\.json")


def _remove_checkpoint_leftover(path: str) -> None:
    """Delete an incomplete checkpoint directory of this run (``ckpt-N.tmp`` of an interrupted save, a ``ckpt-N``
    without its state file), only if it holds nothing but checkpoint files: anything else there is not the
    trainer's to delete."""
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or not os.path.isdir(path) or any(not _CKPT_FILE.fullmatch(n) for n in os.listdir(path)):
        raise ValueError(f"{path} is in the way of a checkpoint and holds files the trainer did not write: move it")
    shutil.rmtree(path)


def rank0_outcome(err: BaseException | None, world: int, device, what: str) -> None:
    """Make every rank learn whether rank 0's part of a collective operation (the files it alone writes) worked:
    raises ``err`` on rank 0 and an error on the others when it failed (they used to wait at the next barrier
    until a timeout). Collective when ``world`` > 1; called on every rank."""
    ok = err is None
    if world > 1:
        flag = torch.tensor([1.0 if ok else 0.0], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ok = bool(flag.item())
    if err is not None:
        raise err
    if not ok:
        raise RuntimeError(f"{what} failed on rank 0 (see its error)")


def _layer_costs(layers: list[nn.Module]) -> tuple[dict, dict, dict]:
    """Per layer: the parameters a token's matmuls use (>= 2-D; a sparse-MoE layer's experts by the share a token
    uses, ``active_fraction`` = top-k / experts), the trainable ones among them, and the attention width (heads x
    head_dim)."""
    def count(layer, trainable_only):
        return sum(p.numel() * getattr(m, "active_fraction", 1.0) for m in layer.modules()
                   for p in m.parameters(recurse=False) if p.dim() >= 2 and (p.requires_grad or not trainable_only))

    params = {i: count(layer, False) for i, layer in enumerate(layers)}
    trainable = {i: count(layer, True) for i, layer in enumerate(layers)}
    width = {i: sum(m.num_heads * m.head_dim for m in layer.modules() if type(m).__name__ == "LoopAttention")
             for i, layer in enumerate(layers)}
    return params, width, trainable


class LocalAdamW(torch.optim.AdamW):
    """AdamW whose update gets FSDP's sharded parameters, gradients and states as their local tensors: the same fused
    kernel on the same storage (the states stay DTensors in ``state``, as checkpoints save them), without DTensor's
    host-side dispatch of the one op over every parameter. On a Dory1.0-4B LoRA step (one B200, some 400 adapter
    tensors) that dispatch took 5.9 ms of the 8.2 ms step of AdamW, the GPU idle meanwhile."""

    def _init_group(self, group, *lists):
        out = super()._init_group(group, *lists)
        from torch.distributed.tensor import DTensor

        for tensors in lists:
            tensors[:] = [t.to_local() if isinstance(t, DTensor) else t for t in tensors]
        return out


def check_fresh_out_dir(out_dir: str) -> None:
    """Without resuming, ``out_dir`` must not hold an earlier run: its checkpoints would be taken for this
    run's (a step it reaches is not saved again, and pruning to ``keep_last`` counts them, deleting this
    run's newest), its exports replaced and its log continued."""
    if not os.path.isdir(out_dir):
        return
    found = sorted(n for n in os.listdir(out_dir)
                   if re.fullmatch(r"ckpt-\d{7}(\.tmp)?|hf|hf-step\d+", n) or n == "train_log.jsonl")
    if found:
        listed = ", ".join(found[:4]) + (", ..." if len(found) > 4 else "")
        raise ValueError(f"{out_dir} holds an earlier run ({listed}): without resuming, train into a new directory "
                         "(or resume from it)")


def check_teacher_vocab(student_dir: str, teacher_dir: str) -> None:
    """A teacher other than the student's own checkpoint reads the student's token ids, and the KL compares their
    logits column by column: both must use one vocabulary. Refused when the logit widths differ, when their
    tokenizer files differ (the same contents elsewhere pass), or when there is nothing to compare."""
    sv, tv = load_hf_config(student_dir).get("vocab_size"), load_hf_config(teacher_dir).get("vocab_size")
    if sv != tv:
        raise ValueError(f"teacher {teacher_dir}: vocab_size {tv}, the model's is {sv}")
    why = tokenizer_mismatch(tokenizer_fingerprint(student_dir), tokenizer_fingerprint(teacher_dir))
    if why:
        raise ValueError(f"teacher {teacher_dir} may not share the model's token ids ({why}): distillation needs one "
                         "vocabulary (same tokenizer files in both checkpoints)")


class LoopTrainer:
    def __init__(self, config: TrainConfig):
        self.cfg = cfg = config
        self._store_dir = None
        self._owns_group = False
        self._in_step = False
        self._units = self._trainable_at = self._gates = None  # (_fsdp_units, _trainable, gate_stats)
        self._next_batch = None  # (micro-batch index, TrainBatch) made ahead by train_step
        # (everything that can be refused without the model, before it is built)
        check_train_config(cfg)
        self.loss_fn = loss_from_spec(cfg.loss) if isinstance(cfg.loss, str) else cfg.loss
        val_labels(cfg.val_data)
        if not cfg.resume:
            check_fresh_out_dir(cfg.out_dir)
        self._init_distributed()
        per_rank_compile_caches(self.rank, self.world)  # (before anything compiles)
        cuda = self.device.type == "cuda"
        self.fsdp = (cuda or self.world > 1) if cfg.fsdp is None else bool(cfg.fsdp)
        # (CPU: float32 unless another dtype is asked for; bf16 matmuls on the CPU are slow and only tests run there)
        self.compute_dtype = _DTYPES[cfg.dtype] if cuda or cfg.dtype != "bfloat16" else torch.float32
        check_parallel(self.world, self.fsdp, self.compute_dtype)
        # master weights: fp32 under FSDP (cast to the compute dtype per all-gather), else the compute dtype
        # (float32: check_parallel refuses a half compute dtype without FSDP)
        master = torch.float32 if self.fsdp else self.compute_dtype
        torch.manual_seed(cfg.seed)
        self.model_dir = resolve_model_path(cfg.model_path)
        if cfg.data:
            self._check_data_tokenizer()
        self.model, self.hf_config, self.loop_spec = build_model(
            self.model_dir, device=self.device, dtype=master, max_loops=cfg.max_loops, kv_policy=cfg.kv_policy,
            allow_untrained=cfg.allow_untrained_loop_config)
        self.model.train()
        self.lora = lora_config(cfg)
        self.lora_also: list[str] = []
        if self.lora is not None:
            n_base = sum(p.numel() for p in self.model.parameters())
            mods = apply_lora(self.model, self.lora)
            self.lora_also = freeze_base(self.model, cfg.lora_train_also)
            n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info("LoRA rank %d (scale %g) on %d projections (%s): %d trainable parameters, %.3f%% of the "
                        "base's %d", self.lora.rank, self.lora.scale, len(mods),
                        ",".join(sorted({m.rpartition(".")[2] for m in mods})), n_train, 100.0 * n_train / n_base,
                        n_base)
        self.layers = decoder_layers(self.model)
        self._freeze()
        if not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("every parameter is fixed (freeze / LoRA settings): nothing would train")
        self.depth: DepthPolicy = self._depth_policy()
        if self.depth.max_depth > self.model.runtime.max_loops:
            raise ValueError(f"depth policy reaches {self.depth.max_depth} loops, the layout has "
                             f"{self.model.runtime.max_loops} (max_loops)")
        self.untrained_depths = sorted({d for d in range(self.depth.min_depth, self.depth.max_depth + 1)
                                        if not self.loop_spec.min_loops <= d <= self.loop_spec.max_loops})
        if self.untrained_depths:
            msg = (f"the depth policy trains depths {self.untrained_depths} outside the checkpoint's trained range "
                   f"[{self.loop_spec.min_loops}, {self.loop_spec.max_loops}]; the engine serves them only with "
                   "allow_untrained_loop_config")
            if not cfg.allow_untrained_loop_config:
                raise ValueError(msg + " (set allow_untrained_loop_config to train them anyway)")
            logger.warning(msg)
        if cfg.router_aux_loss_coef and not any(hasattr(m, "router_sink") for m in self.model.modules()):
            raise ValueError("router_aux_loss_coef: the model has no sparse-MoE router")
        head_dim = next(m for m in self.model.modules() if type(m).__name__ == "LoopAttention").head_dim
        self.kernel = resolve_kernel(cfg.attention, self.device, self.compute_dtype, head_dim)
        self.attn = TrainAttention(self.kernel, cfg.deterministic)
        self._count_visits()
        if cfg.fused_ops and cuda:
            from simpleloop.train import fused

            fused.install(self.model)
        # (a recomputed visit replays its random draws when LoRA's delta dropout is on, the only random op of a
        # training forward: else backward would use other dropout masks than the forward that gave the loss)
        self.recompute = RecomputePlan(cfg.recompute, cfg.recompute_budget, memory=memory_stats(self.device),
                                       world=self.world, device=self.device,
                                       preserve_rng=bool(self.lora is not None and self.lora.dropout))
        if self.recompute.mode != "none":
            install_recompute(self.layers, self.recompute)
        self.module = _TrainModule(self.model)
        if self.fsdp:
            self._shard()
        self.optimizer = self._optimizer()
        self.teacher = self._teacher() if getattr(self.loss_fn, "needs_teacher", False) else None
        self.eos_id = self._eos_id()
        self.data = (PackedTokens(cfg.data, self.eos_id, cfg.tokens_per_micro, cfg.max_seq_len, packing=cfg.packing,
                                  seed=cfg.seed) if cfg.data else None)
        self.val = [PackedTokens(p, self.eos_id, cfg.tokens_per_micro, cfg.max_seq_len, packing=cfg.packing)
                    for p in cfg.val_data]
        if self.data is not None:
            per_step = cfg.grad_accum * self.world
            logger.info("%s: %d micro-batches of %d tokens per pass (%s packing): one epoch is %.1f steps of %d "
                        "micro-batches; %d steps are %.2f epochs", os.path.basename(cfg.data), len(self.data),
                        cfg.tokens_per_micro, self.data.packing, len(self.data) / per_step, per_step, cfg.steps,
                        cfg.steps * per_step / len(self.data))
        for v in self.val:
            if len(v) < cfg.eval_micro_batches * self.world:
                logger.warning("%s holds %d micro-batches of %d tokens: evaluations read those once each, not %d x %d "
                               "ranks", v.path, len(v), cfg.tokens_per_micro, cfg.eval_micro_batches, self.world)
        self.step = 0
        self.tokens_seen = 0
        self.peak = cfg.peak_tflops or (PEAK_TFLOPS.get(torch.cuda.get_device_capability(self.device)[0])
                                         if cuda else None)
        if cfg.resume and self.latest_checkpoint() is not None:
            self.load_checkpoint(self.latest_checkpoint())

    # ------------------------------------------------------------------ set-up
    def _init_distributed(self) -> None:
        cpu = self.cfg.device == "cpu" or not torch.cuda.is_available()
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:  # torchrun
            local = int(os.environ.get("LOCAL_RANK", 0))
            if not cpu:
                torch.cuda.set_device(local)
            self.device = torch.device("cpu") if cpu else torch.device("cuda", local)
            if not dist.is_initialized():
                dist.init_process_group("gloo" if cpu else "nccl", device_id=None if cpu else self.device)
                self._owns_group = True
        else:
            self.device = torch.device("cpu") if cpu else torch.device("cuda", torch.cuda.current_device())
            want_fsdp = self.cfg.fsdp if self.cfg.fsdp is not None else not cpu
            if want_fsdp and not dist.is_initialized():  # a one-rank group for FSDP2
                import tempfile

                self._store_dir = tempfile.TemporaryDirectory(prefix="simpleloop-train-")
                store = dist.FileStore(os.path.join(self._store_dir.name, "store"), 1)
                dist.init_process_group("gloo" if cpu else "nccl", store=store, rank=0, world_size=1,
                                        device_id=None if cpu else self.device)
                self._owns_group = True
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1

    def _freeze(self) -> None:
        pats = [re.compile(p) for p in self.cfg.freeze]
        for name, p in self.model.named_parameters():
            if any(r.search(name) for r in pats):
                p.requires_grad_(False)

    def _depth_policy(self) -> DepthPolicy:
        if self.cfg.twin:
            return DepthSampler.fixed(1)
        d = self.cfg.depth
        if isinstance(d, DepthPolicy):
            pol = d
        elif d in (None, "default"):
            pol = DepthSampler.fixed(self.loop_spec.default_loops)
        else:
            pol = DepthSampler.parse(str(d), self.cfg.seed)
        if self.cfg.depth_override:  # (on a policy object too)
            k, f = self.cfg.depth_override
            pol = DepthSampler.rank_override(pol, int(k), float(f))
        return pol

    def _count_visits(self) -> None:
        """Count the layer visits of training forwards for the FLOP / MFU accounting (``_micro_batch_flops``):
        visits under autograd and visits without it (the loops before a ``bptt_last_k`` truncation) apart, and the
        teacher's (``_teacher``). Only forwards of ``forward_backward`` count (not evaluations); recomputation in
        backward calls the layers' forward directly and is not counted."""
        self._counting = False
        self._visits_grad, self._visits_nograd = defaultdict(int), defaultdict(int)
        self._teacher_visits = defaultdict(int)
        self._step_flops = 0.0
        self._param_count, self._attn_width, self._trainable_count = _layer_costs(self.layers)
        # (the LM head's backward computes its weight's gradient only when it trains: 4 x instead of 6 x)\n
        head = [p for n, p in self.model.named_parameters() if "lm_head" in n or "embed_tokens" in n]
        self._head_mult = 6.0 if any(p.requires_grad for p in head) else 4.0
        for i, layer in enumerate(self.layers):
            def hook(mod, args, _i=i):
                if self._counting:
                    (self._visits_grad if torch.is_grad_enabled() else self._visits_nograd)[_i] += 1

            layer.register_forward_pre_hook(hook)

    def _shard(self) -> None:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        mesh = init_device_mesh(self.device.type, (self.world,))
        mp = MixedPrecisionPolicy(param_dtype=self.compute_dtype, reduce_dtype=torch.float32)
        ignored = self._fixed_outside_fsdp() if self.lora is not None else set()
        # LoRA: one unit, the root. What FSDP holds then is the deltas (a fraction of a percent of the model), which
        # stay unsharded for the whole step as every unit does: units per layer only added FSDP's hooks to every
        # layer visit (B200, Ouro-1.4B: the CPU time of a forward the GPU waited on)
        for layer in self.layers if self.lora is None else ():
            fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=False)
        fully_shard(self.module, mesh=mesh, mp_policy=mp, reshard_after_forward=False, ignored_params=ignored or None)
        # a rank whose micro-batches stayed shallower than another's (a depth override) has no gradient for a
        # deeper pass's parameters (the retrofit's gates in a layer unit, IQuest's gate projections in the
        # root): every unit reduces zeros for them, or the ranks' reduce-scatters differ (and hang).
        # optimizer_step drops the gradients no rank had (see the module docstring).
        self.module.set_reduce_scatter_unused_params(True)
        self.module.set_manual_backward_finalization(True)

    def _fixed_outside_fsdp(self) -> set:
        """LoRA under FSDP: the fixed parameters (the base) left out of FSDP (``ignored_params``: neither sharded nor
        all-gathered, the same on every rank) and held in the compute dtype, where that loses nothing. FSDP would
        cast them to the compute dtype for every forward anyway, and with the whole step unsharded every rank holds
        that copy throughout; a bf16 checkpoint's values are bf16 numbers, so the merged export reads the same values
        too. Saves their fp32 master (Ouro-1.4B: 5.7 GB of a 25 GB step) and its cast and all-gather per step. A
        fixed parameter whose values the compute dtype does not hold exactly (an fp32 checkpoint's) stays FSDP's,
        as fp32 master weights."""
        out = set()
        with torch.no_grad():
            for p in self.module.parameters():  # (shared parameters once)
                if p.requires_grad:
                    continue
                if p.dtype != self.compute_dtype:
                    low = p.to(self.compute_dtype)
                    if not torch.equal(low.to(p.dtype), p):
                        continue
                    p.data = low
                out.add(p)
        return out

    def _optimizer(self) -> torch.optim.Optimizer:
        cfg = self.cfg
        mults = [(re.compile(k), float(v)) for k, v in cfg.lr_mults.items()]
        nodecay = [re.compile(p) for p in cfg.no_decay]
        groups: dict[tuple, list] = defaultdict(list)
        self._group_names: dict[tuple, list[str]] = defaultdict(list)
        for name, p in self.module.model.named_parameters():
            if not p.requires_grad:
                continue
            mult = next((m for r, m in mults if r.search(name)), 1.0)
            decay = p.dim() >= 2 and not any(r.search(name) for r in nodecay)
            groups[(mult, decay)].append(p)
            self._group_names[(mult, decay)].append(name)
        param_groups = [{"params": ps, "lr_mult": m, "weight_decay": cfg.weight_decay if d else 0.0}
                        for (m, d), ps in sorted(groups.items())]
        # (fused AdamW on CUDA, FSDP's sharded parameters included: one kernel per parameter group and dtype; the
        # foreach version took 16 ms of a 0.6 s Ouro-1.4B step on B200, and its host side longer)
        fused = self.device.type == "cuda"
        cls = LocalAdamW if self.fsdp else torch.optim.AdamW
        return cls(param_groups, lr=cfg.lr, betas=cfg.betas, eps=cfg.adam_eps, fused=fused or None)

    def _teacher(self):
        path = self.cfg.teacher
        if not path:
            raise ValueError("the loss needs a teacher: TrainConfig.teacher (a checkpoint, or 'base')")
        path = self.model_dir if path == "base" else resolve_model_path(path)
        if os.path.realpath(path) != os.path.realpath(self.model_dir):
            check_teacher_vocab(self.model_dir, path)
        teacher, t_config, spec = build_model(path, device=self.device, dtype=self.compute_dtype,
                                              max_loops=self.cfg.teacher_depth)
        teacher.eval().requires_grad_(False)
        self.teacher_depth = self.cfg.teacher_depth or spec.default_loops
        self.teacher_path = path
        layers = decoder_layers(teacher)
        self._teacher_param_count, self._teacher_attn_width, _ = _layer_costs(layers)
        self._teacher_head = t_config.get("vocab_size", 0) * t_config.get("hidden_size", 0)
        for i, layer in enumerate(layers):
            def hook(mod, args, _i=i):
                if self._counting:
                    self._teacher_visits[_i] += 1

            layer.register_forward_pre_hook(hook)
        return teacher

    def _check_data_tokenizer(self) -> None:
        """The training data's token ids must be the model's: refuse data a ``prepare`` tokenized with another
        tokenizer than the checkpoint's (its manifest records the tokenizer's fingerprint; a file of an older
        prepare, or a checkpoint without tokenizer files, cannot be checked)."""
        made = read_manifest(self.cfg.data).get("tokenizer_fingerprint")
        here = tokenizer_fingerprint(self.model_dir)
        if made and here and set(made) & set(here):
            why = tokenizer_mismatch(made, here)
            if why:
                raise ValueError(f"{self.cfg.data} was tokenized with another tokenizer than {self.cfg.model_path}'s "
                                 f"({why}): prepare the data with the checkpoint's tokenizer")

    def _eos_id(self) -> int:
        if self.cfg.eos_id is not None:
            return int(self.cfg.eos_id)
        man = read_manifest(self.cfg.data) if self.cfg.data else {}
        if "eos_id" in man:
            return int(man["eos_id"])
        eos = self.hf_config.get("eos_token_id")
        return int(eos[0] if isinstance(eos, list) else eos if eos is not None else 0)

    # ---------------------------------------------------------------- one step
    def make_batch(self, mb) -> TrainBatch:
        # (cu_seqlens copied like the others: TrainBatch's own torch.tensor(..., device=) synchronises the device)
        dev = self.device
        labels = torch.as_tensor(mb.labels)
        lens = list(mb.seq_lens)
        return TrainBatch(
            input_ids=torch.as_tensor(mb.input_ids).to(dev, non_blocking=True),
            positions=torch.as_tensor(mb.positions).to(dev, non_blocking=True),
            labels=labels.to(dev, non_blocking=True),
            seq_lens=lens,
            cu_seqlens=torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32).to(dev, non_blocking=True),
            cache_layout=self.model.cache_layout,
            attn_backend=self.attn,
            keep_kv=needs_kv_reads(self.model.cache_layout),
            num_pad=int(getattr(mb, "num_pad", 0)),
            label_rows=(labels != -100).nonzero().squeeze(1).to(dev, non_blocking=True),  # (on the host: no sync)
        )

    @torch.no_grad()
    def teacher_forward(self, batch: TrainBatch) -> TeacherOutput | None:
        if self.teacher is None:
            return None
        tb = batch.replace(state=BatchState(), cache_layout=self.teacher.cache_layout,
                           keep_kv=needs_kv_reads(self.teacher.cache_layout))
        states = LoopRunner().run_train(self.teacher, tb, self.teacher_depth, keep_states=False)
        return TeacherOutput(self.teacher.coda(states[-1], tb), self.teacher.compute_logits)

    def forward_backward(self, batch: TrainBatch, num_loops: int, scale: float = 1.0) -> dict:
        """One micro-batch: forward at ``num_loops`` loops, the loss, and its backward (times ``scale``).
        Gradients accumulate until ``optimizer_step()``, which reduces them (FSDP) and steps."""
        if not self._in_step:  # (the first micro-batch of a step: FSDP's sync deferred to optimizer_step)
            self._set_sync(False)
            self._in_step = True
            self._step_flops = 0.0
        for counts in (self._visits_grad, self._visits_nograd, self._teacher_visits):
            counts.clear()
        self._counting = True
        self.recompute.start_forward(batch.num_tokens, num_loops)
        try:
            teacher = self.teacher_forward(batch)
            loss, metrics = self.module(batch, num_loops, self.cfg.bptt_last_k, self.loss_fn, self.step, teacher,
                                        self.cfg.loss_chunk, self.cfg.router_aux_loss_coef)
        finally:
            self._counting = False
        self._step_flops += self._micro_batch_flops(batch, getattr(self.module, "exits_used", 1), teacher is not None)
        (loss * scale).backward()
        metrics = dict(metrics)
        metrics["loss"] = loss.detach()
        return metrics

    def _set_sync(self, on: bool) -> None:
        if self.fsdp:
            for unit in self._fsdp_units():
                unit.set_requires_gradient_sync(on, recurse=False)
                unit.set_reshard_after_backward(on, recurse=False)

    def _fsdp_units(self) -> list:
        """The FSDP modules (the root, and without LoRA every decoder layer), found once: FSDP's recursive setters walk
        every module of the model on each call, twice per step at the start of a step, where the GPU waits."""
        if self._units is None:
            from torch.distributed.fsdp import FSDPModule

            self._units = [m for m in self.module.modules() if isinstance(m, FSDPModule)]
        return self._units

    def _ahead_units(self) -> list:
        """The units ``train_step`` all-gathers for the next step: the root and the first decoder layer's unit, the
        ones its forward opens with (with LoRA the root alone, the only unit). The later layers are gathered by their
        own pre-forwards, one ahead of the GPU, as before: gathering every unit between steps would hold the whole
        model in the compute dtype on every rank outside the step."""
        units = self._fsdp_units()
        ids = {id(u) for u in units}
        first = next((layer for layer in self.layers if id(layer) in ids), None)
        return [self.module] + ([first] if first is not None else [])

    def _trainable(self) -> list[tuple[str, nn.Module, str]]:
        """(name, module, attribute) of every trainable parameter, found once. FSDP swaps a unit's registered
        parameters between their sharded and unsharded tensors, so callers read ``module._parameters[attribute]``
        when they need the current one."""
        if self._trainable_at is None:
            mods = dict(self.module.model.named_modules())
            out = []
            for name, p in self.module.model.named_parameters():
                if p.requires_grad:
                    path, _, attr = name.rpartition(".")
                    out.append((name, mods[path], attr))
            self._trainable_at = out
        return self._trainable_at

    def optimizer_step(self) -> tuple[float, float]:
        """End the step: FSDP's gradient reduction (one reduce-scatter per unit), the gradients no rank had
        dropped (so AdamW skips those parameters, as without FSDP), clipping, this step's learning rate and
        AdamW. Advances ``step``; returns (gradient norm, learning rate).

        A non-finite gradient (norm inf or nan) is refused: the gradients are dropped and ``FloatingPointError``
        is raised with parameters, optimizer state and ``step`` those of the last good step (and nothing is saved by
        ``train``): AdamW does not run, or with fused AdamW (CUDA) skips the step on the GPU. The norm is the global
        one, so every rank raises."""
        norm, lr, queued = self._queue_optimizer_step()
        return self._finish_optimizer_step(float(norm), lr, queued)

    def _queue_optimizer_step(self) -> tuple[torch.Tensor | float, float, bool]:
        """``optimizer_step`` up to the point where it needs the gradient norm on the host: FSDP's reduction, the
        unused gradients dropped, clipping, the learning rate, and with fused AdamW (CUDA) AdamW itself, which skips
        a non-finite step on the GPU (``found_inf``: no parameter or state moves, its step counts are put back).
        Waiting for the norm before queueing AdamW left the GPU idle while the host launched it (B200, Ouro-1.4B LoRA:
        ~4.6 ms a step). Returns (norm, learning rate, whether AdamW is queued)."""
        self.recompute.before_optimizer()
        unused = self._unused_everywhere() if self.fsdp else set()
        self._set_sync(True)
        if self.fsdp:
            self.module.finalize_backward()
        if unused:
            for name, mod, attr in self._trainable():
                if name in unused:
                    mod._parameters[attr].grad = None
        self._in_step = False
        norm = self._clip()
        lr = lr_at(self.cfg, self.step)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g["lr_mult"]
        queued = bool(self.optimizer.defaults.get("fused")) and isinstance(norm, torch.Tensor)
        if queued:
            self.optimizer.found_inf = torch.isfinite(norm).logical_not().float()
            try:
                self.optimizer.step()
            finally:
                del self.optimizer.found_inf
            self.optimizer.zero_grad(set_to_none=True)
        return norm, lr, queued

    def _finish_optimizer_step(self, gnorm: float, lr: float, queued: bool) -> tuple[float, float]:
        if not math.isfinite(gnorm):
            # (stopping, not skipping: with bf16 compute and fp32 master weights there is no loss scale that a skip
            # would lower, so a non-finite gradient is a diverging run or broken data, which skipped steps would hide)
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError(f"step {self.step + 1}: the gradient norm is {gnorm}; the step is refused "
                                     "(parameters, optimizer state and step count are the previous step's). Resume "
                                     "from the last checkpoint, e.g. with a lower learning rate or other data")
        if not queued:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        self.recompute.after_step(self.depth.max_depth)  # (auto decides after its first step)
        return gnorm, lr

    def _unused_everywhere(self) -> set[str]:
        """Trainable parameters no rank has a gradient for in this step. Called before FSDP's reduction,
        while the units are unsharded and their parameters hold the accumulated local gradients."""
        names = [name for name, _, _ in self._trainable()]
        flags = [mod._parameters[attr].grad is not None for _, mod, attr in self._trainable()]
        if self.world == 1:  # (no round trip through the GPU: waiting for it here left it idle during FSDP's
            return {n for n, u in zip(names, flags) if not u}  # finalization, which the host then ran alone)
        used = torch.tensor(flags, dtype=torch.float32, device=self.device)
        dist.all_reduce(used, op=dist.ReduceOp.MAX)
        return {n for n, u in zip(names, used.tolist()) if not u}

    def train_step(self) -> dict:
        cfg = self.cfg
        t0 = time.perf_counter()
        sums: dict[str, torch.Tensor] = {}
        counts: dict[str, int] = {}
        depths = []
        for a in range(cfg.grad_accum):
            depth = self.depth.sample(self.step, a, self.rank, self.world, cfg.grad_accum)
            batch = self._batch((self.step * cfg.grad_accum + a) * self.world + self.rank)
            m = self.forward_backward(batch, depth, 1.0 / cfg.grad_accum)
            m["_real_tokens"] = torch.tensor(float(batch.input_ids.shape[0] - batch.num_pad))
            depths.append(depth)
            for k, v in m.items():
                sums[k] = sums.get(k, 0.0) + v.float()
                counts[k] = counts.get(k, 0) + 1
        flops = self._step_flops  # (this rank's micro-batches: _micro_batch_flops)
        norm, lr, queued = self._queue_optimizer_step()
        # what the next step starts with, made while the GPU still runs this one (it waited for the host there): the
        # parameters of the units its forward opens with all-gathered (FSDP's pre-forward of the root: ~7.6 ms of host
        # time per Ouro-1.4B LoRA step, one copy and cast per delta, which the GPU waited for), and its first
        # micro-batch (the host's part; its copies from pageable memory wait for the GPU's queue, so they come last)
        if self.recompute.keep is not None:  # (not while auto measures its first step's memory)
            if self.fsdp and queued:  # (after AdamW: without fused AdamW it runs once the norm is checked)
                for unit in self._ahead_units():
                    unit.unshard()
            index = ((self.step + 1) * cfg.grad_accum) * self.world + self.rank
            self._next_batch = (index, self.make_batch(self.data.micro_batch(index)))
        sums["_flops"], counts["_flops"] = torch.tensor(flops, dtype=torch.float64), 1
        sums["_depth_mean"], counts["_depth_mean"] = torch.tensor(sum(depths) / len(depths)), 1
        metrics, gnorm = self._reduce(sums, counts, extra=norm)  # (one wait for the GPU: the metrics and the norm)
        gnorm, lr = self._finish_optimizer_step(gnorm, lr, queued)
        flops = metrics.pop("_flops") * self.world
        real = metrics.pop("_real_tokens")  # (per micro-batch, padding excluded: docs packing pads every window)
        metrics["depth_mean_all_ranks"] = metrics.pop("_depth_mean")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        tokens = int(round(real * cfg.grad_accum * self.world))
        self.tokens_seen += tokens
        out = {"step": self.step, "lr": lr, "grad_norm": gnorm, "depths": depths, "tokens": self.tokens_seen,
               "step_s": dt, "tok_s_gpu": tokens / dt / self.world, "recomputed_visits": self.recompute.last_recomputed,
               **metrics}
        if self.peak:
            out["mfu"] = flops / dt / self.world / (self.peak * 1e12)
        if self.device.type == "cuda":
            out["mem_gb"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        self.depth.observe(self.step, out)
        return out

    def gate_stats(self) -> dict:
        """Residual-write gates (``loop_gate_*`` [passes - 1, hidden]): mean |g| and max |g| per (branch,
        pass) over the looped layers (the retrofit's monitoring; a gate stuck at 0 or running away shows
        here); likewise the per-token gates' weights and biases (``tgate_*``), the restart topology's message
        gates (``msg_*``: forget / gain weights per target) and the window gates (``wgate_*``). Their activations
        are step metrics (``token_gate_*``, ``msg_*``, ``window_gate_*``: ``models/retrofit_loop.py``).
        Collective under FSDP (the rows are sharded)."""
        acc: dict[str, list] = defaultdict(list)
        if self._gates is None:  # (found once: a walk over every parameter cost the host a few ms per log step)
            # the optimizer's parameters (under FSDP the sharded fp32 masters: after a step the units' registered
            # parameters are the next step's gathered copies in the compute dtype), else the module's
            masters = {n: p for (_, names), g in zip(sorted(self._group_names.items()), self.optimizer.param_groups)
                       for n, p in zip(names, g["params"])}
            mods = dict(self.module.model.named_modules())
            self._gates = [(name, masters.get(name), mods[name.rpartition(".")[0]], name.rpartition(".")[2],
                            _gate_stat_key(name))
                           for name, _ in self.module.model.named_parameters() if _gate_stat_key(name) is not None]
        for name, master, mod, attr, key in self._gates:
            t = (master if master is not None else mod._parameters[attr]).detach()
            t = t.full_tensor() if hasattr(t, "full_tensor") else t
            if key.startswith("msg_"):
                acc[key].append(t.float().flatten())
                continue
            for row in range(t.shape[0]):
                acc[f"{key}_p{row + 2}"].append(t[row].float().flatten())
        out = {}
        for k, rows in acc.items():
            x = torch.stack(rows).abs()
            out[k + "_absmean"] = float(x.mean())
            out[k + "_absmax"] = float(x.max())
        return out

    def _clip(self) -> torch.Tensor | float:
        """Clip the gradients to ``grad_clip``; returns their global norm (a 0-d tensor on the device: not waited for)."""
        params = [p for p in (mod._parameters[attr] for _, mod, attr in self._trainable()) if p.grad is not None]
        if not params:
            return 0.0
        norm = torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip if self.cfg.grad_clip > 0 else float("inf"))
        if hasattr(norm, "full_tensor"):
            norm = norm.full_tensor()
        return norm

    def _batch(self, index: int) -> TrainBatch:
        """Micro-batch ``index`` of the training data on the device (the one the last step made ahead, if it is)."""
        ahead, self._next_batch = self._next_batch, None
        if ahead is not None and ahead[0] == index:
            return ahead[1]
        return self.make_batch(self.data.micro_batch(index))

    def _reduce(self, sums: dict, counts: dict, extra=None):
        """Each metric's mean over the micro-batches (and ranks) that produced it. Ranks may produce
        different metrics in a step (a rank held at depth 1 has no intermediate exit): the key set is
        agreed first, so the all-reduce has the same shape everywhere. ``extra``: a 0-d tensor (or number) read in
        the same transfer, not reduced; returns (metrics, its value) then."""
        keys = sorted(sums)
        if self.world > 1:
            every: list = [None] * self.world
            dist.all_gather_object(every, keys)
            keys = sorted(set().union(*every))
        if not keys:
            return {} if extra is None else ({}, float(extra))
        # one copy to the device and one back (not one round trip per metric): host-side sums and the counts in one
        # vector, the device's metrics put into it there
        n = len(keys)
        host = torch.zeros(2 * n, dtype=torch.float64)
        at, dev = [], []
        for i, k in enumerate(keys):
            v = sums.get(k, 0.0)
            if isinstance(v, torch.Tensor) and v.device.type != "cpu":
                at.append(i)
                dev.append(v.detach().reshape(()).double())
            else:
                host[i] = float(v)
            host[n + i] = float(counts.get(k, 0))
        vec = host.to(self.device)
        if dev:
            vec[torch.tensor(at, device=self.device)] = torch.stack(dev)
        if self.world > 1:
            dist.all_reduce(vec)
        if isinstance(extra, torch.Tensor):
            vec = torch.cat([vec, extra.detach().reshape(1).to(vec)])
        vec = vec.tolist()
        out = {k: vec[i] / max(vec[n + i], 1.0) for i, k in enumerate(keys)}
        if extra is None:
            return out
        return out, (vec[2 * n] if isinstance(extra, torch.Tensor) else float(extra))

    def _micro_batch_flops(self, batch: TrainBatch, exits: int, teacher: bool) -> float:
        """Model FLOPs of one micro-batch (the MFU's numerator; recomputation in backward is not counted), from the
        layer visits its forward made (``_count_visits``), with t its tokens and S the sum of its sequences'
        squared lengths:

        * a layer visit under autograd: 6 x params x t (forward 2, backward 4: the inputs' and the weights' gradients;
          a fixed parameter's weight gradient is not computed: 4 x for it) + 6 x width x S (causal attention,
          width = heads x head_dim: QK^T and PV over the half of the L x L scores, 2 x L^2 x width forward and
          twice that backward; a sliding window does less than this);
        * a visit without autograd (the loops before a ``bptt_last_k`` truncation): forward only, 2 x params x t +
          2 x width x S;
        * the LM head: 6 x vocab x hidden x (labelled tokens) per exit the loss read (4 x when it is fixed): the losses
          run it on the labelled rows only (``TrainBatch.label_rows``);

        Padding (``TrainBatch.num_pad``: the tail of a micro-batch packed by documents) is not counted.
        * the teacher: its visits forward only (2 x params x t + 2 x width x S each) and one LM head (2 x, on the
          labelled rows)."""
        pad = int(getattr(batch, "num_pad", 0))
        t = int(batch.input_ids.shape[0]) - pad
        labelled = int(batch.label_rows.shape[0]) if batch.label_rows is not None else t
        lens = list(batch.seq_lens[:-1]) if pad else list(batch.seq_lens)
        sq = float(sum(n * n for n in lens))

        def visits(counts, params, width, mult):
            return sum(mult * (params[i] * t + width[i] * sq) * n for i, n in counts.items())

        total = sum((4.0 * self._param_count[i] + 2.0 * self._trainable_count[i]) * t * n + 6.0 * self._attn_width[i] * sq * n
                    for i, n in self._visits_grad.items())
        total += visits(self._visits_nograd, self._param_count, self._attn_width, 2.0)
        head = self.hf_config.get("vocab_size", 0) * self.hf_config.get("hidden_size", 0)
        total += self._head_mult * head * labelled * exits
        if teacher:
            total += visits(self._teacher_visits, self._teacher_param_count, self._teacher_attn_width, 2.0)
            total += 2.0 * self._teacher_head * labelled
        return total

    # --------------------------------------------------------------- the loop
    def train(self) -> None:
        cfg = self.cfg
        os.makedirs(cfg.out_dir, exist_ok=True)
        log = open(os.path.join(cfg.out_dir, "train_log.jsonl"), "a") if self.rank == 0 else None
        if self.rank == 0:
            self._write_config()
        frozen = False
        try:
            if self.step == 0 and self.val:  # the starting point, at every evaluated depth
                m0 = {"step": 0, "tokens": 0, **self.evaluate(), **self.gate_stats()}
                if log:
                    log.write(json.dumps(m0) + "\n")
                    log.flush()
            end = min(cfg.steps, cfg.stop_after or cfg.steps)
            while self.step < end:
                m = self.train_step()
                if not frozen:
                    # what is alive after the first step (the model, compiled kernels, the optimizer) stays: out of the
                    # cyclic collector's sight until the run ends. Each full collection walked all of it (Ouro-1.4B:
                    # 0.17-0.2 s every ~12 steps when every visit is recomputed: checkpoints make many objects)
                    gc.collect()
                    gc.freeze()
                    frozen = True
                log_step = self.step % cfg.log_every == 0 or self.step == cfg.steps
                if log_step:
                    m.update(self.gate_stats())
                evaluated = bool(cfg.eval_every and self.step % cfg.eval_every == 0)
                if evaluated:
                    m.update(self.evaluate())
                if log and (log_step or evaluated):  # (an evaluation is logged at its step, a log step or not)
                    log.write(json.dumps(m) + "\n")
                    log.flush()
                    logger.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
                if cfg.save_every and self.step % cfg.save_every == 0 and self.step < end:
                    self.save_checkpoint()
                if cfg.export_every and self.step % cfg.export_every == 0 and self.step < end:
                    hf, adapter = self._export_dirs(f"-step{self.step}")
                    self.export_hf(hf, adapter_dir=adapter)
            self.save_checkpoint()
            hf, adapter = self._export_dirs()
            self.export_hf(hf, adapter_dir=adapter)
            if cfg.eval_depths or self.val:
                m = self.evaluate()
                if log:
                    log.write(json.dumps({"step": self.step, "final_eval": True, **m}) + "\n")
        finally:
            if frozen:
                gc.unfreeze()
            if log:
                log.close()

    @torch.no_grad()
    def evaluate(self, depths: list[int] | None = None) -> dict:
        """Mean next-token loss (per labelled token) of the held-out files at each depth (final exit), over
        ``eval_micro_batches`` distinct micro-batches per rank (micro-batch k x world + rank), or every
        micro-batch of a shorter file once: a short file is not read round again, which weighed its first
        micro-batches more. Logged as ``val_<name>_d<depth>`` (``val_labels``)."""
        from simpleloop.train.losses import FinalCE

        depths = depths or self.cfg.eval_depths or list(range(self.depth.min_depth, self.depth.max_depth + 1))
        out = {}
        for name, val in zip(val_labels([v.path for v in self.val]), self.val):
            limit = min(self.cfg.eval_micro_batches * self.world, len(val))
            for d in depths:
                tot = torch.zeros(2, device=self.device)
                for k in range(-(-limit // self.world)):  # (every rank runs as many forwards: FSDP's collectives)
                    i = k * self.world + self.rank
                    batch = self.make_batch(val.micro_batch(i % len(val)))
                    loss, _ = self.module(batch, d, None, FinalCE(), self.step, None, self.cfg.loss_chunk)
                    if i < limit:  # (past the file's end: a forward that counts for nothing)
                        n = (batch.labels != -100).sum()
                        tot += torch.stack([loss.float() * n, n.float()])
                if self.world > 1:
                    dist.all_reduce(tot)
                if not tot[1] > 0:
                    raise ValueError(f"{val.path}: its evaluated micro-batches hold no labelled token")
                out[f"val_{name}_d{d}"] = float(tot[0] / tot[1])
        return out

    # --------------------------------------------------------- checkpoints
    def _ckpt_dir(self, step: int) -> str:
        return os.path.join(self.cfg.out_dir, f"ckpt-{step:07d}")

    def _checkpoints(self) -> list[str]:
        """Complete checkpoints in ``out_dir`` (oldest first): ``ckpt-NNNNNNN`` with its ``trainer_state.json``."""
        d = self.cfg.out_dir
        if not os.path.isdir(d):
            return []
        return sorted(n for n in os.listdir(d)
                      if re.fullmatch(r"ckpt-\d{7}", n) and os.path.exists(os.path.join(d, n, "trainer_state.json")))

    def latest_checkpoint(self) -> str | None:
        done = self._checkpoints()
        return os.path.join(self.cfg.out_dir, done[-1]) if done else None

    def _state(self):
        """Model and optimizer state for ``torch.distributed.checkpoint``: under LoRA the trainable parameters only
        (the fixed base is read from ``model_path`` again when a run resumes)."""
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

        opts = StateDictOptions(ignore_frozen_params=self.lora is not None)
        model_sd, optim_sd = get_state_dict(self.module, self.optimizer, options=opts)
        return {"model": model_sd, "optim": optim_sd}

    def save_checkpoint(self) -> str:
        """A resumable checkpoint (``torch.distributed.checkpoint``: sharded model and optimizer state,
        restorable on another number of ranks) and ``trainer_state.json``. Written into ``ckpt-N.tmp`` and
        renamed when complete, so a crash never leaves a checkpoint that looks complete and is not; a
        complete checkpoint of this step (a rerun of a finished job) is kept as it is. An interrupted save's
        leftover is replaced only if it holds checkpoint files alone; a failure of rank 0's part reaches
        every rank."""
        import torch.distributed.checkpoint as dcp

        path = self._ckpt_dir(self.step)
        if os.path.exists(os.path.join(path, "trainer_state.json")):
            return path
        tmp = path + ".tmp"
        err = None
        if self.rank == 0:
            try:
                _remove_checkpoint_leftover(tmp)
                os.makedirs(tmp)
            except Exception as e:
                err = e
        rank0_outcome(err, self.world, self.device, "save_checkpoint")
        dcp.save(self._state(), checkpoint_id=tmp)
        self._barrier()
        if self.rank == 0:
            try:
                with open(os.path.join(tmp, "trainer_state.json"), "w") as f:
                    json.dump(self._resume_state(), f)
                _remove_checkpoint_leftover(path)  # (an incomplete leftover of this step)
                os.replace(tmp, path)
                old = self._checkpoints()
                for n in old[: max(len(old) - max(self.cfg.keep_last, 1), 0)]:
                    shutil.rmtree(os.path.join(self.cfg.out_dir, n), ignore_errors=True)
            except Exception as e:
                err = e
        rank0_outcome(err, self.world, self.device, "save_checkpoint")
        return path

    def _resume_state(self) -> dict:
        """``trainer_state.json``: the step and what a resumed run must share with this one to read the data where
        this one would go on (the micro-batch of step s is (s x grad_accum + a) x world + rank of
        tokens_per_micro tokens each)."""
        return {"step": self.step, "tokens_seen": self.tokens_seen, "world_size": self.world,
                "depth": self.depth.describe(), "grad_accum": self.cfg.grad_accum,
                "micro_batches_per_step": self.cfg.grad_accum * self.world,
                "tokens_per_micro": self.cfg.tokens_per_micro,
                "data_tokens": len(self.data.data) if self.data is not None else None, "seed": self.cfg.seed,
                "packing": self.data.packing if self.data is not None else None,
                "lora": self.lora.to_dict() if self.lora is not None else None}

    def _check_resume(self, ts: dict, path: str) -> None:
        """Refuse to resume where the data position would move: another number of micro-batches per step
        (grad_accum x ranks; another number of ranks with the same product reads the same micro-batches), other
        micro-batch sizes, or other training data (its token count). A changed seed or depth policy applies from
        the resumed step on (logged). Checkpoints that did not record a value are not checked on it."""
        now = {"micro_batches_per_step": self.cfg.grad_accum * self.world,
               "tokens_per_micro": self.cfg.tokens_per_micro,
               "data_tokens": len(self.data.data) if self.data is not None else None,
               "packing": self.data.packing if self.data is not None else None}
        bad = [f"{k} {ts[k]} -> {v}" for k, v in now.items() if ts.get(k) is not None and v is not None and ts[k] != v]
        if bad:
            raise ValueError(f"{path}: resuming with {', '.join(bad)} would re-read training data or skip some; "
                             "resume with the run's grad_accum x ranks, tokens per micro-batch and data, or start a "
                             "new run from its weights (model_path=<out_dir>/hf)")
        lora = self.lora.to_dict() if self.lora is not None else None
        if "lora" in ts and ts["lora"] != lora:
            raise ValueError(f"{path}: the checkpoint's LoRA settings ({ts['lora']}) are not this run's ({lora}): resume "
                             "with the run's settings, or start a new run")
        for k, v in (("seed", self.cfg.seed), ("depth", json.loads(json.dumps(self.depth.describe(), default=str)))):
            if k in ts and ts[k] != v:
                logger.warning("resuming %s with %s %s (the checkpoint's: %s)", path, k, v, ts[k])

    def load_checkpoint(self, path: str) -> None:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict

        with open(os.path.join(path, "trainer_state.json")) as f:
            ts = json.load(f)
        self._check_resume(ts, path)
        state = self._state()  # (a template: DCP gives a fresh optimizer state for every parameter)
        # parameters without a gradient so far (e.g. Ouro's exit gate under a fixed-depth loss) have no
        # AdamW state in the checkpoint, and must have none after loading either
        saved = set(dcp.FileSystemReader(path).read_metadata().state_dict_metadata)
        ostate = state["optim"]["state"]
        for fqn in [f for f in ostate if f"optim.state.{f}.step" not in saved]:
            del ostate[fqn]
        dcp.load(state, checkpoint_id=path)
        set_state_dict(self.module, self.optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"],
                       options=StateDictOptions(strict=False))
        self.step, self.tokens_seen = int(ts["step"]), int(ts["tokens_seen"])
        logger.info("resumed from %s at step %d", path, self.step)

    def _barrier(self) -> None:
        if dist.is_initialized() and self.world > 1:
            dist.barrier()

    def full_state_dict(self) -> dict[str, torch.Tensor]:
        """Every parameter, unsharded, on the CPU (rank 0; other ranks get {}), under the model's names."""
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        sd = get_model_state_dict(self.module, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        return {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()}

    def export_hf(self, out_dir: str | None, config: dict | None = None, adapter_dir: str | None = None) -> dict | None:
        """Write the current weights as an HF checkpoint with the source checkpoint's names, dtypes and
        config (``config`` overrides it), served by the engine as it is. Collective under FSDP: a failure of
        rank 0's writing raises on every rank. ``out_dir`` is replaced only if it is an earlier export (it holds
        ``training_info.json``) or empty; returns the export check on rank 0 (None on the others). Under LoRA the
        deltas are merged into the weights (``W + scale B A``, ``lora.merge_state``), and ``adapter_dir`` (if given)
        gets them apart as an adapter (``lora.save_adapter``); ``out_dir`` None writes the adapter alone."""
        if adapter_dir is not None and self.lora is None:
            raise ValueError("adapter_dir: this run trains no LoRA deltas")
        full = self.full_state_dict()
        err = report = None
        if self.rank == 0:
            try:
                if adapter_dir is not None:
                    save_adapter(os.path.abspath(adapter_dir), self.model, full, self.lora, self.hf_config.to_dict(),
                                 source_name(self.cfg.model_path), train_also=self.lora_also,
                                 info=self._export_info())
                if out_dir is not None:
                    merged = merge_state(self.model, full) if self.lora is not None else full
                    report = self._write_export(os.path.abspath(out_dir), merged, config)
            except Exception as e:
                err = e
        rank0_outcome(err, self.world, self.device, "export_hf")
        return report

    def _export_dirs(self, suffix: str = "") -> tuple[str | None, str | None]:
        """(merged checkpoint, adapter) directories of an export in ``out_dir`` (``lora_export`` chooses for LoRA)."""
        hf = os.path.join(self.cfg.out_dir, "hf" + suffix)
        if self.lora is None:
            return hf, None
        adapter = os.path.join(self.cfg.out_dir, "adapter" + suffix)
        return {"merged": (hf, None), "adapter": (None, adapter), "both": (hf, adapter)}[self.cfg.lora_export]

    def _export_info(self) -> dict:
        return {"base": source_name(self.cfg.model_path), "step": self.step, "tokens_seen": self.tokens_seen,
                "depth": self.depth.describe(), "trained_depths": [self.depth.min_depth, self.depth.max_depth]}

    def _write_export(self, out_dir: str, full: dict, config: dict | None) -> dict:
        tensors = export_hf_state_dict(self.model, full)
        cfg = config or self.hf_config.to_dict()
        if isinstance(cfg.get("loop_config"), dict) and "depth_head" in cfg["loop_config"]:
            # (the source's depth head was trained on its weights, not these: not carried over)
            cfg = {**cfg, "loop_config": {k: v for k, v in cfg["loop_config"].items() if k != "depth_head"}}
        # (the export may leave this machine: checkpoints, data and the output by name, not by local path; the run
        # directory's train_config.json keeps the paths)
        tc = {k: v for k, v in dataclasses.asdict(self.cfg).items() if k not in ("loss", "depth")}
        tc.update({k: source_name(tc[k]) for k in ("model_path", "teacher") if tc[k] and tc[k] != "base"},
                  out_dir=os.path.basename(os.path.normpath(tc["out_dir"])),
                  data=tc["data"] and os.path.basename(tc["data"]),
                  val_data=[os.path.basename(p) for p in tc["val_data"]])
        info = {**self._export_info(), "loss": getattr(self.loss_fn, "describe", lambda: {})(),
                "untrained_depths_trained": self.untrained_depths, "train_config": tc}
        if self.lora is not None:
            info["lora"] = {**self.lora.to_dict(), "merged": True}
        replace = os.path.isdir(out_dir) and bool(os.listdir(out_dir))
        if replace and not os.path.isfile(os.path.join(out_dir, "training_info.json")):
            raise ValueError(f"{out_dir} holds files and is not an export of the trainer (no training_info.json): "
                             "refusing to replace it")
        # written into a directory of its own beside the target and renamed over it: a crash leaves the previous
        # export intact, and no directory this export did not create is deleted
        parent, name = os.path.split(out_dir)
        os.makedirs(parent, exist_ok=True)
        tmp = staging_dir(parent, name)
        try:
            report = save_hf_checkpoint(tmp, tensors, cfg, self.model_dir, info=info,
                                        allow_new=getattr(self.model, "trainer_new_tensors", ()))
            if replace:
                old = tempfile.mkdtemp(prefix=f"{name}.old-", dir=parent)
                os.replace(out_dir, old)  # (onto an empty directory of its own)
                try:
                    os.replace(tmp, out_dir)
                except BaseException:
                    os.replace(old, out_dir)  # (the previous export back in place)
                    raise
                shutil.rmtree(old, ignore_errors=True)
            else:
                os.replace(tmp, out_dir)  # (out_dir: absent or an empty directory)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return report

    def _write_config(self) -> None:
        os.makedirs(self.cfg.out_dir, exist_ok=True)
        c = {k: (v if isinstance(v, (int, float, str, bool, list, dict, tuple, type(None))) else str(v))
             for k, v in dataclasses.asdict(self.cfg).items()}
        c.update(depth_policy=self.depth.describe(), loss_desc=getattr(self.loss_fn, "describe", lambda: {})(),
                 attention_kernel=self.kernel, world_size=self.world, fsdp=self.fsdp,
                 compute_dtype=str(self.compute_dtype), optimizer_groups={str(k): len(v) for k, v in self._group_names.items()})
        with open(os.path.join(self.cfg.out_dir, "train_config.json"), "w") as f:
            json.dump(c, f, indent=1, default=str)

    def close(self) -> None:
        """Release what this trainer created: the process group it initialised (a group the caller had initialised
        before is the caller's, and stays usable) and the one-rank group's store. Safe to call twice."""
        if self._owns_group and dist.is_initialized():
            dist.destroy_process_group()
        self._owns_group = False
        if self._store_dir is not None:  # (the one-rank group's FileStore)
            self._store_dir.cleanup()
            self._store_dir = None
