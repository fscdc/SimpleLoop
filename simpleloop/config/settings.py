"""Machine-dependent defaults in one place: what they are, how each is decided, and who decided it.

``REGISTRY`` lists every default whose best value depends on the machine (GPU, libraries, memory)
or on the model's shapes, with the rule it follows today, what decides it, and the measurement
that does (or could) replace the rule. ``ModelRunner`` resolves the engine-level ones through the
functions below and records a ``Decision`` for each; the engine prints them once at start-up
(``Settings.report``), so a log says which value every setting has and why. Kernel switches
(``SIMPLELOOP_*`` variables and module thresholds of the kernel files) are listed too: their
modules keep deciding them; the report shows what they resolved to.

Who decides, strongest first (``Decision.source``):

* ``argument``: the caller set the server argument (or the HTTP launcher's flag).
* ``profile``: a tuning profile (``SIMPLELOOP_TUNING_PROFILE``) filled the argument.
* ``environment``: an ``SIMPLELOOP_*`` variable.
* ``fixed``: another setting leaves one value (tensor parallelism has no side stream).
* ``measured``: measured on this machine for this model and engine build, kept in the cache
  (``tuning/cache.py``; written by ``scripts/measure_settings.py``).
* ``rule``: a rule over static facts (compute capability, installed libraries, the KV layout),
  where nothing was measured.
* ``default``: a constant.

Measured settings are looked up per machine (GPU, driver, libraries), engine source and model
(config and the arguments that shape its kernels); anything else, or ``SIMPLELOOP_MEASURED=0``,
falls back to the rules, which are the defaults H200 and B200 were tuned with.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from simpleloop.config.server_args import CARRY, SYNC

logger = logging.getLogger(__name__)

MEASURED_ENV = "SIMPLELOOP_MEASURED"
SOURCES = ("argument", "profile", "environment", "fixed", "measured", "rule", "default")


@dataclass(frozen=True)
class Setting:
    name: str
    switch: str  # how a user sets it: a server argument, an environment variable
    rule: str  # the default today
    decided_by: str  # what decides it
    measurement: str  # the measurement behind it, or the one that could replace the rule
    where: str  # the code that resolves it
    scope: str = "engine"  # "engine": resolved per engine and reported; "kernel": a kernel module's switch


REGISTRY: tuple[Setting, ...] = (
    # ------------------------------------------------------------------ engine
    Setting("attention_backend", "attention_backend",
            "the model's own attention if it has one (Inkling 2 Mini: rel_bias); else trtllm where FlashInfer has "
            "the trtllm-gen kernels (compute capability 10), FlashInfer on other CUDA GPUs (fp16 / bf16), "
            "torch_native elsewhere",
            "installed libraries, compute capability",
            "decode and prefill graphs per backend (round 3: trtllm-gen 11-13% ahead of FlashInfer on B200, "
            "FlashInfer 9.8% ahead of FA3 on H200); minutes, not taken at start-up",
            "attention/base.py resolve_attention_backend"),
    Setting("page_size", "page_size", "64 tokens for trtllm, 1 for the other backends", "the attention backend",
            "B200: 32 / 64 / 128-token pages within 1% of each other (round 3)", "model_executor/model_runner.py"),
    Setting("chunked_prefill_size", "chunked_prefill_size",
            "8192 for KV layouts with windowed families (their pools are sized for two forwards' tokens: larger "
            "forwards would take full-attention KV away), except the model's own size on compute capability 10.0 "
            "or newer where its state rows are checkpointed (Inkling 2 Mini: 16384); otherwise the measured size, "
            "else 16384 on compute capability 10.0 or newer and 8192 below",
            "the KV layout; a measurement where one exists; else compute capability",
            "the scheduler's prefill of 64 x 1024-token prompts with 8192- and 16384-token forwards, alternating in "
            "one engine (scripts/measure_settings.py; B200: 16384 faster by 1.5-3%). H200: 16384 measured 0.8% faster "
            "for Nanbeige (6 of 6 rounds), yet the rule below compute capability 10 stays 8192: +0.8% on one model is "
            "inside what other changes move, backlog and chunk scheduling are being reworked (round 4), and a machine "
            "where the script finds 16384 better takes it through the measured path",
            "config/settings.py resolve_chunked_prefill_size"),
    Setting("prefill_side_stream", "prefill_side_stream",
            "off where the scheduler cannot use it (layer split, tensor parallelism, speculative decoding, no "
            "overlap scheduling, no prefill graphs, enable_mixed_chunk) and for models with state slots unless asked "
            "for (True); otherwise the measured value, else on for compute capability 10.0 or newer",
            "the features in use; a measurement where one exists; else compute capability",
            "an online load (1024-token prompts at 16 requests/s) with and without it, alternating "
            "(scripts/measure_settings.py; round 3: B200 on +3.6-3.9%, H200 off +3.0%)",
            "config/settings.py resolve_side_stream"),
    Setting("stage_side_stream", "stage_side_stream",
            "with depth_schedule carry (and stage steps: stage_boundaries and max_loops other than 1): on where the stage graphs run "
            "(CUDA graphs on a CUDA device); off otherwise",
            "the features in use (CUDA graphs, the schedule)",
            "fixed batches and an online load of depths 1-5 with and without it (TML-d24-varloop-research, B200, "
            "stage_boundaries 2: depth 5's ms per token online 0.94x sync's against 1.12x, fixed-batch tok/s "
            "1.19-1.31x sync's against 1.16-1.25x, TTFT p50 36 against 29 ms, up to 2 tokens per delivery; "
            "docs/user_guide/loop_depth.md)",
            "config/settings.py resolve_depth_schedule"),
    Setting("prefill_mixed_step", "prefill_mixed_step",
            "mixed graphs on compute capability 9 or newer where the scheduler does not use the side stream (H200: "
            "every model; B200: models with state slots); with a layer split or tensor parallelism only on request; "
            "never with speculative decoding, no overlap scheduling or enable_mixed_chunk",
            "compute capability, the side-stream decision, the features in use",
            "online A/Bs per GPU (round 4: on H200 they put every Dory real-text cell ahead once the capture's "
            "eager warm-ups ran on the current stream; the earlier 3-4% capture cost was that launch-latency state)",
            "model_executor/model_runner.py"),
    Setting("prefill_split_loops", "prefill_split_loops",
            "on with tensor parallelism, off on one GPU; never with a layer split, without CUDA or prefill graphs, with "
            "speculative decoding, without overlap scheduling, with enable_mixed_chunk, for a model of one loop or "
            "one that takes images, or beside the side stream",
            "the features in use (the number of devices)",
            "online A/Bs of IQuest-40B TP=2 at 2 and 4 requests/s against SGLang and vLLM (fork tp-r14, round 14: "
            "ITL p99 95 -> 59 ms at 2 requests/s, TTFT p50 86 -> 105 ms, outputs bit for bit)",
            "config/settings.py resolve_split_loops"),
    Setting("prefill_queue_rules", "prefill_interleave_waiting, prefill_drain_tokens, prefill_mixed_burst, "
            "prefill_mixed_tokens",
            "compute capability 9 (H200): 2 / 4096 / 2 / 896 (chunks outside a burst); elsewhere "
            "4 / 4096 / 0 / whole prompts",
            "compute capability (where no side stream takes prompts beside the decode steps)",
            "online A/Bs of the H200 cells, forks online-h200 and latency-r5, 2026-12-03 (variable lengths and real "
            "text); B200 keeps the values it was measured with",
            "model_executor/model_runner.py resolve_queue_rules"),
    Setting("swiglu_math", "swiglu_math, SIMPLELOOP_SWIGLU_MATH",
            "approx on compute capability 9 and 10, exact elsewhere",
            "numerics: validated per architecture (1,000-text likelihood test), never a tuner's choice",
            "none (a numerics class, chosen by the user)", "models/inkling2.py resolve_swiglu_approx"),
    Setting("cuda_graph_max_bs", "cuda_graph_max_bs",
            "max_running_requests (256 at most with speculative decoding); graphs for 1, 2, 4, 8, then every 8 up to it",
            "the running bound",
            "a step past the largest graph runs eagerly (B200, TML at a bound of 512 with graphs up to 256, up to 294 "
            "running: 1.9x the time with sync, 2.6-3.2x with stage steps); the graphs above 256 cost start-up time and "
            "memory (+12-20 s, 1.4-2.2 GiB)",
            "model_executor/cuda_graph_runner.py graph_max_bs"),
    Setting("max_running_requests", "max_running_requests (cuda_graph_max_bs with it)",
            "256", "a constant: the load and the KV pool's size decide what serves best",
            "the settings search (python -m simpleloop.profile MODEL --goal throughput): a larger bound where the KV "
            "pool holds that many requests of the workload, a smaller one where it does not, confirmed in fresh engines",
            "managers/scheduler.py"),
    Setting("max_total_tokens", "max_total_tokens, mem_fraction_static",
            "mem_fraction_static (0.85) of the GPU memory free after the weights", "GPU memory",
            "none needed (read at start-up)", "model_executor/model_runner.py _kv_capacity"),
    Setting("prefill_refill_min", "prefill_refill_min",
            "max_running_requests // 8 from a bound of 128, else 1", "the running bound (the load), not the GPU",
            "measured on B200 (2026-12-03: gates 8 to 64 at a bound of 256; 1/8 beat 1/16 offline)",
            "managers/scheduler.py default_refill_min"),
    Setting("tensor_parallel", "tp_size, tp_devices, device_map",
            "the caller's; device_map auto balances the layers for the largest KV pool; tensor parallelism all-"
            "reduces in its own kernels where peers can write each other's memory (a one-shot Lamport kernel for "
            "decode sizes, a two-shot one from 1 MiB with 3-8 ranks, 7 CTAs per SM: SIMPLELOOP_TP_LAMPORT / _PDL / "
            "_TWO_SHOT_MIN / _TWO_SHOT_CTAS; SIMPLELOOP_TP_FUSE fuses it with the add and norm at decode sizes, a "
            "row's CTAs as one cluster from 3 ranks (_CLUSTER_MIN_RANKS), with more than 4 ranks from 56 rows "
            "(_FUSE_MIN_ROWS)), on the host otherwise; a process "
            "with a multi-device engine keeps the GEMM choice without the cuBLASLt candidate",
            "the GPU count and peer access (fork tp's settings, reported here unchanged)",
            "none taken (all-reduce kernel against NCCL measured in round 3: 5.8-10.5 us against 26-34)",
            "distributed/tensor_parallel.py, distributed/layer_split.py"),
    Setting("prefill_chunk_graph", "prefill_chunk_graph",
            "on with tensor parallelism over more than two ranks (an eager prefill forward waits there for the one "
            "process launching every rank's kernels), and on one GPU for a model whose eager prefill is launch-bound "
            "(Inkling 2 Mini; token buckets up to 4096 on compute capability 10, 1024 otherwise: "
            "chunk_graph.CHUNK_MAX_TOKENS_LAUNCH_BOUND), off otherwise; not with a layer split, speculative decoding or a "
            "backend without chunk graphs (trtllm and rel_bias have them)",
            "the rank count, the model, the attention backend; the token cap by compute capability",
            "IQuest-40B, 16 x 1024 eagerly: the rank threads' host work 85% (TP=8) / 90% (TP=4) of the forwards' time; "
            "chunk graphs: prefill 9.2k -> 39.2k tok/s at TP=8, 21.4k -> 24.6-24.9k at TP=4 (fork tp-r5). Inkling 2 "
            "Mini on B200: eager forwards 63-78 ms up to 4096 tokens, graphs 10.7 ms (256 tokens) to 50.1 (4096), "
            "93.2 against 93.6 at 8192; H200: eager 57-62 ms up to 1024, graphs 18.3 (256) to 43.9 (1024), 73.5 "
            "against 75.8 at 2048 (fork ink-serve); the cap could be measured per machine (graph and eager forward "
            "times per bucket)",
            "model_executor/chunk_graph.py resolve_chunk_graphs"),
    Setting("prune_final_layer", "SIMPLELOOP_PRUNE_FINAL, SIMPLELOOP_PRUNE_MIN_TOKENS",
            "eager prefill forwards of 2048+ tokens with last-token logits run the final loop's last layer's o_proj, "
            "MLP and final norm on the LM head's rows (Nanbeige, Dory, IQuest; one CUDA device, bf16, fused kernels, no "
            "speculative decoding)",
            "a start-up check: every kernel of the pruned layer bit-equal to the full forward's on this GPU",
            "fork dense-level (round 11): Nanbeige / IQuest prefill A/B against the unpruned layer",
            "model_executor/model_runner.py _check_prune_final, model_executor/prune.py"),
    Setting("prune_final_attention", "SIMPLELOOP_PRUNE_ATTN",
            "with prune_final_layer on the trtllm backend (Nanbeige): that layer's attention runs the context kernel "
            "on each request's last block of 256 queries alone (every row's K/V still written); elsewhere it attends "
            "for every row",
            "a start-up check: the last rows' query blocks bit-equal to the whole call's on this GPU",
            "fork long-dense (round 12): B200, Nanbeige, a 16,384-token chunk behind 114,688 cached tokens: 39.0 ms "
            "per attention call, 2.0 for the block; TTFT 32k / 128k / 256k -1.2% / -1.9% / -2.2%",
            "model_executor/model_runner.py _check_prune_attention, attention/trtllm_backend.py forward_kept"),
    # ------------------------------------------------------------------ kernels
    Setting("prefill_gemm_algos", "SIMPLELOOP_PREFILL_ALGOS, SIMPLELOOP_PREFILL_ALGOS_MIN_M",
            "bf16 GEMMs of 4096+ rows: the cuBLASLt algorithm listed for the weight shape, GPU and cuBLASLt version "
            "(gemm.PREFILL_ALGOS: H200 Nanbeige / IQuest, B200 Nanbeige), else cuBLAS's default; taken after its first "
            "product equals the default's bit for bit",
            "a table measured per GPU (non-split-K algorithms only: the default's bits)",
            "every heuristic candidate against the default in loops of a second at the power cap (an internal "
            "sweep); a sweep per machine could fill the table",
            "kernels/gemm.py", scope="kernel"),
    Setting("small_m_gemm", "SIMPLELOOP_SMALL_M_GEMM",
            "decode-size GEMMs (M <= 32): the fastest accurate of cuBLAS and FlashInfer's low-M kernels per shape (not for "
            "wide layers from 24 rows, LM heads from 16, where they never won); "
            "on compute capability 10 also 16-256 rows with cuBLASLt's other algorithms as a candidate; listed shapes "
            "whose choice is cuBLAS run a measured cuBLASLt algorithm with the default's bits (gemm.DECODE_ALGOS, "
            "SIMPLELOOP_DECODE_ALGOS; B200 Nanbeige / Dory shapes at 48-256 rows measured against the choice take "
            "theirs without timing, gemm.UNTIMED) "
            "(SIMPLELOOP_CUBLASLT_ALGOS; such a pick is kept with TunableOp's result row, handed back to TunableOp at a later start)",
            "a measurement per shape at first use, kept in the cache",
            "graph-timed candidates (0.1-0.5 s per shape on B200, once per machine with the cache)",
            "kernels/gemm.py", scope="kernel"),
    Setting("triton_decode_gemm", "SIMPLELOOP_TRITON_DECODE_GEMM",
            "decode-size GEMMs whose choice is cuBLAS (and H200's 33-256 rows): a Triton GEMM with cuBLAS's bits (one "
            "fp32 chain over K per output; cuBLAS's split-K factor with the partials summed in order), launched with "
            "PDL and an L2 prefetch of its first weight columns before the wait, where decode_gemm.TABLE lists the "
            "shape for the GPU (H200: Nanbeige4.2-3B and IQuest-40B); taken after its first product equals cuBLAS's "
            "bit for bit",
            "a table measured per GPU (tile, stages, warps, split, prefetch)",
            "round 15: Triton configurations bit-checked and timed against cuBLAS in CUDA graphs "
            "(an internal sweep); a sweep per machine could fill the table",
            "kernels/decode_gemm.py, kernels/gemm.py _listed", scope="kernel"),
    Setting("sandwich_norm", "SIMPLELOOP_SANDWICH_NORM",
            "Ouro's norm + add + norm as one Triton kernel up to 32 rows (SANDWICH_MAX_ROWS)", "a constant tuned on B200",
            "the limit moves with the SM count (round 3, MPS: below 16 at 15% of a B200's SMs): a per-shape "
            "timing like the GEMM dispatch could replace it", "layers/basic.py", scope="kernel"),
    Setting("silu_triton_rows", "SIMPLELOOP_SILU_TRITON_ROWS",
            "SiLU x mul as a Triton kernel up to 64 rows on compute capability 9 and 10, and on 10 up to 256 rows "
            "(above 64 rows up to 160 x 27648 outputs)", "compute capability, constants",
            "B200 graphs: 64 x 10752 1.55 against 1.86 us, 256 x 13824 4.00 against 4.35 us", "layers/basic.py", scope="kernel"),
    Setting("pdl_preload", "SIMPLELOOP_PDL_PRELOAD",
            "Inkling's decode kernels load before the PDL wait on compute capability 10 (PRELOAD_ARCHS); the dense models' "
            "rope + K/V store, Dory's nGPT kernels and Inkling's router, conv, prologue, gate-combine and down-GEMV "
            "kernels on 9 too (PRELOAD_SM90)",
            "exactness, validated per architecture", "none (bit identity, not speed, decides)",
            "kernels/triton_ops.py", scope="kernel"),
    Setting("trtllm_moe", "SIMPLELOOP_TRTLLM_MOE",
            "Inkling's expert GEMMs on TRT-LLM-gen batched GEMMs on compute capability 10; their configs ranked by "
            "timing once per shape at load", "compute capability, a measurement per shape (at load)",
            "the ranking at load (round 3: -19% without them on B200)", "kernels/trtllm_moe.py", scope="kernel"),
    Setting("fused_route", "SIMPLELOOP_FUSED_ROUTE", "MoE routing of up to 64 tokens as one launch on compute capability 10",
            "compute capability, a constant", "B200 batch 1: 0.96 -> 0.32 ms", "kernels/trtllm_moe.py", scope="kernel"),
    Setting("conv_mix", "SIMPLELOOP_CONV_MIX, SIMPLELOOP_CONV_MIX_PDL",
            "Inkling's conv + AttnRes as one CUDA kernel from 512 tokens on compute capability 9 / 10, without PDL",
            "compute capability, constants", "B200: the fused kernel lost below 512 tokens inside the decode graph",
            "kernels/conv_mix.py", scope="kernel"),
    Setting("tma_prefill", "SIMPLELOOP_TMA_PREFILL, SIMPLELOOP_STAG_BIAS, SIMPLELOOP_BIAS_PREFETCH, "
            "SIMPLELOOP_STAG_TWO_PER_SM",
            "Inkling's prefill attention through TMA with a staggered bias table (compute capability 9 / 10), the "
            "bias prefetched 8 key blocks ahead (10), two staggered-kernel programs per SM from 2048 tokens (10: 2 "
            "stages, 128 registers)", "compute capability, constants",
            "round 3: prefetch distance 0 / 4 / 16 within 0.7%; round 16: two programs per SM 243 -> 228 us per "
            "8 x 1024 call in the engine (one 1024-token prompt was +10-16%: hence the 2048-token gate)", "kernels/rel_bias_attention_triton.py",
            scope="kernel"),
    Setting("hopper_nib4", "SIMPLELOOP_HOPPER_NIB4, SIMPLELOOP_HOPPER_PACK4",
            "Hopper NVFP4 experts as the 4-bit stream alone (memory and decode speed against prefill speed)",
            "compute capability 9, a constant", "H200 decode batch 16: 8.32 against 9.19 ms", "kernels/hopper_moe.py",
            scope="kernel"),
    Setting("hopper_c8", "SIMPLELOOP_HOPPER_C8",
            "Hopper MXFP8 experts on the CUDA byte-code GEMMs, the codes kept in their order alone (bit-identical to "
            "the Triton GEMMs, NaN codes aside)", "compute capability 9, a constant",
            "H200, a forward's MXFP8 calls at 512 tokens: 1.89 against 2.67 ms", "kernels/hopper_moe.py", scope="kernel"),
    Setting("mixed_attention", "SIMPLELOOP_MIXED_ATTN",
            "a mixed graph's attention as one ragged call (FlashInfer, compute capability 10) or split",
            "backend, compute capability", "the faster of the two per backend (round 3)", "attention/base.py",
            scope="kernel"),
)

BY_NAME = {s.name: s for s in REGISTRY}


@dataclass
class Decision:
    value: Any
    source: str
    reason: str = ""


@dataclass
class Settings:
    """The resolved settings of one engine and who decided each."""

    decisions: dict[str, Decision] = field(default_factory=dict)

    def record(self, name: str, value: Any, source: str, reason: str = "") -> Any:
        assert source in SOURCES, source
        self.decisions[name] = Decision(value, source, reason)
        return value

    def __getitem__(self, name: str) -> Decision:
        return self.decisions[name]

    def __contains__(self, name: str) -> bool:
        return name in self.decisions

    def as_dict(self) -> dict:
        return {k: {"value": d.value, "source": d.source, "reason": d.reason} for k, d in self.decisions.items()}

    def report(self) -> str:
        width = max((len(k) for k in self.decisions), default=0)
        lines = []
        for name, d in self.decisions.items():
            value = {True: "on", False: "off", None: "-"}.get(d.value, d.value) if isinstance(d.value, (bool, type(None))) else d.value
            lines.append(f"  {name:<{width}}  {str(value):<10} {d.source}" + (f": {d.reason}" if d.reason else ""))
        return "settings (value, who decided):\n" + "\n".join(lines)


def measured_enabled() -> bool:
    return os.environ.get(MEASURED_ENV, "1") != "0"


# ----------------------------------------------------------- capability rules
def capability(device) -> tuple[int, int] | None:
    import torch

    if getattr(device, "type", None) != "cuda":
        return None
    return tuple(torch.cuda.get_device_capability(device))


def side_stream_rule(device) -> bool:
    """The rule without a measurement: on for compute capability 10.0 or newer (B200: every measured
    cell gains), off otherwise (H200: it buys first tokens and the longest gaps for the medians)."""
    cap = capability(device)
    return cap is not None and cap >= (10, 0)


def chunk_rule(device, windowed: bool) -> int:
    """The rule without a measurement: 16384 tokens per prefill forward on compute capability 10.0 or
    newer for a KV layout without windowed families, 8192 otherwise and without a GPU."""
    cap = capability(device)
    return 16384 if cap is not None and cap >= (10, 0) and not windowed else 8192


# --------------------------------------------------------------- resolution
def resolve_side_stream(runner, args) -> bool:
    """``prefill_side_stream`` of one engine: off with several devices, else the caller's, else the
    value measured on this machine, else the capability rule. This is also how the graph runner lays
    out the prefill graphs (their own pool and stream when True, but for split prefill graphs): features
    that keep the scheduler from using the side stream (state slots, ...) do not change it; the report says so (``ModelRunner._record_after_graphs``). Records the
    decision on ``runner.settings``."""
    st = runner.settings
    name = "prefill_side_stream"
    if runner.split or runner.tp:
        # (a split replays its graphs as chains over the devices, TP one graph per rank: nothing runs beside them)
        why = "layer split" if runner.split else "tensor parallelism"
        return st.record(name, False, "fixed", why + (" (asked for)" if args.prefill_side_stream else ""))
    if args.prefill_side_stream is not None:
        return st.record(name, bool(args.prefill_side_stream), "argument")
    if runner.device.type != "cuda":
        return st.record(name, False, "rule", "no GPU")
    if not side_stream_blocker(runner, args):
        got = measured_value(runner, name)
        if got is not None:
            return st.record(name, bool(got["value"]), "measured", got.get("summary", ""))
    value = side_stream_rule(runner.device)
    cap = capability(runner.device)
    return st.record(name, value, "rule", f"compute capability {cap[0]}.{cap[1]} {'>=' if value else '<'} 10.0")


def stage_steps_blocker(runner, args) -> str | None:
    """Why this engine cannot run stage steps (``depth_schedule="carry"``), None if it can (``max_loops`` 1 aside: every
    step is a sync step there)."""
    return runner.model.stage_blocker() or (
        "speculative decoding" if args.speculative_algorithm
        else "a layer split" if runner.split else "tensor parallelism" if runner.tp
        else "num_loops='auto'" if runner.default_auto
        else "enable_mixed_chunk" if args.enable_mixed_chunk
        else f"page_size {runner.page_size}" if runner.page_size != 1 else None)


def resolve_depth_schedule(runner, args, graphs: bool) -> None:
    """The decode-step schedule of one engine (``depth_schedule``, ``stage_boundaries``, ``stage_side_stream``,
    ``stage_side_sms``; loop/stage.py), checked and resolved in place once at start-up, before the KV pool is built
    and cuBLASLt learns of a second stream: every later reader sees the result. ``graphs``: whether the engine replays
    CUDA graphs (the stage graphs run with them). Raises where the engine cannot run stage steps or the options
    contradict one another (each option's own values: ``ServerArgs.__post_init__``).

    ``carry`` with ``stage_boundaries`` 1, or with ``max_loops`` 1, runs only sync steps: it becomes ``sync`` (no stacked
    pool, stage runner or stage graphs). ``stage_side_stream`` becomes a bool, recorded on ``runner.settings`` for an engine with stage
    steps: None is on with ``carry`` where the stage graphs run, off otherwise; True where none run still works (the
    stage steps run its plans eagerly, on one stream), with a warning."""
    side, sms = args.stage_side_stream, args.stage_side_sms
    if args.depth_schedule == CARRY and runner.max_loops == 1:
        logger.info("depth_schedule=%r with max_loops=1 (the default with num_loops=1): every request runs one pass, so "
                    "every step is a sync step: depth_schedule=%r", CARRY, SYNC)
        if side or sms:
            logger.warning("stage_side_stream / stage_side_sms do nothing with max_loops=1 (sync steps)")
        args.depth_schedule, side, sms = SYNC, False, None
    elif args.depth_schedule == CARRY:
        why = stage_steps_blocker(runner, args)
        if why is not None:
            raise ValueError(f"depth_schedule={CARRY!r} is not supported with {why}")
        if args.stage_boundaries == 1:
            logger.info("depth_schedule=%r with stage_boundaries=1 runs sync steps only: depth_schedule=%r", CARRY, SYNC)
            if side or sms:
                logger.warning("stage_side_stream / stage_side_sms do nothing with stage_boundaries=1 (sync steps)")
            args.depth_schedule, side, sms = SYNC, False, None
    elif side:
        raise ValueError(f"stage_side_stream needs depth_schedule={CARRY!r}")
    if args.depth_schedule == SYNC:
        if sms:
            raise ValueError("stage_side_sms needs stage_side_stream")
        args.stage_side_stream, args.stage_side_sms = False, None  # (resolved: the arguments may build another engine)
        return
    if side is None:
        side, src, why = graphs, "rule", "carry on CUDA graphs" if graphs else "no CUDA graphs"
    else:
        src, why = "argument", ""
        if side and not graphs:
            logger.warning("stage_side_stream=True without CUDA graphs: the stage steps run its plans eagerly, on one "
                           "stream%s", " (stage_side_sms does nothing)" if sms else "")
    if sms:
        if not side:
            raise ValueError(f"stage_side_stream is off ({why or 'asked for'}): stage_side_sms needs it")
        if runner.device.type == "cuda":
            import torch

            count = torch.cuda.get_device_properties(runner.device).multi_processor_count
            if sms > count:
                raise ValueError(f"stage_side_sms={sms}: the device has {count} SMs")
    args.stage_side_stream = side
    runner.settings.record("stage_side_stream", side, src, why)


def resolve_split_loops(runner, args) -> bool:
    """``prefill_split_loops`` of one engine: off where the split cannot apply (``split_loops_blocker``), also when
    asked for; else the caller's; else on with tensor parallelism (the decode step between the halves halves the
    decoding requests' longest gap behind a prompt, for one decode step on that prompt's first token: IQuest-40B
    TP=2 at 2 requests/s, ITL p99 95 -> 59 ms, TTFT p50 86 -> 105, both ahead of SGLang and vLLM), off on one GPU
    (where the side stream or mixed steps take fresh prompts) and for models with state slots (not measured).
    Records the decision on ``runner.settings``; the graph runner captures split graphs only when it is on."""
    st = runner.settings
    name = "prefill_split_loops"
    asked = args.prefill_split_loops
    why = split_loops_blocker(runner, args)
    if why is not None:
        return st.record(name, False, "fixed", why + (" (asked for)" if asked else ""))
    if asked is not None:
        return st.record(name, bool(asked), "argument")
    if not runner.tp:
        return st.record(name, False, "rule", "one device")
    if any(f.state_slots for f in runner.families):
        return st.record(name, False, "rule", "state slots (not measured)")
    return st.record(name, True, "rule", "tensor parallelism")


def split_loops_blocker(runner, args) -> str | None:
    """Why a slot's prefill could not run in two halves with these arguments (None: it could)."""
    if runner.split:
        return "layer split"
    if runner.device.type != "cuda" or args.disable_cuda_graph:
        return "no CUDA graphs"
    if args.disable_prefill_graph:
        return "no prefill graphs"
    if args.speculative_algorithm:
        return "speculative decoding"
    if args.disable_overlap_schedule:
        return "no overlap scheduling"
    if args.enable_mixed_chunk:
        return "enable_mixed_chunk"
    if runner.default_loops < 2:
        return "one loop: no boundary to cut at"
    if getattr(getattr(runner, "model", None), "image_spec", None) is not None:
        return "a model that takes images"
    if getattr(runner, "prefill_side_stream", False) and side_stream_blocker(runner, args) is None:
        return "the side stream takes fresh prompts"
    return None


def side_stream_blocker(runner, args) -> str | None:
    """Why the scheduler could not use the side stream with these arguments (None: it could)."""
    if args.disable_cuda_graph:
        return "no CUDA graphs"
    if args.disable_prefill_graph:
        return "no prefill graphs"
    if args.speculative_algorithm:
        return "speculative decoding"
    if args.disable_overlap_schedule:
        return "no overlap scheduling"
    if args.enable_mixed_chunk:
        return "enable_mixed_chunk"
    if state_slots_keep_side_off(runner, args):
        return "the model has state slots (on when asked for)"
    return None


def state_slots_keep_side_off(runner, args) -> bool:
    """Whether the model's state slots keep the scheduler from prefilling fresh prompts on the side stream: unless the
    caller asked for it (``prefill_side_stream=True``). Safe either way (its prefill graphs take a scratch lane of their
    own, ``cuda_graph_runner.PREFILL_LANE``), but not the better default: on Inkling 2 Mini (TML, B200) with stage steps
    (carry) the side stream gives end to end -1..-5% and ITL p99 up to -33% for first tokens up to 9% later (p50; p90 up to
    15%: a deep prompt's prefill shares the GPU with the steps the gate lets run beside it); with sync steps ahead on the
    longest gaps and end to end, but first tokens' p90 up to 3.5% later at some loads (pooled over depths up to 6%). One
    rule for both schedules: the settings search measures the side stream for such models under the schedule it picks
    and takes it where the goal's score wins (docs/user_guide/kv_cache.md)."""
    return any(f.state_slots for f in runner.families) and args.prefill_side_stream is not True


def checkpointed(runner, args) -> bool:
    """Whether the engine's state-only windowed families keep checkpointed rows (``ModelRunner._state_checkpoints``,
    before the pools are sized)."""
    b = getattr(args, "state_checkpoint_stride", 0)
    return bool(b) and any(f.state_slots and not f.kv_slots and b > f.window for f in runner.families[1:])


def resolve_chunked_prefill_size(runner, args, windowed: bool) -> int:
    """``chunked_prefill_size`` of one engine, before the KV pools are sized: the caller's, else 8192
    for a layout with windowed KV families (the model's ``windowed_chunk_tokens`` on compute capability
    9.0 or newer when its state rows are checkpointed), else the value measured on this machine, else
    the capability rule (records the decision)."""
    st = runner.settings
    name = "chunked_prefill_size"
    if args.chunked_prefill_size is not None:
        return st.record(name, int(args.chunked_prefill_size), "argument")
    if windowed:
        cap = capability(runner.device)
        own = getattr(getattr(runner, "model", None), "windowed_chunk_tokens", None)
        # (H200 too since 2026-12-12: Inkling 2 Mini's prefill at batch 16 / 32 3.5% / 3.8%
        # faster, offline long prompts 2.6%, for 6% of the KV pool; prompts past 8192 tokens are chunked elsewhere)
        if own and cap is not None and cap >= (9, 0) and checkpointed(runner, args):
            if getattr(args, "prefill_pack_tokens", 0) is None:  # (several prompts share at most what they did)
                args.prefill_pack_tokens = 8192
            return st.record(name, int(own), "rule", "the model's, for a windowed layout whose state rows are "
                             "checkpointed (state_rows.py), on compute capability 9.0 or newer")
        return st.record(name, 8192, "rule", "windowed KV families (their pools are sized for two forwards)")
    cap = capability(runner.device)
    if cap is None:
        return st.record(name, 8192, "rule", "no GPU")
    if not runner.split and not runner.tp:
        got = measured_value(runner, name)
        if got is not None:
            return st.record(name, int(got["value"]), "measured", got.get("summary", ""))
    value = chunk_rule(runner.device, windowed)
    return st.record(name, value, "rule", f"compute capability {cap[0]}.{cap[1]} {'>=' if value > 8192 else '<'} 10.0")


# ------------------------------------------------------------ measured values
def model_key(runner) -> dict:
    """What of an engine a measured setting depends on besides the machine and the code: the
    model's config and the arguments that shape its kernels and graphs."""
    from simpleloop.tuning.cache import digest

    cfg = runner.hf_config.to_dict() if hasattr(runner.hf_config, "to_dict") else dict(runner.hf_config)
    return {"config": digest(cfg), "dtype": str(runner.dtype), "backend": runner.attn_backend_name,
            "page_size": runner.page_size, "loops": runner.default_loops, "kv_policy": runner.runtime.kv_policy,
            "expert_precision": runner.args.expert_precision}


def measured_file(device_index: int):
    """The cache file of measured settings for this machine and engine build (None: caching off)."""
    from simpleloop.tuning import cache

    if cache.cache_dir() is None:
        return None
    return cache.RecordFile("settings", {**cache.device_identity(device_index), **cache.library_versions(),
                                         "engine": cache.engine_digest()})


def measured_value(runner, name: str) -> dict | None:
    """A measured record ``{"value", "summary", ...}`` for setting ``name`` of this engine, if one exists
    (and measured settings are enabled)."""
    if not measured_enabled() or runner.device.type != "cuda":
        return None
    try:
        f = measured_file(runner.device.index or 0)
        if f is None:
            return None
        from simpleloop.tuning.cache import digest

        rec = f.get(f"{name}/{digest(model_key(runner))}")
    except Exception as e:  # noqa: BLE001 - never worse than without a cache: the rule decides
        logger.warning("measured settings unavailable (%s: %s): the rules decide", type(e).__name__, e)
        return None
    if rec is None:
        return None
    value = rec.get("value") if isinstance(rec, dict) else None
    ok = (isinstance(value, bool) if name == "prefill_side_stream"
          else isinstance(value, int) and not isinstance(value, bool) and 256 <= value <= 1 << 20)
    if not ok:
        logger.warning("ignoring a malformed measured %s in the cache (%r): the rule decides", name, rec)
        return None
    return rec


def store_measured(runner, name: str, value, summary: str, evidence: dict | None = None) -> bool:
    """Keep a measured value of setting ``name`` for this engine's machine, build and model (it replaces
    an earlier measurement). True if it is on disk."""
    import time

    from simpleloop.tuning.cache import digest

    f = measured_file(runner.device.index or 0)
    if f is None:
        return False
    f.put(f"{name}/{digest(model_key(runner))}",
          {"value": value, "summary": summary, "evidence": evidence or {}, "model": model_key(runner),
           "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}, replace=True)
    return f.save() and f.path is not None


# ------------------------------------------------------------- the report
def kernel_report(runner) -> dict[str, Decision]:
    """What the kernel modules resolved to for this engine (read from them, not changed)."""
    out: dict[str, Decision] = {}
    if runner.device.type != "cuda":
        return out
    from simpleloop.kernels import gemm

    s = gemm.STATS
    files = gemm.cache_files()
    where = f"cache {files[0]}" if files else "not cached"
    out["small_m_gemm"] = Decision(
        "on" if gemm._ENABLED else "off", "environment" if "SIMPLELOOP_SMALL_M_GEMM" in os.environ else "measured",
        f"{s['cached']} shapes from the cache, {s['timed']} timed now ({s['timed_seconds']:.1f}s); {where}")
    return out
