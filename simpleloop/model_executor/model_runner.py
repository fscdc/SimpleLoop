"""Owns the model, the KV memory and the attention backend (cf. SGLang ``ModelRunner``)."""

from __future__ import annotations

import contextlib
import logging
import os
import time
from collections.abc import Callable

import torch

from simpleloop.attention.base import (PAGED_BACKENDS, backend_supports_cuda_graph, create_attention_backend,
                                      resolve_attention_backend)
from simpleloop.config import settings as machine_settings
from simpleloop.config.server_args import SYNC, ServerArgs
from simpleloop.kernels import check_fused_kernels, fused_kernels_enabled, gemm, set_fused_kernels
from simpleloop.layers.rotary import set_max_positions
from simpleloop.layers.sampler import Sampler
from simpleloop.loop import depth_head as dh
from simpleloop.loop.cache_layout import kv_families
from simpleloop.loop.runner import LoopRunner
from simpleloop.loop.spec import LoopRuntime, LoopSpec
from simpleloop.loop.stage import StageRunner
from simpleloop.mem_cache.memory_pool import (
    LoopKVPool,
    PagedTokenToKVPoolAllocator,
    ReqToTokenPool,
    TokenToKVPoolAllocator,
)
from simpleloop.mem_cache.state_rows import NO_CHECKPOINTS, StateCheckpoints
from simpleloop.model_executor import prune
from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode, KVFamilyMap
from simpleloop.model_executor.weight_utils import iterate_safetensors
from simpleloop.models.base import LoopCausalLM
from simpleloop.models.registry import get_model_class
from simpleloop.utils.device import h2d
from simpleloop.utils.hf_config import HFConfig, load_hf_config, resolve_model_path

logger = logging.getLogger(__name__)


def resolve_prefill_side_stream(value: bool | None, device: torch.device) -> bool:
    """``prefill_side_stream`` by the rule alone (None): on for compute capability 10.0 or newer,
    off otherwise and without a GPU. On Blackwell (B200) every measured cell gains; on Hopper
    (H200) it buys first tokens and the longest gaps for the medians (docs: KV cache). An
    explicit True / False wins. The engine decides through ``config/settings.py``, which takes a
    measurement of this machine before this rule."""
    if value is not None:
        return bool(value)
    return machine_settings.side_stream_rule(device)

def resolve_chunked_prefill_size(value: int | None, device: torch.device, windowed: bool = False) -> int:
    """``chunked_prefill_size`` left to the GPU (None): 16384 tokens per prefill forward on
    compute capability 10.0 or newer for a KV layout without windowed families, 8192 otherwise
    and without a GPU. An explicit value wins.

    B200 runs a backlog's prefill at its power limit, where forwards of 16384 tokens take less
    time per token than forwards of 8192 launched back to back (same engine, switched between
    runs, 64 prompts of 1024 tokens: Nanbeige 726 ms against 745, Dory 663 against 686; 32768
    gains nothing more). Windowed KV families are sized for two forwards' tokens
    (``_kv_capacity``), so a larger forward would take full-attention KV away from a layout with
    them (B200: Dory -2.8%, IQuest-40B -7.4%, Inkling 2 Mini -18.3% of the full pool); sized
    for 8192-token forwards instead, its 16384-token forwards could not be pipelined at a full
    running bound, and Dory's variable-length offline run was slower than with 8192:
    those layouts keep 8192. The engine decides through ``config/settings.py``, which takes a
    measurement of this machine before this rule."""
    if value is not None:
        return int(value)
    return machine_settings.chunk_rule(device, windowed)


# The online queue's rules left to the GPU (None): (compute capability 9, otherwise).
QUEUE_RULES = {"prefill_interleave_waiting": (2, 4), "prefill_drain_tokens": (4096, 4096),
               "prefill_mixed_burst": (2, 0), "prefill_mixed_tokens": (896, 0)}


def resolve_queue_rules(args, device: torch.device) -> None:
    """The online queue's rules left to the GPU (None), set in place once at start-up (the
    scheduler reads the same args). On compute capability 9 (H200), where no side stream
    takes prompts beside the decode steps: a queue of three or more is drained in a slot of up
    to 4096 tokens (2048 until round 5: the slot then stopped short of the third or fourth
    prompt of a burst, which waited for a decode step and a mixed step of its own); with mixed
    steps two waiting prompts are drained in a slot instead of riding one per step, and a
    prompt of more than 896 tokens outside a burst rides in two chunks (the longest such
    mixed step is then one of 896 tokens). Otherwise four, 4096 tokens, no burst rule and
    whole prompts. Explicit values win. H200 measurements on the KV cache page."""
    hopper = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9
    for name, (h, other) in QUEUE_RULES.items():
        if getattr(args, name) is None:
            setattr(args, name, h if hopper else other)


# Keys a checkpoint declares its context window under (vLLM's list), on its config or its ``text_config``.
CONTEXT_KEYS = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "model_max_length",
                "max_sequence_length", "max_seq_length", "seq_len")


def declared_context_len(config) -> int | None:
    """The context window a checkpoint declares: the smallest value of ``CONTEXT_KEYS`` on the config and on its
    ``text_config`` (vLLM's rule). Inkling 2 Mini declares only ``text_config.model_max_length`` (1048576)."""
    found = []
    for cfg in (config, config.get("text_config") or {}):
        found += [int(v) for k in CONTEXT_KEYS if isinstance(v := cfg.get(k), (int, float)) and v > 0]
    return min(found) if found else None


def default_context_len(config, cap: int | None = 1 << 17) -> int:
    """``max_context_len`` left unset: what the checkpoint declares (8192 if nothing), at most ``cap`` (the model
    class's ``default_context_cap``). Until round 8 only ``max_position_embeddings`` was read, so Inkling 2 Mini,
    which declares ``text_config.model_max_length``, got 8192."""
    declared = declared_context_len(config) or 8192
    return declared if cap is None else min(declared, cap)


# The request tables (``ReqToTokenPool``: int64, a row per running request and a column per position, one per KV
# family) are allocated after the KV pools are sized, from the memory ``mem_fraction_static`` leaves. That margin
# was set when contexts were at most this long; what a longer context adds to the tables comes out of the KV budget
# (Inkling 2 Mini at 1048576 positions, 257 rows, 3 families: 6.5 GB, 5.7 of them beyond).
TABLE_MARGIN_CONTEXT = 1 << 17


def table_excess_bytes(args, max_context_len: int, families: int) -> int:
    """What the request tables take beyond ``TABLE_MARGIN_CONTEXT`` positions, on every device that holds them."""
    return (args.max_running_requests + 1) * max(0, max_context_len - TABLE_MARGIN_CONTEXT) * 8 * families


# Windowed KV pools are sized for every running request at a full window, but take at
# most this fraction of the KV memory (the full-attention pool gets the rest).
WINDOW_POOL_MAX_FRACTION = 0.6


def share_kv_budget(rows: list[int], per: list[list[int]], budgets: list[float]) -> int | None:
    """Family 0's rows when it and windowed families of ``rows`` rows (their shares, after the
    ``WINDOW_POOL_MAX_FRACTION`` cap) split ``budgets[d]`` bytes on every device d; ``per[family][device]``:
    a row's bytes there. A windowed family never holds more rows than family 0 has tokens, so a family
    whose share is larger (a long window: IQuest-Coder-V1-40B-Loop-Thinking's 8192 at the default running
    bound) is clipped, and its clipped bytes go to family 0 and the other clipped families: they share the
    budget, the same number of rows each, while the other families keep their shares. Water-filling:
    family 0's rows only grow and the set of clipped families only shrinks, so it ends within
    ``len(rows) + 1`` rounds. None when no device holds family 0 (or a clipped family)."""
    big: set[int] = set()
    for _ in range(len(rows) + 2):
        caps = []
        for d, b in enumerate(budgets):
            unit = per[0][d] + sum(per[1 + g][d] for g in big)
            if unit:
                rest = sum(n * p[d] for g, (n, p) in enumerate(zip(rows, per[1:])) if g not in big)
                caps.append((b - rest) // unit)
        if not caps:
            return None
        n0 = int(min(caps))
        nxt = {g for g, n in enumerate(rows) if n > n0}
        if nxt == big:
            break
        big = nxt
    return n0

_DTYPES = {
    "float64": torch.float64,  # numerical debugging only
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def graph_limit_decision(args, gr) -> tuple:
    """The settings record's entry for ``cuda_graph_max_bs`` (value, source, why) after the graph runner ``gr`` (None:
    no graphs): the decode graphs it made and, where the largest is below the running bound, the steps that run eagerly
    (a looped model pays layers x loops launches for each: ``cuda_graph_runner.DEFAULT_MAX_BS``)."""
    if gr is None:
        return (None, "argument" if args.disable_cuda_graph else "fixed",
                "no CUDA graphs" if args.disable_cuda_graph else "no graphs for this backend or device")
    sizes = gr.batch_sizes
    why = f"{len(sizes)} decode graphs ({sizes[0]}..{sizes[-1]})"
    if gr.max_bs < args.max_running_requests:
        why += (f"; decode steps of {gr.max_bs + 1} to {args.max_running_requests} rows run eagerly"
                + ("" if args.cuda_graph_max_bs else " (speculative decoding keeps a logits output per graph)"))
    return gr.max_bs, "argument" if args.cuda_graph_max_bs else "default", why


def _pick_device(name: str) -> torch.device:
    """The device ``name`` ("auto": a GPU if there is one). A GPU without an index is the thread's current one, by its index:
    the engine stays there whatever another thread, or the caller later, has current."""
    device = torch.device(name if name != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def engine_devices(args) -> list[torch.device]:
    """The devices an engine of ``args`` runs on, the home device first."""
    if args.device_map:
        from simpleloop.distributed.layer_split import parse_device_map

        return parse_device_map(args.device_map)[0]
    home = _pick_device(args.device)
    if args.tp_size > 1:
        from simpleloop.distributed.tensor_parallel import parse_tp_devices

        return parse_tp_devices(args.tp_devices, args.tp_size, home)
    return [home]


def _pick_dtype(name: str, config: HFConfig, device: torch.device) -> torch.dtype:
    if name != "auto":
        return _DTYPES[name]
    if device.type == "cpu":
        return torch.float32
    cfg = config.get("torch_dtype") or config.get("dtype") or "bfloat16"
    return _DTYPES.get(cfg, torch.bfloat16)


class EagerForward:
    """``ModelRunner.forward``'s eager path for a batch that is not a decode step (a prefill, a verification), whole
    (``run``) or a piece at a time (``launch``: a refill slot's forward with decode steps between its pieces,
    ``ModelRunner.prefill_pieces``): piece 0 is the embeddings, the prelude and loop 0, piece r loop r (on the requests
    that run it), the last one also the coda and the logits. One implementation of the forward's rules (the GEMMs an
    eager forward does not time, its pruned final layer, the rows it takes logits of), and the same loop program either
    way (``LoopRunner.run_from`` is ``run_range`` then the coda), so the pieces give ``forward``'s values bit for bit;
    the loop state stays on the device between pieces. ``logits_rows``: as ``forward``'s."""

    def __init__(self, runner: "ModelRunner", fb: ForwardBatch, logits_rows: torch.Tensor | None = None):
        self.runner, self.fb, self.logits_rows = runner, fb, logits_rows
        # (a prefill's row counts are shapes of their own: its tokens behind a prefix-cache hit in the layers, its
        # request count in the logits)
        self.prefill = fb.forward_mode == ForwardMode.EXTEND
        self.last = [s + n - 1 for s, n in zip(fb.extend_start_loc, fb.extend_lens)] if fb.logits_mode == "last" else None
        # (a prefill-sized forward at one depth: its last layer runs o_proj / MLP on those rows only, prune.py)
        if (self.last is not None and getattr(runner, "prune_final", False) and fb.forward_mode == ForwardMode.EXTEND
                and fb.num_tokens >= prune.MIN_TOKENS and fb.num_loops[0] == fb.num_loops[-1] and fb.mm is None
                and not fb.sparse_rows):
            fb.keep_rows = h2d(self.last, torch.int64, runner.device)
        self.loops = max(fb.num_loops)
        self.done = 0  # loops launched (``launch``)
        self.state = None

    def _gemms(self):
        """The context of the forward's GEMMs (a verification's shapes are the drafts', timed at first use)."""
        return self.runner.eager_gemms() if self.prefill else contextlib.nullcontext()

    def run(self) -> torch.Tensor:
        """The whole forward (its attention metadata set): float32 logits (``LoopRunner.run``, which tensor
        parallelism runs on every rank)."""
        r = self.runner
        with self._gemms():
            hidden = r.loop_runner.run(r.model, self.fb)
        return self._logits(hidden)

    @torch.no_grad()
    def launch(self) -> torch.Tensor | None:
        """Launch the next piece; the last one returns the float32 logits."""
        r, fb, model = self.runner, self.fb, self.runner.model
        r.check_fused_kernels()
        with self._gemms():
            if self.done == 0:
                r.attn_backend.init_forward_metadata(fb)
                self.state = model.prelude(model.embed(fb.input_ids, fb), fb)
            self.state = r.loop_runner.run_range(model, fb, self.state, self.done, self.done + 1)
            self.done += 1
            if self.done < self.loops:
                return None
            hidden = model.coda(self.state, fb)
        self.state = None
        return self._logits(hidden)

    def _logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """The logits of the rows the forward returns: each request's last token (the coda ran on those rows alone
        where the final layer was pruned), ``logits_rows``, or every row."""
        fb = self.fb
        if fb.keep_rows is not None:
            fb.keep_rows = None  # (the coda ran on the kept rows: one per request)
        elif self.last is not None:
            hidden = hidden[h2d(self.last, torch.int64, hidden.device)]
        elif self.logits_rows is not None:
            hidden = hidden[self.logits_rows]
        with self._gemms():
            return self.runner.model.compute_logits(hidden).float()


class ModelRunner:
    def __init__(self, args: ServerArgs, hf_config: HFConfig | None = None):
        t_start = time.perf_counter()
        self.args = args
        # FlashAttention 4's file cache of compiled kernels, read once when flash_attn.cute is imported (every FA4
        # import of the engine is inside a function and comes later): an engine's processes only, not every importer
        from simpleloop.tuning import cache as kernel_cache

        kernel_cache.enable_fa4_cache()
        # machine-dependent defaults and who decided each (config/settings.py; logged at the end)
        self.settings = machine_settings.Settings()
        self.startup: dict = {}  # seconds per start-up phase, and the GEMM choices' origin
        self.hf_config = hf_config or load_hf_config(args.model_path)
        # a layer split (``device_map``): several devices, the first one is the home device
        self.split = None
        if args.device_map:
            from simpleloop.distributed.layer_split import LayerSplit

            self.split = LayerSplit.from_args(args)
        self.device = self.split.devices[0] if self.split else _pick_device(args.device)
        # tensor parallelism (``tp_size``): a replica of the model per rank, rank 0's device is home
        self.tp = None
        if args.tp_size > 1:
            from simpleloop.distributed.tensor_parallel import TensorParallel

            self.tp = TensorParallel.from_args(args, self.device)
            self.device = self.tp.devices[0]
        self.bind_device()
        self.dtype = _pick_dtype(args.dtype, self.hf_config, self.device)
        # (process-wide: an engine built later with the other setting makes this one refuse to run, see
        # ``check_fused_kernels``)
        self._fused_setter = object()
        set_fused_kernels(not args.disable_fused_kernels, self._fused_setter)
        if self.split or self.tp:
            gemm.base_choices_only()  # (several devices: the GEMM choice of base-r4, see gemm.base_choices_only)

        model_cls = get_model_class(self.hf_config.get("architectures"))
        if self.tp:
            self.tp.check_model(model_cls)
        self.loop_spec: LoopSpec = model_cls.get_loop_spec(self.hf_config)
        allow = args.allow_untrained_loop_config
        # num_loops="auto": requests that set no depth have the depth head choose it (``depth_head_config``)
        self.default_auto = args.num_loops == "auto"
        self.depth_head_config = self._depth_head_config(model_cls)
        if self.default_auto and self.depth_head_config is None:
            raise ValueError("num_loops='auto' needs a depth head: the checkpoint's loop_config.depth_head, or "
                             "--depth-head")
        fixed = None if self.default_auto else args.num_loops
        # (only None means unset: num_loops=0 / max_loops=0 are refused, not replaced by the defaults)
        self.default_loops = self.loop_spec.check_loops(self.loop_spec.default_loops if fixed is None else fixed, allow)
        # KV slots are allocated for max_loops; requests may use any depth <= it.
        deepest = max(self.default_loops, self.depth_head_config.max_loops) if self.default_auto else self.default_loops
        self.max_loops = self.loop_spec.check_loops(deepest if args.max_loops is None else args.max_loops, allow,
                                                    "max_loops")
        if self.max_loops < self.default_loops:
            raise ValueError(f"max_loops={self.max_loops} < default num_loops={self.default_loops}")
        self._check_depth_head()
        kv_policy = self.loop_spec.check_kv_policy(args.kv_policy or self.loop_spec.default_kv_policy, allow)
        self.runtime = LoopRuntime(max_loops=self.max_loops, kv_policy=kv_policy,
                                   expert_precision=args.expert_precision, swiglu_math=args.swiglu_math,
                                   vision=not args.disable_vision, cuda_graph=not args.disable_cuda_graph)

        torch.manual_seed(args.seed)
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        try:
            # split: built on the CPU (empty parameters cost no memory), then placed layer by layer
            with torch.device("cpu" if self.split else self.device), (self.tp.building(0) if self.tp else contextlib.nullcontext()):
                self.model = model_cls(self.hf_config, self.runtime)
        finally:
            torch.set_default_dtype(prev_dtype)
        self.model.eval()
        if self.split:
            self.split.plan(self, self.model)
            self.split.place(self.model)
        t = time.perf_counter()
        self._head_tensors: dict = {}
        self._load_weights()
        if self.tp:
            self.tp.build_replicas(self, model_cls)
        self.depth_head = self._build_depth_head()
        self.startup["weights"] = time.perf_counter() - t

        self.cache_layout = self.model.cache_layout
        self.max_context_len = args.max_context_len or default_context_len(
            self.hf_config, getattr(model_cls, "default_context_cap", 1 << 17))
        set_max_positions(self.max_context_len)
        own = getattr(self.model, "attention_backend", None)
        dims = {d for slot in self.cache_layout.slots for d in (slot.head_dim, slot.v_dim)}
        self.attn_backend_name = resolve_attention_backend(args.attention_backend, self.device, self.dtype, own, dims)
        self._record_backend(own)
        if self.attn_backend_name == "trtllm" and self.device.index and not (self.split or self.tp):
            # (FlashInfer's TRT-LLM-gen library keeps a kernel for the device that used it first: an engine on another device
            # than device 0 launches a copy of its own, from its first check on. Loaded here from the shared library, a kernel
            # gave the engines on device 0 garbage, without an error. Several devices: ``DeviceSet.create_backends``)
            from simpleloop.distributed.layer_split import trtllm_per_device

            trtllm_per_device([self.device])
        self.page_size = args.page_size or PAGED_BACKENDS.get(self.attn_backend_name, 1)
        if self.attn_backend_name in PAGED_BACKENDS and self.page_size not in (16, 32, 64, 128):
            raise ValueError(f"attention backend {self.attn_backend_name!r} needs page_size in 16/32/64/128")
        self.settings.record("page_size", self.page_size, "argument" if args.page_size else "rule",
                             "" if args.page_size else f"{self.attn_backend_name}'s pages")
        self.families = kv_families(self.cache_layout, windowed=not args.disable_windowed_kv)
        if self.page_size > 1 and any(f.state_slots for f in self.families[1:]):
            # (their rows stay per token while family 0's pages are whole; the prefix cache cannot cut both alike)
            raise ValueError(f"page_size {self.page_size}: models with windowed state rows (conv states, "
                             f"{type(self.model).__name__}) need page_size 1")
        # side-stream prefill: off with several devices (a split replays its graphs as chains over
        # the devices, tensor parallelism one per rank: nothing runs beside them), else the caller's,
        # else measured on this machine, else by compute capability (config/settings.py)
        self.prefill_side_stream = machine_settings.resolve_side_stream(self, args)
        # CUDA graphs, decided here: the decode-step schedule depends on them (below; tensor parallelism without its
        # all-reduce kernel turns them off later)
        graphs = (self.device.type == "cuda" and not args.disable_cuda_graph
                  and backend_supports_cuda_graph(self.attn_backend_name)
                  and getattr(self.model, "supports_cuda_graph", True))
        # the decode-step schedule (``depth_schedule`` and its options), checked and resolved in place: before the KV
        # pool (stacked for stage steps) and cuBLASLt's overlap switch (config/settings.py)
        machine_settings.resolve_depth_schedule(self, args, graphs)
        if self.device.type == "cuda":
            from simpleloop.kernels import cublaslt

            # (cuBLASLt plans with a workspace: not beside a side stream)
            self.streams_overlap = bool(self.prefill_side_stream) or bool(args.stage_side_stream)
            cublaslt.streams_overlap(self.device.index or 0, self.streams_overlap)
        # (resolved once, in place, before the pools are sized: the scheduler and the graph
        # runner read the same args)
        args.chunked_prefill_size = machine_settings.resolve_chunked_prefill_size(
            self, args, windowed=len(self.families) > 1)
        if args.prefill_pack_tokens is None:
            args.prefill_pack_tokens = args.chunked_prefill_size
        if self.depth_head_config is not None:  # (a head pools the rows of the first prefill chunk)
            msg = dh.window_mismatch(self.depth_head_config, args.chunked_prefill_size)
            if msg:
                logger.warning("%s: %s", args.depth_head or "the checkpoint's depth head", msg)
        # the last layer of a prefill forward on the LM head's rows (model_executor/prune.py): checked before the
        # KV pools take the memory
        self.prune_final = self._check_prune_final(args)
        self.prune_attention = self._check_prune_attention()
        given = {k: getattr(args, k) for k in QUEUE_RULES}
        resolve_queue_rules(args, self.device)
        hopper = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] == 9
        self.settings.record("prefill_queue_rules", "/".join(str(getattr(args, k)) for k in QUEUE_RULES),
                             "argument" if all(v is not None for v in given.values()) else "rule",
                             "" if all(v is not None for v in given.values())
                             else ("compute capability 9" if hopper else "not compute capability 9"))
        self.slot_family = {s: g for g, f in enumerate(self.families) for s in f.kv_slots}
        self.state_family = {s: g for g, f in enumerate(self.families) for s in f.state_slots}
        # mixed graphs (CudaGraphRunner): for the decode pipeline of overlap scheduling, where
        # the scheduler uses mixed steps. ``prefill_mixed_step`` None: on GPUs of compute
        # capability 9 or newer where the scheduler does not use the side stream (B200: models
        # with state slots unless asked for, see Scheduler; H200: every model, the side stream is off there).
        # Several devices (a layer split, tensor parallelism; no side stream there either): mixed
        # graphs are chains over the devices or a graph per rank, as the other graphs; on request only.
        side_used = self.prefill_side_stream and not machine_settings.state_slots_keep_side_off(self, args)
        by_gpu = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 9
        self.mixed_graphs = ((args.prefill_mixed_step is True or (args.prefill_mixed_step is None and not side_used and by_gpu))
                             and (args.prefill_mixed_step is True or (not self.split and not self.tp))
                             and not args.speculative_algorithm and not args.disable_overlap_schedule
                             and not args.enable_mixed_chunk)
        self._record_mixed(side_used, by_gpu)
        # loop-split prefill slots (CudaGraphRunner, Scheduler): on with tensor parallelism unless asked otherwise
        self.prefill_split_loops = machine_settings.resolve_split_loops(self, args)
        # windowed families read by paged kernels use the KV page size; state-only ones are
        # read per token (conv windows), so their rows are not paged
        self.family_page_sizes = [self.page_size] + [self.page_size if f.kv_slots else 1 for f in self.families[1:]]
        self.state_ckpt = self._state_checkpoints()
        sizes = self.split.kv_capacity(self) if self.split else self._kv_capacity()
        self.req_to_token_pool = ReqToTokenPool(args.max_running_requests + 1, self.max_context_len, self.device,
                                                num_families=len(self.families))
        if self.split or self.tp:
            (self.split or self.tp).replicate_tables(self.req_to_token_pool)
        self.allocators, pool_rows = [], []
        for n, p in zip(sizes, self.family_page_sizes):
            alloc = PagedTokenToKVPoolAllocator(n, p, self.device) if p > 1 else TokenToKVPoolAllocator(n, self.device)
            self.allocators.append(alloc)
            pool_rows.append(alloc.size + p - 1)  # + page 0 (dummy token 0) when paged
        self.token_allocator = self.allocators[0]
        self.max_total_tokens = self.token_allocator.size
        self.family_capacity = [a.size for a in self.allocators]
        self.kv_map = None if len(self.families) == 1 else KVFamilyMap(
            self.slot_family, self.state_family, tuple(f.window for f in self.families))
        self.kv_pool = LoopKVPool(self.cache_layout, pool_rows[0], self.dtype, self.device,
                                  families=self.families, family_sizes=pool_rows,
                                  slot_devices=self.split.slot_devices(self.cache_layout) if self.split else None,
                                  stacked=args.depth_schedule != SYNC)
        if self.split:
            self.attn_backend = self.split.create_backends(self, self.attn_backend_name)
            self.split.install(self.model)
        elif self.tp:
            self.tp.create_pools(self, pool_rows)
            self.attn_backend = self.tp.create_rank_backends(self, self.attn_backend_name)
        else:
            self.attn_backend = create_attention_backend(self.attn_backend_name, self)
            # (the pruned layer's attention on the kept rows' queries: checked with ``prune_final``)
            self.attn_backend.kept_rows_attention = self.prune_attention
        self.loop_runner = self.tp.loop_runner() if self.tp else LoopRunner()
        self.sampler = Sampler(args.seed, self.device)
        self.stage = StageRunner(self) if args.depth_schedule != SYNC else None
        self.graph_runner = None
        if self.tp:
            if self.tp.create_kernel(self):
                self.tp.create_fusion(self)  # all-reduce + residual add + RMSNorm in one kernel at decode sizes
            else:
                graphs = False  # a graph per rank needs the all-reduce inside it

        # decode-size GEMM kernels: chosen at first use (the graphs' warm-up runs; the LM head here where
        # eager forwards would time it), from the cache file where it has the shape, saved once at the end
        # (kernels/gemm.py). The LM head's are chosen before the captures, so a start that times kernels
        # does all of it before or during them, as before this warm-up existed.
        with gemm.deferred_saves():
            t = time.perf_counter()
            self.startup["lm_head_shapes"] = self._warm_logits(graphs)
            self.startup["lm_head"] = time.perf_counter() - t
            if graphs:
                from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

                t = time.perf_counter()
                self.graph_runner = CudaGraphRunner(self)
                self.startup["graphs"] = time.perf_counter() - t
        self._record_after_graphs()
        self.startup.update(gemm_timed=gemm.STATS["timed"], gemm_timed_seconds=gemm.STATS["timed_seconds"],
                            gemm_cached=gemm.STATS["cached"], total=time.perf_counter() - t_start)
        logger.info(
            "loaded %s: %s, loops default=%d max=%d, kv tokens=%d (page %d)%s, attention=%s, cuda graphs=%s, "
            "side-stream prefill=%s%s",
            type(self.model).__name__,
            self.cache_layout.summary(),
            self.default_loops,
            self.max_loops,
            self.max_total_tokens,
            self.page_size,
            "".join(f", window {f.window}: {n} rows" for f, n in zip(self.families[1:], self.family_capacity[1:])),
            self.attn_backend_name,
            self.graph_runner is not None,
            self._side_stream_summary(),
            f", layer split: {self.split.describe()}" if self.split
            else f", tensor parallel: {self.tp.describe()}" if self.tp else "",
        )
        su = self.startup
        if self.device.type == "cuda":
            logger.info("start-up %.1fs: weights %.1fs, graphs %.1fs, LM-head warm-up %.2fs (%d sizes); decode-size GEMMs "
                        "(process so far): %d shapes from the cache, %d timed (%.1fs)", su["total"], su["weights"],
                        su.get("graphs", 0.0), su["lm_head"], su["lm_head_shapes"], su["gemm_cached"], su["gemm_timed"],
                        su["gemm_timed_seconds"])

    # ------------------------------------------------------- start-up decisions
    def _record_backend(self, own: str | None) -> None:
        args, st = self.args, self.settings
        if own is not None:
            st.record("attention_backend", own, "fixed", "the model's own attention")
        elif args.attention_backend != "auto":
            st.record("attention_backend", self.attn_backend_name, "argument")
        else:
            cap = machine_settings.capability(self.device)
            why = ("no GPU, not fp16 / bf16, or a head size no GPU kernel here takes"
                   if self.attn_backend_name == "torch_native"
                   else f"trtllm-gen kernels on compute capability {cap[0]}.{cap[1]}" if self.attn_backend_name == "trtllm"
                   else "a head size FlashInfer has no kernel for: FlashAttention 4" if self.attn_backend_name == "fa4"
                   else f"FlashInfer on compute capability {cap[0]}.{cap[1]}" if cap else "")
            st.record("attention_backend", self.attn_backend_name, "rule", why)

    def _record_mixed(self, side_used: bool, by_gpu: bool) -> None:
        args = self.args
        if args.prefill_mixed_step is not None:
            src = "argument"
            why = "" if self.mixed_graphs == bool(args.prefill_mixed_step) else "not with these features"
        elif self.split or self.tp:
            src, why = "fixed", "several devices: on request only"
        elif args.speculative_algorithm or args.disable_overlap_schedule or args.enable_mixed_chunk:
            src, why = "fixed", "overlap scheduling only"
        elif side_used:
            src, why = "rule", "the side stream takes fresh prompts"
        else:
            cap = machine_settings.capability(self.device)
            src = "rule"
            why = (f"compute capability {cap[0]}.{cap[1]} {'>=' if by_gpu else '<'} 9" if cap else "no GPU")
        self.settings.record("prefill_mixed_step", self.mixed_graphs, src, why)

    def _record_after_graphs(self) -> None:
        """What the graph runner made of the decisions, the kernel modules' choices, the rest."""
        args, st = self.args, self.settings
        gr = self.graph_runner
        d = st.decisions.get("prefill_side_stream")
        # (what the scheduler will do: the graph runner's side stream, for models with state slots only when asked for)
        used = (gr is not None and gr.side_stream is not None and not machine_settings.state_slots_keep_side_off(self, args)
                and not args.enable_mixed_chunk)
        if d is not None and d.value and not used:  # asked for (or by rule), but nothing can run it here
            why = machine_settings.side_stream_blocker(self, args) or ("no CUDA graphs" if gr is None else "no prefill graphs")
            st.record("prefill_side_stream", False, "fixed", why + (" (asked for)" if d.source == "argument" else ""))
        if "prefill_mixed_step" in st and st["prefill_mixed_step"].value and not (gr is not None and gr.mixed_ok):
            st.record("prefill_mixed_step", False, "fixed", "no mixed graphs with this backend or batch bound")
        d = st.decisions.get("prefill_split_loops")
        if d is not None and d.value and not (gr is not None and gr.split_graphs):  # (on, but nothing to split here)
            why = ("no CUDA graphs" if gr is None else "no prefill graphs" if not gr.prefill_ok
                   else "no prefill bucket of 512 tokens or more")
            st.record("prefill_split_loops", False, "fixed", why + (" (asked for)" if d.source == "argument" else ""))
        st.record("cuda_graph_max_bs", *graph_limit_decision(args, gr))
        st.record("max_total_tokens", self.max_total_tokens, "argument" if args.max_total_tokens else "rule",
                  "" if args.max_total_tokens else f"{args.mem_fraction_static} of the free GPU memory"
                  if self.device.type == "cuda" else "no GPU")
        from simpleloop.managers.scheduler import default_refill_min

        if args.prefill_refill_min is not None:
            st.record("prefill_refill_min", args.prefill_refill_min, "argument")
        else:
            st.record("prefill_refill_min", default_refill_min(args.max_running_requests), "rule",
                      f"running bound {args.max_running_requests}")
        if any(hasattr(m, "swiglu_approx") for m in self.model.modules()):
            from simpleloop.models.inkling2 import resolve_swiglu_approx

            approx = resolve_swiglu_approx(args.swiglu_math, self.device)
            if args.swiglu_math != "auto":
                src, why = "argument", ""
            elif os.environ.get("SIMPLELOOP_SWIGLU_MATH"):
                src, why = "environment", "SIMPLELOOP_SWIGLU_MATH"
            else:
                cap = machine_settings.capability(self.device)
                src, why = "rule", (f"validated on compute capability {cap[0]}" if approx else "not validated here")
            st.record("swiglu_math", "approx" if approx else "exact", src, why)
        if self.tp or self.split:
            st.record("tensor_parallel", self.tp.describe() if self.tp else f"layer split: {self.split.describe()}",
                      "argument")
        for name, d in machine_settings.kernel_report(self).items():
            st.decisions[name] = d

    def _warm_logits(self, graphs: bool = False) -> int:
        """Run the LM head on 1 .. ``gemm.MAX_M`` rows once, so that its small-M GEMM kernel is
        chosen for each of those sizes now (from the cache file, else by timing). The graphs'
        warm-up covers the decode batch sizes only, and an eager prefill of a few requests
        computes logits for M = its request count: without this, the first prefill of 3 or 7
        requests stalls every running request while the candidates are timed (B200, Dory /
        Nanbeige over HTTP, shared prefixes: two such stalls in the first second, 0.3 s). Every
        caller gets it (it was the HTTP server's own warm-up); with the cache it costs
        milliseconds. Returns the number of sizes newly chosen.

        Not for a one-device engine with CUDA graphs (``graphs``) without speculative decoding: there
        an eager prefill's logits run cuBLAS for a row count not chosen yet instead of timing it
        (``gemm.no_tuning``), and the decode graphs' warm-up chooses the LM head's kernel for their
        batch sizes. The other 25 row
        counts were timed for nothing at a first start: 4.3 s on B200 (Dory, with the cuBLASLt
        candidate from 16 rows), the costliest shapes of the start-up's GEMM timing."""
        from simpleloop.kernels import gemm

        if self.device.type != "cuda" or not gemm._ENABLED or self.args.disable_fused_kernels:
            return 0
        if self._times_at_start_up_only(graphs) and not self.args.speculative_algorithm:
            return 0  # (speculative decoding: eager verification forwards compute logits of any row count)
        cfg = self.hf_config
        hidden = cfg.get("hidden_size") or (cfg.get("text_config") or {}).get("hidden_size")
        if not hidden:
            return 0
        before = len(gemm.tuned_choices())
        try:
            with torch.no_grad():
                for m in range(1, gemm.MAX_M + 1):
                    self.model.compute_logits(torch.zeros(m, hidden, dtype=self.dtype, device=self.device))
            torch.cuda.synchronize(self.device)
        except Exception:  # noqa: BLE001 - a model whose logits need more than hidden states: chosen at first use
            logger.warning("could not warm the LM head's small-batch GEMMs", exc_info=True)
        return len(gemm.tuned_choices()) - before

    def _side_stream_summary(self) -> str:
        on = self.graph_runner is not None and self.graph_runner.side_stream is not None
        d = self.settings.decisions.get("prefill_side_stream")
        tag = ""
        if d is not None and on == bool(d.value) and d.source in ("rule", "measured"):
            tag = " (by GPU)" if d.source == "rule" else " (measured)"
        return ("on" if on else "off") + tag

    def family_of_window(self, window: int | None) -> int:
        """KV family of the slots with this sliding window (0 when windows are not split off)."""
        if window is None or len(self.families) == 1:
            return 0
        return next(g for g, f in enumerate(self.families) if f.window == window and f.kv_slots)

    def table_for_window(self, window: int | None) -> torch.Tensor:
        """``req_to_token`` table of the KV slots with this sliding window."""
        return self.req_to_token_pool.tables[self.family_of_window(window)]

    @property
    def vocab_size(self) -> int:
        """Width of the logits (some checkpoints pad the embedding beyond it)."""
        return int(getattr(self.model, "logits_size", None) or self.hf_config.vocab_size)

    def bind_device(self) -> None:
        """Make the engine's (home) device the calling thread's current CUDA device. Kernel launches (Triton),
        events and streams that name no device follow the thread's current device, which starts at device 0 in
        every thread: an engine on another device (``device="cuda:1"``) is built and driven with its own current
        (here while it is built, inside ``Engine``'s ``device_scope``; the HTTP server's engine thread, which only
        steps this engine, binds for good)."""
        dev = self.device
        if dev.type == "cuda" and dev.index is not None and torch.cuda.current_device() != dev.index:
            torch.cuda.set_device(dev)

    def device_scope(self):
        """The engine's device as the thread's current CUDA device within the block; the caller's is restored after
        (``Engine.generate``: the caller's own "cuda" tensors stay on the device they chose)."""
        dev = self.device
        if dev.type == "cuda" and dev.index is not None:
            return torch.cuda.device(dev)
        return contextlib.nullcontext()

    @property
    def input_vocab_size(self) -> int:
        """Rows of the input embedding: the token ids a prompt may hold without indexing past it. It can exceed the
        logits' width (Inkling 2 pads its embedding to 201024 rows, its logits to 200058); the rows past the width hold
        no token of the tokenizer (its special and image tokens are below it)."""
        return int(getattr(self.model, "input_vocab_size", None) or self.hf_config.vocab_size)

    def _load_weights(self, model=None) -> None:
        """Weights for ``model`` (the runner's; a tensor-parallel rank's replica). A depth head's tensors
        (``depth_head.*``) are not the model's: they are kept for ``_build_depth_head``."""
        model = self.model if model is None else model
        if self.args.load_format == "dummy":
            model.init_dummy_weights(self.args.seed)
            return

        def tensors():
            for name, t in iterate_safetensors(resolve_model_path(self.args.model_path)):
                if name.startswith(dh.PREFIX):
                    self._head_tensors[name] = t
                else:
                    yield name, t

        with torch.no_grad():
            model.load_weights(tensors())

    # ----------------------------------------------------------- depth head
    def _depth_head_config(self, model_cls):
        """The depth head's configuration: ``depth_head`` (a head file) if given, else the checkpoint's
        ``loop_config.depth_head``, else None; ``depth_head_tau`` replaces its threshold. A model that does
        not expose its loop block's output (Inkling 2) is refused one."""
        import dataclasses

        args = self.args
        if args.depth_head:
            cfg, self._head_file_tensors = dh.read_head_file(args.depth_head)
        else:
            self._head_file_tensors = None
            cfg = dh.checkpoint_head_config(self.hf_config, self.loop_spec.max_loops)
        if cfg is not None and args.depth_head_tau is not None:
            cfg = dataclasses.replace(cfg, tau=args.depth_head_tau)
        if cfg is not None and model_cls.loop_output is LoopCausalLM.loop_output:
            src = f"depth head {args.depth_head}" if args.depth_head else "the checkpoint's depth head"
            raise ValueError(f"{src}: {model_cls.__name__} does not expose its loop block's output, so it serves "
                             "no depth head (num_loops='auto')")
        if cfg is not None:
            self.loop_spec.check_loops(cfg.max_loops, args.allow_untrained_loop_config)
            self.loop_spec.check_loops(cfg.k_min, args.allow_untrained_loop_config)
        return cfg

    def _check_depth_head(self) -> None:
        """Refuse at start-up a depth head this engine cannot run; the first automatic request would
        otherwise fail inside the engine loop. (A head whose deepest choice exceeds max_loops is capped.)"""
        cfg, args = self.depth_head_config, self.args
        if cfg is None:
            return
        src = f"depth head {args.depth_head}" if args.depth_head else "the checkpoint's depth head"
        if self.max_loops < cfg.k_min:
            raise ValueError(f"{src}: its floor k_min={cfg.k_min} exceeds max_loops={self.max_loops}, so it could "
                             f"choose no depth; start with --max-loops {cfg.k_min} or more (requests may still ask "
                             "for fewer loops)")
        if args.load_format == "dummy" and not args.depth_head:
            raise ValueError("load_format='dummy' reads no tensors, so the checkpoint's depth head "
                             "(loop_config.depth_head) would have none: pass a head file with --depth-head")
        if self._head_file_tensors is not None:
            self._check_head_tensors(self._head_file_tensors, src)

    def _check_head_tensors(self, tensors: dict, src: str) -> None:
        missing = [dh.PREFIX + n for n in ("weight", "bias") if dh.PREFIX + n not in tensors]
        if missing:
            raise ValueError(f"{src}: no {' or '.join(missing)} tensor")
        width, hidden = tensors[dh.PREFIX + "weight"].shape[-1], self.hf_config.get("hidden_size")
        if hidden is not None and width != 2 * hidden:
            raise ValueError(f"{src}: it reads {width} features, this model's pooled loop-block output has "
                             f"2 x {hidden} (a head trained for another model?)")

    def _build_depth_head(self):
        cfg = self.depth_head_config
        if cfg is None:
            return None
        tensors = self._head_file_tensors if self._head_file_tensors is not None else self._head_tensors
        self._head_file_tensors = None
        self._head_tensors = {}
        if not tensors:
            raise ValueError("the checkpoint declares loop_config.depth_head but holds no depth_head.* tensors")
        self._check_head_tensors(tensors, f"depth head {self.args.depth_head}" if self.args.depth_head
                                 else "the checkpoint's depth head")
        hidden = tensors[dh.PREFIX + "weight"].shape[-1] // 2
        head = dh.DepthHead(cfg, hidden, self.device)
        head.load_tensors(tensors)
        if cfg.max_loops > self.max_loops:
            logger.warning("depth head: its deepest choice %d exceeds max_loops=%d; automatic depths are capped "
                           "there (start with --max-loops %d for its full range)", cfg.max_loops, self.max_loops,
                           cfg.max_loops)
        return head

    @torch.no_grad()
    def forward_decide(self, fb: ForwardBatch):
        """The first pass of an automatic-depth prefill: embeddings, prelude and the loop block's first pass
        over ``fb`` (writing that pass's KV), then the depth head on each request's rows. Returns (state,
        continue-scores [B, K - k_min] on the host). ``forward_resume`` goes on from the state."""
        head = self.depth_head
        if fb.sparse_rows:  # (``select`` and ``Scheduler._release_probe`` take every token's rows to be its own)
            raise NotImplementedError("automatic depth over a sparse forward (checkpointed state rows): build it "
                                      "dense (build_forward_batch without sparse)")
        if fb.attn_metadata is None:
            self.attn_backend.init_forward_metadata(fb)
        with self.eager_gemms():
            state = self.loop_runner.run_loops(self.model, fb, 0, head.cfg.decision_pass)
            scores = head.scores(self.model.loop_output(state), fb.extend_lens)
        return state, scores.cpu()

    @torch.no_grad()
    def forward_resume(self, fb: ForwardBatch, state, rows: list[int], depths: list[int]) -> torch.Tensor:
        """The rest of a prefill that ``forward_decide`` began: requests ``rows`` of ``fb`` (in that order) at
        ``depths`` (non-increasing) run on from the decision pass to their own depth, then the coda. Returns
        the float32 logits of each one's last token. The other requests of ``fb`` stop here (their KV of the
        first pass stays written)."""
        start = self.depth_head.cfg.decision_pass
        sub, idx = fb.select(rows, depths)
        if idx is not None:
            state = {k: v if v is None else v.index_select(0, idx) for k, v in state.items()}
        if sub.attn_metadata is None:
            self.attn_backend.init_forward_metadata(sub)
        with self.eager_gemms():
            hidden = self.loop_runner.run_from(self.model, sub, state, start)
            last = h2d([s + n - 1 for s, n in zip(sub.extend_start_loc, sub.extend_lens)], torch.int64, hidden.device)
            return self.model.compute_logits(hidden[last]).float()

    def _check_prune_final(self, args) -> bool:
        """Whether eager prefill forwards of at least ``prune.MIN_TOKENS`` tokens run the last layer's o_proj / MLP
        on the LM head's rows only: a model that supports it, on one CUDA device in bf16 with FlashInfer, where
        ``prune.check`` finds every kernel of the pruned layer bit-equal to the full forward's."""
        from simpleloop.kernels import has_flashinfer

        name = "prune_final_layer"
        model = self.model
        if not (prune.ENABLED and getattr(model, "prunes_final_layer", False) and self.device.type == "cuda"
                and self.dtype == torch.bfloat16 and not self.split and not self.tp and fused_kernels_enabled()
                and has_flashinfer() and not args.speculative_algorithm):
            self.settings.record(name, False, "rule", "not on this engine (model, device, dtype, several devices, "
                                 "speculative decoding or SIMPLELOOP_PRUNE_FINAL=0)")
            return False
        shapes, hidden, inter, eps = model.prune_shapes()
        tokens = tuple(sorted({prune.MIN_TOKENS, int(args.chunked_prefill_size), *prune.CHECK_TOKENS}))
        ok, why = prune.check(shapes, hidden, inter, eps, self.device, tokens, model.prune_row_ops())
        if not ok:
            logger.warning("prefill forwards run the last layer on every row: %s", why)
        return self.settings.record(name, ok, "rule", f"from {prune.MIN_TOKENS} tokens; kernels bit-equal at "
                                    f"{'/'.join(map(str, tokens))} tokens" if ok else why)

    def _check_prune_attention(self) -> bool:
        """Whether the pruned final layer's attention runs on the kept rows' queries alone (the trtllm backend's
        ``forward_kept``), where ``kept_rows_exact`` finds each request's last row bit-equal to the whole call's."""
        name = "prune_final_attention"
        if not self.prune_final:
            return self.settings.record(name, False, "rule", "no final-layer pruning on this engine")
        asks = getattr(self.model, "prunes_final_attention", False)
        if not (prune.ATTENTION and asks and self.attn_backend_name == "trtllm"):
            return self.settings.record(name, False, "rule", "not on this engine (attention backend other than trtllm, "
                                        "a model whose pruned layer attends for every row, or SIMPLELOOP_PRUNE_ATTN=0)")
        from simpleloop.attention.trtllm_backend import kept_rows_exact
        from simpleloop.layers.attention import LoopAttention

        layer = next(m for m in self.model.modules() if isinstance(m, LoopAttention))
        ok, why = kept_rows_exact(layer.num_heads, layer.num_kv_heads, layer.head_dim, self.page_size, self.device)
        torch.cuda.empty_cache()
        if not ok:
            logger.warning("the pruned final layer attends for every row: %s", why)
        return self.settings.record(name, ok, "rule", "the last rows' query blocks bit-equal to the whole call's"
                                    if ok else why)

    def _state_checkpoints(self) -> StateCheckpoints | None:
        """The checkpointed-rows rule (``mem_cache/state_rows.py``) for the state-only windowed families,
        or None (no such family, or ``state_checkpoint_stride`` 0)."""
        args = self.args
        if getattr(self.model, "sparse_state_rows_only", False):
            # rows too large to keep per token: every extend forward sparse, no checkpoints (``state_rows``)
            name = type(self.model).__name__
            if args.speculative_algorithm:
                raise ValueError(f"{name}: speculative decoding verifies drafts at positions whose state rows this "
                                 "model does not keep (its rows are kept at each request's last two positions)")
            if args.disable_windowed_kv:
                raise ValueError(f"{name}: its state rows need their windowed families (no disable_windowed_kv)")
            fams = tuple(g for g, f in enumerate(self.families)
                         if g and f.state_slots and not f.kv_slots and self.family_page_sizes[g] == 1)
            if len(fams) != sum(1 for f in self.families[1:] if f.state_slots):
                raise ValueError(f"{type(self.model).__name__}: its state rows need state-only families of page size 1")
            return StateCheckpoints(NO_CHECKPOINTS, 0, fams, {g: self.families[g].window for g in fams}, always=True)
        fams = tuple(g for g, f in enumerate(self.families)
                     if g and f.state_slots and not f.kv_slots and self.family_page_sizes[g] == 1
                     and args.state_checkpoint_stride > f.window)
        if not fams or not args.state_checkpoint_stride:
            return None
        return StateCheckpoints(args.state_checkpoint_stride, args.state_dense_tokens, fams,
                                {g: self.families[g].window for g in fams})

    def forward_rows(self, g: int, tokens: int, requests: int) -> int:
        """At most how many rows of KV family ``g`` a scheduler prefill forward of up to ``tokens`` tokens
        over up to ``requests`` requests takes (page size 1; checkpointed rows: ``state_rows``)."""
        ck = self.state_ckpt
        if ck is None or g not in ck.windows:
            return tokens
        return max(min(tokens, ck.dense_tokens), ck.forward_rows(g, tokens, requests))

    def least_window_rows(self, g: int, chunk: int) -> int:
        """Rows of windowed family ``g`` with which a prompt can be computed when nothing else holds any, ``chunk`` tokens
        at a time: the window of its cached prefix (locked until its own rows hold one:
        ``Scheduler._drop_stale_window_locks``), its own window, a chunk, and the pages these begin and end in."""
        p = self.family_page_sizes[g]
        return 2 * max(self.families[g].window, p) + self.forward_rows(g, chunk, 1) + 4 * p

    def _kv_capacity(self) -> list[int]:
        """Rows per KV family: family 0 gets what the windowed families leave of the budget."""
        args, fams = self.args, self.families
        size = torch.empty((), dtype=self.dtype).element_size()
        per = [f.bytes_per_token(self.cache_layout, size) for f in fams]
        budget = None
        if args.max_total_tokens is not None:
            n0 = args.max_total_tokens
        elif self.device.type != "cuda":
            n0 = 16384
        else:
            # (tensor parallelism: every rank holds its share of the K/V of every token)
            free = self.tp.free_memory() if self.tp else torch.cuda.mem_get_info(self.device)[0]
            budget = free * args.mem_fraction_static
            budget -= table_excess_bytes(args, self.max_context_len, len(fams))
        if len(fams) == 1:
            return [n0 if budget is None else max(int(budget // per[0]), 1024)]
        least = [self.least_window_rows(g, args.chunked_prefill_size) for g in range(1, len(fams))]
        if args.windowed_kv_ratio is not None:
            r = args.windowed_kv_ratio
            if budget is not None:
                n0 = int(budget // (per[0] + r * sum(per[1:])))
            rows = [int(r * n0) for _ in fams[1:]]
            split = any(n < m for n, m in zip(rows, least))
        else:
            # every running request at a full window and its drafts, a prefill chunk in flight
            # and one more chunk for the prefix cache's copies (prompts just prefilled)
            spec = args.speculative_num_draft_tokens if args.speculative_algorithm else 0
            reqs = args.max_running_requests
            rows = [reqs * (f.window + 2 * p + spec) + 2 * self.forward_rows(g, args.chunked_prefill_size, reqs) + p
                    for g, (f, p) in enumerate(zip(fams[1:], self.family_page_sizes[1:]), start=1)]
            if budget is not None:
                win_bytes = sum(n * b for n, b in zip(rows, per[1:]))
                if win_bytes > WINDOW_POOL_MAX_FRACTION * budget:
                    rows = [int(n * WINDOW_POOL_MAX_FRACTION * budget / win_bytes) for n in rows]
            split = True
        rows = [max(n, m) for n, m in zip(rows, least)]  # (never fewer than one prompt alone may need)
        if budget is not None and split:
            # (a family whose share is more rows than family 0 then has tokens: a long window such as IQuest-
            # Coder-V1-40B-Loop-Thinking's 8192, or a 64-token one with little free memory or a large running
            # bound, shares the budget with family 0 instead of leaving its clipped bytes unused)
            n0 = share_kv_budget(rows, [[b] for b in per], [budget]) if per[0] else args.max_running_requests * self.max_context_len
        n0 = max(n0, 1024) if budget is not None else n0
        # a windowed family never holds more rows than family 0 has tokens
        return [n0] + [min(n, n0) for n in rows]

    def check_fused_kernels(self) -> None:
        """Raise if an engine built after this one in the process changed the fused-kernel switch
        (``disable_fused_kernels``), which this engine's eager forwards read."""
        check_fused_kernels(not self.args.disable_fused_kernels, self._fused_setter)

    @torch.no_grad()
    def forward(self, fb: ForwardBatch, extend_slot: int | None = None, logits_rows: torch.Tensor | None = None,
                raw_logits: bool = False) -> torch.Tensor:
        """Return float32 logits: [B, V] (``logits_mode="last"``) or [T, V] ("all"); with
        ``logits_rows`` (int64 token indices on the device, mode "all") those rows only.
        ``extend_slot``: a verification batch whose requests may span several slots of that
        many tokens in an extend graph (``CudaGraphRunner.extend_shape``). ``raw_logits``: a
        decode step's logits in the LM head's dtype (``run_decode_step``), for a caller that
        widens them only where it needs to (``Sampler.sample``); other forwards stay float32."""
        self.check_fused_kernels()
        replay = self._graph_route(fb, extend_slot, logits_rows)
        if replay is not None:
            out = replay()
            return out if raw_logits else out.float()
        self.attn_backend.init_forward_metadata(fb)
        if fb.forward_mode == ForwardMode.DECODE:
            with self.eager_gemms():
                out = self.run_decode_step(fb)
            return out if raw_logits else out.float()
        return EagerForward(self, fb, logits_rows).run()

    def _times_at_start_up_only(self, graphs: bool) -> bool:
        """Whether the engine times GEMM shapes (``kernels/gemm.py``) at start-up only: one device, with CUDA graphs."""
        return graphs and not (self.split or self.tp)

    def eager_gemms(self):
        """The context of the GEMMs whose row count an eager forward chooses: a prefill's (its logits: the request count; its
        layers: the tokens behind a prefix-cache hit, any number up to the few hundred that are timed at all), and a decode
        or stage step past the graphs (its depths make row counts of any size, a loop's prefix or a stage part).
        Where the shapes are timed at start-up only, a new one runs cuBLAS here (``gemm.no_tuning``): timed while requests
        wait, it stalled them all, and beside a full KV pool the timings ran out of memory (TML, 512 requests at depths 1-5
        under carry: 76 shapes in 7 steps, one of them 7 s; Dory, 250 prompts behind cached prefixes: 1,080 shapes). Other
        engines time a shape at first use: without graphs every decode step is eager, and on several devices batches that
        mix depths always are."""
        return gemm.no_tuning() if self._times_at_start_up_only(self.graph_runner is not None) else contextlib.nullcontext()

    def _graph_route(self, fb: ForwardBatch, extend_slot: int | None = None,
                     logits_rows: torch.Tensor | None = None) -> Callable[[], torch.Tensor] | None:
        """The CUDA graph that serves ``forward(fb, extend_slot, logits_rows)``, as a function that replays it and
        returns the logits (a decode graph's in the LM head's dtype); None: ``forward`` runs ``fb`` eagerly. The one
        routing rule of ``forward`` and ``prefill_pieces``, so that a refill forward is cut into pieces exactly where
        ``forward`` would run it eagerly."""
        gr = self.graph_runner
        if gr is None:
            return None
        if gr.can_run(fb):
            return lambda: gr.replay(fb)
        # (image rows, fb.mm: the prefill and mixed graphs' overlays take them; else eager)
        if gr.can_run_prefill(fb):
            return lambda: gr.replay_prefill(fb)
        if fb.mixed_split is not None and gr.can_run_mixed(fb):
            return lambda: gr.replay_mixed(fb)
        if gr.can_run_prefix(fb):  # (one prompt behind cached KV: a mixed graph without decode rows)
            return lambda: gr.replay_mixed(fb)
        chunk = gr.chunk  # several requests, or one behind cached KV (model_executor/chunk_graph.py)
        if chunk is not None and logits_rows is None and chunk.can_run(fb):
            return lambda: chunk.replay(fb)
        if (fb.forward_mode == ForwardMode.TARGET_VERIFY and fb.logits_mode == "all" and fb.mm is None
                and fb.num_loops[0] == fb.num_loops[-1]):
            shape = gr.extend_shape(fb, extend_slot)  # verification blocks: bs x n tokens
            if shape is not None:
                def verify() -> torch.Tensor:
                    hidden = self.model.coda(gr.replay_extend(fb, 0, fb.num_loops[0], shape=shape), fb)
                    return self.model.compute_logits(hidden if logits_rows is None else hidden[logits_rows]).float()

                return verify
        return None

    def prefill_pieces(self, fb: ForwardBatch) -> "EagerForward | None":
        """``forward`` of prefill batch ``fb`` (last-token logits) in pieces cut at its loop boundaries
        (``EagerForward.launch``), where ``forward`` would run it eagerly over two loops or more; None where a graph
        serves it (``_graph_route``), for one loop, and with several devices."""
        if (self.split or self.tp or fb.forward_mode != ForwardMode.EXTEND or fb.logits_mode != "last"
                or fb.mixed_split is not None or max(fb.num_loops) < 2 or self._graph_route(fb) is not None):
            return None
        return EagerForward(self, fb)

    @torch.no_grad()
    def forward_loops(self, fb: ForwardBatch, start: int, stop: int, state=None):
        """Loops ``[start, stop)`` over ``fb`` (``LoopRunner.run_loops``); returns the state."""
        if self.graph_runner is not None:
            shape = self.graph_runner.extend_shape(fb)
            if shape is not None:
                return self.graph_runner.replay_extend(fb, start, stop, state, shape)
        if fb.attn_metadata is None:
            self.attn_backend.init_forward_metadata(fb)
        return self.loop_runner.run_loops(self.model, fb, start, stop, state)

    def run_decode_step(self, fb: ForwardBatch) -> torch.Tensor:
        """One token per request, attention metadata already set (also the graph body). The logits in the LM head's
        dtype: the decode graphs keep no float32 copy of them (``forward``'s ``raw_logits``; B200, Nanbeige at batch
        64: an 8 us kernel and a 42 MB buffer per graph)."""
        hidden = self.loop_runner.run(self.model, fb)
        return self.model.compute_logits(hidden)
