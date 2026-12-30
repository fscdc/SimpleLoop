"""Start-up compilation of the Triton kernel variants that serving would otherwise compile on first use.

Triton compiles one binary per specialization of a kernel's arguments: besides the constexprs and the launch options,
every integer argument is specialized on whether it equals 1 (then a constant) and whether it is divisible by 16, and
every pointer on 16-byte alignment. An integer that follows the batch (a token count, a count of query blocks or of
expert tiles) therefore gives one kernel several binaries, and the start-up's own runs (weight warm-ups, graph
captures) reach only the classes of their shapes. A binary they miss is compiled while requests wait: 0.5-1.9 s per
variant on B200 with an empty Triton cache, a few ms with a warm one (docs: design/autotuning.md, "Triton kernel
variants").

``recording()`` notes, while the engine starts, one launch per configuration (the arguments other than the listed
ones, as Triton specializes them; constexprs and launch options by value) of every kernel of ``VARYING``, the kernels
whose binaries a batch's shape picks in eager forwards (from a cold-cache inventory of the benchmark cells on B200 and
H200). ``compile_recorded()`` then compiles, for each noted launch, every class of the listed arguments
(``JITFunction.warmup``: compiled, not launched; in a thread pool, whose compiles overlap) and loads them onto the
device (``load_compiled``: a first launch loads its binary otherwise, and a load waits for the device's queue). The
kernels and the binaries a batch runs are unchanged; only the time they are compiled and loaded moves. Where a
constexpr follows the tokens too (Hopper's expert routing, ``moe_align``: block size and path), the engine has the
model run those kernels for forwards up to the chunk size before (``warm_up_prefill_kernels``).
``SIMPLELOOP_JIT_VARIANTS=0`` turns both off.

Arguments are listed rather than found (any integer the start-up saw in several classes): found ones also took the
decode graphs' token counts, whose captures already reach every class a configuration meets, and their combinations
tripled the variants to compile (151 instead of 50 on B200, 31.1 s instead of 9.7 s on an empty cache) for none that
serving met."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import logging
import os
import threading
import time

import torch

logger = logging.getLogger(__name__)

# Kernels with integer arguments that follow the batch in eager forwards, "module:qualname" -> {argument: classes to
# compile}, the classes "1" (equal to 1), "d" (divisible by 16) and "n" (neither).
VARYING: dict[str, dict[str, str]] = {
    # staggered prefill attention: TP (rows of the bias table per head, from the tokens and requests), MBS (query
    # blocks of the longest request)
    "simpleloop.kernels.rel_bias_attention_triton:_rel_attn_stag_kernel": {"TP": "dn", "MBS": "1dn"},
    "simpleloop.kernels.rel_bias_attention_triton:_rel_attn_tma_kernel": {"MBS": "1dn"},
    "simpleloop.kernels.rel_bias_attention_triton:_stag_table_kernel": {"TP": "dn", "ROWS": "dn"},
    "simpleloop.kernels.rel_bias_attention_triton:_merge_far_kernel": {"T": "dn", "s_lfh": "dn"},
    # attention residuals over token tiles
    "simpleloop.kernels.inkling_triton:_attn_res_tile_kernel": {"T": "dn"},
    # Inkling's fp32 GEMMs on bf16 tensor cores (router past ROUTER_GEMV_MAX_TOKENS, message gates' up projection past
    # MSG_TRITON_MAX_TOKENS): M, the forward's rows; an eager forward of mixed depths has few at its deep loops (TML:
    # 9-15 rows with 16-row tiles, which no start-up run reaches, 0.4-0.6 s each on an empty cache)
    "simpleloop.kernels.split3:_gemm_split3_kernel": {"M": "dn"},
    # the TRT-LLM-gen MoE's glue: CTAs of the expert GEMMs (from the routed rows per expert), tokens (the routing and
    # placement of up to 64 tokens: a prompt's rest behind a prefix-cache hit)
    "simpleloop.kernels.trtllm_moe:_route_place_kernel": {"T": "dn", "ctas": "dn"},
    "simpleloop.kernels.trtllm_moe:_bmm_offsets_kernel": {"ctas": "1dn"},
    "simpleloop.kernels.trtllm_moe:_swiglu_quant_kernel": {"ctas": "1dn"},
    "simpleloop.kernels.trtllm_moe:_swiglu_nvfp4_rows_kernel": {"ctas": "1dn"},
    # Hopper's MoE (block_quant_moe: byte-code and 4-bit experts): moe_align over the routed rows (tk) into blocks
    # (nblk), the activation rows gathered in that order (cap positions, num_valid rows), rows quantized (R)
    "simpleloop.kernels.inkling_triton:_align_count_kernel": {"tk": "dn"},
    "simpleloop.kernels.inkling_triton:_align_offsets_kernel": {"tk": "dn", "nblk": "dn"},
    "simpleloop.kernels.inkling_triton:_align_place_kernel": {"tk": "dn"},
    "simpleloop.kernels.inkling_triton:_moe_hist_kernel": {"tk": "dn"},  # (moe_align's chunked path: programs G)
    "simpleloop.kernels.inkling_triton:_moe_offsets_kernel": {"G": "dn", "nblk": "dn"},
    "simpleloop.kernels.inkling_triton:_moe_place_kernel": {"tk": "dn"},
    "simpleloop.kernels.block_quant_moe:_gather_rows_kernel": {"cap": "dn", "num_valid": "dn"},
    "simpleloop.kernels.block_quant_moe:_quant_rows_chunked_kernel": {"R": "dn"},
    # dense models: the prefill rope + KV store over whole heads (from ROPE_WIDE_FROM tokens)
    "simpleloop.kernels.triton_ops:_rope_qk_store_wide_kernel": {"T": "dn"},
    # (Dory's prefill-sized kernels, ``_rope_qk_store_heads_kernel`` and the nGPT kernels' register-capped launches,
    # take no token count or take it unspecialized: one binary each, which ``DoryForCausalLM.warm_up_prefill_kernels``
    # compiles at start-up)
}
_REPR = {"1": 1, "d": 16, "n": 17}  # a value of each class


def enabled() -> bool:
    return os.environ.get("SIMPLELOOP_JIT_VARIANTS", "1") != "0"


def _key(fn) -> str:
    return f"{fn.module}:{fn.fn.__qualname__}"


def _cls(v: int) -> str:
    return "1" if v == 1 else "d" if v % 16 == 0 else "n"


@dataclasses.dataclass(frozen=True)
class _Ptr:
    """A pointer argument's stand-in: what Triton specializes a tensor on (its dtype, its address modulo 16), without
    holding the tensor."""
    dtype: torch.dtype
    addr: int

    def data_ptr(self) -> int:
        return self.addr


def _light(v):
    """An argument as the specialization sees it, without references to device memory: tensors as ``_Ptr``, tensor
    descriptors with a ``_Ptr`` base; other values as they are."""
    if isinstance(v, torch.Tensor):
        return _Ptr(v.dtype, v.data_ptr() % 16)
    base = getattr(v, "base", None)
    if isinstance(base, torch.Tensor) and dataclasses.is_dataclass(v):
        return dataclasses.replace(v, base=_Ptr(base.dtype, base.data_ptr() % 16))
    return v


def _value(v):
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


def _sig(v):
    """What of a value decides the binary, for telling launch configurations apart."""
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return ("int", _cls(v), v.bit_length() > 31)
    if isinstance(v, float):
        return "float"
    if isinstance(v, (torch.Tensor, _Ptr)):
        return ("ptr", v.dtype, v.data_ptr() % 16 == 0)
    base = getattr(v, "base", None)
    if isinstance(base, (torch.Tensor, _Ptr)) and dataclasses.is_dataclass(v):
        return ("desc", base.dtype, base.data_ptr() % 16 == 0, tuple(v.block_shape), getattr(v, "padding", None))
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


class _Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        # kernel -> {(device, config signature): (device, named arguments, options)}
        self.launches: dict = {}
        self._const: dict = {}  # kernel -> names of its constexpr parameters

    def note(self, fn, args, kwargs) -> None:
        listed = VARYING.get(_key(fn))
        if listed is None:
            return
        names = fn.arg_names
        const = self._const.get(fn)
        if const is None:
            const = self._const[fn] = frozenset(names[i] for i in fn.constexprs)
        named = dict(zip(names, args))
        opts = {}
        for k, v in kwargs.items():
            (named if k in names else opts)[k] = v
        # constexprs and launch options by value, the other arguments by what Triton specializes them on (in the
        # kernel's parameter order; a call site passing keywords in another order only notes a duplicate)
        cfg = tuple((k, ("const", _value(named[k])) if k in const else _sig(named[k])) for k in names
                    if k in named and k not in listed) + \
            tuple((k, ("opt", _value(opts[k]))) for k in sorted(opts))
        dev = torch.cuda.current_device() if torch.cuda.is_available() else -1
        seen = self.launches.setdefault(fn, {})
        if (dev, cfg) in seen:
            return
        light = {k: _light(v) for k, v in named.items()}  # (no reference to the tensors kept)
        with self.lock:
            seen.setdefault((dev, cfg), (dev, light, opts))


_ACTIVE: list[_Recorder] = []
_ORIG: list = []  # JITFunction.run as it was before the first active recording
_INSTALL = threading.Lock()


@contextlib.contextmanager
def recording():
    """Note the launches of Triton kernels while the body runs (the engine's start-up); yields the recorder (None when
    off). Kernels launched on several devices are noted per device. Recordings may overlap (engines started in
    several threads): one wrapper serves every active recorder, and the last to end restores ``JITFunction.run``."""
    if not enabled() or not torch.cuda.is_available():
        yield None
        return
    from triton.runtime.jit import JITFunction

    rec = _Recorder()
    with _INSTALL:
        if not _ACTIVE:
            orig = JITFunction.run
            _ORIG.append(orig)

            def run(self, *args, grid, warmup, **kwargs):
                if not warmup:
                    for r in tuple(_ACTIVE):
                        try:
                            r.note(self, args, kwargs)
                        except Exception:  # (never in the way of a launch)
                            logger.debug("jit_variants: could not note a launch of %s", self, exc_info=True)
                return orig(self, *args, grid=grid, warmup=warmup, **kwargs)

            JITFunction.run = run
        _ACTIVE.append(rec)
    try:
        yield rec
    finally:
        with _INSTALL:
            _ACTIVE.remove(rec)
            if not _ACTIVE:
                JITFunction.run = _ORIG.pop()


def _variants(rec: _Recorder):
    """(kernel, device, arguments, options) of every variant to compile: per noted configuration, every combination of
    the classes of its listed arguments."""
    for fn, configs in rec.launches.items():
        vary = VARYING.get(_key(fn), {})
        names = sorted(vary)
        for dev, light, opts in configs.values():
            if not all(k in light for k in names):
                continue
            for combo in itertools.product(*(vary[k] for k in names)):
                args = dict(light)
                args.update({k: _REPR[c] for k, c in zip(names, combo)})
                yield fn, dev, args, opts


def compile_recorded(rec: _Recorder | None, threads: int | None = None) -> tuple[int, float]:
    """Compile the variants of ``rec``'s launches that are not compiled yet (from the Triton cache when it has them), then
    load the binaries onto their devices (``load_compiled``: a first launch would load them while requests wait).
    Returns (variants compiled or read from the cache, seconds)."""
    if rec is None or not rec.launches:
        return 0, 0.0
    import triton
    from concurrent.futures import ThreadPoolExecutor

    t = time.perf_counter()
    todo = list(_variants(rec))
    before = sum(_cached(fn) for fn in rec.launches)
    if threads is None:
        threads = max(1, min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 4))
    by_dev: dict[int, list] = {}
    for fn, dev, args, opts in todo:
        by_dev.setdefault(dev, []).append((fn, args, opts))
    with ThreadPoolExecutor(threads) as pool:
        # one AsyncCompileMode per device: it shares one compiled kernel between submissions of the same source and
        # options, whatever their device, and a kernel's module is loaded on the device that first runs it, so a
        # variant noted on two devices (tensor parallelism: one process, every rank's launches) got the first
        # device's function on the second ("invalid resource handle" at its launch). The later devices load the
        # binaries from the Triton cache the first one filled.
        for dev, items in by_dev.items():
            with triton.AsyncCompileMode(pool, ignore_errors=True):
                for fn, args, opts in items:
                    with torch.cuda.device(dev):
                        try:
                            fn.warmup(grid=(1,), **args, **opts)
                        except Exception:  # a combination the kernel cannot take: it is not reachable either
                            logger.debug("jit_variants: %s does not compile with %s", _key(fn), args, exc_info=True)
    n = sum(_cached(fn) for fn in rec.launches) - before
    load_compiled(rec.launches, set(by_dev))
    return n, time.perf_counter() - t


def _cached(fn) -> int:
    return sum(len(c[0]) for c in fn.device_caches.values())


def load_compiled(fns, devices=None) -> int:
    """Load the binaries of ``fns`` that are compiled but not loaded (``JITFunction.warmup`` compiles only) onto their
    devices (``devices``: those only; None: every device). Triton loads a binary at its first launch, and loading a
    module waits for the work queued on the device: up to 27 ms each on B200 behind a forward (TML: 34 loads, 0.13 s,
    in the first batches after its start-up). Returns the binaries loaded."""
    n = 0
    for fn in fns:
        for dev, cache in list(fn.device_caches.items()):
            if devices is not None and dev not in devices:
                continue
            for kernel in list(cache[0].values()):
                if getattr(kernel, "module", 0) is not None:
                    continue  # loaded (or no compiled kernel)
                with torch.cuda.device(dev):
                    try:
                        kernel._init_handles()
                        n += 1
                    except Exception:  # (one that cannot load would not launch either: its launch raises as before)
                        logger.debug("jit_variants: could not load a binary of %s", _key(fn), exc_info=True)
    return n
