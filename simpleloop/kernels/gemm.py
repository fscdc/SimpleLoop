"""Small-M bf16 GEMMs (decode batches): for each (M, N, K) the fastest accurate one of
cuBLAS and FlashInfer's low-M kernels, picked by timing at first use.

Decode multiplies tiny activation blocks (M = batch <= 32) with large weights, and a
looped model does R x L of them per token, so each GEMM's fixed latency matters as
much as its bandwidth. FlashInfer's low-M kernels launch with PDL and may stream the
weight before the preceding kernel finishes (weights are static here, which is what
makes that safe): CuTe DSL direct / split-K kernels and TGV on Blackwell, TinyGEMM on
Hopper and Blackwell. Which one wins depends on the shape (measured: up to 6x faster
than cuBLAS at M = 1 for narrow layers, slower for wide ones at M >= 16), so each
shape is timed once, inside a CUDA graph so launch gaps and PDL overlap count. A
candidate must also match the fp32 product as closely as cuBLAS does: split-K
variants over long K can lose accuracy.

cuBLAS itself has more than one algorithm per shape, and its default heuristic does not
pick the fastest for decode sizes with weights read from HBM (B200, cold weights: Nanbeige's
LM head at M = 64 175 us with the default, 156 with the fastest cuBLASLt candidate; IQuest-40B's
gate_up at M = 16 96 against 82 us). So on compute capability 10 or newer, from ``LT_MIN_M`` to
``LT_MAX_M`` rows, there is one more candidate (``SIMPLELOOP_CUBLASLT_ALGOS=0`` / ``1``: never / on
every GPU): PyTorch's TunableOp times cuBLASLt's heuristic candidates for the shape (with a rotating
buffer, so weights come from HBM), and its pick competes like the others, all of them timed then with
weights read from HBM (several copies in turn). TunableOp is switched on only around these calls and
writes no results file (it reads only the ones the cache below hands it); prefill GEMMs keep cuBLAS's
default (TunableOp's picks were slower there, at the power cap: B200, Nanbeige and IQuest prefill
-2..-5% with every GEMM tuned).

Shapes first seen during CUDA-graph capture (where timing is impossible) use cuBLAS;
the engine's warm-up forward runs every captured batch size eagerly first. Shapes first
seen inside an eager forward of a one-device engine with CUDA graphs (``no_tuning``,
``ModelRunner.eager_gemms``) run cuBLAS there instead of being timed (a shape
``UNTIMED`` lists takes its listed algorithm there too, see below): a prefill's logits for M = its
request count, a decode or stage step of a batch past the graphs. A timing there (0.1-0.2 s on B200)
stalls every running request. The other engines time a shape at first use, and choose the LM head's
kernel for 1 .. ``MAX_M`` rows at start-up (``ModelRunner._warm_logits``).
Only inference uses this path: with autograd on, or off CUDA, it is ``F.linear``.

The choices are kept across starts (``tuning/cache.py``): per GPU, driver, library versions and
this file's code, a JSON file in ``SIMPLELOOP_CACHE_DIR`` maps each (M, N, K) to its kernel, and
a later start takes the kernel from there instead of timing the candidates again (0.2-0.5 s per
shape on B200, mostly building every candidate's CuTe DSL kernel; 35-67 shapes per start-up). A
choice from the file is used only for a kernel this build offers, and only if its first run
succeeds; anything else is timed as before, and the new choice replaces the record. TunableOp keeps
the cuBLASLt algorithm it picked in memory, so a "cublaslt" record carries TunableOp's result row for
the shape (the algorithm's configuration, as TunableOp names it) and the validators it was tuned
under (torch 2.15: the PyTorch and cuBLASLt versions, the GPU): a later process hands TunableOp
those rows in a results file of TunableOp's own format (``read_file``: a temporary file, removed at
once), and uses the record only if TunableOp then has the shape with that algorithm (``_lt_take``).
Saves are batched while the engine starts (``deferred_saves``) and made at once afterwards.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import tempfile
import threading
import time
import warnings

import torch
import torch.nn.functional as F

from simpleloop.kernels import fused_kernels_enabled
from simpleloop.utils.device import CAPTURE_MODE

logger = logging.getLogger(__name__)

MAX_M = 32  # FlashInfer's low-M kernels
LT_MIN_M, LT_MAX_M = 16, 256  # cuBLASLt's other algorithms (decode graphs of 16 to 256 rows)
_CHOICE: dict[tuple, str] = {}
UNTIMED_IN_CAPTURE: set[tuple] = set()  # shapes first met inside a graph capture: cuBLAS there, whatever is chosen later
_GROUP: dict[int, int] = {}  # device index -> the device whose choices it shares
_ENABLED = os.environ.get("SIMPLELOOP_SMALL_M_GEMM", "1") == "1"
_LT_ENV = os.environ.get("SIMPLELOOP_CUBLASLT_ALGOS")  # unset: by GPU (``_lt``)


class _Thread(threading.local):
    pinning = 0  # > 0: inside ``no_tuning`` (per thread: another engine's start-up times its shapes meanwhile)


_THREAD = _Thread()
_BASE_ONLY = False  # a multi-device engine exists in this process (``base_choices_only``)
# TunableOp's tuning of one shape: candidates requested from cuBLASLt's heuristic, the rotating
# buffer that keeps operands out of L2 (MB), its time limit per candidate (ms), and its timed calls per
# candidate after its screening passes (TunableOp's default: 100). The heuristic offers 8 algorithms
# for these shapes (TunableOp's own default makes 9 candidates), and TunableOp's pick is a candidate
# that the graph timing below confirms or not: 20 calls each pick as fast a kernel as 100 (B200, the
# summed picks of Nanbeige's and Dory's shapes at 16-256 rows equal within 0.1%), in a third of the time.
LT_ALGOS, LT_ROTATE_MB, LT_TUNE_MS, LT_TUNE_ITERS = 32, 256, 15, 20
COLD_BYTES = 512 << 20  # timings read weights from this many bytes of copies in turn (past the L2)
_FILES: dict[int, object] = {}  # device index -> its cache file (tuning.cache.RecordFile), None: no cache
_DEFER = [0]  # > 0 while saves are batched (deferred_saves)
# this process: shapes timed (and the seconds it took), shapes taken from the cache file
STATS = {"timed": 0, "timed_seconds": 0.0, "cached": 0, "rejected": 0}


def base_choices_only() -> None:
    """A multi-device engine (layer split, tensor parallelism) keeps the per-shape choice of base-r4:
    from now on no shape of this process gets the cuBLASLt candidate (one chosen earlier runs cuBLAS's
    default) and ``no_tuning`` does nothing. Its ranks' GEMMs were validated against their oracle with
    that choice (B200, Ouro TP = 2: the same outputs with this as on base-r4; tests hold a one-device
    engine of the same process as their reference, so they call this first). The products that run
    cuBLAS's default still take ``DECODE_ALGOS``' algorithm for their shape, which is used only once its
    first product equals cuBLAS's default bit for bit: the same outputs."""
    global _BASE_ONLY
    _BASE_ONLY = True


@contextlib.contextmanager
def no_tuning():
    """Within this context a shape not chosen yet runs cuBLAS instead of being timed (the choice is
    not recorded: the shape is still timed where it is met outside; a shape that
    ``UNTIMED`` lists is never timed and takes its ``DECODE_ALGOS`` entry here too, recorded).
    ``ModelRunner.eager_gemms`` says which forwards run in it. First were the eager prefills: their small-M GEMMs are the
    logits of M = the forward's request count (any value from 1 to ``MAX_M``, unlike the decode graphs' batch
    sizes, which the start-up warm-up times), and a timing at first use stalled every running request:
    B200, Dory, 1024 requests of variable lengths offline: five timings of the LM head at M = 3 / 6 / 7 /
    9 / 11, 0.09-0.20 s each, 0.76 s of a 16.4 s run. One GEMM per forward of thousands of tokens gains
    nothing measurable from a faster kernel."""
    on = not _BASE_ONLY  # (a multi-device engine: base-r4's timing at first use, see base_choices_only)
    _THREAD.pinning += on
    try:
        yield
    finally:
        _THREAD.pinning -= on


@functools.cache
def _candidates(device_index: int) -> tuple[str, ...]:
    try:
        import flashinfer  # noqa: F401
    except ImportError:
        return ()
    major = torch.cuda.get_device_capability(device_index)[0]
    if major == 10:
        return ("cute-dsl", "tgv", "tinygemm")
    if major == 9:
        return ("tinygemm",)
    return ()


_LT_READY = False
# this process: TunableOp result rows (operator, parameters) handed to TunableOp from cache records, and
# TunableOp's results after the last hand-over ((operator, parameters) -> algorithm)
_LT_TRIED: set[tuple[str, str]] = set()
_LT_TAKEN: dict[tuple[str, str], str] = {}


@functools.cache
def _lt(device_index: int) -> bool:
    """The cuBLASLt candidate on this device: ``SIMPLELOOP_CUBLASLT_ALGOS`` 1 / 0, else on for compute
    capability 10 or newer. Measured on B200 (decode +2.5-4.6%, Nanbeige and Dory); on H200 the same
    rule (and the timing with weights from HBM it brings) made Nanbeige's decode at batch 1 / 16 2.6%
    slower and IQuest's no faster than the choice timed with the weight in L2."""
    if _LT_ENV is not None:
        return _LT_ENV == "1"
    return torch.cuda.get_device_capability(device_index)[0] >= 10


def _lt_flag(index: int) -> bool:
    """``_lt`` for the cache file's identity (False where no GPU answers: tests on the CPU)."""
    try:
        return bool(_lt(index))
    except Exception:  # noqa: BLE001
        return False


def _lt_api():
    """PyTorch TunableOp, set up for this module at first use (before anything reads its results: its
    results file is ``os.devnull``, so none is read from or written to the working directory)."""
    import torch.cuda.tunable as tunable

    global _LT_READY
    if not _LT_READY:
        tunable.set_filename(os.devnull, False)
        tunable.set_cublaslt_requested_algo_count(LT_ALGOS)
        tunable.set_rotating_buffer_size(LT_ROTATE_MB)
        tunable.set_max_tuning_duration(LT_TUNE_MS)
        tunable.set_max_tuning_iterations(LT_TUNE_ITERS)
        _LT_READY = True
    return tunable


@contextlib.contextmanager
def _tunable(tune: bool):
    """PyTorch TunableOp on for the calls inside: with ``tune``, a GEMM shape it has no result for
    is tuned now; without, a tuned shape runs its cuBLASLt algorithm (others the default)."""
    tunable = _lt_api()
    tunable.enable(True)
    tunable.tuning_enable(tune)
    try:
        yield
    finally:
        tunable.tuning_enable(False)
        tunable.enable(False)


def _lt_results() -> list[tuple]:
    """TunableOp's results in this process: (operator, parameters, algorithm, milliseconds) rows."""
    return [tuple(r) for r in _lt_api().get_results()]


def _lt_record(rec) -> tuple[tuple, tuple] | None:
    """The TunableOp rows a "cublaslt" cache record carries, as (validators, rows), or None: no rows, or
    malformed ones (fields that are not text a results-file line can hold, a time that is no number)."""
    lt = rec.get("tunableop") if isinstance(rec, dict) and rec.get("backend") == "cublaslt" else None
    try:
        validators = tuple((k, v) for k, v in lt["validators"])
        rows = tuple((op, params, algo, float(ms)) for op, params, algo, ms in lt["results"])
    except Exception:  # noqa: BLE001 - None, not a dict, wrong lengths or types
        return None
    fields = [s for kv in validators for s in kv] + [s for r in rows for s in r[:3]]
    if (not validators or not rows or not all(math.isfinite(r[3]) for r in rows)
            or not all(isinstance(s, str) and s and not any(c in s for c in ",\n\r") for s in fields)):
        return None
    return validators, rows


def _lt_give(recs) -> None:
    """Hand TunableOp the rows of the cache records ``recs`` it has not been given yet in this process, each
    group with the validators it was tuned under, through ``torch.cuda.tunable.read_file`` (a results file
    in its CSV format: a temporary file in the cache directory, else in the system's, removed at once).
    TunableOp takes a group only if every validator it has holds in this process (torch 2.15: the PyTorch
    and cuBLASLt versions and the GPU), and runs a row's algorithm by its name (its configuration); one it
    cannot run here falls back to cuBLAS's default (B200: never a wrong result)."""
    groups: dict[tuple, list] = {}
    for rec in recs:
        lt = _lt_record(rec)
        for row in lt[1] if lt is not None else ():
            if row[:2] not in _LT_TRIED:
                _LT_TRIED.add(row[:2])
                groups.setdefault(lt[0], []).append(row)
    if not groups:
        return
    tunable = _lt_api()
    from simpleloop.tuning import cache

    for validators, rows in groups.items():
        tmp = None
        try:
            for folder in (cache.cache_dir(), None):
                try:
                    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tunableop-", suffix=".csv")
                    break
                except OSError:
                    if folder is None:
                        raise
            with os.fdopen(fd, "w") as f:
                f.writelines(f"Validator,{k},{v}\n" for k, v in validators)
                f.writelines(f"{op},{params},{algo},{ms!r}\n" for op, params, algo, ms in rows)
            with warnings.catch_warnings():  # (a file it refuses also warns: logged below instead)
                warnings.simplefilter("ignore")
                taken = tunable.read_file(tmp)
            if not taken:
                logger.info("TunableOp did not take %d cached cuBLASLt picks (tuned under other versions): "
                            "timing them again", len(rows))
        except Exception as e:  # noqa: BLE001 - never worse than without a cache: those shapes are timed
            logger.warning("cached cuBLASLt picks not handed to TunableOp (%s: %s)", type(e).__name__, e)
        finally:
            if tmp is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
    _LT_TAKEN.clear()
    _LT_TAKEN.update({r[:2]: r[2] for r in _lt_results()})


def _lt_take(f, rec) -> bool:
    """Whether TunableOp runs the cuBLASLt algorithm the cache record ``rec`` (of the cache file ``f``) names:
    at the first such record of a process, every "cublaslt" record of the file is handed to TunableOp in
    one results file (``_lt_give``), and a record is used only if TunableOp then has each of its rows."""
    lt = _lt_record(rec)
    if lt is None:
        return False
    if any(row[:2] not in _LT_TRIED for row in lt[1]):
        _lt_give([rec, *f.records().values()])
    return all(_LT_TAKEN.get(row[:2]) == row[2] for row in lt[1])


def _run(backend: str, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if backend == "cublas":
        return F.linear(x, w)
    if backend == "cublaslt":
        if _BASE_ONLY:
            return F.linear(x, w)
        with _tunable(False):
            return F.linear(x, w)
    import flashinfer

    return flashinfer.mm_bf16(x, w.t(), pdl=True, backend=backend)


# Replays of a candidate's graph (of ``reps`` calls) are timed for about this long, at least 3 and at
# most ``iters`` of them: a decode-size GEMM of a few microseconds gets ``iters`` replays as before, an
# LM head of 0.1-0.2 ms per call three (B200: its 32 sizes took 3.5-6.5 s of graph timing with 20).
TIMING_BUDGET_S = 3e-3


@functools.cache
def _timing_stream(device_index: int):
    """The stream that every timing on the device is captured on. FlashInfer keeps a workspace of 40 MiB for each stream its
    kernels have run on: with a stream of its own for each timing, a first start left one on every stream of PyTorch's pool
    (1.2 GiB, which TML with stage graphs at 5 loops then lacked)."""
    return torch.cuda.Stream(device_index)


def _graph_us(fn, reps: int = 10, iters: int = 20, weights: list | None = None) -> float:
    """us per call of ``fn()`` in a CUDA graph of ``reps`` calls; with ``weights``, ``fn(w)``
    over the copies in turn (each call reads its weight from HBM, as a decode step does)."""
    calls = [fn] * reps if weights is None else [lambda w=w: fn(w) for w in weights] * max(1, reps // len(weights))
    # The warm-up runs on the current stream, not on the capture stream: on H200 an eager kernel
    # on another stream than the default one, after start-up, puts the CUDA context into a state
    # where every later kernel launch (graphs included) starts ~0.2 us later, for the rest of
    # the process. A first-use tuning while serving (an eager prefill batch of a new number of
    # prompts: its LM head) did that, and every decode step was 3-5% slower from then on; so did
    # a process that timed its kernels at start-up against one that read them from the cache
    # (fork online-h200 and fork autotune-r4, 2026-12-03). Captures and replays on another stream do not.
    calls[0]()
    calls[-1]()
    stream = _timing_stream(torch.cuda.current_device())
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    # (on a stream of this device: torch.cuda.graph's default capture stream is one stream for
    # the process, on the device that was current when it was first used. A bare capture, not
    # ``torch.cuda.graph``: that one synchronizes and empties the allocator's caches before each
    # capture, so the next shape's copies and products were allocated from the driver again:
    # B200, a first start's ~370 timings 1.1 s faster with the same timings)
    with torch.cuda.stream(stream):
        graph.capture_begin(capture_error_mode=CAPTURE_MODE)
        try:
            for c in calls:
                c()
        finally:
            graph.capture_end()
    graph.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    graph.replay()
    torch.cuda.synchronize()
    one = time.perf_counter() - t0
    n = int(min(iters, max(3, TIMING_BUDGET_S / max(one, 1e-9))))
    t0 = time.perf_counter()
    for _ in range(n):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (n * len(calls)) * 1e6


# FlashInfer's low-M kernels are not timed for wide layers from these row counts: in the kernel cache's records of
# every model of the benchmarks (B200 and H200, 2026-12-03) none was faster than the best cuBLAS kernel from 24 rows
# for N >= 5120 (1.007-2.3 times its time), nor 5% faster from 16 rows for N >= 32768 (LM heads: 0.96-2.7), while
# they won at 16 rows up to N = 27648 and at 24-32 rows up to N = 4096. Timing one there builds a CuTe DSL kernel
# for nothing (~0.5 s each on B200, 3 s of a first start).
WIDE_N, WIDE_M, HEAD_N = 5120, 24, 32768


def _wide(m: int, n: int) -> bool:
    """A GEMM of ``m`` rows and ``n`` output columns too wide for FlashInfer's low-M kernels to win."""
    return (m >= WIDE_M and n >= WIDE_N) or (m >= LT_MIN_M and n >= HEAD_N)


def _tune(x: torch.Tensor, w: torch.Tensor, times: dict | None = None, lt_rows: dict | None = None) -> str:
    """The fastest accurate kernel for ``x @ w.T``; ``times``: filled with each candidate's
    microseconds (a string for one that failed or was inaccurate); ``lt_rows``: with the cuBLASLt
    candidate, filled with what a cache record needs to have TunableOp run its pick in another process
    (the validators and the result rows TunableOp's tuning of this shape added)."""
    times = {} if times is None else times
    probe = torch.randn_like(x)
    ref = probe.float() @ w.float().t()
    scale = float(ref.abs().max()) + 1e-6
    base_err = float((F.linear(probe, w).float() - ref).abs().max())
    m = x.shape[0]
    names = list(_candidates(x.device.index or 0)) if m <= MAX_M and not _wide(m, w.shape[0]) else []
    copies = None
    lt = LT_MIN_M <= m and not _BASE_ONLY and _lt(x.device.index or 0)
    if lt:
        names.insert(0, "cublaslt")
        # (the weight and copies of it: timings read it from HBM, as the engine's decode steps do; a
        # weight of half that size or more is read from HBM by itself)
        n = min(8, -(-COLD_BYTES // (w.numel() * w.element_size())))
        copies = [w] + [w.clone() for _ in range(n - 1 if n > 2 else 0)]
    best, best_us = "cublas", _graph_us(lambda v=w: F.linear(probe, v), weights=copies)
    times["cublas"] = round(best_us, 2)
    for backend in names:
        try:
            if backend == "cublaslt":
                before = {r[:2] for r in _lt_results()}
                with _tunable(True):
                    F.linear(probe, w)  # TunableOp times cuBLASLt's candidates for this shape
                new = [r for r in _lt_results() if r[:2] not in before]
                if lt_rows is not None:
                    lt_rows.update(validators=[list(v) for v in _lt_api().get_validators()], results=[list(r) for r in new])
                if new and all(r[2] == "Default" for r in new):
                    # TunableOp found cuBLAS's own algorithm fastest: this candidate is the cuBLAS call timed above
                    times[backend] = "default"
                    continue
            err = float((_run(backend, probe, w).float() - ref).abs().max())
            # (a cuBLASLt algorithm is held to cuBLAS's own accuracy: they differ in tiling and split-K only)
            if err > (1.25 * base_err + 1e-4 * scale if backend == "cublaslt" else 2 * base_err + 1e-3 * scale):
                times[backend] = "inaccurate"
                continue
            us = _graph_us(lambda v=w: _run(backend, probe, v), weights=copies)
        except torch.cuda.OutOfMemoryError:  # (says nothing of the kernel: ``_choose`` starts over)
            raise
        except Exception:  # unsupported shape / backend
            times[backend] = "failed"
            continue
        times[backend] = round(us, 2)
        if us < best_us * 0.95:
            best, best_us = backend, us
    return best


def _file(index: int):
    """The cache file of the choices made on device ``index`` (None: caching off or unavailable)."""
    if index not in _FILES:
        f = None
        try:
            from simpleloop.tuning import cache

            if cache.cache_dir() is not None:
                f = cache.RecordFile("gemm", {**cache.device_identity(index), **cache.library_versions(),
                                              "candidates": list(_candidates(index)), "cublaslt": _lt_flag(index),
                                              "code": cache.source_digest(__file__)})
        except Exception as e:  # noqa: BLE001 - never worse than without a cache: time every shape
            logger.warning("GEMM choices are not cached (%s: %s)", type(e).__name__, e)
        _FILES[index] = f
    return _FILES[index]


def _cached(index: int, m: int, n: int, k: int) -> tuple[str | None, bool]:
    """The kernel the cache file names for (m, n, k), if this build offers it (a cuBLASLt pick: if TunableOp
    takes its algorithm, ``_lt_take``); and whether a record was there that cannot be used here (the shape's
    new timing then replaces it)."""
    f = _file(index)
    rec = f.get(f"{m},{n},{k}") if f is not None else None
    if rec is None:
        return None, False
    backend = rec.get("backend") if isinstance(rec, dict) else None
    if backend == "cublas" or backend in _candidates(index):
        return backend, False
    if backend == "cublaslt" and _BASE_ONLY:
        return None, False  # (a multi-device engine times base-r4's choice; the record stays for the others)
    if backend == "cublaslt" and _lt_flag(index):
        try:
            if _lt_take(f, rec):
                return backend, False
        except Exception as e:  # noqa: BLE001 - never worse than without a cache: the shape is timed
            logger.warning("a cached cuBLASLt pick is timed again (%s: %s)", type(e).__name__, e)
    STATS["rejected"] += 1
    return None, True


def _choose(x: torch.Tensor, w: torch.Tensor, index: int) -> tuple[str, torch.Tensor | None]:
    """The kernel for a shape seen for the first time in this process: the cache file's, if its
    first run works (then its output is returned too), else timed now (and recorded: in place of a
    record that could not be used here)."""
    m, n, k = x.shape[0], w.shape[0], w.shape[1]
    backend, stale = _cached(index, m, n, k)
    if backend is not None:
        try:
            out = _run(backend, x, w)
        except Exception:  # noqa: BLE001 - a kernel that no longer runs this shape: time the candidates
            STATS["rejected"] += 1
            stale = True
        else:
            STATS["cached"] += 1
            return backend, out
    t = time.perf_counter()
    times: dict = {}
    lt_rows: dict = {}
    for last in (False, True):
        try:
            backend = _tune(x, w, times, lt_rows)
            break
        except RuntimeError as e:  # (beside a full KV pool: the memory pools of earlier timings' graphs are free, but the
            why = str(e)  # allocator gives them back only outside a capture; the text alone, as ``e`` holds the tensors)
        torch.cuda.empty_cache()
        times.clear(), lt_rows.clear()
        if last:
            logger.warning("the GEMM %d x %d x %d is not timed (%s): cuBLAS", m, n, k, why)
            return "cublas", None  # (not recorded: a later start times it)
        logger.info("timing the GEMM %d x %d x %d failed (%s): once more with the cached memory released", m, n, k, why)
    STATS["timed"] += 1
    STATS["timed_seconds"] += time.perf_counter() - t
    f = _file(index)
    if f is not None:
        rec = {"backend": backend, "us": times}
        if backend == "cublaslt" and lt_rows.get("results"):
            rec["tunableop"] = lt_rows
        # (a cuBLASLt pick without rows, TunableOp's tuning of the shape being older than this timing, is one a
        # later start times again: it replaces no record)
        f.put(f"{m},{n},{k}", rec, replace=stale and (backend != "cublaslt" or "tunableop" in rec))
        if not _DEFER[0]:
            f.save()
    return backend, None


def save_choices() -> None:
    """Write the choices made since the last save to the cache files."""
    for f in _FILES.values():
        if f is not None:
            f.save()


@contextlib.contextmanager
def deferred_saves():
    """New choices are saved once, at the end (an engine's start-up times dozens of shapes)."""
    _DEFER[0] += 1
    try:
        yield
    finally:
        _DEFER[0] -= 1
        if not _DEFER[0]:
            save_choices()


def cache_files() -> list[str]:
    """Paths of the cache files in use (for logs)."""
    return sorted({f.path for f in _FILES.values() if f is not None and f.path})


def share_choices(indices: list[int]) -> None:
    """The devices of one model in one process (a layer split, tensor-parallel ranks) use one
    choice per shape, the first one made on any of them. The choice is made by timing, so
    two devices would not always make the same one, and a layer must run the same kernel
    wherever it lives: that is what makes a split run equal the single-device run bit for
    bit. Devices of another kind than the first keep their own choices."""
    first = _GROUP.get(indices[0], indices[0])
    kind = (torch.cuda.get_device_name(first), torch.cuda.get_device_capability(first))
    for i in indices[1:]:
        if i != first and (torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) == kind:
            _GROUP[i] = first


# Prefill-sized products: cuBLASLt algorithms measured faster than cuBLAS's default for a weight shape (N, K), per GPU
# and cuBLASLt version (major * 100 + minor). Measured with every product of a model's prefill (8192 rows on H200,
# 8192 / 16384 on B200, as their chunks are) timed in loops of a second at the GPU's power cap, each candidate of
# cuBLASLt's heuristic against the default in one process (internal
# sweep): H200 Nanbeige qkv 696 -> 650 us, gate_up 1784 -> 1701, down 878 -> 868; IQuest o_proj 706 -> 698, gate_up
# 7483 -> 7419, down 3752 -> 3681; B200 Nanbeige o_proj 465 -> 457, down 824 -> 790 (IQuest on B200: cuBLAS's
# default is the fastest). None of them splits K, so each gives the default's bits (every candidate of those sweeps
# did); ``_prefill_algo`` checks that on the first product of each shape before taking it. B200 Dory (round 14, every
# non-split-K tile / cluster shape cuBLASLt builds by hand, 504 per shape, all bit-equal; internal
# sweep): down 244 -> 232 us, o_proj 136 -> 132 (qkv, g_proj, gate_up within 2%).
PREFILL_ALGOS = {
    ("NVIDIA H200", 1304): {
        (8192, 3072): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (21504, 3072): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (3072, 10752): "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_4_inner_0_cluster_3",
        (5120, 5120): "Gemm_Cublaslt_id_66_tile_24_stages_35_splitk_1_red_0_swizzle_0_custom_7_inner_0_cluster_5",
        (55296, 5120): "Gemm_Cublaslt_id_66_tile_24_stages_35_splitk_1_red_0_swizzle_0_custom_7_inner_0_cluster_5",
        (5120, 27648): "Gemm_Cublaslt_id_66_tile_24_stages_35_splitk_1_red_0_swizzle_0_custom_7_inner_0_cluster_5",
    },
    ("NVIDIA B200", 1304): {
        (3072, 6144): "Gemm_Cublaslt_id_66_tile_232_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (3072, 10752): "Gemm_Cublaslt_id_66_tile_232_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (2560, 7168): "Gemm_Cublaslt_id_66_tile_232_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (2560, 4096): "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_4",
    },
}
# rows: the sweeps' sizes and above; never below 2048, where cuBLAS's default was checked not to split K (2048-16384
# rows, every listed shape, B200) and the first product's check stands for every later row count
PREFILL_MIN_M = max(2048, int(os.environ.get("SIMPLELOOP_PREFILL_ALGOS_MIN_M", "4096")))
_PREFILL_ON = os.environ.get("SIMPLELOOP_PREFILL_ALGOS", "1") == "1"
PREFILL_CHECK_ROWS = 2048  # rows per slice of the first product's comparison
_PREFILL: dict[tuple, dict | None] = {}  # (device, N, K) -> the algorithm taken (None: cuBLAS's default)
# Decode-size products whose per-shape choice is cuBLAS (``_choose``): a cuBLASLt algorithm measured faster than
# cuBLAS's default for (M, N, K) with the weight read from HBM (sweep of every heuristic candidate in CUDA graphs over
# three weight copies): H200, IQuest-40B's gate_up at 16 rows 140.6 -> 136.0 us (tile 128x16 against 256x16;
# neither splits K, the same bits); B200, Nanbeige4.2-3B's gate_up at 64 rows 23.1 -> 22.7 us (80x64 against
# 168x64), which the per-shape timing took as its cuBLASLt candidate or not by a hair of the 5% margin (round 18:
# 22.86-23.00 us, as fast as TunableOp's pick, 22.86; since then it is in ``UNTIMED`` below and not timed on a one-device
# B200). Taken in place of cuBLAS's default after its first product equals it.
DECODE_ALGOS = {
    ("NVIDIA H200", 1304): {
        (16, 55296, 5120): "Gemm_Cublaslt_id_66_tile_394_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        # Round 15: Nanbeige4.2-3B's gate_up and down at 16 rows (internal sweep: every
        # heuristic and hand-built configuration of the default's split-K class, bit-checked, timed in CUDA graphs over
        # weight copies past the L2: 37.2 -> 34.3 and 22.5 -> 21.8 us; decode step at batch 16 5.86 -> 5.81
        # ms). Every cuBLASLt plan on H200 memsets a 4-byte workspace before its product, which ate the gain of the
        # other shapes that sweep found 2-5% faster (IQuest's qkv / o_proj / down, Nanbeige's at 64 rows: the decode
        # step level or slower with them); the Triton decode GEMM (kernels/decode_gemm.py) runs these shapes first.
        (16, 21504, 3072): "Gemm_Cublaslt_id_66_tile_449_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (16, 3072, 10752): "Gemm_Cublaslt_id_66_tile_394_stages_35_splitk_2_red_2_swizzle_0_custom_5_inner_0_cluster_2",
    },
    ("NVIDIA B200", 1304): {
        (64, 21504, 3072): "Gemm_Cublaslt_id_66_tile_134_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        # IQuest-40B's rank shapes, TP=2 (qkv 3584 x 5120, o_proj 5120 x 2560, gate_up 27648 x 5120, down 5120 x 13824,
        # LM head 76800 x 5120 on rank 0) and TP=4 (1792 x 5120, 5120 x 1280, 13824 x 5120, 5120 x 6912), at the decode
        # graphs' row counts: the fastest of cuBLASLt's heuristic candidates without split K and without a workspace
        # that gives cuBLAS's bits, where it was 3% or more faster in CUDA graphs over weight copies past the L2
        # (internal sweep). gate_up TP=2: 46.4 -> 42.6 us at 32 rows, 58.1 -> 49.7 at 128,
        # 67.1 -> 54.6 at 192. Where cuBLAS's default splits K (TP=2 down below 168 rows, qkv below 32, the LM head
        # below 4; TP=4 gate_up below 24, down below 56) no candidate without split K gives its bits.
        (32, 3584, 5120): "Gemm_Cublaslt_id_66_tile_314_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (136, 3584, 5120): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
        (192, 3584, 5120): "Gemm_Cublaslt_id_66_tile_26_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
        (200, 3584, 5120): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (224, 3584, 5120): "Gemm_Cublaslt_id_66_tile_321_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
        (232, 3584, 5120): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (240, 3584, 5120): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (248, 3584, 5120): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (256, 3584, 5120): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (40, 5120, 2560): "Gemm_Cublaslt_id_66_tile_80_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_4",
        (48, 5120, 2560): "Gemm_Cublaslt_id_66_tile_80_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_4",
        (56, 5120, 2560): "Gemm_Cublaslt_id_66_tile_80_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_4",
        (72, 5120, 2560): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (80, 5120, 2560): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (88, 5120, 2560): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (96, 5120, 2560): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (104, 5120, 2560): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (208, 5120, 2560): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (224, 5120, 2560): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (232, 5120, 2560): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (240, 5120, 2560): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (8, 27648, 5120): "Gemm_Cublaslt_id_66_tile_10_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (16, 27648, 5120): "Gemm_Cublaslt_id_66_tile_312_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (24, 27648, 5120): "Gemm_Cublaslt_id_66_tile_13_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (32, 27648, 5120): "Gemm_Cublaslt_id_66_tile_13_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (40, 27648, 5120): "Gemm_Cublaslt_id_66_tile_314_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (48, 27648, 5120): "Gemm_Cublaslt_id_66_tile_315_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (56, 27648, 5120): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (64, 27648, 5120): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (72, 27648, 5120): "Gemm_Cublaslt_id_66_tile_455_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (120, 27648, 5120): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (128, 27648, 5120): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (136, 27648, 5120): "Gemm_Cublaslt_id_66_tile_463_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (152, 27648, 5120): "Gemm_Cublaslt_id_66_tile_465_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (160, 27648, 5120): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (168, 27648, 5120): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (184, 27648, 5120): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (192, 27648, 5120): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (200, 27648, 5120): "Gemm_Cublaslt_id_66_tile_472_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (208, 27648, 5120): "Gemm_Cublaslt_id_66_tile_470_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (216, 27648, 5120): "Gemm_Cublaslt_id_66_tile_472_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (224, 27648, 5120): "Gemm_Cublaslt_id_66_tile_472_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (232, 27648, 5120): "Gemm_Cublaslt_id_66_tile_474_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (168, 5120, 13824): "Gemm_Cublaslt_id_66_tile_18_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (200, 5120, 13824): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (208, 5120, 13824): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (216, 5120, 13824): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (224, 5120, 13824): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (232, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (240, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (248, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (256, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (4, 76800, 5120): "Gemm_Cublaslt_id_66_tile_10_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (8, 76800, 5120): "Gemm_Cublaslt_id_66_tile_10_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (16, 76800, 5120): "Gemm_Cublaslt_id_66_tile_312_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (24, 76800, 5120): "Gemm_Cublaslt_id_66_tile_13_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (32, 76800, 5120): "Gemm_Cublaslt_id_66_tile_13_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (152, 76800, 5120): "Gemm_Cublaslt_id_66_tile_465_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (168, 76800, 5120): "Gemm_Cublaslt_id_66_tile_467_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (184, 76800, 5120): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (192, 76800, 5120): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (200, 76800, 5120): "Gemm_Cublaslt_id_66_tile_470_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (72, 1792, 5120): "Gemm_Cublaslt_id_66_tile_312_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (168, 1792, 5120): "Gemm_Cublaslt_id_66_tile_315_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_9",
        (16, 5120, 1280): "Gemm_Cublaslt_id_66_tile_312_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (24, 5120, 1280): "Gemm_Cublaslt_id_66_tile_313_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (32, 5120, 1280): "Gemm_Cublaslt_id_66_tile_314_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (72, 5120, 1280): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (80, 5120, 1280): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (88, 5120, 1280): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (96, 5120, 1280): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (104, 5120, 1280): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (208, 5120, 1280): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (224, 5120, 1280): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (232, 5120, 1280): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (24, 13824, 5120): "Gemm_Cublaslt_id_66_tile_396_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (40, 13824, 5120): "Gemm_Cublaslt_id_66_tile_396_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (48, 13824, 5120): "Gemm_Cublaslt_id_66_tile_397_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (56, 13824, 5120): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (72, 13824, 5120): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (80, 13824, 5120): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (88, 13824, 5120): "Gemm_Cublaslt_id_66_tile_33_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (96, 13824, 5120): "Gemm_Cublaslt_id_66_tile_33_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (104, 13824, 5120): "Gemm_Cublaslt_id_66_tile_403_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (112, 13824, 5120): "Gemm_Cublaslt_id_66_tile_403_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (120, 13824, 5120): "Gemm_Cublaslt_id_66_tile_220_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (128, 13824, 5120): "Gemm_Cublaslt_id_66_tile_220_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
        (136, 13824, 5120): "Gemm_Cublaslt_id_66_tile_406_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (144, 13824, 5120): "Gemm_Cublaslt_id_66_tile_406_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (160, 13824, 5120): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (192, 13824, 5120): "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (200, 13824, 5120): "Gemm_Cublaslt_id_66_tile_412_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (56, 5120, 6912): "Gemm_Cublaslt_id_66_tile_80_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_4",
        (72, 5120, 6912): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (80, 5120, 6912): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (88, 5120, 6912): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (200, 5120, 6912): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
        (208, 5120, 6912): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (216, 5120, 6912): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (224, 5120, 6912): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (232, 5120, 6912): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (240, 5120, 6912): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (248, 5120, 6912): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (256, 5120, 6912): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        # (candidates that split K as cuBLAS's default does there, the same factor and fp32 partials reduced
        # after, give its bits too; these need the workspace, so they are not used where a device's streams overlap)
        (136, 5120, 13824): "Gemm_Cublaslt_id_66_tile_406_stages_35_splitk_3_red_2_swizzle_0_custom_1_inner_0_cluster_4",
        (152, 5120, 13824): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_3_red_2_swizzle_0_custom_1_inner_0_cluster_4",
        (40, 3584, 5120): "Gemm_Cublaslt_id_66_tile_314_stages_35_splitk_2_red_2_swizzle_0_custom_1_inner_0_cluster_4",
        (72, 3584, 5120): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_2_red_2_swizzle_0_custom_1_inner_0_cluster_4",
        (48, 76800, 5120): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (64, 76800, 5120): "Gemm_Cublaslt_id_66_tile_27_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (160, 5120, 6912): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_6",
    },
}
# IQuest-40B's TP=2 rank shapes, configurations built by hand (round 15): every tile x custom option x cluster shape that
# cuBLASLt's algorithm 66 builds for the shape (~9000, where its heuristic offers 8 candidates), without split K or
# with the default's split factor and fp32 partials reduced after it, each compared with cuBLAS's product bit for bit;
# the winners then timed over every decode graph size from 40 to 256 rows against cuBLAS's default and the entry above,
# in CUDA graphs over weight copies past the L2, and taken where 3% or more faster in every round
# (internal sweeps). These replace the entries above at
# the same shapes. gate_up at 256 rows 69.0 -> 57.0 us (the default's own 192x128 tile, with a 1x2 cluster instead of
# 2x1), at 80-128 rows 48-51 -> 46-47 (192x64 tiles, 1x2 clusters); down where the default splits K by 2 (96-128
# rows) 31-32 -> 29-30 (a 144x64 tile splitting K by 2), at 208-224 rows 37-40 -> 33-35 (160x64, a 1x4 cluster).
# IQuest TP=2 decode (two jobs, alternating twice in each): batch 128 +2.4 / +2.3%, batch 256 +5.4 / +5.6%,
# batch 64 / 192 unchanged; the TP=2 identity against the table before (every listed choice, then none) the same.
DECODE_ALGOS[("NVIDIA B200", 1304)].update({
    (80, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (88, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (96, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (104, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (112, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (128, 27648, 5120): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (248, 27648, 5120): "Gemm_Cublaslt_id_66_tile_31_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (256, 27648, 5120): "Gemm_Cublaslt_id_66_tile_31_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (96, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_2_red_2_swizzle_0_custom_0_inner_0_cluster_5",
    (104, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_2_red_2_swizzle_0_custom_0_inner_0_cluster_5",
    (112, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_2_red_2_swizzle_0_custom_0_inner_0_cluster_5",
    (120, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_2_red_2_swizzle_0_custom_0_inner_0_cluster_5",
    (128, 5120, 13824): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_2_red_2_swizzle_0_custom_0_inner_0_cluster_5",
    (208, 5120, 13824): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_8",
    (216, 5120, 13824): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_8",
    (224, 5120, 13824): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_8",
})
# Round 18 (fork decode-b200): Nanbeige4.2-3B's and Dory-4B's products at the decode graphs' row counts from 48 to 256
# (the 192 / 256-token prefill buckets reach the same rows). Every tile, custom option and cluster shape of cuBLASLt's
# algorithm 66 (stages 64xAUTO, no split K, no workspace), each compared with cuBLAS's product bit for bit, the ten
# fastest per weight then timed at each row count in CUDA graphs over weight copies past the L2 (one output buffer),
# three rounds alternating with cuBLAS's default and with TunableOp's pick as the per-shape timing makes it
# (internal sweeps): candidates where the
# worst round was 3% or more faster than the engine's choice in its best round. Then each kept only where the decode
# step gained with it (decode by slope, the fork's kernel cache seeded with base-r18's choices, four rounds
# alternating): Nanbeige gate_up at 96-128 rows 24.9-26.6 -> 23.7-23.9 us (the per-shape timing keeps
# the default at 104-128: the heuristic's best misses its 5% margin; batch 96-120 +1.0-1.5%), at 192 30.7 -> 28.6;
# qkv at 152-208 11.5-13.6 (TunableOp's pick 12.0-12.3) -> 11.1-11.8; o_proj at 120 / 200 / 208 (+0.6 / +0.7 / +1.0%);
# down at 168 18.8 -> 17.5; gate_up at 48 (40-120-row sweep); Dory qkv at 72 (same
# sweep) and qkv / g_proj / o_proj / down / gate_up at 160-256 (o_proj at 200-224 only; batch 168-256 +1.0-1.3%).
# Left out although faster alone: Dory's o_proj at 56-192 rows (8.0-9.7 -> 7.6-8.1 us alone; batch 104 / 112 / 128 / 152 / 160 0.2-0.9% slower with them,
# 168 / 184 level), and entries that left their batch level (Dory qkv at 40 / 80-96 / 152, g_proj and down at 232 /
# 240, down at 120; Nanbeige o_proj at 72, gate_up at 40). Where cuBLAS's default splits K (Nanbeige down at
# 128-160, 176, 200-208, 224, 248-256 rows; Dory down at 128) no unsplit configuration gives its bits; the per-shape
# timing keeps those. These shapes, and the 64-row gate_up above, take their entry without the per-shape timing
# (``UNTIMED``): they were measured against what it picks.
_ROUND18 = {
    (200, 2560, 4096): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (208, 2560, 4096): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_11",
    (216, 2560, 4096): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (224, 2560, 4096): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (168, 2560, 7168): "Gemm_Cublaslt_id_66_tile_15_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_11",
    (176, 2560, 7168): "Gemm_Cublaslt_id_66_tile_15_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (208, 2560, 7168): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (216, 2560, 7168): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (224, 2560, 7168): "Gemm_Cublaslt_id_66_tile_318_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (200, 3072, 6144): "Gemm_Cublaslt_id_66_tile_321_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_13",
    (208, 3072, 6144): "Gemm_Cublaslt_id_66_tile_321_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6",
    (168, 3072, 10752): "Gemm_Cublaslt_id_66_tile_26_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6",
    (200, 4096, 2560): "Gemm_Cublaslt_id_66_tile_321_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6",
    (160, 6144, 2560): "Gemm_Cublaslt_id_66_tile_326_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_11",
    (168, 6144, 2560): "Gemm_Cublaslt_id_66_tile_328_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_4",
    (200, 6144, 2560): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
    (208, 6144, 2560): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
    (216, 6144, 2560): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
    (224, 6144, 2560): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
    (248, 6144, 2560): "Gemm_Cublaslt_id_66_tile_200_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (152, 8192, 3072): "Gemm_Cublaslt_id_66_tile_326_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_3",
    (160, 8192, 3072): "Gemm_Cublaslt_id_66_tile_326_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_3",
    (168, 8192, 3072): "Gemm_Cublaslt_id_66_tile_328_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    (176, 8192, 3072): "Gemm_Cublaslt_id_66_tile_328_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_3",
    (184, 8192, 3072): "Gemm_Cublaslt_id_66_tile_116_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    (192, 8192, 3072): "Gemm_Cublaslt_id_66_tile_116_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_4",
    (200, 8192, 3072): "Gemm_Cublaslt_id_66_tile_331_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_3",
    (208, 8192, 3072): "Gemm_Cublaslt_id_66_tile_331_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
    (160, 14336, 2560): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_4",
    (248, 14336, 2560): "Gemm_Cublaslt_id_66_tile_215_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (256, 14336, 2560): "Gemm_Cublaslt_id_66_tile_215_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (128, 21504, 3072): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_6",
    (192, 21504, 3072): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_3",
    # (40-120-row sweep)
    (120, 3072, 6144): "Gemm_Cublaslt_id_66_tile_92_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (72, 6144, 2560): "Gemm_Cublaslt_id_66_tile_26_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_15",
    (48, 21504, 3072): "Gemm_Cublaslt_id_66_tile_134_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
    (96, 21504, 3072): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_7",
    (104, 21504, 3072): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
    (112, 21504, 3072): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
    (120, 21504, 3072): "Gemm_Cublaslt_id_66_tile_193_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
}
DECODE_ALGOS[("NVIDIA B200", 1304)].update(_ROUND18)
# listed shapes (GPU model, cuBLASLt version) -> (M, N, K) above MAX_M that take their entry without the per-shape
# timing on a one-device engine: measured against TunableOp's pick as well as the default (the 64-row gate_up: as fast
# as TunableOp's pick, round 18; DECODE_ALGOS' other entries
# were measured against the default alone, and keep the timing there: TunableOp's pick may be faster)
UNTIMED: dict[tuple, frozenset] = {("NVIDIA B200", 1304): frozenset(_ROUND18) | {(64, 21504, 3072)}}
_DECODE_ON = os.environ.get("SIMPLELOOP_DECODE_ALGOS", "1") == "1"
# the Triton decode GEMM with cuBLAS's bits (kernels/decode_gemm.py) where its table lists the shape for this GPU (H200)
_TRITON_ON = os.environ.get("SIMPLELOOP_TRITON_DECODE_GEMM", "1") == "1"
_DECODE: dict[tuple, dict | None] = {}  # (device, M, N, K) -> the algorithm taken (None: cuBLAS's default)
# Prompt-sized products between the decode and the prefill ranges, listed per row count (M, N, K): M is a prefill
# graph's bucket (cuda_graph_runner.PREFILL_BUCKETS), so every prompt that pads to it runs that product. cuBLAS's
# default changes tile with M here, and below ~1000 rows it splits K (other bits), so an algorithm is listed only for
# the row counts where it was measured faster and bit-equal (B200, IQuest-40B at 1024 rows, a single prompt of
# 961-1024 tokens; every hand-built configuration without split K timed in loops of a second at the power cap,
# internal sweeps at 1024 rows and over 256-6144 rows):
# down 239.8 -> 229.4 us (the default's 320x128 tile with 6 stages instead of 4; at 1280-1536 and 3072-4096 rows it
# is 2-40% slower than the default's other tiles there, at 256-768 the default splits K), qkv 63.8 -> 60.7, o_proj
# 42.7 -> 41.4, gate_up 441.6 -> 434.3; round 16 added Nanbeige4.2-3B (down and o_proj at 1024 / 2048 rows, gate_up
# at 832 / 896) and Dory-4B (qkv at 512 / 1024), round 17 their other buckets of 384-896 rows, each judged by the
# bucket graph's critical path in the engine (power-cap loops misranked some). Taken after its first product equals
# cuBLAS's bit for bit (the eager warm-up before the bucket's capture); ``SIMPLELOOP_PREFILL_ALGOS=0`` turns these off
# too.
BUCKET_ALGOS = {
    ("NVIDIA B200", 1304): {
        (1024, 7168, 5120): "Gemm_Cublaslt_id_66_tile_570_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
        (1024, 5120, 5120): "Gemm_Cublaslt_id_66_tile_184_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_9",
        (1024, 55296, 5120): "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_9",
        (1024, 5120, 27648): "Gemm_Cublaslt_id_66_tile_248_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_8",
        # Nanbeige4.2-3B and Dory-4B, the buckets of a single prompt's prefill graph (round 16: the 504 hand-built
        # configurations of each product at 1024 rows, the best two over 256-3072
        # rows, in sustained loops of a second at the power cap, us; then each listed bucket's prefill graph
        # per kernel in the engine, base-r16 against these, two rounds alternating): Nanbeige down 58.6 ->
        # 55.5 at 1024 rows, 118.8 -> 112.3 at 2048, o_proj 31.3 -> 28.0 at 1024, 62.0 -> 58.9 at 2048 (in the graph
        # both 3.26 -> 2.99 ms at 1024; its critical path 11.48 -> 11.37 ms, 22.14-22.57 -> 21.87 at 2048); gate_up
        # 116.2 -> 100.0 at 832, 117.4 -> 103.5 at 896 (in the graph that product is 4% slower, unthrottled, but the
        # kernels around it run faster: critical path 10.70 -> 10.56, 10.88 -> 10.72 ms, both rounds); Dory qkv 13.7 ->
        # 12.9 at 512, 25.9 -> 23.9 at 1024 (critical path 6.79 -> 6.70, 10.72 -> 10.65 ms). Not listed: the gate_up
        # winners at 1024 rows (1.7% / 2.4% at the power cap, 12% slower in the graph, no gain on its critical path),
        # Nanbeige's qkv and Dory's other products (within 1.1%), and the other row counts of 256-3072 (the default was
        # faster there, or split K: Nanbeige down at 256 rows, other bits).
        (1024, 3072, 10752): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (2048, 3072, 10752): "Gemm_Cublaslt_id_66_tile_31_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_8",
        (1024, 3072, 6144): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (2048, 3072, 6144): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (832, 21504, 3072): "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_9",
        (896, 21504, 3072): "Gemm_Cublaslt_id_66_tile_23_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_9",
        (512, 6144, 2560): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        (1024, 6144, 2560): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_5",
        # Round 17, the other buckets of 256-1024 rows (internal sweep: the 504 hand-built
        # configurations of each product at every bucket, sustained loops at the power cap, us; then each bucket's
        # prefill graph per kernel in the engine, base-r17 against these, two rounds alternating, twice):
        # Nanbeige gate_up 53.1 -> 46.5 at 384 rows, 88.7 -> 81.1 at 704, 89.9 -> 84.1 at 768, qkv 25.1 -> 23.2 at 576,
        # 38.0 -> 36.7 at 896, down 31.5 -> 30.4 at 512 (critical path 6.03 -> 5.91 ms at 384, 6.96 -> 6.93 at 512,
        # 7.30 -> 7.23 at 576, 8.89 -> 8.68 at 704, 9.07 -> 8.96 at 768, 10.66-10.76 -> 10.64-10.69 at 896, all four
        # rounds). Not listed: winners at the power cap that were slower in the graph (o_proj at 320 and 832 rows, every
        # product at 448, down at 704 / 768) and the 256-row ones (decode range, DECODE_ALGOS / cuBLASLt's own table).
        (384, 21504, 3072): "Gemm_Cublaslt_id_66_tile_535_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (512, 3072, 10752): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (576, 8192, 3072): "Gemm_Cublaslt_id_66_tile_209_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (704, 21504, 3072): "Gemm_Cublaslt_id_66_tile_535_stages_35_splitk_1_red_0_swizzle_0_custom_3_inner_0_cluster_9",
        (768, 21504, 3072): "Gemm_Cublaslt_id_66_tile_24_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (896, 8192, 3072): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6",
        # Dory (same sweep and judging): gate_up 28.3 -> 25.9 at 384 rows, 32.6 -> 31.8 at
        # 512, 39.8 -> 36.2 at 576, 48.0 -> 46.5 at 768, 55.9 -> 53.8 at 832; down 20.5 -> 18.1 and o_proj 12.5 -> 11.1
        # at 448; g_proj 11.6 -> 11.1 at 576, 13.7 -> 12.8 at 704, 14.0 -> 12.9 at 768 (critical path 6.03 -> 5.80 ms at
        # 384, 6.72 -> 6.55 at 448, 6.70 -> 6.53 at 512, 7.35 -> 7.16 at 576, 8.57 -> 8.48 at 704, 8.75 -> 8.60 at 768,
        # 9.60 -> 9.33 at 832, both rounds of each job). Not listed: qkv at 320 (level in the graph) and 640 (slower),
        # gate_up at 448 (slower), the 10240 x 2560 product (not in Dory's prefill graph).
        (384, 14336, 2560): "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_6",
        (448, 2560, 7168): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_9",
        (448, 2560, 4096): "Gemm_Cublaslt_id_66_tile_28_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_9",
        (512, 14336, 2560): "Gemm_Cublaslt_id_66_tile_184_stages_35_splitk_1_red_0_swizzle_0_custom_2_inner_0_cluster_9",
        (576, 4096, 2560): "Gemm_Cublaslt_id_66_tile_29_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (576, 14336, 2560): "Gemm_Cublaslt_id_66_tile_535_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (704, 4096, 2560): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (768, 4096, 2560): "Gemm_Cublaslt_id_66_tile_201_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_5",
        (768, 14336, 2560): "Gemm_Cublaslt_id_66_tile_248_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_6",
        (832, 14336, 2560): "Gemm_Cublaslt_id_66_tile_232_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
    },
    # H200, IQuest-40B at 1024 rows (round 15, internal sweep: every
    # heuristic and hand-built configuration, none splitting K as the default does not here, timed in loops of a second
    # at the power cap): gate_up 994.6 -> 955.2 us, down 473.3 -> 459.6, qkv 135.5 -> 130.3, o_proj 90.1 -> 87.8.
    ("NVIDIA H200", 1304): {
        (1024, 55296, 5120): "Gemm_Cublaslt_id_66_tile_248_stages_35_splitk_1_red_0_swizzle_0_custom_4_inner_0_cluster_5",
        (1024, 5120, 27648): "Gemm_Cublaslt_id_66_tile_248_stages_35_splitk_1_red_0_swizzle_0_custom_6_inner_0_cluster_5",
        (1024, 7168, 5120): "Gemm_Cublaslt_id_66_tile_165_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_3",
        (1024, 5120, 5120): "Gemm_Cublaslt_id_66_tile_248_stages_35_splitk_1_red_0_swizzle_0_custom_6_inner_0_cluster_5",
        # Nanbeige4.2-3B and Dory-4B (round 18), the buckets of a single prompt's prefill graph (320-1024 rows) and, for
        # Nanbeige, its mixed graphs (a prompt's bucket n plus 8 / 16 / 24 / 32 decoding requests: n + 8 ... n + 32
        # rows; H200 runs them in place of the side stream). Candidates: cuBLASLt's heuristic and hand-built algo-66
        # configurations from every tile it offers for these products (x cluster shapes x customs), bit-checked against
        # the default on seeded random input, ranked by single-product timings (internal
        # sweeps), the best 3-11 per (M, N, K). Those timings rank them poorly in the graph (they
        # move ~5% between jobs; most of their winners were level or slower in the graph), so each candidate was timed
        # in its graph: one engine recaptures the graph with the candidate listed and replays it in turn with the
        # start-up graph and a control (the start-up graph captured again), isolated and back to back
        # (bh_gab.py). That ranks well but flatters some: a graph replayed back to back on its own, near the power
        # cap, can be slower with an algorithm that wins among other graphs. So each graph's winners were kept only
        # where this tree's start-up graph beat base-r18's in separate engines, alternating four times, in every round,
        # replayed isolated and back to back (bh_gtime.py), graph ms isolated, base-r18 -> this tree: Nanbeige
        # p320 8.71 -> 8.25 (o_proj, down), p576 14.08 -> 13.63 (gate_up), mixed 384 x 8 10.21 -> 9.96 (down), 384 x 16
        # 10.41 -> 10.11 (o_proj, down), 384 x 32 11.48 -> 10.87 (o_proj); Dory p320 8.76 -> 8.39 (qkv, o_proj, down),
        # p448 11.86 -> 11.47 (qkv, gate_up, down). Not listed: graphs whose winners in the A/B lost or tied there -
        # Nanbeige p768 (all four products: 3.5-5.6% slower in every round), p832 (qkv: 1.2% faster isolated, 1.7%
        # slower back to back), p448 / p896 / mixed 1024 x 32 (faster isolated, not in every back-to-back round),
        # mixed 640 x 32 and 768 x 32 (level), Dory p512 / p640 / p832 / p1024 (level) - and the other graphs of
        # 320-1056 rows (no candidate faster, among them all of Nanbeige's mixed graphs of 16 / 24 decoding requests
        # but 384 x 16).
        (320, 3072, 6144): "Gemm_Cublaslt_id_66_tile_18_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_2",
        (320, 3072, 10752): "Gemm_Cublaslt_id_66_tile_18_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_2",
        (392, 3072, 10752): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_5_inner_0_cluster_3",
        (400, 3072, 6144): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_3",
        (400, 3072, 10752): "Gemm_Cublaslt_id_66_tile_400_stages_35_splitk_1_red_0_swizzle_0_custom_5_inner_0_cluster_3",
        (416, 3072, 6144): "Gemm_Cublaslt_id_66_tile_33_stages_35_splitk_1_red_0_swizzle_0_custom_1_inner_0_cluster_4",
        (576, 21504, 3072): "Gemm_Cublaslt_id_66_tile_32_stages_35_splitk_1_red_0_swizzle_0_custom_7_inner_0_cluster_3",
        (320, 2560, 4096): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
        (320, 2560, 7168): "Gemm_Cublaslt_id_66_tile_164_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
        (320, 6144, 2560): "Gemm_Cublaslt_id_66_tile_21_stages_35_splitk_1_red_0_swizzle_0_custom_4_inner_0_cluster_2",
        (448, 2560, 7168): "Gemm_Cublaslt_id_66_tile_183_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
        (448, 6144, 2560): "Gemm_Cublaslt_id_66_tile_200_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
        (448, 14336, 2560): "Gemm_Cublaslt_id_66_tile_208_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_2",
    },
}
_BUCKET_ON = _PREFILL_ON
_BUCKET: dict[tuple, dict | None] = {}  # (device, M, N, K) -> the algorithm taken (None: cuBLAS's default)


@functools.cache
def _gpu_key(index: int) -> tuple | None:
    """(GPU name, cuBLASLt major * 100 + minor): the key of the measured tables."""
    from simpleloop.kernels import cublaslt

    try:
        v = int(cublaslt._lib().cublasLtGetVersion())  # e.g. 130401
    except Exception:  # noqa: BLE001
        return None
    return torch.cuda.get_device_name(index), v // 100


def _prefill_table(index: int) -> dict:
    return PREFILL_ALGOS.get(_gpu_key(index), {})


def _decode_table(index: int) -> dict:
    return DECODE_ALGOS.get(_gpu_key(index), {})


def _decode_algo(x: torch.Tensor, w: torch.Tensor) -> dict | None:
    """The listed algorithm of a decode-size product that would run cuBLAS's default, once its first product (eager,
    outside a capture) equals cuBLAS's bit for bit; None: cuBLAS's default. An all-zero product (a warm-up's reset
    inputs: zeroed KV makes the attention output zero) proves nothing, and the decode graphs are captured right after
    such warm-ups: the check then runs on a seeded random input of the same shape instead."""
    from simpleloop.kernels import cublaslt

    index = x.device.index or 0
    key = (index, x.shape[0], w.shape[0], w.shape[1])
    if key in _DECODE:
        return _DECODE[key]
    if torch.cuda.is_current_stream_capturing():
        return None  # (decided at an eager product: the warm-up before each capture)
    name = _decode_table(index).get(key[1:]) if _DECODE_ON else None
    if name is None:
        _DECODE[key] = None
        return None
    probe = x
    ref = F.linear(probe, w)
    if not ref.any():
        gen = torch.Generator(device=x.device)
        gen.manual_seed(0)
        probe = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
        ref = F.linear(probe, w)
    cfg = None
    try:
        if torch.equal(cublaslt.linear(probe, w, cublaslt.parse_name(name)), ref):
            cfg = cublaslt.parse_name(name)
        else:
            logger.warning("decode GEMM %s: cuBLASLt's %s gives other bits than cuBLAS's default; not used", key[1:], name)
    except Exception as e:  # noqa: BLE001
        logger.warning("decode GEMM %s: %s not used (%s: %s)", key[1:], name, type(e).__name__, e)
    _DECODE[key] = cfg
    return cfg


def _bucket_algo(x: torch.Tensor, w: torch.Tensor) -> tuple[dict | None, torch.Tensor | None]:
    """The listed algorithm of a prompt-sized product (``BUCKET_ALGOS``; None: cuBLAS's default), and, at its first
    use, the product itself: computed both ways, the algorithm is taken for this (M, N, K) only if the two are equal
    bit for bit (an all-zero product proves nothing: decided at a later one)."""
    from simpleloop.kernels import cublaslt

    if _BASE_ONLY:
        return None, None
    index = x.device.index or 0
    key = (index, x.shape[0], w.shape[0], w.shape[1])
    if key in _BUCKET:
        return _BUCKET[key], None
    if torch.cuda.is_current_stream_capturing():
        return None, None  # (decided at an eager product: the warm-up before each capture)
    name = BUCKET_ALGOS.get(_gpu_key(index), {}).get(key[1:])
    if name is None:
        _BUCKET[key] = None
        return None, None
    out = F.linear(x, w)
    if not out.any():
        return None, out
    cfg = None
    try:
        algo = cublaslt.parse_name(name)
        if torch.equal(cublaslt.linear(x, w, algo), out):
            cfg = algo
        else:
            logger.warning("prompt GEMM %s: cuBLASLt's %s gives other bits than cuBLAS's default; not used", key[1:], name)
    except Exception as e:  # noqa: BLE001 - another cuBLASLt build or GPU: the default
        logger.warning("prompt GEMM %s: %s not used (%s: %s)", key[1:], name, type(e).__name__, e)
    _BUCKET[key] = cfg
    return cfg, out


def _prefill_algo(x: torch.Tensor, w: torch.Tensor) -> tuple[dict | None, torch.Tensor | None]:
    """The algorithm of a prefill-sized product of ``w``'s shape (None: cuBLAS's default), and, at its first use,
    the product itself: computed both ways, the algorithm is taken only if the two are equal bit for bit (and
    then for every later product of that shape: algorithms that do not split K do not change bits with M)."""
    from simpleloop.kernels import cublaslt

    if _BASE_ONLY:  # (also over a pick cached before: base_choices_only's promise)
        return None, None
    index = x.device.index or 0
    key = (index, w.shape[0], w.shape[1])
    if key in _PREFILL:
        return _PREFILL[key], None
    if torch.cuda.is_current_stream_capturing():
        return None, None  # (decided at an eager product)
    name = _prefill_table(index).get(key[1:])
    if name is None or _BASE_ONLY:
        _PREFILL[key] = None
        return None, None
    out = F.linear(x, w)
    cfg = None
    try:
        # compared in slices of rows: the first product runs after the KV pools are sized, and a second M x N output
        # plus its comparison would take ~1.4 GB for IQuest's gate_up at 8192 rows (a tiled algorithm that does not
        # split K computes each output tile the same way at any M)
        algo, step = cublaslt.parse_name(name), PREFILL_CHECK_ROWS
        if all(torch.equal(cublaslt.linear(x[i:i + step], w, algo), out[i:i + step]) for i in range(0, x.shape[0], step)):
            cfg = algo
        else:
            logger.warning("prefill GEMM %s: cuBLASLt's %s gives other bits than cuBLAS's default; not used",
                           key[1:], name)
    except Exception as e:  # noqa: BLE001 - another cuBLASLt build or GPU: the default
        logger.warning("prefill GEMM %s: %s not used (%s: %s)", key[1:], name, type(e).__name__, e)
    _PREFILL[key] = cfg
    return cfg, out


def linear(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """``F.linear(x, w, bias)``; for decode-size bf16 inputs on CUDA, the shape's tuned kernel; for prefill-sized
    ones, the shape's measured cuBLASLt algorithm where ``PREFILL_ALGOS`` has one."""
    if (x.dim() == 2 and x.shape[0] >= PREFILL_MIN_M and _PREFILL_ON and bias is None and x.is_cuda
            and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and fused_kernels_enabled() and not torch.is_grad_enabled()):
        cfg, out = _prefill_algo(x, w)
        if out is not None:
            return out
        if cfg is not None:
            from simpleloop.kernels import cublaslt

            try:
                return cublaslt.linear(x, w, cfg)
            except cublaslt.CublasLtError:
                pass  # (this row count has no such algorithm: cuBLAS's default, the same bits)
    if (LT_MAX_M < x.shape[0] < PREFILL_MIN_M and _BUCKET_ON and bias is None and x.dim() == 2 and x.is_cuda
            and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and fused_kernels_enabled() and not torch.is_grad_enabled()):
        cfg, out = _bucket_algo(x, w)
        if out is not None:
            return out
        if cfg is not None:
            from simpleloop.kernels import cublaslt

            try:
                return cublaslt.linear(x, w, cfg)
            except cublaslt.CublasLtError:
                pass  # (refused here, e.g. a workspace beside another stream: cuBLAS's default, the same bits)
    if ((_DECODE_ON or _TRITON_ON) and MAX_M < x.shape[0] <= LT_MAX_M and x.dim() == 2 and bias is None
            and x.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and x.is_contiguous()
            and w.is_contiguous() and _ENABLED and fused_kernels_enabled() and not torch.is_grad_enabled()
            and (_BASE_ONLY or not _lt(x.device.index or 0))):
        # (decode products above the small-M kernels' rows in a multi-device engine, and in every engine on a GPU
        # without the cuBLASLt candidate (H200), where they run cuBLAS's default: that, or a listed kernel with its
        # bits)
        out = _listed(x, w)
        return F.linear(x, w) if out is None else out
    if (
        not _ENABLED
        or not fused_kernels_enabled()
        or bias is not None
        or not x.is_cuda
        or x.dim() != 2
        or x.shape[0] > (LT_MAX_M if x.shape[0] >= LT_MIN_M and not _BASE_ONLY and _lt(x.device.index or 0) else MAX_M)
        or x.shape[0] == 0
        or x.dtype != torch.bfloat16
        or w.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not w.is_contiguous()
        or torch.is_grad_enabled()
    ):
        return F.linear(x, w, bias)
    group = _GROUP.get(x.device.index, x.device.index)
    key = (x.shape[0], w.shape[0], w.shape[1], group)
    backend = _CHOICE.get(key)
    if backend is None:
        if torch.cuda.is_current_stream_capturing():
            UNTIMED_IN_CAPTURE.add(key)
            return F.linear(x, w)
        if _DECODE_ON and x.shape[0] > MAX_M and key[:3] in UNTIMED.get(_gpu_key(group or 0), ()):
            # (a listed shape measured against TunableOp's pick as well as the default: its entry without timing; it
            # still runs only once its first product equals cuBLAS's, see _decode_algo)
            backend = _CHOICE[key] = "cublas"
        elif _THREAD.pinning:
            return F.linear(x, w)  # (not recorded: met outside, the shape is still chosen)
        else:
            backend, out = _choose(x, w, group or 0)
            _CHOICE[key] = backend
            if out is not None:
                return out
    if backend == "cublas":
        out = _listed(x, w)
        if out is not None:
            return out
    return _run(backend, x, w)


@functools.cache
def _triton_usable() -> bool:
    from simpleloop.kernels import has_triton

    return has_triton()


def _listed(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """The product of a listed kernel with cuBLAS's bits for a decode-size product whose kernel is cuBLAS's default, or
    None (cuBLAS's default): the Triton decode GEMM (``decode_gemm.TABLE``; PDL), else the cuBLASLt algorithm of
    ``DECODE_ALGOS``; each only after its first product of the shape equals cuBLAS's bit for bit."""
    if _TRITON_ON and _triton_usable():
        from simpleloop.kernels import decode_gemm

        cfg = decode_gemm.config(x, w)
        if cfg is not None:
            return decode_gemm.run(x, w, cfg)
    if _DECODE_ON and DECODE_ALGOS:
        cfg = _decode_algo(x, w)
        if cfg is not None:
            from simpleloop.kernels import cublaslt

            try:
                return cublaslt.linear(x, w, cfg)
            except cublaslt.CublasLtError:
                pass  # (refused on this device now: cuBLAS's default, the same bits)
    return None


def tuned_choices() -> dict[tuple, str]:
    """(M, N, K, device) -> backend, for logs and benchmarks."""
    return dict(_CHOICE)


# Every this many rows, the start-up's first uses of the kernels cuBLAS picks for an eager forward's products
# (``warm_up_rows``); 0: none
WARM_ROWS_STEP = int(os.environ.get("SIMPLELOOP_WARM_ROWS", "64"))


def warm_up_rows(products, step: int | None = None) -> tuple[int, float]:
    """Run each of ``products`` at every ``step``-th row count of its range and at its last, so that eager forwards
    find the kernels cuBLAS picks for their row counts loaded. Returns (products run, seconds).

    cuBLAS picks a kernel per (M, N, K), and over the row counts of prefill forwards that is dozens of kernels per
    weight, some for a few row counts only (B200, cuBLAS 13.4, its nvjet kernels: TML's attention projections take
    32-89 over 257-16384 rows, its products 457 in all). It loads a kernel at its first use, and the load waits for
    the device's queue: about 2 ms at an idle device, but behind the steps an eager forward is queued after the host
    waits for all of them (48 ms behind 50 ms queued), and the GPU then idles while the host launches again.
    ``CUDA_MODULE_LOADING`` does not change it (cuBLAS loads its kernels itself). TML's first offline load of 512
    requests in a process met 71 new kernels, 0.92 s of host time and about 0.5 s of its 14.9 s; a repeat met none.

    ``products``: (run, rows) pairs, ``run(m)`` issuing one product at ``m`` rows the way an eager forward does (in
    the forward's GEMM context, ``ModelRunner.eager_gemms``; the model's ``prefill_products``), ``rows`` the range of
    row counts it can take. Every 64th row count from the first reaches the kernels of 98% of the row counts (each
    count weighted alike; TML, B200): 1,796 products in 0.67 s of start-up, and the first offline load ran in 14.37 s
    instead of 15.02 (a repeat: 14.18); some kernels serve single row counts, so no step short of 1 reaches them all.
    The kernels and bits of every product stay as they were; only the time of the loads moves. ``step``: None,
    ``WARM_ROWS_STEP``."""
    step = WARM_ROWS_STEP if step is None else step
    if step <= 0 or not products:
        return 0, 0.0
    t, n = time.perf_counter(), 0
    with torch.no_grad():
        for run, rows in products:
            if len(rows) == 0:
                continue
            for m in (*rows[::step], *([rows[-1]] if (len(rows) - 1) % step else [])):
                run(m)
                n += 1
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()
    return n, time.perf_counter() - t
