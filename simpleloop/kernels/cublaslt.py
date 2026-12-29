"""bf16 GEMMs through cuBLASLt with a chosen algorithm, or with any algorithm that does not split K.

``linear(x, w)`` is ``F.linear(x, w)`` (``x [M, K] @ w[N, K].T``, fp32 accumulation, bf16 out) on the cuBLASLt
that PyTorch loaded, called through ctypes:

* with ``config`` (an algorithm configuration: id, tile, stages, split-K, reduction, swizzle, custom option, inner
  and cluster shape, as PyTorch's TunableOp names them), that algorithm (``cublasLtMatmulAlgoInit``, checked with
  ``cublasLtMatmulAlgoCheck``);
* without, cuBLASLt's first heuristic choice among the algorithms that do not split K (the preference's reduction
  scheme mask is ``CUBLASLT_REDUCTION_SCHEME_NONE``).

Why: every algorithm that does not split K accumulates each output element over K in the same order (the tensor
cores' K-steps one after the other), so its bits do not depend on the tile shape or on M (B200, 64 algorithms
over 8 prefill shapes of Nanbeige and IQuest-40B, 0 bits differ). cuBLAS's own choice for a few rows often
splits K, which changes the bits. So a product over some rows of a large batch, computed without split K, gives
the same bits as those rows of the whole product that cuBLAS computes without split K, which is what it does for
prefill-sized batches (``model_executor/prune.py`` checks it per shape before relying on it).

Plans (descriptors, the chosen algorithm, its workspace size) are kept per device, shape and configuration; the
workspace (32 MiB per device) is allocated only when an algorithm needs one. A plan
that cannot be made (no such algorithm, an unsupported shape) raises ``CublasLtError``; callers fall back to
``F.linear``.
"""

from __future__ import annotations

import ctypes
import functools
import threading

import torch

CUBLAS_COMPUTE_32F = 68
CUDA_R_32F, CUDA_R_16BF = 0, 14
CUBLAS_OP_T = 1
DESC_TRANSA = 3
PREF_MAX_WORKSPACE_BYTES, PREF_REDUCTION_SCHEME_MASK = 1, 3
REDUCTION_SCHEME_NONE = 0
# cublasLtMatmulAlgoConfigAttributes_t: (attribute, ctypes type), in TunableOp's name order
CONFIG_FIELDS = (
    ("id", 0, ctypes.c_int32), ("tile", 1, ctypes.c_uint32), ("stages", 6, ctypes.c_uint32),
    ("splitk", 2, ctypes.c_int32), ("red", 3, ctypes.c_uint32), ("swizzle", 4, ctypes.c_uint32),
    ("custom", 5, ctypes.c_uint32), ("inner", 7, ctypes.c_uint16), ("cluster", 8, ctypes.c_uint16),
)
WORKSPACE_BYTES = 32 << 20


class CublasLtError(RuntimeError):
    pass


class _Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class _Heuristic(ctypes.Structure):
    _fields_ = [("algo", _Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int),
                ("wavesCount", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


@functools.cache
def _lib() -> ctypes.CDLL:
    """The libcublasLt that this process loaded with PyTorch (found in /proc/self/maps)."""
    z = torch.zeros(8, 8, device="cuda", dtype=torch.bfloat16)
    torch.nn.functional.linear(z, z)  # (cuBLAS and cuBLASLt are loaded by the first product)
    path = None
    with open("/proc/self/maps") as f:
        for line in f:
            if "libcublasLt.so" in line:
                path = line.split()[-1]
                break
    if path is None:
        raise CublasLtError("libcublasLt is not loaded in this process")
    lib = ctypes.CDLL(path)
    vp, sz = ctypes.c_void_p, ctypes.c_size_t
    lib.cublasLtCreate.argtypes = [ctypes.POINTER(vp)]
    lib.cublasLtMatmulDescCreate.argtypes = [ctypes.POINTER(vp), ctypes.c_int, ctypes.c_int]
    lib.cublasLtMatmulDescSetAttribute.argtypes = [vp, ctypes.c_int, vp, sz]
    lib.cublasLtMatrixLayoutCreate.argtypes = [ctypes.POINTER(vp), ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
                                               ctypes.c_int64]
    lib.cublasLtMatmulPreferenceCreate.argtypes = [ctypes.POINTER(vp)]
    lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [vp, ctypes.c_int, vp, sz]
    lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [vp, vp, vp, vp, vp, vp, vp, ctypes.c_int,
                                                   ctypes.POINTER(_Heuristic), ctypes.POINTER(ctypes.c_int)]
    lib.cublasLtMatmulAlgoInit.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Algo)]
    lib.cublasLtMatmulAlgoConfigSetAttribute.argtypes = [ctypes.POINTER(_Algo), ctypes.c_int, vp, sz]
    lib.cublasLtMatmulAlgoConfigGetAttribute.argtypes = [ctypes.POINTER(_Algo), ctypes.c_int, vp, sz,
                                                         ctypes.POINTER(sz)]
    lib.cublasLtMatmulAlgoCheck.argtypes = [vp, vp, vp, vp, vp, vp, ctypes.POINTER(_Algo), ctypes.POINTER(_Heuristic)]
    lib.cublasLtMatmul.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.POINTER(_Algo), vp, sz, vp]
    for f in ("cublasLtMatmulDescDestroy", "cublasLtMatrixLayoutDestroy", "cublasLtMatmulPreferenceDestroy"):
        getattr(lib, f).argtypes = [vp]
    lib.cublasLtGetVersion.restype = sz
    return lib


def _check(status: int, what: str) -> None:
    if status != 0:
        raise CublasLtError(f"{what}: cuBLAS status {status}")


_LOCK = threading.Lock()
_HANDLES: dict[int, ctypes.c_void_p] = {}
_WORKSPACES: dict[int, torch.Tensor] = {}
_ONE, _ZERO = ctypes.c_float(1.0), ctypes.c_float(0.0)


def _handle(dev: int) -> ctypes.c_void_p:
    h = _HANDLES.get(dev)
    if h is None:
        h = ctypes.c_void_p()
        with torch.cuda.device(dev):  # (the handle binds to the current device)
            _check(_lib().cublasLtCreate(ctypes.byref(h)), "cublasLtCreate")
        _HANDLES[dev] = h
    return h


def _workspace(dev: int, size: int) -> int:
    """The workspace for a plan that needs ``size`` bytes on ``dev`` (0: none). Allocated once, at the first plan
    that needs one, at the largest size any plan may take (``WORKSPACE_BYTES``): CUDA graphs captured with it keep
    its address, so it is never reallocated."""
    if size == 0:
        return 0
    ws = _WORKSPACES.get(dev)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise CublasLtError("no workspace yet: a plan that needs one runs eagerly first")
        ws = _WORKSPACES[dev] = torch.empty(WORKSPACE_BYTES, dtype=torch.uint8, device=f"cuda:{dev}")
    return ws.data_ptr()


def algo_config(algo: _Algo) -> dict:
    """The configuration of a cuBLASLt algorithm (TunableOp's fields)."""
    lib, out = _lib(), {}
    for name, attr, ct in CONFIG_FIELDS:
        v, n = ct(), ctypes.c_size_t()
        _check(lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), attr, ctypes.byref(v), ctypes.sizeof(v),
                                                         ctypes.byref(n)), f"config {name}")
        out[name] = int(v.value)
    return out


def config_name(cfg: dict) -> str:
    """TunableOp's name of an algorithm configuration."""
    return ("Gemm_Cublaslt_id_{id}_tile_{tile}_stages_{stages}_splitk_{splitk}_red_{red}_swizzle_{swizzle}_custom_{custom}"
            "_inner_{inner}_cluster_{cluster}").format(**cfg)


def parse_name(name: str) -> dict:
    """``config_name``'s inverse."""
    parts = name.split("_")
    vals = {parts[i]: int(parts[i + 1]) for i in range(2, len(parts) - 1, 2)}
    return {f: vals[f] for f, _, _ in CONFIG_FIELDS}


class _Plan:
    def __init__(self, dev: int, m: int, n: int, k: int, config: tuple | None):
        lib, vp = _lib(), ctypes.c_void_p
        self.dev = dev
        self.handle = _handle(dev)
        self.desc, self.a, self.b, self.c, self.pref = vp(), vp(), vp(), vp(), vp()
        _check(lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc")
        op = ctypes.c_int32(CUBLAS_OP_T)
        _check(lib.cublasLtMatmulDescSetAttribute(self.desc, DESC_TRANSA, ctypes.byref(op), 4), "transa")
        # column-major: D [N, M] = op(A) [N, K] x B [K, M], A = w ([K, N] column-major, transposed), B = x
        _check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.a), CUDA_R_16BF, k, n, k), "layout A")
        _check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.b), CUDA_R_16BF, k, m, k), "layout B")
        _check(lib.cublasLtMatrixLayoutCreate(ctypes.byref(self.c), CUDA_R_16BF, n, m, n), "layout C")
        _check(lib.cublasLtMatmulPreferenceCreate(ctypes.byref(self.pref)), "preference")
        ws = ctypes.c_size_t(WORKSPACE_BYTES)
        _check(lib.cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_MAX_WORKSPACE_BYTES, ctypes.byref(ws), 8), "ws")
        res = _Heuristic()
        if config is None:
            mask = ctypes.c_uint32(REDUCTION_SCHEME_NONE)
            _check(lib.cublasLtMatmulPreferenceSetAttribute(self.pref, PREF_REDUCTION_SCHEME_MASK, ctypes.byref(mask), 4),
                   "reduction mask")
            got = ctypes.c_int(0)
            _check(lib.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, self.pref,
                                                      1, ctypes.byref(res), ctypes.byref(got)), "heuristic")
            if got.value < 1 or res.state != 0:
                raise CublasLtError(f"no algorithm without split K for M={m} N={n} K={k}")
            self.algo = res.algo
        else:
            self.algo = _Algo()
            cfg = dict(config)
            _check(lib.cublasLtMatmulAlgoInit(self.handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,
                                              CUDA_R_16BF, CUDA_R_16BF, cfg["id"], ctypes.byref(self.algo)), "algo init")
            for name, attr, ct in CONFIG_FIELDS[1:]:
                v = ct(cfg[name])
                _check(lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(self.algo), attr, ctypes.byref(v),
                                                                 ctypes.sizeof(v)), f"config {name}")
            _check(lib.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.a, self.b, self.c, self.c,
                                               ctypes.byref(self.algo), ctypes.byref(res)), "algo check")
        if res.workspaceSize > WORKSPACE_BYTES:
            raise CublasLtError(f"algorithm needs {res.workspaceSize} bytes of workspace")
        if res.workspaceSize > 0 and dev in _OVERLAP:
            raise CublasLtError(f"algorithm needs {res.workspaceSize} bytes of workspace, shared by this device's "
                                "streams, two of which run at once")
        self.config = algo_config(self.algo)
        if config is None and self.config["splitk"] > 1:
            raise CublasLtError(f"the heuristic split K ({self.config}) under a mask without reductions")
        self.ws_size = int(res.workspaceSize)

    def run(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.ws_size and self.dev in _OVERLAP:
            raise CublasLtError("a plan with a workspace on a device whose streams overlap")
        ws = _workspace(self.dev, self.ws_size)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        _check(_lib().cublasLtMatmul(self.handle, self.desc, ctypes.byref(_ONE), w.data_ptr(), self.a, x.data_ptr(),
                                     self.b, ctypes.byref(_ZERO), out.data_ptr(), self.c, out.data_ptr(), self.c,
                                     ctypes.byref(self.algo), ws, self.ws_size, stream), "cublasLtMatmul")
        return out

    def __del__(self):
        try:
            lib = _lib()
            lib.cublasLtMatmulDescDestroy(self.desc)
            for layout in (self.a, self.b, self.c):
                lib.cublasLtMatrixLayoutDestroy(layout)
            lib.cublasLtMatmulPreferenceDestroy(self.pref)
        except Exception:  # noqa: BLE001 - at interpreter exit
            pass


_PLANS: dict[tuple, _Plan] = {}
# Devices whose engine replays graphs on two streams at once (side-stream prefill graphs beside decode graphs,
# ``prefill_side_stream``; stage steps' token boundaries beside a loop pass, ``stage_side_stream``): the one workspace
# of a device is shared by its streams, so plans that need one are refused there (the callers fall back to cuBLAS's
# default, the same bits). B200's plans need none; H200's take 4 bytes, and H200 runs no side stream by default. Set by
# the engine that has the device: at its start-up, and with every turn it takes there (``Engine._take_over``).
_OVERLAP: set[int] = set()


def streams_overlap(dev: int, overlap: bool = True) -> None:
    """Whether device ``dev``'s engine runs two streams at once: if so, from now on no plan that needs a workspace
    runs there (cached ones included)."""
    with _LOCK:
        if not overlap:
            _OVERLAP.discard(dev)
            return
        if dev in _OVERLAP:
            return
        _OVERLAP.add(dev)
        for key in [k for k, p in _PLANS.items() if k[0] == dev and p.ws_size > 0]:
            del _PLANS[key]


MAX_PLANS = 4096  # (one per row count: prefill forwards of every size; beyond this the cache starts again)


def plan(dev: int, m: int, n: int, k: int, config: dict | None = None) -> _Plan:
    key = (dev, m, n, k, None if config is None else tuple(sorted(config.items())))
    p = _PLANS.get(key)
    if p is None:
        with _LOCK:
            p = _PLANS.get(key)
            if p is None:
                if len(_PLANS) >= MAX_PLANS:
                    _PLANS.clear()
                p = _PLANS[key] = _Plan(dev, m, n, k, key[-1])
    return p


def linear(x: torch.Tensor, w: torch.Tensor, config: dict | None = None) -> torch.Tensor:
    """``F.linear(x, w)`` for contiguous bf16 ``x [M, K]`` and ``w [N, K]`` on CUDA, with the algorithm ``config``
    (None: cuBLASLt's first one without split K). Raises ``CublasLtError`` where cuBLASLt has none."""
    m, k = x.shape
    n = w.shape[0]
    if not (x.is_contiguous() and w.is_contiguous() and x.dtype == w.dtype == torch.bfloat16 and w.shape[1] == k):
        raise CublasLtError("bf16 contiguous operands only")
    p = plan(x.device.index or 0, m, n, k, config)
    return p.run(x, w, torch.empty(m, n, dtype=x.dtype, device=x.device))
