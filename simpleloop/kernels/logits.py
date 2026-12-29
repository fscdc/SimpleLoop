"""Triton kernels after the LM head: the final logit softcap, and the greedy choice.

``softcap_logits``: ``tanh(x / cap) * cap`` over the LM head's output columns ``[:v]``, in fp32, as one pass instead
of PyTorch's four (the slice to fp32, ``x * (1 / cap)``, ``tanh``, ``* cap``). It computes PyTorch's steps: the
division by a scalar is a product with the fp32 reciprocal, then libdevice's ``tanhf`` (CUDA's), then the product
with the fp32 cap. Triton links libdevice with flush-to-zero, so a subnormal ``x / cap`` skips the ``tanh``
(``tanhf`` returns it). Its inputs are bf16, so ``tests/test_logits_kernels.py`` checks every one of the 65,536
values.

``argmax_rows``: ``x.argmax(-1)`` of an fp32 or bf16 [rows, columns] tensor in two launches: programs over column chunks
keep each row's largest (value, column) pair, the second launch picks among a row's pairs. Ties go to the lowest
column, a NaN wins (the lowest NaN column) and -0.0 equals 0.0, as in PyTorch's reduction.
"""

from __future__ import annotations

import functools
import os

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

# SIMPLELOOP_LOGITS_KERNELS=0: PyTorch's ops (A/B)
ON = os.environ.get("SIMPLELOOP_LOGITS_KERNELS", "1") == "1"
# compute capabilities (major) the kernels run on: the GPU types the suite and the engine's identity ran on with them
# (H200, B200)
ARCHS = (9, 10)


@functools.cache
def _arch_ok(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] in ARCHS


def enabled(x: torch.Tensor) -> bool:
    return ON and x.is_cuda and _arch_ok(x.device.index if x.device.index is not None else torch.cuda.current_device())


@triton.jit
def _softcap_kernel(X, Y, v, sx, sy, inv, cap, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < v
    t = tl.load(X + row * sx + c, mask=m, other=0.0).to(tl.float32) * inv
    # Triton's libdevice flushes a subnormal input to zero; CUDA's tanhf (PyTorch's) returns it
    th = tl.where(tl.abs(t) < 1.17549435e-38, t, libdevice.tanh(t))
    tl.store(Y + row * sy + c, th * cap, mask=m)


def softcap_logits(x: torch.Tensor, v: int, cap: float) -> torch.Tensor:
    """``torch.tanh(x[:, :v].float() / cap) * cap`` for a [rows, >= v] tensor with unit column stride."""
    n = x.shape[0]
    y = torch.empty(n, v, dtype=torch.float32, device=x.device)
    if n == 0:
        return y
    inv = float(np.float32(1.0) / np.float32(cap))  # PyTorch's ``x / scalar``: x * (1 / scalar), in fp32
    BLOCK = 2048
    _softcap_kernel[(n, triton.cdiv(v, BLOCK))](x, y, v, x.stride(0), y.stride(0), inv, float(np.float32(cap)),
                                                BLOCK=BLOCK, num_warps=4)
    return y


@triton.jit
def _pick(av, ai, bv, bi):
    """The (value, column) pair PyTorch's argmax keeps of two: the larger value, a NaN above any number, the lower
    column on equal values (-0.0 == 0.0) or two NaNs; an empty pair (column 2^31 - 1) loses."""
    an, bn = av != av, bv != bv
    a = (av > bv) | (an & ~bn) | (((av == bv) | (an & bn)) & (ai < bi))
    a = (a & (ai != 2147483647)) | (bi == 2147483647)
    return tl.where(a, av, bv), tl.where(a, ai, bi)


@triton.jit
def _argmax_part_kernel(X, PV, PI, v, sx, chunk, parts, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    lo = part * chunk
    bv = tl.full([BLOCK], float("-inf"), tl.float32)
    bi = tl.full([BLOCK], 2147483647, tl.int32)
    for s in range(lo, lo + chunk, BLOCK):  # each lane over increasing columns: a later equal value never wins
        c = s + tl.arange(0, BLOCK)
        m = c < v
        x = tl.load(X + row * sx + c, mask=m, other=float("-inf")).to(tl.float32)  # (bf16: an exact widening)
        take = m & ((x > bv) | ((x != x) & (bv == bv)) | (bi == 2147483647))
        bv = tl.where(take, x, bv)
        bi = tl.where(take, c, bi)
    rv, ri = tl.reduce((bv, bi), 0, _pick)
    tl.store(PV + row * parts + part, rv)
    tl.store(PI + row * parts + part, ri)


@triton.jit
def _argmax_final_kernel(PV, PI, Out, parts, PARTS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, PARTS)
    m = o < parts
    rv, ri = tl.reduce((tl.load(PV + row * parts + o, mask=m, other=float("-inf")),
                        tl.load(PI + row * parts + o, mask=m, other=2147483647)), 0, _pick)
    tl.store(Out + row, ri.to(tl.int64))


_SMS: dict[int, int] = {}


def _sms(dev: int) -> int:
    if dev not in _SMS:
        _SMS[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    return _SMS[dev]


def _layout(n: int, v: int, sms: int, block: int, per_sm: int) -> tuple[int, int]:
    """(parts, chunk) of ``argmax_rows`` for n rows of v columns: about per_sm programs per SM over the whole
    tensor, each a whole number of blocks."""
    parts = max(1, min(triton.cdiv(v, block), triton.cdiv(per_sm * sms, n), 1024))
    chunk = triton.cdiv(triton.cdiv(v, parts), block) * block
    return triton.cdiv(v, chunk), chunk


def argmax_rows(x: torch.Tensor, block: int = 1024, warps: int = 4, per_sm: int = 8) -> torch.Tensor:
    """``x.argmax(-1)`` (int64) of an fp32 or bf16 [rows, columns] tensor with unit column stride (bf16: the columns
    of ``x.float().argmax(-1)``, each value compared as its exact widening)."""
    n, v = x.shape
    out = torch.empty(n, dtype=torch.int64, device=x.device)
    if n == 0:
        return out
    parts, chunk = _layout(n, v, _sms(x.device.index or 0), block, per_sm)
    pv = torch.empty(n, parts, dtype=torch.float32, device=x.device)
    pi = torch.empty(n, parts, dtype=torch.int32, device=x.device)
    _argmax_part_kernel[(n, parts)](x, pv, pi, v, x.stride(0), chunk, parts, BLOCK=block, num_warps=warps)
    _argmax_final_kernel[(n,)](pv, pi, out, parts, PARTS=triton.next_power_of_2(parts),
                               num_warps=1 if parts <= 256 else 4)
    return out


def warm_up_argmax(device: torch.device, v: int, block: int = 1024, warps: int = 4, per_sm: int = 8,
                   dtypes: tuple = (torch.float32, torch.bfloat16)) -> int:
    """Compile the binaries ``argmax_rows`` takes for rows of v columns, for every row count (``JITFunction.warmup``:
    compiled, not launched), and load them onto the device (``jit_variants.load_compiled``). Its split follows the row
    count: ``parts``, an integer Triton specializes (equal to 1, divisible by 16), and the final launch's PARTS and
    warps. The sampler runs it eagerly after every forward and no start-up run samples, so on an empty Triton cache the
    first batch of each size class compiled one while requests waited (Inkling 2 Mini on B200: 7 configurations over
    1-256 rows). ``dtypes``: of the logits (float32, and the decode steps' bf16 that greedy batches take as they are,
    ``Sampler.sample``). Returns the configurations."""
    dev = device.index if device.index is not None else torch.cuda.current_device()
    sms = _sms(dev)
    xs = [torch.empty(1, v, dtype=dt, device=device) for dt in dtypes]
    pv = torch.empty(1, dtype=torch.float32, device=device)
    pi = torch.empty(1, dtype=torch.int32, device=device)
    out = torch.empty(1, dtype=torch.int64, device=device)
    seen = set()
    with torch.cuda.device(device):
        for n in range(1, per_sm * sms + 2):  # (from per_sm * SMs rows on: one part per row)
            parts, chunk = _layout(n, v, sms, block, per_sm)
            key = (parts == 1, parts % 16 == 0, triton.next_power_of_2(parts))
            if key in seen:
                continue
            seen.add(key)
            # (x's row stride as argmax_rows passes it for a [n, v] tensor: v)
            for x in xs:
                _argmax_part_kernel.warmup(x, pv, pi, v, v, chunk, parts, BLOCK=block, num_warps=warps, grid=(1,))
            _argmax_final_kernel.warmup(pv, pi, out, parts, PARTS=triton.next_power_of_2(parts),
                                        num_warps=1 if parts <= 256 else 4, grid=(1,))
    from simpleloop.kernels.jit_variants import load_compiled

    load_compiled((_argmax_part_kernel, _argmax_final_kernel), (dev,))  # (loaded now, not at the first batches)
    return len(seen)
