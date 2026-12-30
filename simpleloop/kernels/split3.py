"""fp32 GEMMs whose activations hold bf16 values, on bf16 tensor cores.

Inkling's router (``F.linear(x.float(), w)``, x in bf16) and its message gates' up
projection (``g @ up^T``, g rounded to bf16 by the down GEMM) multiply bf16 values by
fp32 weights. Split each weight once into three bf16 terms, ``w = w1 + w2 + w3`` with
``w1 = bf16(w)``, ``w2 = bf16(w - w1)``, ``w3 = bf16(w - w1 - w2)`` (24 significant bits,
fp32's), and every product ``a * w_i`` is exact in the MMA's fp32 accumulator: the GEMM
runs at bf16 tensor-core rates (cuBLAS's fp32 GEMM is SIMT) with fp32-level accuracy.
Each K chunk accumulates the small terms first into a fresh accumulator that is then
added to the running sum in IEEE fp32 (``CHUNKED``), which keeps the tensor cores'
truncating accumulation from compounding over long K.

Weights that already hold bf16 values need the first term only: ``w2`` and ``w3`` are
zero then, and the MMAs that add them change nothing. ``split_terms`` keeps one term
for such weights (Inkling 2 Mini's checkpoint stores its router and message-gate
weights in bf16), and the kernel runs one MMA per K chunk instead of three: the same
chunks, the same order, the same bits. For the bits, the chunk's MMA must start from an
accumulator the compiler cannot see to be zero (``zero``, a launch argument): Triton
folds ``acc += dot(a, b)`` of a dot without accumulator into the MMA's accumulator, and
the tensor cores round that sum differently from the IEEE add.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from simpleloop.kernels.triton_ops import _pdl_wait, _prefetch_l2, cdiv, next_power_of_2, pdl
from simpleloop.kernels.block_quant_moe import _splitk_fixup
from simpleloop.kernels.inkling_triton import active_rows
from simpleloop.kernels import triton_ops as T_OPS


def _p2(n: int) -> int:
    return next_power_of_2(n)


# weights that hold bf16 values keep one term (``split_terms``); SIMPLELOOP_SPLIT1=0 keeps three (A/B checks)
ONE_TERM = os.environ.get("SIMPLELOOP_SPLIT1", "1") == "1"


def split3(w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """fp32 [...] -> bf16 [3, ...] with w1 + w2 + w3 == w to fp32 precision (into ``out``
    in place when given, so captured graphs keep reading the same buffer)."""
    w = w.float()
    w1 = w.to(torch.bfloat16)
    r = w - w1.float()
    w2 = r.to(torch.bfloat16)
    w3 = (r - w2.float()).to(torch.bfloat16)
    if out is None:
        return torch.stack([w1, w2, w3]).contiguous()
    for i, wi in enumerate((w1, w2, w3)):
        out[i].copy_(wi)
    return out


def split_terms(w: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """``split3(w)``, or its first term alone (bf16 [1, ...]) when every value of w is a
    bf16 value: the other two terms would be zero. ``out``: the stack returned earlier for
    this weight, refreshed in place (captured graphs keep reading it, and the kernel compiled
    for its number of terms): a three-term stack stays one, and weights that stop being bf16
    values cannot be refreshed into a one-term stack."""
    if out is not None and out.shape[0] == 3:
        return split3(w, out)
    w = w.float()
    w1 = w.to(torch.bfloat16)
    exact = bool((w1.float() == w).all())
    if out is not None:
        if not exact:
            raise ValueError("a weight that held bf16 values no longer does: its one-term GEMM (kernels/split3.py) may "
                             "be captured in CUDA graphs; load the model with SIMPLELOOP_SPLIT1=0")
        out[0].copy_(w1)
        return out
    return w1[None].contiguous() if ONE_TERM and exact else split3(w)


@triton.jit
def _gemm_split3_kernel(A, W, C, Part, Cnt, M, N, K, s_ab, s_am, s_wt, s_wb, s_wn, s_cb, s_cm, zero,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CHUNKED: tl.constexpr,
                        SPLIT: tl.constexpr, USE_PDL: tl.constexpr, TERMS: tl.constexpr = 3, PFL: tl.constexpr = 0,
                        Active=None):
    """C[b] = A[b] @ (W[0, b] + W[1, b] + W[2, b])^T, fp32 out; A bf16 [B, M, K]. SPLIT > 1:
    split-K over grid axis 2 (b * SPLIT + split), partials summed in split order. TERMS = 1:
    W holds the first term only (the others are zero): the same sums without their MMAs
    (``zero``: 0.0, the chunk accumulator's start, see the module docstring). PFL > 0: the
    program's weight rows (PFL 128-byte lines of its K range each) are prefetched into L2
    before the PDL wait (decode: the router's weights, while the kernel before it runs);
    the loop is unchanged. ``Active`` (uint8 [M]): an M tile none of whose rows is used is
    not computed (``inkling_triton.active_rows``; every split of it, so its split-K counter
    stays untouched)."""
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    if Active is not None:  # (loaded beside the weight prefetch, tested before the wait)
        unused = tl.max(tl.load(Active + m, mask=m < M, other=0), 0) == 0
    if PFL == 0:
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    b = (tl.program_id(2) // SPLIT).to(tl.int64)
    pid_s = tl.program_id(2) % SPLIT
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    mm = (m < M)[:, None]
    nm = (n < N)[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    ks_len = tl.cdiv(tl.cdiv(K, SPLIT), BK) * BK
    if PFL > 0:
        kl = pid_s * ks_len + tl.arange(0, PFL) * 64
        pm = nm & ((kl < K) & (kl < (pid_s + 1) * ks_len))[None, :]
        for term in tl.static_range(TERMS):
            _prefetch_l2(W + term * s_wt + b * s_wb + n[:, None].to(tl.int64) * s_wn + kl[None, :], pm)
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    for k0 in range(pid_s * ks_len, tl.minimum(K, (pid_s + 1) * ks_len), BK):
        k = k0 + tl.arange(0, BK)
        km = (k < K)[None, :]
        a = tl.load(A + b * s_ab + m[:, None].to(tl.int64) * s_am + k[None, :], mask=mm & km, other=0.0)
        wp = W + b * s_wb + n[:, None].to(tl.int64) * s_wn + k[None, :]
        if TERMS == 3:
            w3 = tl.load(wp + 2 * s_wt, mask=nm & km, other=0.0)
            w2 = tl.load(wp + s_wt, mask=nm & km, other=0.0)
        w1 = tl.load(wp, mask=nm & km, other=0.0)
        if CHUNKED:
            if TERMS == 3:
                part = tl.dot(a, tl.trans(w3))
                part = tl.dot(a, tl.trans(w2), part)
                part = tl.dot(a, tl.trans(w1), part)
            else:
                part = tl.dot(a, tl.trans(w1), tl.zeros((BM, BN), dtype=tl.float32) + zero)
            acc += part
        else:
            if TERMS == 3:
                acc = tl.dot(a, tl.trans(w3), acc)
                acc = tl.dot(a, tl.trans(w2), acc)
            acc = tl.dot(a, tl.trans(w1), acc)
    if SPLIT > 1:
        tile = (b * tl.num_programs(0) + tl.program_id(0)) * tl.num_programs(1) + tl.program_id(1)
        acc, last = _splitk_fixup(acc, Part, Cnt, tile, pid_s, SPLIT)
        if last == 0:
            return
    tl.store(C + b * s_cb + m[:, None].to(tl.int64) * s_cm + n[None, :], acc, mask=mm & (n < N)[None, :])


TILES: dict = {}


def _tiles(m: int, n: int, k: int) -> tuple[int, int, int, int, int, int]:
    """(BM, BN, BK, num_warps, num_stages, split-K)."""
    hit = TILES.get((m > 64, n, k))
    if hit:
        return hit
    bn = min(128, max(16, _p2(n)))
    bk = min(128, max(16, _p2(k)))
    if m <= 64:  # decode: one M tile, N and long K split across programs
        bm = 16 if m <= 16 else 32 if m <= 32 else 64
        return bm, min(bn, 32), bk, 4, 3, max(1, min(8, cdiv(k, 4 * bk)))
    if m <= 1024 and k > 128:  # large decode batches: a few M tiles, so split K (router at batch 256: 4 programs)
        return 64, min(bn, 64), 64, 4, 3, max(1, min(8, cdiv(k, 256)))
    # B200 / H200 sweeps: router [8192, 2304] x [128, 2304]^T 26 / 33 us (cuBLAS fp32 111 /
    # 135 us); message up [3, 8192, 64] x [3, 4608, 64]^T 167 / 193 us (429 / 424 us)
    if k <= 128:
        return 64, 64, bk, 4, 2, 1
    return 128, 64, 64, 4, 3, 1  # 40 KB per stage: fits H200's shared memory at 3 stages


def gemm_split3(a: torch.Tensor, w3: torch.Tensor, chunked: bool = True, prefetch: bool = False,
                active: torch.Tensor | None = None) -> torch.Tensor:
    """a: bf16 [M, K] or [B, M, K]; w3: ``split3`` (three terms) or ``split_terms`` (three, or
    one for bf16-valued weights) of an fp32 [N, K] / [B, N, K] weight. Returns fp32 [M, N] /
    [B, M, N]. prefetch: at decode sizes (one M tile), each program pulls its weight rows into
    L2 before its PDL wait (for calls whose predecessor lets this kernel start early). ``active``
    (bool [M] on the device): the rows whose output is used (``inkling_triton.active_rows``)."""
    from simpleloop.kernels.block_quant_moe import _split_counters

    squeeze = a.dim() == 2
    if squeeze:
        a, w3 = a[None], w3[:, None]
    nb, m, k = a.shape
    n = w3.shape[2]
    assert a.dtype == torch.bfloat16 and w3.dtype == torch.bfloat16 and a.stride(-1) == 1 and w3.stride(-1) == 1
    assert w3.shape[0] in (1, 3)
    c = torch.empty(nb, m, n, dtype=torch.float32, device=a.device)
    bm, bn, bk, nw, ns, split = _tiles(m, n, k)
    grid = (cdiv(m, bm), cdiv(n, bn), nb)
    cnt = _split_counters(a.device) if split > 1 else None
    if cnt is None or grid[0] * grid[1] * nb > cnt.numel():
        split = 1
    part = (torch.empty(grid[0] * grid[1] * nb * split * bm * bn, dtype=torch.float32, device=a.device)
            if split > 1 else c)
    _gemm_split3_kernel[(grid[0], grid[1], nb * split)](
        a, w3, c, part, cnt if cnt is not None else c, m, n, k, a.stride(0), a.stride(1), w3.stride(0),
        w3.stride(1), w3.stride(2), c.stride(0), c.stride(1), 0.0, BM=bm, BN=bn, BK=bk, CHUNKED=chunked, SPLIT=split,
        TERMS=w3.shape[0], PFL=_p2(cdiv(cdiv(cdiv(k, split), bk) * bk, 64))
        if prefetch and m <= 64 and T_OPS.preload("split3") else 0,
        Active=active_rows(active, grid[0] * grid[1] * nb * split), num_warps=nw, num_stages=ns, **pdl(a))
    return c[0] if squeeze else c


def router_logits(x: torch.Tensor, w: torch.Tensor, w3: torch.Tensor | None = None,
                  active: torch.Tensor | None = None) -> torch.Tensor:
    """``F.linear(x.float(), w)`` (fp32 logits); on bf16 tensor cores when ``w3`` holds
    ``split3(w)`` and x is bf16 (``active``: ``gemm_split3``'s)."""
    if w3 is not None and x.dtype == torch.bfloat16 and x.stride(-1) == 1 and x.is_cuda:
        return gemm_split3(x, w3, prefetch=True, active=active)
    return F.linear(x.float(), w)
