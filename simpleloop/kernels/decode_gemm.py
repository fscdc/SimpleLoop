"""Decode GEMMs with cuBLAS's bits, as Triton kernels launched with PDL (H200).

``x [M, K] @ w [N, K].T`` at decode sizes, computed as cuBLAS's default computes it on H200, bit for bit: each output
accumulates over K in one chain of tensor-core steps (``tl.dot`` into one fp32 accumulator, K in order, which compiles
to Hopper's wgmma as cuBLAS's nvjet kernels do), or, for the shapes where cuBLAS's default splits K (factor S, fp32
partials reduced after), S such chains over equal K ranges, summed in split order by the last of a column's programs
to finish (a counter per column block, which that program resets). On H200 every configuration measured gave
cuBLAS's bits: 5 unsplit shapes of Nanbeige4.2-3B and IQuest-40B at 16 / 32 / 64 rows, 30-40 tiles each, and the
split-K shapes with the default's factor, the sum separate or fused (internal sweep);
without the default's split factor the bits differ (0.4-3% of the outputs).

What the kernel adds over cuBLAS is its launch: with PDL, its programs start while the kernel before them (a norm, the
SiLU) still runs, pull the first columns of their weight rows into the L2 (weights are static: nothing of the step
writes them) and only then wait for that kernel's output; the next kernel may start while it drains. cuBLAS's nvjet
kernels after a norm start only once it has ended, and cuBLASLt's algorithms on H200 memset a 4-byte workspace before
each product. The split-K shapes also lose cuBLAS's separate reduction kernel.

A shape runs it only where ``TABLE`` lists a configuration for (GPU, M, N, K) (measured per shape: tile, stages,
warps, split, prefetched columns), and only once its first product (eager, outside a capture: the warm-up before each
graph's capture) equals cuBLAS's bit for bit; otherwise cuBLAS. ``SIMPLELOOP_TRITON_DECODE_GEMM=0`` keeps cuBLAS.
The split-K configurations use a workspace per device and shape (fp32 partials and the counters), so they are not
used where a device's streams overlap (``cublaslt.streams_overlap``: side-stream prefill graphs, stage steps' side stream).
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from simpleloop.kernels.triton_ops import _prefetch_l2

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SIMPLELOOP_TRITON_DECODE_GEMM", "1") == "1"

# GPU name -> {(M, N, K): (BLOCK_N, BLOCK_K, stages, warps, split, prefetched columns of K)}
# Measured on H200 (hd_tgemm.py: CUDA graphs over weight copies past the L2, us per product against cuBLAS's
# default, which includes its split-K reduction; hd_tchain.py: PDL and a 256-column prefetch took 0.5-1.2 us more off
# each product after a norm). Nanbeige4.2-3B: qkv 14.5 -> 14.0 at 16 rows, 15.6 -> 14.9 at 64; gate_up 34.9 -> 32.8 at
# 16 (at 64 cuBLAS is faster: not listed); o_proj (split 2) 14.0 -> 12.6 at 16, 14.7 -> 14.4 at 64; down (split 2)
# 21.2 -> 19.3 at 16, 22.0 -> 21.7 at 64. IQuest-40B: qkv 20.3 -> 19.5 at 16, 20.6 -> 20.0 at 32; o_proj 15.5 -> 15.3
# / 15.7 -> 15.7; gate_up 150.4 -> 132.8 at 16 (cuBLASLt's listed algorithm: 132.5 plus its workspace memset), 137.3
# -> 137.5 at 32; down (split 3) 72.6 -> 68.8 at 16, 74.0 -> 70.4 at 32.
TABLE: dict[str, dict[tuple, tuple]] = {
    "NVIDIA H200": {
        (16, 8192, 3072): (64, 128, 5, 4, 1, 256),
        (64, 8192, 3072): (64, 128, 5, 4, 1, 256),
        (16, 21504, 3072): (64, 128, 3, 4, 1, 256),
        (16, 3072, 6144): (64, 256, 4, 4, 2, 256),
        (64, 3072, 6144): (64, 128, 5, 4, 2, 256),
        (16, 3072, 10752): (64, 256, 4, 4, 2, 256),
        (64, 3072, 10752): (64, 128, 5, 4, 2, 256),
        (16, 7168, 5120): (64, 256, 4, 4, 1, 256),
        (32, 7168, 5120): (64, 256, 4, 4, 1, 256),
        (16, 5120, 5120): (64, 256, 4, 4, 1, 256),
        (32, 5120, 5120): (64, 256, 4, 4, 1, 256),
        (16, 55296, 5120): (128, 128, 3, 4, 1, 256),
        (32, 55296, 5120): (256, 128, 3, 8, 1, 256),
        (16, 5120, 27648): (64, 128, 4, 4, 3, 256),
        (32, 5120, 27648): (128, 128, 4, 8, 3, 256),
    },
}

_TAKEN: dict[tuple, tuple | None] = {}  # (device, M, N, K) -> the configuration taken (None: cuBLAS)
_WORKSPACE: dict[tuple, tuple] = {}  # (device, M, N, K, split, BLOCK_N) -> (fp32 partials, int32 counters)


@triton.jit
def _gemm_kernel(X, W, O, P, C, M, N, K, sxm, swn, som, KS, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr,
                 BLOCK_K: tl.constexpr, SPLIT: tl.constexpr, PRE: tl.constexpr, USE_PDL: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    k0 = pid_s * KS
    rows = W + offs_n[:, None].to(tl.int64) * swn
    if PRE > 0:  # (before the wait: the weight is static)
        lines = k0 + tl.arange(0, PRE // 64) * 64
        _prefetch_l2(rows + lines[None, :], (lines < k0 + KS)[None, :] & (offs_n < N)[:, None])
    if USE_PDL:
        gdc_wait()
        gdc_launch_dependents()
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for k in range(k0, k0 + KS, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        w = tl.load(rows + offs_k[None, :])
        x = tl.load(X + offs_m[None, :] * sxm + offs_k[:, None], mask=offs_m[None, :] < M, other=0.0)
        acc = tl.dot(w, x, acc)
    mask = offs_m[None, :] < M
    if SPLIT == 1:
        tl.store(O + offs_m[None, :] * som + offs_n[:, None], acc.to(O.dtype.element_ty), mask=mask)
    else:
        tile = offs_m[None, :] * N + offs_n[:, None]
        tl.store(P + pid_s.to(tl.int64) * M * N + tile, acc, mask=mask)
        tl.debug_barrier()
        old = tl.atomic_add(C + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT - 1:  # the column block's last split: the partials in split order, as cuBLAS's reduction
            tot = tl.load(P + tile, mask=mask, other=0.0, cache_modifier=".cg")
            for s in tl.static_range(1, SPLIT):
                tot += tl.load(P + s * M * N + tile, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(O + offs_m[None, :] * som + offs_n[:, None], tot.to(O.dtype.element_ty), mask=mask)
            tl.atomic_xchg(C + pid_n, 0, sem="relaxed", scope="gpu")


def _workspace(dev: int, m: int, n: int, k: int, split: int, bn: int) -> tuple:
    key = (dev, m, n, k, split, bn)  # (K too: one workspace per weight shape, never shared by two layers' products)
    ws = _WORKSPACE.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("no workspace yet: the shape runs eagerly first")
        ws = _WORKSPACE[key] = (torch.empty(split, m, n, dtype=torch.float32, device=f"cuda:{dev}"),
                                torch.zeros(n // bn, dtype=torch.int32, device=f"cuda:{dev}"))
    return ws


def run(x: torch.Tensor, w: torch.Tensor, cfg: tuple, out: torch.Tensor | None = None) -> torch.Tensor:
    """``x @ w.T`` with configuration ``cfg`` (unchecked: ``config`` gives a checked one)."""
    bn, bk, stages, warps, split, pre = cfg
    m, k = x.shape
    n = w.shape[0]
    if out is None:
        out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    part, cnt = _workspace(x.device.index or 0, m, n, k, split, bn) if split > 1 else (out, out)
    _gemm_kernel[(n // bn, split)](x, w, out, part, cnt, m, n, k, x.stride(0), w.stride(0), out.stride(0), k // split,
                                   BLOCK_N=bn, BLOCK_M=max(16, triton.next_power_of_2(m)), BLOCK_K=bk, SPLIT=split,
                                   PRE=pre, USE_PDL=True, num_stages=stages, num_warps=warps, launch_pdl=True)
    return out


def _fits(cfg: tuple, m: int, n: int, k: int) -> bool:
    bn, bk, _, _, split, pre = cfg
    return (m <= 64 and n % bn == 0 and k % split == 0 and (k // split) % bk == 0
            and (pre == 0 or (pre % 64 == 0 and (pre // 64) & (pre // 64 - 1) == 0)))


def config(x: torch.Tensor, w: torch.Tensor) -> tuple | None:
    """The listed configuration for this product, once its first product (eager) has given cuBLAS's bits; None: cuBLAS
    (unlisted, refused, not decided yet inside a capture, or a split-K one where the device's streams overlap)."""
    index = x.device.index or 0
    key = (index, x.shape[0], w.shape[0], w.shape[1])
    if key in _TAKEN:
        cfg = _TAKEN[key]
    else:
        if torch.cuda.is_current_stream_capturing():
            return None  # (decided at an eager product: the warm-up before each capture)
        cfg = TABLE.get(torch.cuda.get_device_name(index), {}).get(key[1:]) if ENABLED else None
        if cfg is not None:
            cfg = _check(x, w, cfg, key)
        _TAKEN[key] = cfg
    if cfg is not None and cfg[4] > 1:
        from simpleloop.kernels import cublaslt

        if index in cublaslt._OVERLAP:
            return None  # (the workspace would be shared by two streams at once)
    return cfg


def _check(x: torch.Tensor, w: torch.Tensor, cfg: tuple, key: tuple) -> tuple | None:
    """``cfg`` if its product equals cuBLAS's bit for bit (an all-zero product proves nothing: the warm-ups before the
    decode graphs' captures run on zeroed inputs, so a seeded random input of the same shape is compared then)."""
    if not _fits(cfg, *key[1:]):
        logger.warning("decode GEMM %s: configuration %s does not fit; cuBLAS", key[1:], cfg)
        return None
    probe = x
    ref = F.linear(probe, w)
    if not ref.any():
        gen = torch.Generator(device=x.device)
        gen.manual_seed(0)
        probe = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
        ref = F.linear(probe, w)
    try:
        got = run(probe, w, cfg)
        got2 = run(probe, w, cfg)  # (a split-K configuration's counters must have reset themselves)
    except Exception as e:  # noqa: BLE001 - another Triton build or GPU: cuBLAS
        logger.warning("decode GEMM %s: Triton kernel not used (%s: %s)", key[1:], type(e).__name__, e)
        return None
    if torch.equal(got, ref) and torch.equal(got2, ref):
        return cfg
    logger.warning("decode GEMM %s: the Triton kernel %s gives other bits than cuBLAS's default; not used", key[1:], cfg)
    return None
