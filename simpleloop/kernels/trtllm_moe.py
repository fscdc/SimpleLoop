"""Checkpoint-precision MoE on TRT-LLM-gen batched expert GEMMs (FlashInfer cubins), sm_100.

The expert GEMMs are FlashInfer's TRT-LLM-gen batched GEMMs (2-CTA tcgen05 MMAs,
persistent, warp-specialized), driven by ``csrc/trtllm_bmm.cu``. The kernels around them
(this module) keep the numerics of the Triton path (``block_quant_moe.py``, oracle
``layers/block_quant.py``) and touch each row once:

* routing: fp32 router logits, then one kernel for the top-k, the routing weights and the
  per-expert counts (one atomic per expert and program, ranks within the program from a
  prefix count), and one single-program kernel for the tile-padded expert segments and the
  GEMMs' tile metadata (it also resets the counters);
* up to 64 tokens (decode batches) those two kernels and the next item's are one cooperative
  launch, a program per token (``_route_place_kernel``): the tokens mark themselves in a
  64-bit mask per expert, wait for each other, and each derives the whole layout from the
  masks; the same experts, routing weights and expert outputs, bit for bit. Only where all its
  programs fit the SMs it runs on at once (``triton_ops.cooperative_fits``: a green context of a
  few SMs holds fewer than 64, 3 per SM with a used-row mask);
* each token row is quantized once (the quantizers of ``quantize_rows``) and written to the
  sorted rows of its top-k assignments: codes, block scales in the R128c4 (tiles of 128+
  rows) or R8c4 layout and the NVFP4 GEMM's output scale ``(x_amax * w_amax[e]) * w_rcp``,
  the product the Triton epilogue applies (results differ from the Triton path only by the
  fp32 summation order of the MMAs);
* the softcapped SwiGLU times the routing weight (the Triton epilogue's operations, bf16
  gate/up in, rounded to bf16) and the down projection's input quantization run in one
  kernel on the valid sorted rows, the row held in registers as two power-of-two parts
  (Inkling: 1152 = 1024 + 128, 2304 = 2048 + 256): no padding columns, no second pass;
* both quantizing kernels hold whole quantization blocks per thread (``_place_rows_kernel``,
  ``_swiglu_nvfp4_rows_kernel``: one row per program, a head block per thread, a tail block
  on a few lanes; the idea of vLLM's Inkling kernels), so a block's scale and its 6-or-4
  error sums need no shuffles; the operations, and the order of every sum, are those of
  ``quantize_rows``' quantizers, and the codes equal the earlier layout's bit for bit
  (``tests/test_block_quant.py``);
* the down projection's rows stay in sorted order; ``src2dst`` tells the top-k sum
  (``conv_residual``) where each assignment's row is. Padding rows are never written: an
  output row depends only on its own input row, and no padding row is read.

Weights are copied once at load into the GEMMs' operand layout (rows shuffled in blocks of
32, scales in R128c4): an exact permutation of the checkpoint's bytes.
"""

from __future__ import annotations

import functools
import math
import os

import torch
import triton
import triton.language as tl

from triton.language.extra import libdevice
from triton.language.extra.cuda import gdc_wait

from simpleloop.kernels.block_quant_moe import (
    _FLT_MAX, FMT, ROUTER_GEMV_MAX_TOKENS, _atom_offset, _e2m1_index, _e2m1_value, _e2m1x2_hw, _mxfp8_blocks, _nvfp4_packed,
    _router_gemv_kernel, _sigmoid_approx, _tanh_approx, _tanh_f32, hw_e2m1,
)
from simpleloop.kernels.inkling_triton import _p2
from simpleloop.kernels.triton_ops import _pdl_wait, _round_to, cdiv, pdl, release_dependents
from simpleloop.kernels import lane_scratch
from simpleloop.kernels import triton_ops as T_OPS

_SOURCE = os.path.join(os.path.dirname(__file__), "csrc", "trtllm_bmm.cu")
# TMA reads of a GEMM operand may touch its first 128 KiB however few rows are used
# (Blackwell's out-of-bounds address generation), as FlashInfer's MoE launchers note.
MIN_OPERAND_BYTES = 128 * 1024


def operand(rows: int, *shape: int, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.empty((rows, *shape))`` backed by at least ``MIN_OPERAND_BYTES``."""
    row_bytes = math.prod(shape) * dtype.itemsize
    alloc = max(rows, -(-MIN_OPERAND_BYTES // max(row_bytes, 1)))
    return torch.empty((alloc, *shape), dtype=dtype, device=device)[:rows]


@functools.cache
def _module():
    """JIT-build the launcher against FlashInfer's TRT-LLM-gen MoE module (cached by FlashInfer)."""
    from flashinfer.fused_moe.core import get_trtllm_moe_sm100_module
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec
    from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

    get_trtllm_moe_sm100_module()  # loads the runner's library and its cubin loader
    moe = gen_trtllm_gen_fused_moe_sm100_module()
    flags = [f for f in moe.extra_cuda_cflags if f.startswith(("-DTLLM", "-DENABLE"))]
    spec = gen_jit_spec(
        "simpleloop_trtllm_bmm", [_SOURCE],
        extra_cuda_cflags=flags + current_compilation_context.get_nvcc_flags_list(supported_major_versions=[10]),
        extra_ldflags=[str(moe.get_library_path())],
        extra_include_paths=moe.extra_include_dirs,
    )
    return spec.build_and_load()


@functools.cache
def available(device_index: int = 0) -> bool:
    """sm_100 with FlashInfer's TRT-LLM-gen MoE module and a working JIT build (FlashInfer
    compiles the launcher with nvcc from ``CUDA_HOME``); ``SIMPLELOOP_TRTLLM_MOE=0`` keeps
    the Triton path. B200, Inkling 2 Mini, decode step against the Triton path: batch 32 /
    64 / 128 / 256 8.92 / 12.81 / 20.14 / 32.56 -> 8.20 / 10.37 / 15.86 / 23.56 ms. The
    GEMMs' operand layout is a second copy of the experts (~16 GiB for Inkling 2 Mini)."""
    if os.environ.get("SIMPLELOOP_TRTLLM_MOE", "1") == "0" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device_index)[0] != 10:
        return False
    try:
        _module()
    except Exception as e:  # noqa: BLE001 - no nvcc, no module: the Triton path runs
        import logging

        logging.getLogger(__name__).warning("TRT-LLM-gen expert GEMMs unavailable (%s); using the Triton path", e)
        return False
    return True


# ------------------------------------------------------------------ tiles
# Token tile by mean routed rows per expert: tiles above the mean pay off once routing is skewed
_TILE_BY_MEAN_ROWS = ((1, 8), (8, 16), (24, 32), (48, 64), (256, 128), (float("inf"), 256))


def token_tile(rows: int, num_experts: int) -> int:
    mean = rows / num_experts
    return next(t for bound, t in _TILE_BY_MEAN_ROWS if mean <= bound)


def max_ctas(rows: int, tile: int, num_experts: int) -> int:
    """Upper bound on the tiles ``moe_align`` lays out (its block count)."""
    return rows // tile + min(num_experts, rows)


# --------------------------------------------------------------- kernel choice
class _Choice:
    """Configs of one (format, tile, projection, shape), fastest first (timed once)."""

    def __init__(self, ranked: list[int]):
        self.ranked = ranked
        self.valid: dict[int, int] = {}  # max_ctas -> config

    def pick(self, nvfp4: bool, tile: int, n: int, k: int, e: int, ctas: int) -> int:
        hit = self.valid.get(ctas)
        if hit is None:
            mod = _module()
            hit = next((c for c in self.ranked if mod.bmm_workspace_size(nvfp4, tile, c, n, k, e, ctas) == 0), None)
            if hit is None:
                raise RuntimeError(f"no TRT-LLM-gen expert GEMM for n={n} k={k} tile={tile} ctas={ctas}")
            self.valid[ctas] = hit
        return hit


_CHOICES: dict[tuple, _Choice] = {}


def _time_config(fn, iters: int = 10) -> float:
    for _ in range(2):
        fn()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


def _tiles_uniform(rows: int, tile: int, e: int, ctas: int, device) -> torch.Tensor:
    per = [rows // e + (1 if i < rows % e else 0) for i in range(e)]
    expert, limit, start = [], [], 0
    for i, c in enumerate(per):
        nt = -(-c // tile)
        for j in range(nt):
            expert.append(i)
            limit.append(min(start + (j + 1) * tile, start + c))
        start += nt * tile
    t = torch.zeros(2 * ctas + 2, dtype=torch.int32)
    n = len(expert)
    t[:n] = torch.tensor(expert, dtype=torch.int32)
    t[ctas : ctas + n] = torch.tensor(limit, dtype=torch.int32)
    t[2 * ctas], t[2 * ctas + 1] = n, n * tile
    return t.to(device)


def tune(w, projection: int, tile: int, rows: int) -> _Choice:
    """Rank the passing configs of ``w``'s GEMM at ``tile`` by time on ``rows`` uniformly
    routed rows (once per shape; also loads every candidate before any graph capture)."""
    nvfp4 = w.kind == "nvfp4"
    e, n, kp = w.bmm_data.shape
    k = kp * (2 if nvfp4 else 1)
    key = (nvfp4, tile, projection, e, n, k)
    hit = _CHOICES.get(key)
    if hit is not None:
        return hit
    mod = _module()
    dev = w.bmm_data.device
    ctas = max_ctas(rows, tile, e)
    flat = list(mod.bmm_configs(nvfp4, tile))
    want = 3 if tile >= 128 else 1  # activation scales R128c4 / R8c4
    cands = [c for c, layout in zip(flat[::2], flat[1::2])
             if layout == want and mod.bmm_workspace_size(nvfp4, tile, c, n, k, e, ctas) == 0]
    if not cands:
        raise RuntimeError(f"no TRT-LLM-gen expert GEMM config for {key}")
    g = 16 if nvfp4 else 32
    act = operand(ctas * tile, kp, dtype=w.bmm_data.dtype, device=dev)
    act.view(torch.uint8).random_(0, 256)
    if not nvfp4:  # e4m3 codes: keep them finite
        act.view(torch.uint8).bitwise_and_(0x77)
    a_s = operand(ctas * tile, k // g, dtype=torch.uint8, device=dev)
    a_s.fill_(0x38 if nvfp4 else 127)  # e4m3 1.0 / e8m0 1.0
    rs = operand(ctas * tile, dtype=torch.float32, device=dev).fill_(1e-3) if nvfp4 else None
    out = operand(ctas * tile, n, dtype=torch.bfloat16, device=dev)
    ones = torch.ones(e, dtype=torch.float32, device=dev)
    tiles = _tiles_uniform(rows, tile, e, ctas, dev)
    times = []
    for c in cands:
        def run(c=c):
            mod.bmm_run(nvfp4, tile, c, w.bmm_data, w.bmm_scale, act, a_s, rs, ones, out,
                        tiles[:ctas], tiles[ctas : 2 * ctas], tiles[2 * ctas : 2 * ctas + 1], tiles[2 * ctas + 1 :], ctas)
        times.append((_time_config(run), c))
    choice = _CHOICES[key] = _Choice([c for _, c in sorted(times)])
    return choice


# Rows each tile is tuned at (decode-size tiles at their top end, prefill tiles at 8k tokens x top-8)
_TUNE_ROWS = {8: 128, 16: 1024, 32: 3072, 64: 6144, 128: 32768, 256: 65536}


def split_k(k: int) -> tuple[int, int] | None:
    """K as (KA, KB): the largest power of two <= K and a power-of-two rest >= 64 (or 0),
    the two register tiles a row is quantized in; None if K has no such split."""
    ka = 1 << (k.bit_length() - 1)
    kb = k - ka
    if ka < 64 or (kb and (kb < 64 or kb & (kb - 1))):
        return None
    return ka, kb


def supports(w) -> bool:
    """Layouts the operand copies need: 128-row weight blocks (shuffle, R128c4 scales),
    whole 4-column scale tiles, and the GEMM's K (the activation row: w13's K and w2's,
    which is the SwiGLU output width) in two power-of-two parts. Whether a GEMM config runs
    the shape is the runner's call (``tune`` keeps only configs it validates, and the
    Triton path takes over otherwise)."""
    e, rows, k = w.shape
    g = 16 if w.kind == "nvfp4" else 32
    return (w.kind in FMT and not w.expanded and rows % 128 == 0 and k % g == 0 and (k // g) % 4 == 0
            and split_k(k) is not None)


def prepare_experts(w) -> None:
    """Add the GEMM operand layout to ``ExpertWeights`` (rows shuffled in blocks of 32 for
    the transposed epilogue, scales R128c4 after the shuffle)."""
    data = w.data
    e, r, c = data.shape
    assert r % 128 == 0
    w.bmm_data = data.view(e, r // 32, 8, 4, c).transpose(2, 3).reshape(e, r, c).contiguous()
    s = w.scale.view(torch.uint8)
    sc = s.shape[2]
    s = s.view(e, r // 32, 8, 4, sc).transpose(2, 3).reshape(e, r, sc)
    s = s.reshape(e, r // 128, 4, 32, sc // 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(e, r, sc).contiguous()
    w.bmm_scale = s.view(torch.float8_e4m3fn) if w.kind == "nvfp4" else s
    w.bmm_ones = torch.ones(e, dtype=torch.float32, device=data.device)


def tune_all(w13, w2) -> bool:
    """Tune both projections at every tile; False (and the Triton path) if any has no config."""
    try:
        _counters(w13.bmm_data.device, w13.shape[0])  # before any graph capture
        for tile, rows in _TUNE_ROWS.items():
            tune(w13, 0, tile, rows)
            tune(w2, 1, tile, rows)
    except RuntimeError as e:
        import logging

        logging.getLogger(__name__).warning("TRT-LLM-gen expert GEMMs: %s; using the Triton path", e)
        return False
    return True


def drop(w) -> None:
    w.bmm_data = w.bmm_scale = w.bmm_ones = None


# ----------------------------------------------------------- triton kernels
@triton.jit
def _scale_offset(rows, cols, C4, TILE: tl.constexpr):
    """Byte offsets of scales (rows [R], cols [G]) of a C4*4-column scale matrix in the
    R128c4 (TILE >= 128) or R8c4 layout."""
    if TILE >= 128:
        return _atom_offset(rows, cols, C4)
    return ((rows // 8) * C4)[:, None] * 32 + (cols // 4)[None, :] * 32 + ((rows % 8) * 4)[:, None] + (cols % 4)[None, :]


@triton.jit
def _sum_topk(wv):
    """Sum (a scalar or [1]) of one token's routing scores [TOPKP]. ``_route_count_kernel``
    sums each row of its [BT, TOPKP] scores with a reduction whose order follows from its
    layout: for the 8 scores of Inkling's top-8, ((0 + 2) + (1 + 3)) + ((4 + 6) + (5 + 7))
    (found by trying the orders against that kernel: any other moves a quarter of the weights
    by an ulp; it is also the order vLLM's Inkling kernels give for the reference). Written
    as elementwise adds here, so no layout changes it."""
    N: tl.constexpr = wv.shape[0]
    if N == 8:
        lo, hi = tl.split(tl.permute(tl.reshape(wv, (2, 2, 2)), (0, 2, 1)))
        lo, hi = tl.split(lo + hi)
        lo, hi = tl.split(tl.reshape(lo + hi, (1, 2)))
        r = lo + hi
    else:
        r = tl.sum(wv, 0)
    return r


@triton.jit
def _route_count_kernel(Logits, Bias, Ids, Gam, Rank, Counts, T, E, s_lt, route_scale,
                        TOPK: tl.constexpr, TOPKP: tl.constexpr, EP: tl.constexpr, HAS_BIAS: tl.constexpr,
                        BT: tl.constexpr, USE_PDL: tl.constexpr, Active=None):
    """BT tokens: ``inkling_triton.router_topk`` (sigmoid scores, the biased top-k with ties
    to the lower expert, renormalized weights), then the program's count per expert added
    to Counts (one atomic per expert) and each assignment's rank among its expert's rows
    (the atomic's base plus the earlier assignments of this program). ``Active`` (uint8 [T],
    ``trtllm_moe``'s ``active``): a token where it is 0 is counted nowhere and routed from zero
    logits (its row of the logits may be unwritten: NaN would pick no expert, or one past E); a
    program of such tokens only returns at once (their ids and weights unwritten)."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    lm = tm  # (the tokens whose logits are read)
    if Active is not None:
        lm = tm & (tl.load(Active + t, mask=tm, other=0) != 0)
        if tl.max(lm.to(tl.int32), 0) == 0:
            return
    _pdl_wait(USE_PDL)
    t64 = t.to(tl.int64)
    oe = tl.arange(0, EP)
    em = oe < E
    s = tl.sigmoid(tl.load(Logits + t64[:, None] * s_lt + oe[None, :], mask=lm[:, None] & em[None, :], other=0.0))
    ch = s
    if HAS_BIAS:
        ch = s + tl.load(Bias + oe, mask=em, other=0.0)[None, :]
    ch = tl.where(em[None, :], ch, float("-inf"))
    ok = tl.arange(0, TOPKP)
    wv = tl.zeros([BT, TOPKP], tl.float32)
    iv = tl.zeros([BT, TOPKP], tl.int32)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(ch, 1)
        sel = oe[None, :] == idx[:, None]
        wv = tl.where((ok == k)[None, :], tl.sum(tl.where(sel, s, 0.0), 1)[:, None], wv)
        iv = tl.where((ok == k)[None, :], idx[:, None], iv)
        ch = tl.where(sel, float("-inf"), ch)
    m2 = tm[:, None] & (ok < TOPK)[None, :]
    a = t64[:, None] * TOPK + ok[None, :]
    tl.store(Ids + a, iv, mask=m2)
    tl.store(Gam + a, wv / (tl.sum(wv, 1)[:, None] + 1e-20) * route_scale, mask=m2)
    if Active is not None:  # (a stopped token's assignments take no row)
        m2 = m2 & lm[:, None]
    flat = tl.reshape(tl.where(m2, iv, EP), [BT * TOPKP])  # EP: no expert
    hot = (flat[:, None] == oe[None, :]).to(tl.int32)  # [BT * TOPKP, EP]
    local = tl.sum(hot, 0)
    base = tl.atomic_add(Counts + oe, local, mask=em & (local > 0))
    base = tl.where(local > 0, base, 0)
    rank = tl.sum(hot * (tl.cumsum(hot, 0) - hot + base[None, :]), 1)
    tl.store(Rank + tl.reshape(a, [BT * TOPKP]), rank, mask=tl.reshape(m2, [BT * TOPKP]))


@triton.jit
def _bmm_offsets_kernel(Counts, Start, Tiles, ctas, E, EP: tl.constexpr, TILE: tl.constexpr, NTP: tl.constexpr,
                        BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    """One program: expert segments padded to TILE rows (Start), the GEMMs' tile metadata
    (Tiles: expert of each tile [ctas], its row limit [ctas], the tile count, the padded
    rows; tiles past the count: expert 0, no rows), and the counters reset for the next call.
    Each expert writes its own tiles (at most NTP: an expert has at most one row per token)."""
    _pdl_wait(USE_PDL)
    oe = tl.arange(0, EP)
    em = oe < E
    counts = tl.load(Counts + oe, mask=em, other=0)
    # with fewer experts than threads the counts are replicated across warps: every copy is read before any
    # thread resets them, or a warp that resets first hands a later one zeros (tile metadata from zero counts)
    tl.debug_barrier()
    tl.store(Counts + oe, tl.zeros([EP], tl.int32), mask=em)
    ntile = (counts + TILE - 1) // TILE
    tile0 = tl.cumsum(ntile, 0) - ntile
    start = tile0 * TILE
    tl.store(Start + oe, start, mask=em)
    nt = tl.sum(ntile, 0)
    tl.store(Tiles + 2 * ctas, nt)
    tl.store(Tiles + 2 * ctas + 1, nt * TILE)
    oj = tl.arange(0, NTP)
    b = tile0[:, None] + oj[None, :]
    mine = em[:, None] & (oj[None, :] < ntile[:, None])
    tl.store(Tiles + b, tl.broadcast_to(oe[:, None], (EP, NTP)), mask=mine)
    tl.store(Tiles + ctas + b, tl.minimum((b + 1) * TILE, (start + counts)[:, None]), mask=mine)
    for b0 in range(0, ctas, BLOCK):
        ob = b0 + tl.arange(0, BLOCK)
        unused = (ob >= nt) & (ob < ctas)
        tl.store(Tiles + ob, tl.zeros([BLOCK], tl.int32), mask=unused)
        tl.store(Tiles + ctas + ob, ob * TILE, mask=unused)


@triton.jit
def _quant_chunk(x, amax, FMT: tl.constexpr, HW: tl.constexpr):
    """x [BR, KC] fp32 with the row amax [BR] -> (codes uint8 [BR, KC / PK], scale bytes
    uint8 [BR, KC / G]): ``quantize_rows``' quantizers on whole blocks."""
    BR: tl.constexpr = x.shape[0]
    KC: tl.constexpr = x.shape[1]
    if FMT == 0:
        blk = tl.reshape(tl.broadcast_to(amax[:, None], (BR, KC // 16)), (BR * KC // 16,))
        packed, scale = _nvfp4_packed(tl.reshape(x, (BR * KC // 16, 16)), blk, HW)
        codes = tl.reshape(packed, (BR, KC // 2)).to(tl.uint8)
        scales = tl.reshape(scale.to(tl.uint8, bitcast=True), (BR, KC // 16))
    else:
        v, ex = _mxfp8_blocks(tl.reshape(x, (BR * KC // 32, 32)))
        codes = tl.reshape(v, (BR, KC)).to(tl.uint8, bitcast=True)
        scales = tl.reshape(ex.to(tl.uint8), (BR, KC // 32))
    return codes, scales


@triton.jit
def _store_chunk(Q, S, rows64, rmask, codes, scales, q0, g0, KQ, KS, TILE: tl.constexpr):
    """codes [BR, CQ] to columns [q0, q0 + CQ) of rows ``rows64`` of Q [*, KQ]; scales
    [BR, CS] to scale columns [g0, g0 + CS) in the tile layout of S (KS columns)."""
    cq = q0 + tl.arange(0, codes.shape[1])
    tl.store(Q + rows64[:, None] * KQ + cq[None, :], codes, mask=rmask[:, None])
    g = g0 + tl.arange(0, scales.shape[1])
    tl.store(S + _scale_offset(rows64, g, KS // 4, TILE), scales, mask=rmask[:, None])


@triton.jit
def _place_quant_kernel(X, s_x, Ids, Rank, Start, AQ, AS, RS, WA, WR, Src2Dst, Dst2Src, T,
                        KA: tl.constexpr, KB: tl.constexpr, TOPK: tl.constexpr, FMT: tl.constexpr,
                        TILE: tl.constexpr, BR: tl.constexpr, HW: tl.constexpr, USE_PDL: tl.constexpr,
                        Active=None):
    """BR token rows quantized once, each written to the sorted rows of its TOPK
    assignments (Start[expert] + rank): codes, block scales in the tile layout and (NVFP4)
    the gate/up GEMM's output scale (amax * w_amax[e]) * w_rcp; both row maps. ``Active``: a
    token where it is 0 writes nothing but its assignments' row 0 in Src2Dst (a program of
    such tokens only, nothing else)."""
    _pdl_wait(USE_PDL)
    PK: tl.constexpr = 2 if FMT == 0 else 1
    G: tl.constexpr = 16 if FMT == 0 else 32
    K: tl.constexpr = KA + KB
    t = tl.program_id(0) * BR + tl.arange(0, BR)
    tm = t < T
    t64 = t.to(tl.int64)
    if Active is not None:
        live = tm & (tl.load(Active + t, mask=tm, other=0) != 0)
        for k in tl.static_range(TOPK):
            tl.store(Src2Dst + t64 * TOPK + k, tl.zeros([BR], tl.int32), mask=tm & ~live)
        if tl.max(live.to(tl.int32), 0) == 0:
            return
        tm = live
    xa = tl.load(X + t64[:, None] * s_x + tl.arange(0, KA)[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(xa), 1)
    if KB > 0:
        xb = tl.load(X + t64[:, None] * s_x + (KA + tl.arange(0, KB))[None, :], mask=tm[:, None],
                     other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xb), 1))
    qa, sa = _quant_chunk(xa, amax, FMT, HW)
    if KB > 0:
        qb, sb = _quant_chunk(xb, amax, FMT, HW)
    for k in tl.static_range(TOPK):
        a = t64 * TOPK + k
        e = tl.load(Ids + a, mask=tm, other=0)
        dst = (tl.load(Start + e, mask=tm, other=0) + tl.load(Rank + a, mask=tm, other=0)).to(tl.int64)
        _store_chunk(AQ, AS, dst, tm, qa, sa, 0, 0, K // PK, K // G, TILE)
        if KB > 0:
            _store_chunk(AQ, AS, dst, tm, qb, sb, KA // PK, KA // G, K // PK, K // G, TILE)
        if FMT == 0:
            tl.store(RS + dst, (amax * tl.load(WA + e, mask=tm, other=0.0)) * tl.load(WR), mask=tm)
        tl.store(Src2Dst + a, dst.to(tl.int32), mask=tm)
        tl.store(Dst2Src + dst, a.to(tl.int32), mask=tm)


@triton.jit
def _rcp_rn(x):
    """1 / x correctly rounded (= ``tl.div_rn(1.0, x)``)."""
    return tl.inline_asm_elementwise("rcp.rn.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_const(x, D: tl.constexpr):
    """``tl.div_rn(x, D)`` bit for bit: by 4, an exact scaling; by 25, the rounded
    reciprocal and one FMA correction (exact on every float32: checked exhaustively in
    tests/test_block_quant.py; the residual is clamped for infinite x); otherwise div_rn."""
    if D == 4.0:
        q = x * 0.25
    elif D == 25.0:
        q = x * (1.0 / 25.0)
        r = tl.maximum(tl.fma(q, 25.0, -x), -3.4028234663852886e38)
        q = tl.fma(-r, 1.0 / 25.0, q)
    else:
        q = tl.div_rn(x, D)
    return q


@triton.jit
def _swiglu_words(GU, rows64, valid, w0, W: tl.constexpr, s_gw, gam, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                  APPROX: tl.constexpr = False):
    """h of outputs [w0, w0 + W) of rows ``rows64`` as fp32 holding bf16: each (gate, up)
    bf16 pair is one 32-bit word of the gate/up row (gate in the low half); the operations
    of the Triton epilogue (``block_quant_moe._qmoe_epilogue``), times the routing weight."""
    pairs = tl.load(GU + rows64[:, None] * s_gw + (w0 + tl.arange(0, W))[None, :], mask=valid[:, None], other=0)
    return _swiglu_h(pairs, gam[:, None], GATE_CAP, UP_CAP, APPROX)


@triton.jit
def _swiglu_h(pairs, gam, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, APPROX: tl.constexpr = False):
    """h of (gate, up) words (gate in the low half) times the routing weight gam, as fp32
    holding bf16. APPROX: the same operations with the tanh, the exponential and the
    reciprocal on the GPU's approximate instructions (``swiglu_math``)."""
    g = (pairs << 16).to(tl.float32, bitcast=True)
    u = (pairs & -65536).to(tl.float32, bitcast=True)
    if APPROX:
        sig = _sigmoid_approx(g)
        h = ((GATE_CAP * _tanh_approx(_div_const(g, GATE_CAP))) * sig) * (UP_CAP * _tanh_approx(_div_const(u, UP_CAP)))
    else:
        sig = _rcp_rn(1.0 + libdevice.exp(-g))
        h = ((GATE_CAP * _tanh_f32(_div_const(g, GATE_CAP))) * sig) * (UP_CAP * _tanh_f32(_div_const(u, UP_CAP)))
    return _round_to(h * gam, tl.bfloat16)


@triton.jit
def _swiglu_quant_kernel(GU, s_gw, Dst2Src, Gam, Tiles, HQ, HS, HR, WA, WR, ctas,
                         IA: tl.constexpr, IB: tl.constexpr, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
                         FMT: tl.constexpr, TILE: tl.constexpr, BR: tl.constexpr, HW: tl.constexpr,
                         USE_PDL: tl.constexpr, APPROX: tl.constexpr = False):
    """BR sorted rows (the valid ones: below their tile's row limit): softcapped SwiGLU x
    routing weight, rounded to bf16, quantized for the down GEMM (codes, tile-layout scales
    and, NVFP4, its output scale (amax * w_amax[e]) * w_rcp). MXFP8 runs here; NVFP4 runs
    ``_swiglu_nvfp4_rows_kernel`` (same bits) when the row splits into its layout. Programs
    of padding rows return at once (B200, 8k tokens x top-8: 338 -> 222 us for MXFP8)."""
    _pdl_wait(USE_PDL)
    PK: tl.constexpr = 2 if FMT == 0 else 1
    G: tl.constexpr = 16 if FMT == 0 else 32
    I: tl.constexpr = IA + IB
    p0 = tl.program_id(0) * BR
    lim = tl.load(Tiles + ctas + p0 // TILE)  # the tile's row limit (BR divides TILE)
    if p0 >= lim:
        return
    p = p0 + tl.arange(0, BR)
    valid = p < lim
    src = tl.load(Dst2Src + p, mask=valid, other=0)
    gam = tl.load(Gam + src, mask=valid, other=0.0)
    p64 = p.to(tl.int64)
    ha = _swiglu_words(GU, p64, valid, 0, IA, s_gw, gam, GATE_CAP, UP_CAP, APPROX)
    amax = tl.max(tl.abs(ha), 1)
    if IB > 0:
        hb = _swiglu_words(GU, p64, valid, IA, IB, s_gw, gam, GATE_CAP, UP_CAP, APPROX)
        amax = tl.maximum(amax, tl.max(tl.abs(hb), 1))
    qa, sa = _quant_chunk(ha, amax, FMT, HW)
    _store_chunk(HQ, HS, p64, valid, qa, sa, 0, 0, I // PK, I // G, TILE)
    if IB > 0:
        qb, sb = _quant_chunk(hb, amax, FMT, HW)
        _store_chunk(HQ, HS, p64, valid, qb, sb, IA // PK, IA // G, I // PK, I // G, TILE)
    if FMT == 0:
        e = tl.load(Tiles + p // TILE, mask=valid, other=0)
        tl.store(HR + p64, (amax * tl.load(WA + e, mask=valid, other=0.0)) * tl.load(WR), mask=valid)


# ------------------------------------------- row kernels: whole blocks per thread
# One row per program. A row of K columns is a head of KA columns (a power of two) and a tail of
# KB, in blocks of G columns (NVFP4 16, MXFP8 32): each head block on LA adjacent lanes (one
# thread per block when KA / G >= 32), each tail block on LB lanes, REP copies of the tail when
# its blocks need fewer threads than the program has (the first copy stores). Tensors are
# [blocks, lanes, values per lane]; a block's values are consecutive columns, its lanes adjacent.
# The load pattern of ``_row_part`` follows vLLM's ``_situ``
# (vllm/models/inkling2/nvidia/ops/activation.py, Apache-2.0, copyright the vLLM project's
# contributors); the quantizers are ``block_quant_moe``'s.
@triton.jit
def _row_part(P, base, c0, NB: tl.constexpr, L: tl.constexpr, REP: tl.constexpr, G: tl.constexpr):
    """Elements [c0, c0 + NB * G) of the row at element ``base`` of P as [REP * NB, L, G / L]:
    block b's part l (G / L consecutive elements) in one thread. The load's layout gives each
    thread the last dimension (16 bytes) and spreads the next ones over the lanes, so the
    within-thread index comes first here (column 16 * b + 4 * i + j at [i, b, j] in vLLM's
    ``_situ``)."""
    V: tl.constexpr = G // L
    EPL: tl.constexpr = 4 if V >= 4 else V
    qt = tl.arange(0, V // EPL)[:, None, None, None, None]
    r = tl.arange(0, REP)[None, :, None, None, None]
    b = tl.arange(0, NB)[None, None, :, None, None]
    ln = tl.arange(0, L)[None, None, None, :, None]
    j = tl.arange(0, EPL)[None, None, None, None, :]
    v = tl.load(P + base + (c0 + G * b + V * ln + EPL * qt + j + 0 * r))
    return tl.reshape(tl.permute(v, (1, 2, 3, 0, 4)), (REP * NB, L, V))


@triton.jit
def _thread_sum(d):
    """[N, L, P] -> [N, L]: adjacent pairs, then pairs of pairs, inside a thread."""
    N: tl.constexpr = d.shape[0]
    L: tl.constexpr = d.shape[1]
    P: tl.constexpr = d.shape[2]
    if P == 8:
        lo, hi = tl.split(tl.reshape(d, (N, L, 4, 2)))
        d = lo + hi
    if P >= 4:
        lo, hi = tl.split(tl.reshape(d, (N, L, 2, 2)))
        d = lo + hi
    if P >= 2:
        lo, hi = tl.split(tl.reshape(d, (N, L, 1, 2)))
        d = lo + hi
    return tl.reshape(d, (N, L))


@triton.jit
def _lane_sum(d):
    """[N, L] -> [N], continuing ``_thread_sum``'s order across a block's lanes: each step adds
    two values (adjacent lanes, then pairs of them), so the order is the reference's whatever
    the reduction's layout."""
    N: tl.constexpr = d.shape[0]
    L: tl.constexpr = d.shape[1]
    if L == 8:
        d = tl.sum(tl.sum(tl.sum(tl.reshape(d, (N, 2, 2, 2)), 3), 2), 1)
    elif L == 4:
        d = tl.sum(tl.sum(tl.reshape(d, (N, 2, 2)), 2), 1)
    elif L == 2:
        d = tl.sum(d, 1)
    else:
        d = tl.reshape(d, (N,))
    return d


@triton.jit
def _abs_max(x):
    return tl.max(tl.max(tl.max(tl.abs(x), 2), 1), 0)


@triton.jit
def _nvfp4_rows(xl, xh, enc, dec, outer, HW: tl.constexpr):
    """``_nvfp4_packed`` for blocks given as their even / odd columns xl, xh [N, L, P] (a
    block's 8 column pairs on L lanes, P each), the row's encode / decode / outer scales as
    scalars: (bytes int32 [N, L, P], e4m3 scales [N]). The 16 errors of a candidate are summed
    in the reference's order: column pairs, then adjacent pairs of pairs (in a thread, then
    across the block's lanes). Exact zeros go to the conversion as +0.0 (the reference's code 0:
    the conversion keeps -0.0's sign), the predicate the earlier layout masked the codes with."""
    bmax = tl.max(tl.max(tl.maximum(tl.abs(xl), tl.abs(xh)), 2), 1)
    s6 = tl.minimum(bmax * (enc * (1.0 / 6.0)), 448.0).to(tl.float8e4nv)
    s4 = tl.minimum(bmax * (enc * 0.25), 448.0).to(tl.float8e4nv)
    f6 = s6.to(tl.float32)
    f4 = s4.to(tl.float32)
    inv6 = tl.minimum(tl.div_rn(1.0, f6 * dec), _FLT_MAX)[:, None, None]
    inv4 = tl.minimum(tl.div_rn(1.0, f4 * dec), _FLT_MAX)[:, None, None]
    yl6, yh6 = xl * inv6, xh * inv6
    yl4, yh4 = xl * inv4, xh * inv4
    if HW:
        q6, vl6, vh6 = _e2m1x2_hw(tl.where(yl6 == 0.0, 0.0, yl6), tl.where(yh6 == 0.0, 0.0, yh6))
        q4, vl4, vh4 = _e2m1x2_hw(tl.where(yl4 == 0.0, 0.0, yl4), tl.where(yh4 == 0.0, 0.0, yh4))
    else:
        il6, ih6 = _e2m1_index(yl6), _e2m1_index(yh6)
        il4, ih4 = _e2m1_index(yl4), _e2m1_index(yh4)
        vl6 = tl.where(yl6 < 0, -_e2m1_value(il6), _e2m1_value(il6))
        vh6 = tl.where(yh6 < 0, -_e2m1_value(ih6), _e2m1_value(ih6))
        vl4 = tl.where(yl4 < 0, -_e2m1_value(il4), _e2m1_value(il4))
        vh4 = tl.where(yh4 < 0, -_e2m1_value(ih4), _e2m1_value(ih4))
        q6 = (il6 | ((yl6 < 0).to(tl.int32) << 3)) | ((ih6 | ((yh6 < 0).to(tl.int32) << 3)) << 4)
        q4 = (il4 | ((yl4 < 0).to(tl.int32) << 3)) | ((ih4 | ((yh4 < 0).to(tl.int32) << 3)) << 4)
    g6 = f6[:, None, None]
    g4 = f4[:, None, None]
    e6 = _lane_sum(_thread_sum(tl.abs((vl6 * g6) * outer - xl) + tl.abs((vh6 * g6) * outer - xh)))
    e4 = _lane_sum(_thread_sum(tl.abs((vl4 * g4) * outer - xl) + tl.abs((vh4 * g4) * outer - xh)))
    four = e4 < e6
    return tl.where(four[:, None, None], q4, q6), tl.where(four, s4, s6)


@triton.jit
def _mxfp8_rows(x):
    """``_mxfp8_blocks`` for blocks x [N, L, V] (a block's 32 values on L lanes): (e4m3
    [N, L, V], e8m0 exponent codes int32 [N])."""
    tiny = tl.full((), 2.0**-127, tl.float32)
    raw = tl.max(tl.max(tl.abs(x), 2), 1) * (1.0 / 448.0)
    ex = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    ex = tl.where(raw <= tiny, 0, tl.minimum(ex, 254))
    scale = tl.maximum((ex << 23).to(tl.float32, bitcast=True), tiny)
    inv = tl.where(ex == 0, 2.0**127, tl.div_rn(1.0, scale))
    v = tl.minimum(tl.maximum(x * inv[:, None, None], -448.0), 448.0)
    return v.to(tl.float8e4nv), ex


@triton.jit
def _store_blocks(Q, S, row, codes, scales, c0, REP: tl.constexpr, K: tl.constexpr, G: tl.constexpr,
                  TILE: tl.constexpr):
    """Code bytes [REP * NB, L, C] (NVFP4: two columns per byte, MXFP8: one) and scale bytes
    [REP * NB] of NB blocks of G columns from column c0 of ``row`` (int64) of Q [*, K / PK] and
    S (tile layout): the first copy stores, each block's scale from its first lane."""
    NB: tl.constexpr = codes.shape[0] // REP
    L: tl.constexpr = codes.shape[1]
    C: tl.constexpr = codes.shape[2]
    PK: tl.constexpr = 2 if G == 16 else 1
    rows = row + tl.zeros((REP,), tl.int64)
    first = tl.arange(0, REP) == 0
    ob = tl.arange(0, NB)
    ol = tl.arange(0, L)
    oc = tl.arange(0, C)
    col = c0 // PK + (G // PK) * ob[None, :, None, None] + C * ol[None, None, :, None] + oc[None, None, None, :]
    tl.store(Q + rows[:, None, None, None] * (K // PK) + col, tl.reshape(codes, (REP, NB, L, C)),
             mask=first[:, None, None, None])
    so = _scale_offset(rows, c0 // G + ob, K // (4 * G), TILE)
    sb = tl.broadcast_to(tl.reshape(scales, (REP, NB, 1)), (REP, NB, L))
    tl.store(S + so[:, :, None] + 0 * ol[None, None, :], sb, mask=first[:, None, None] & (ol == 0)[None, None, :])


@triton.jit
def _place_rows_kernel(Xw, s_xw, Ids, Rank, Start, AQ, AS, RS, WA, WR, Src2Dst, Dst2Src,
                       KA: tl.constexpr, KB: tl.constexpr, TOPK: tl.constexpr, FMT: tl.constexpr,
                       TILE: tl.constexpr, NT: tl.constexpr, LA: tl.constexpr, LB: tl.constexpr,
                       HW: tl.constexpr, USE_PDL: tl.constexpr, Active=None):
    """``_place_quant_kernel`` with one token row per program on NT threads, read as 32-bit
    words (two bf16 columns each) in the row layout above: quantized once and written to the
    sorted rows of its TOPK assignments, with both row maps (B200, 8k tokens: 99 -> 45 us
    NVFP4, 48 -> 38 us MXFP8). ``Active``: as ``_place_quant_kernel``'s (a stopped token's
    program stores its row 0s and returns)."""
    _pdl_wait(USE_PDL)
    K: tl.constexpr = KA + KB
    G: tl.constexpr = 16 if FMT == 0 else 32
    NBA: tl.constexpr = KA // G
    RA: tl.constexpr = NT // (NBA * LA)
    t64 = tl.program_id(0).to(tl.int64)
    if Active is not None:
        if tl.load(Active + t64) == 0:  # its assignments read row 0 (whatever they read, its output is not used)
            for k in tl.static_range(TOPK):
                tl.store(Src2Dst + t64 * TOPK + k, 0)
            return
    base = t64 * s_xw
    wa = _row_part(Xw, base, 0, NBA, LA, RA, G // 2)
    xla = (wa << 16).to(tl.float32, bitcast=True)
    xha = (wa & -65536).to(tl.float32, bitcast=True)
    amax = tl.maximum(_abs_max(xla), _abs_max(xha))
    if KB > 0:
        NBB: tl.constexpr = KB // G
        RB: tl.constexpr = NT // (NBB * LB)
        wb = _row_part(Xw, base, KA // 2, NBB, LB, RB, G // 2)
        xlb = (wb << 16).to(tl.float32, bitcast=True)
        xhb = (wb & -65536).to(tl.float32, bitcast=True)
        amax = tl.maximum(amax, tl.maximum(_abs_max(xlb), _abs_max(xhb)))
    if FMT == 0:
        enc = tl.minimum(tl.div_rn(1536.0, amax), _FLT_MAX)
        dec = tl.div_rn(1.0, enc)
        outer = amax * (1.0 / 1536.0)
        qa, sa = _nvfp4_rows(xla, xha, enc, dec, outer, HW)
        qa, sa = qa.to(tl.uint8), sa.to(tl.uint8, bitcast=True)
        if KB > 0:
            qb, sb = _nvfp4_rows(xlb, xhb, enc, dec, outer, HW)
            qb, sb = qb.to(tl.uint8), sb.to(tl.uint8, bitcast=True)
    else:
        va, ea = _mxfp8_rows(tl.reshape(tl.join(xla, xha), (RA * NBA, LA, G // LA)))
        qa, sa = va.to(tl.uint8, bitcast=True), ea.to(tl.uint8)
        if KB > 0:
            vb, eb = _mxfp8_rows(tl.reshape(tl.join(xlb, xhb), (RB * NBB, LB, G // LB)))
            qb, sb = vb.to(tl.uint8, bitcast=True), eb.to(tl.uint8)
    for k in tl.static_range(TOPK):
        a = t64 * TOPK + k
        e = tl.load(Ids + a)
        dst = (tl.load(Start + e) + tl.load(Rank + a)).to(tl.int64)
        _store_blocks(AQ, AS, dst, qa, sa, 0, RA, K, G, TILE)
        if KB > 0:
            _store_blocks(AQ, AS, dst, qb, sb, KA, RB, K, G, TILE)
        if FMT == 0:
            tl.store(RS + dst, (amax * tl.load(WA + e)) * tl.load(WR))
        tl.store(Src2Dst + a, dst.to(tl.int32))
        tl.store(Dst2Src + dst, a.to(tl.int32))


@triton.jit
def _spin_until(Counter, value):
    """Wait until other programs of this launch (a cooperative grid: all of them resident)
    have raised the counter to ``value``."""
    while tl.atomic_add(Counter, 0, sem="acq_rel", scope="gpu") < value:
        pass


@triton.jit
def _route_place_kernel(Xw, s_xw, Logits, s_lt, Bias, Sync, Ids, Gam, AQ, AS, RS, WA, WR, Src2Dst, Dst2Src,
                        Tiles, T, E, ctas, route_scale,
                        KA: tl.constexpr, KB: tl.constexpr, TOPK: tl.constexpr, TOPKP: tl.constexpr,
                        EP: tl.constexpr, HAS_BIAS: tl.constexpr, FMT: tl.constexpr, TILE: tl.constexpr,
                        NTP: tl.constexpr, NT: tl.constexpr, LA: tl.constexpr, LB: tl.constexpr,
                        HW: tl.constexpr, BLOCK: tl.constexpr, XPRE: tl.constexpr,
                        USE_PDL: tl.constexpr, PACK: tl.constexpr = False, Active=None):
    """Routing and the gate/up operand of up to 64 tokens in one launch, a program per token
    (the three launches of ``_route_count_kernel``, ``_bmm_offsets_kernel`` and
    ``_place_rows_kernel``; the scheme of vLLM's Inkling ``_fused_route_kernel``, Apache-2.0):

    1. the token's row is quantized (``_place_rows_kernel``'s code) and its top-k experts and
       routing weights are chosen (``_route_count_kernel``'s operations for one token);
    2. the token sets its bit in the mask of each of its experts (Sync[e], 64-bit, one atomic)
       and waits until every token has (Sync[EP + 16] counts them): the masks are the
       routing of the whole batch;
    3. from the masks every program derives the same layout: an expert's rows are its
       tokens in token order (rank = set bits below the token's), segments padded to TILE
       rows in expert order. The token stores its quantized row at its TOPK rows; every program
       stores the GEMMs' tile metadata (``_bmm_offsets_kernel``'s); the last program to
       finish clears the masks and the counter.

    The launch is cooperative (programs wait for each other: ``trtllm_moe`` launches it only where
    they all fit the SMs at once, ``triton_ops.cooperative_fits``); with one token there is
    nothing to wait for. The dependent launch (the expert GEMM) reads its tile count and the tiles'
    experts before it waits, so it may start only once they are stored and visible: every program
    stores the metadata (the same values) and then lets it start behind a release fence
    (``release_dependents``). The selection bias and the weights' outer
    scale are loaded before the PDL wait (no kernel writes them). With XPRE the row is also
    read and quantized before the wait, while the router kernel runs: the row was written two
    launches back, and the launch in between (the router, a kernel of ours) lets this one
    start only after it has itself waited for the row's writer (``_pdl_wait``).

    PACK (``ROUTE_PACKED``): each round of the top-k is one max over 64-bit keys (the biased
    score's bits in an order-preserving form, then the expert's index reversed: the argmax's
    tie rule, the lower expert first) instead of an argmax and a sum; the weights are picked
    once after the rounds. The same experts in the same order and the same weights (each a
    single score picked out of zeros) for scores that are not NaN.

    ``Active`` (uint8 [T], ``trtllm_moe``'s ``active``): a token where it is 0 is routed from zero
    logits (its row of the logits may be unwritten: NaN would pick no expert, or one past E, whose
    weight amax is then read out of bounds) but sets no bit (it takes no row, and the experts only it
    chose are not read) and stores nothing but row 0 as its assignments' rows; it still counts at
    the barrier.

    Compiled without FP fusion, as the row kernels (the quantizer's sums must stay unfused);
    the routing part has no product feeding an add, and its weights equal
    ``_route_count_kernel``'s bit for bit once the 8 scores are added in that kernel's order
    (``_sum_topk``)."""
    oe = tl.arange(0, EP)
    em = oe < E
    if HAS_BIAS:
        bias = tl.load(Bias + oe, mask=em, other=0.0)
    if FMT == 0:
        wr = tl.load(WR)
    if USE_PDL and not XPRE:
        gdc_wait()
    K: tl.constexpr = KA + KB
    G: tl.constexpr = 16 if FMT == 0 else 32
    NBA: tl.constexpr = KA // G
    RA: tl.constexpr = NT // (NBA * LA)
    token = tl.program_id(0)
    t64 = token.to(tl.int64)
    # ---- the row, quantized
    base = t64 * s_xw
    wa = _row_part(Xw, base, 0, NBA, LA, RA, G // 2)
    xla = (wa << 16).to(tl.float32, bitcast=True)
    xha = (wa & -65536).to(tl.float32, bitcast=True)
    amax = tl.maximum(_abs_max(xla), _abs_max(xha))
    if KB > 0:
        NBB: tl.constexpr = KB // G
        RB: tl.constexpr = NT // (NBB * LB)
        wb = _row_part(Xw, base, KA // 2, NBB, LB, RB, G // 2)
        xlb = (wb << 16).to(tl.float32, bitcast=True)
        xhb = (wb & -65536).to(tl.float32, bitcast=True)
        amax = tl.maximum(amax, tl.maximum(_abs_max(xlb), _abs_max(xhb)))
    if FMT == 0:
        enc = tl.minimum(tl.div_rn(1536.0, amax), _FLT_MAX)
        dec = tl.div_rn(1.0, enc)
        outer = amax * (1.0 / 1536.0)
        qa, sa = _nvfp4_rows(xla, xha, enc, dec, outer, HW)
        qa, sa = qa.to(tl.uint8), sa.to(tl.uint8, bitcast=True)
        if KB > 0:
            qb, sb = _nvfp4_rows(xlb, xhb, enc, dec, outer, HW)
            qb, sb = qb.to(tl.uint8), sb.to(tl.uint8, bitcast=True)
    else:
        va, ea = _mxfp8_rows(tl.reshape(tl.join(xla, xha), (RA * NBA, LA, G // LA)))
        qa, sa = va.to(tl.uint8, bitcast=True), ea.to(tl.uint8)
        if KB > 0:
            vb, eb = _mxfp8_rows(tl.reshape(tl.join(xlb, xhb), (RB * NBB, LB, G // LB)))
            qb, sb = vb.to(tl.uint8, bitcast=True), eb.to(tl.uint8)
    lm = em  # (the logits read)
    if Active is not None:  # (written before the forward: read beside the static inputs)
        live = tl.load(Active + token) != 0
        lm = em & live
    if USE_PDL and XPRE:
        gdc_wait()
    # ---- top-k and routing weights of this token
    s = tl.sigmoid(tl.load(Logits + t64 * s_lt + oe, mask=lm, other=0.0))
    ch = s
    if HAS_BIAS:
        ch = s + bias
    ch = tl.where(em, ch, float("-inf"))
    ok = tl.arange(0, TOPKP)
    km = ok < TOPK
    iv = tl.zeros([TOPKP], tl.int32)
    if PACK:
        cb = ch.to(tl.int32, bitcast=True)
        key = (tl.where(cb < 0, cb ^ 0x7FFFFFFF, cb).to(tl.int64) << 32) | (EP - 1 - oe).to(tl.int64)
        for k in tl.static_range(TOPK):
            idx = (EP - 1 - (tl.max(key, 0) & 0xFFFFFFFF)).to(tl.int32)
            iv = tl.where(ok == k, idx, iv)
            key = tl.where(oe == idx, -9223372036854775807 - 1, key)
            ch = tl.where(oe == idx, float("-inf"), ch)
        wv = tl.sum(tl.where((iv[:, None] == oe[None, :]) & km[:, None], s[None, :], 0.0), 1)
    else:
        wv = tl.zeros([TOPKP], tl.float32)
        for k in tl.static_range(TOPK):
            idx = tl.argmax(ch, 0)
            sel = oe == idx
            wv = tl.where(ok == k, tl.sum(tl.where(sel, s, 0.0), 0), wv)
            iv = tl.where(ok == k, idx, iv)
            ch = tl.where(sel, float("-inf"), ch)
    a = t64 * TOPK + ok
    tl.store(Ids + a, iv, mask=km)
    tl.store(Gam + a, wv / (_sum_topk(wv) + 1e-20) * route_scale, mask=km)
    if FMT == 0:  # the experts' weight amax: fetched while the layout is worked out
        was = tl.load(WA + iv, mask=km, other=0.0)
    # ---- the batch's routing: a bit per token in each expert's mask
    own = em & (ch == float("-inf"))  # this token's experts
    if Active is not None:
        own = own & live
    bit = (t64 * 0 + 1) << t64
    if T > 1:
        tl.atomic_or(Sync + oe, bit + oe.to(tl.int64) * 0, mask=own, sem="acq_rel", scope="gpu")
        tl.debug_barrier()  # every thread's bits before the count below
        tl.atomic_add(Sync + EP + 16, 1, sem="acq_rel", scope="gpu")
        _spin_until(Sync + EP + 16, T)
        masks = tl.load(Sync + oe, mask=em, other=0, cache_modifier=".cg")
    else:
        masks = own.to(tl.int64)
    # ---- the layout every program derives from the masks
    counts = libdevice.popc(masks)
    ntile = (counts + TILE - 1) // TILE
    tile0 = tl.cumsum(ntile, 0) - ntile
    start = tile0 * TILE
    pos = start + libdevice.popc(masks & (bit - 1))  # this token's row in each expert's segment
    # the GEMMs' tile metadata (``_bmm_offsets_kernel``'s), the same values from every
    # program: each has stored them before it lets the dependent launch start
    nt = tl.sum(ntile, 0)
    tl.store(Tiles + 2 * ctas, nt)
    tl.store(Tiles + 2 * ctas + 1, nt * TILE)
    oj = tl.arange(0, NTP)
    b = tile0[:, None] + oj[None, :]
    mine = em[:, None] & (oj[None, :] < ntile[:, None])
    tl.store(Tiles + b, tl.broadcast_to(oe[:, None], (EP, NTP)), mask=mine)
    tl.store(Tiles + ctas + b, tl.minimum((b + 1) * TILE, (start + counts)[:, None]), mask=mine)
    for b0 in range(0, ctas, BLOCK):
        ob = b0 + tl.arange(0, BLOCK)
        unused = (ob >= nt) & (ob < ctas)
        tl.store(Tiles + ob, tl.zeros([BLOCK], tl.int32), mask=unused)
        tl.store(Tiles + ctas + ob, ob * TILE, mask=unused)
    if USE_PDL:
        release_dependents(NT)
    dstv = tl.sum(tl.where(iv[:, None] == oe[None, :], pos[None, :], 0), 1)  # [TOPKP]
    if KB == 0:  # (no tail: placeholders for the helper's unused arguments)
        qb, sb, RB = qa, sa, RA
    if FMT != 0:  # (MXFP8: no output scale)
        was, wr = amax, amax
    if Active is None:
        _store_token(a, dstv, km, qa, sa, qb, sb, amax, was, wr, AQ, AS, RS, Src2Dst, Dst2Src, KA, KB, TOPK, FMT, TILE,
                     RA, RB)
    elif live:
        _store_token(a, dstv, km, qa, sa, qb, sb, amax, was, wr, AQ, AS, RS, Src2Dst, Dst2Src, KA, KB, TOPK, FMT, TILE,
                     RA, RB)
    else:  # a stopped token: its assignments read row 0 (whatever they read, its output is not used)
        tl.store(Src2Dst + a, dstv * 0, mask=km)
    if T > 1:
        tl.debug_barrier()
        if tl.atomic_add(Sync + EP + 16, 1, sem="acq_rel", scope="gpu") == 2 * T - 1:
            tl.store(Sync + oe, tl.zeros([EP], tl.int64), mask=em)  # every program has read the masks
            tl.store(Sync + EP + 16, bit * 0)


@triton.jit
def _store_token(a, dstv, km, qa, sa, qb, sb, amax, was, wr, AQ, AS, RS, Src2Dst, Dst2Src, KA: tl.constexpr,
                 KB: tl.constexpr, TOPK: tl.constexpr, FMT: tl.constexpr, TILE: tl.constexpr, RA: tl.constexpr,
                 RB: tl.constexpr):
    """``_route_place_kernel``'s stores of one token: both row maps of its assignments ``a`` (rows ``dstv``), the
    NVFP4 output scale and its quantized row at each of them."""
    K: tl.constexpr = KA + KB
    G: tl.constexpr = 16 if FMT == 0 else 32
    tl.store(Src2Dst + a, dstv, mask=km)
    tl.store(Dst2Src + dstv, a.to(tl.int32), mask=km)
    if FMT == 0:
        tl.store(RS + dstv, (amax * was) * wr, mask=km)
    ok = tl.arange(0, dstv.shape[0])
    for k in tl.static_range(TOPK):
        dst = tl.sum(tl.where(ok == k, dstv, 0), 0).to(tl.int64)
        _store_blocks(AQ, AS, dst, qa, sa, 0, RA, K, G, TILE)
        if KB > 0:
            _store_blocks(AQ, AS, dst, qb, sb, KA, RB, K, G, TILE)


@triton.jit
def _swiglu_nvfp4_rows_kernel(GU, s_gw, Dst2Src, Gam, Tiles, HQ, HS, HR, WA, WR, ctas,
                              IA: tl.constexpr, IB: tl.constexpr, GATE_CAP: tl.constexpr,
                              UP_CAP: tl.constexpr, TILE: tl.constexpr, NT: tl.constexpr, LA: tl.constexpr,
                              LB: tl.constexpr, HW: tl.constexpr, USE_PDL: tl.constexpr,
                              PRE: tl.constexpr = False, APPROX: tl.constexpr = False,
                              PERSIST: tl.constexpr = False):
    """``_swiglu_quant_kernel`` for NVFP4 with one valid sorted row per program on NT threads
    in the row layout above (a (gate, up) word per output column). B200, 8k tokens x top-8:
    508 -> 272 us; the precise exp / tanh are now most of it. PRE (``triton_ops.PDL_PRELOAD``):
    the down weights' outer scale is loaded before the PDL wait and the expert's amax
    while the row computes. PERSIST: fewer programs than rows, each taking every
    num_programs-th row of the segments in use (the padding rows past them get no program)."""
    wr = 0.0
    if PRE:
        wr = tl.load(WR)  # the weights' outer scale: no kernel writes it (before the PDL wait)
    _pdl_wait(USE_PDL)
    if PERSIST:
        for p in range(tl.program_id(0), tl.load(Tiles + 2 * ctas + 1), tl.num_programs(0)):
            if p < tl.load(Tiles + ctas + p // TILE):
                _swiglu_nvfp4_row(p, GU, s_gw, Dst2Src, Gam, Tiles, HQ, HS, HR, WA, WR, wr, IA, IB, GATE_CAP, UP_CAP,
                                  TILE, NT, LA, LB, HW, PRE, APPROX)
    else:
        p = tl.program_id(0)
        if p < tl.load(Tiles + ctas + p // TILE):
            _swiglu_nvfp4_row(p, GU, s_gw, Dst2Src, Gam, Tiles, HQ, HS, HR, WA, WR, wr, IA, IB, GATE_CAP, UP_CAP,
                              TILE, NT, LA, LB, HW, PRE, APPROX)


@triton.jit
def _swiglu_nvfp4_row(p, GU, s_gw, Dst2Src, Gam, Tiles, HQ, HS, HR, WA, WR, wr, IA: tl.constexpr, IB: tl.constexpr,
                      GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, TILE: tl.constexpr, NT: tl.constexpr,
                      LA: tl.constexpr, LB: tl.constexpr, HW: tl.constexpr, PRE: tl.constexpr, APPROX: tl.constexpr):
    """Valid sorted row p of ``_swiglu_nvfp4_rows_kernel``."""
    I: tl.constexpr = IA + IB
    NBA: tl.constexpr = IA // 16
    RA: tl.constexpr = NT // (NBA * LA)
    if PRE:
        wae = tl.load(WA + tl.load(Tiles + p // TILE))  # the expert's weight amax, fetched while the row computes
    p64 = p.to(tl.int64)
    base = p64 * s_gw
    wa = _row_part(GU, base, 0, NBA, LA, RA, 16)
    if IB > 0:
        NBB: tl.constexpr = IB // 16
        RB: tl.constexpr = NT // (NBB * LB)
        wb = _row_part(GU, base, IA, NBB, LB, RB, 16)
    gam = tl.load(Gam + tl.load(Dst2Src + p))
    ha = _swiglu_h(wa, gam, GATE_CAP, UP_CAP, APPROX)
    amax = _abs_max(ha)
    if IB > 0:
        hb = _swiglu_h(wb, gam, GATE_CAP, UP_CAP, APPROX)
        amax = tl.maximum(amax, _abs_max(hb))
    enc = tl.minimum(tl.div_rn(1536.0, amax), _FLT_MAX)
    dec = tl.div_rn(1.0, enc)
    outer = amax * (1.0 / 1536.0)
    xl, xh = tl.split(tl.reshape(ha, (RA * NBA, LA, 8 // LA, 2)))
    q, s = _nvfp4_rows(xl, xh, enc, dec, outer, HW)
    _store_blocks(HQ, HS, p64, q.to(tl.uint8), s.to(tl.uint8, bitcast=True), 0, RA, I, 16, TILE)
    if IB > 0:
        xl, xh = tl.split(tl.reshape(hb, (RB * NBB, LB, 8 // LB, 2)))
        q, s = _nvfp4_rows(xl, xh, enc, dec, outer, HW)
        _store_blocks(HQ, HS, p64, q.to(tl.uint8), s.to(tl.uint8, bitcast=True), IA, RB, I, 16, TILE)
    if PRE:
        tl.store(HR + p64, (amax * wae) * wr)
    else:
        e = tl.load(Tiles + p // TILE)
        tl.store(HR + p64, (amax * tl.load(WA + e)) * tl.load(WR))


def _row_lanes(k_head: int, k_tail: int, g: int, max_lanes: int, lanes: int = 1):
    """(threads, lanes per head block, lanes per tail block) of a row kernel: ``lanes`` per head
    block of g columns, at least one warp (then more lanes per block), a tail block on up to
    ``max_lanes`` lanes; None if the head does not fit."""
    nba = k_head // g
    nt = max(32, lanes * nba)
    la = nt // nba
    lb = min(max_lanes, nt // (k_tail // g)) if k_tail else 1
    return (nt, la, lb) if la <= max_lanes and nt <= 1024 else None


# --------------------------------------------------------------------- MoE
def _counters(device, num_experts: int) -> torch.Tensor:
    """Per-device expert counters, zero between calls (``_bmm_offsets_kernel`` resets them; ``lane_scratch``)."""
    c = lane_scratch("trtllm_counts", device, (num_experts,), torch.int32)
    if c is None:
        raise RuntimeError("trtllm_moe: the routing's expert counters are allocated outside graph capture: run the MoE "
                           "eagerly in this scratch lane before capturing it (tune_all, a warm-up forward)")
    return c


def _router_logits(x, router_w, router_w3, active=None):
    t, k = x.shape
    if t <= ROUTER_GEMV_MAX_TOKENS and x.stride(1) == 1:
        e = router_w.shape[0]
        logits = torch.empty(t, e, dtype=torch.float32, device=x.device)
        be = 2  # many short programs, each one round of loads (decode sizes)
        _router_gemv_kernel[(t * cdiv(e, be),)](x, x.stride(0), router_w, logits, k, e, BE=be, BKR=_p2(k),
                                                       PRE=T_OPS.preload("router"), num_warps=4, **pdl(x))
        return logits
    from simpleloop.kernels.split3 import router_logits

    return router_logits(x, router_w, router_w3, active)


def _bmm(w, projection: int, tile: int, ctas: int, act, a_s, rs, tiles, out):
    nvfp4 = w.kind == "nvfp4"
    e, n, kp = w.bmm_data.shape
    k = kp * (2 if nvfp4 else 1)
    choice = _CHOICES.get((nvfp4, tile, projection, e, n, k)) or tune(w, projection, tile, _TUNE_ROWS[tile])
    cfg = choice.pick(nvfp4, tile, n, k, e, ctas)
    _module().bmm_run(nvfp4, tile, cfg, w.bmm_data, w.bmm_scale, act, a_s, rs, w.bmm_ones, out,
                      tiles[:ctas], tiles[ctas : 2 * ctas], tiles[2 * ctas : 2 * ctas + 1], tiles[2 * ctas + 1 :], ctas)


def route(logits: torch.Tensor, router_b, top_k: int, route_scale: float, num_experts: int, tile: int, ctas: int,
          active=None):
    """(ids [T, k] int32, routing weights [T, k] fp32, ranks [T * k], segment starts [E], tile metadata [2 * ctas + 2])
    of at most ``ctas`` tiles (``max_ctas``) from the router logits [T, E] (``_router_logits``): see
    ``_route_count_kernel`` / ``_bmm_offsets_kernel`` (``active``: ``trtllm_moe``'s, as uint8)."""
    t = logits.shape[0]
    tk = t * top_k
    dev = logits.device
    ids = torch.empty(t, top_k, dtype=torch.int32, device=dev)
    gam = torch.empty(t, top_k, dtype=torch.float32, device=dev)
    rank = torch.empty(tk, dtype=torch.int32, device=dev)
    counts = _counters(dev, num_experts)
    # launch constants that do not vary with the token count (no compile per batch shape)
    _route_count_kernel[(cdiv(t, ROUTE_TOKENS),)](
        logits, router_b if router_b is not None else logits, ids, gam, rank, counts, t, num_experts,
        logits.stride(0), float(route_scale), TOPK=top_k, TOPKP=_p2(top_k), EP=_p2(num_experts),
        HAS_BIAS=router_b is not None, BT=ROUTE_TOKENS, num_warps=4, Active=active, **pdl(logits))
    start = torch.empty(num_experts, dtype=torch.int32, device=dev)
    tiles = torch.empty(2 * ctas + 2, dtype=torch.int32, device=dev)
    # (an expert has at most one row per token: at most cdiv(t, tile) tiles; past 16k tokens, a power of two more)
    ntp = max(MAX_TILES_PER_EXPERT, _p2(cdiv(t, tile)))
    _bmm_offsets_kernel[(1,)](counts, start, tiles, ctas, num_experts, EP=_p2(num_experts), TILE=tile,
                              NTP=ntp, BLOCK=128, num_warps=4, **pdl(counts))
    return ids, gam, rank, start, tiles


ROUTE_TOKENS = 8
# programs of the NVFP4 SwiGLU kernel when the sorted rows are more (0: one program per row; B200, one MoE call
# at 8192 / 4096 tokens: 536.0 -> 533.3 / 319.8 -> 314.8 us with 16384, the cap of vLLM's kernel)
SWIGLU_PROGRAMS = int(os.environ.get("SIMPLELOOP_SWIGLU_PROGRAMS", "16384"))
# tiles of one expert: at most cdiv(T, tile); token_tile() keeps T / tile <= 64 up to 16k tokens (``route`` lays out
# more past that: 32k-token prefill forwards)
MAX_TILES_PER_EXPERT = 64
# a token count per token tile (``token_tile`` with 128 experts, top-8), for the warm-up
_WARM_TOKENS = {8: 1, 16: 64, 32: 256, 64: 512, 128: 2048, 256: 8192}
# up to this many tokens (a mask bit each), routing and the gate/up operand are one launch
# (``_route_place_kernel``, where its programs fit the SMs at once); SIMPLELOOP_FUSED_ROUTE=0 keeps the three launches
FUSED_ROUTE_MAX_TOKENS = 64
_FUSED_ROUTE = os.environ.get("SIMPLELOOP_FUSED_ROUTE", "1") == "1"
# the fused launch's top-k rounds as one max over packed keys (``_route_place_kernel``'s PACK); SIMPLELOOP_ROUTE_PACKED=0:
# argmax and sum per round
ROUTE_PACKED = os.environ.get("SIMPLELOOP_ROUTE_PACKED", "1") == "1"
# a token count that reaches the fused launch's other configuration (several tokens; 64, token tile 16, is in _WARM_TOKENS);
# the classes of its token and CTA counts are compiled from these at the end of the start-up (``jit_variants.VARYING``)
_WARM_FUSED_TOKENS = (2,)


def _route_sync(device, num_experts: int) -> torch.Tensor | None:
    """The fused routing launch's 64-bit words, zero between calls (its last program clears
    them): a token mask per expert [EP], then its token counter a 128-byte line further
    (``lane_scratch``; None: capturing before the load-time warm-up allocated them, so the three launches)."""
    return lane_scratch("trtllm_route_sync", device, (_p2(num_experts) + 32,), torch.int64)


def warm_up(w13, w2, router_b, top_k: int, gate_cap: float, up_cap: float, approx: bool = False) -> None:
    """Run the MoE once per token tile on synthetic rows: compiles every glue kernel variant
    at load, so no serving step waits for a compile when a new batch shape shows up. ``router_b``: the
    layer's routing bias (or None), which the routing kernels are compiled with or without."""
    e, _, hid_in = w13.shape
    dev = w13.bmm_data.device
    g = torch.Generator(device=dev).manual_seed(0)
    router = torch.randn(e, hid_in, device=dev, generator=g)
    for tile, t in _WARM_TOKENS.items():
        if token_tile(t * top_k, e) != tile:
            continue
        x = torch.randn(t, hid_in, device=dev, generator=g).to(torch.bfloat16)
        trtllm_moe(x, router, router_b, top_k, 1.0, w13, w2, gate_cap, up_cap, approx=approx)
    for t in _WARM_FUSED_TOKENS:
        x = torch.randn(t, hid_in, device=dev, generator=g).to(torch.bfloat16)
        trtllm_moe(x, router, router_b, top_k, 1.0, w13, w2, gate_cap, up_cap, approx=approx)
    torch.cuda.synchronize(dev)


def trtllm_moe(x: torch.Tensor, router_w: torch.Tensor, router_b, top_k: int, route_scale: float, w13, w2,
               gate_cap: float, up_cap: float, router_w3=None, return_routing: bool = False, approx: bool = False,
               active: torch.Tensor | None = None):
    """Checkpoint-precision MoE without the top-k sum: (down [rows, H] bf16 in sorted order,
    src2dst [T * top_k] int32: the row of each (token, slot) assignment) and, with
    ``return_routing``, the (ids, routing weights) it used. approx: the SwiGLU on the
    approximate instructions (``ServerArgs.swiglu_math``, see ``_swiglu_h``).

    ``active`` (bool [T] on the device, or None: every token): the tokens whose output is used. The
    others take no row: no expert's weights are read for them alone, and their assignments read
    row 0 (whatever ``down`` holds there); their router logits, ids and weights may be left
    uncomputed (``inkling_triton.active_rows``). An active token's row is computed as without
    ``active``, in the same tile and kernel configuration, so its output is the same bit for bit;
    only its place in its expert's segment differs (as between the fused and the three-launch
    routing)."""
    t, hid_in = x.shape
    tk = t * top_k
    num_e = w13.shape[0]
    _, hid, inter = w2.shape
    assert x.stride(1) == 1 and w13.kind == w2.kind
    tile = token_tile(tk, num_e)
    dev = x.device
    nv = w13.kind == "nvfp4"
    pk, g = (2, 16) if nv else (1, 32)
    hw = hw_e2m1(dev)
    ka, kb = split_k(hid_in)
    lanes = _row_lanes(ka, kb, g, 8 if nv else 16, 1 if nv else 2)
    words = lanes is not None and x.stride(0) % 2 == 0 and x.storage_offset() % 2 == 0  # the row as 32-bit words
    sync = _route_sync(dev, num_e) if _FUSED_ROUTE and words and t <= FUSED_ROUTE_MAX_TOKENS else None
    act = None if active is None else active.view(torch.uint8)
    logits = _router_logits(x, router_w, router_w3, active)
    ctas = max_ctas(tk, tile, num_e)
    rows = ctas * tile
    # gate/up operand: each token row quantized once, placed at its top-k rows
    aq = operand(rows, hid_in // pk, dtype=torch.uint8, device=dev)
    a_s = operand(rows * (hid_in // g), dtype=torch.uint8, device=dev)
    rs = operand(rows, dtype=torch.float32, device=dev) if nv else None
    src2dst = torch.empty(tk, dtype=torch.int32, device=dev)
    dst2src = torch.empty(rows, dtype=torch.int32, device=dev)
    if sync is not None:  # routing, layout and placement in one launch, where all its programs fit the SMs at once
        ids = torch.empty(t, top_k, dtype=torch.int32, device=dev)
        gam = torch.empty(t, top_k, dtype=torch.float32, device=dev)
        tiles = torch.empty(2 * ctas + 2, dtype=torch.int32, device=dev)
        nt, la, lb = lanes
        args = (x.view(torch.int32), x.stride(0) // 2, logits, logits.stride(0),
                router_b if router_b is not None else logits, sync, ids, gam, aq, a_s, rs if nv else aq,
                w13.amax if nv else aq, w13.rcp if nv else aq, src2dst, dst2src, tiles, t, num_e, ctas,
                float(route_scale))
        kw = dict(KA=ka, KB=kb, TOPK=top_k, TOPKP=_p2(top_k), EP=_p2(num_e), HAS_BIAS=router_b is not None,
                  FMT=FMT[w13.kind], TILE=tile, NTP=cdiv(FUSED_ROUTE_MAX_TOKENS, 8), NT=nt, LA=la, LB=lb,
                  HW=hw, BLOCK=128, XPRE=T_OPS.preload("route_row"),
                  PACK=ROUTE_PACKED, Active=act, num_warps=nt // 32, enable_fp_fusion=False,
                  launch_cooperative_grid=t > 1, **pdl(x))
        if t > 1 and not T_OPS.cooperative_fits(t, dev, lambda: _route_place_kernel.warmup(*args, grid=(t,), **kw)):
            sync = None  # (a green context of few SMs: the three launches, the same values)
        else:
            _route_place_kernel[(t,)](*args, **kw)
    if sync is None:
        ids, gam, rank, start, tiles = route(logits, router_b, top_k, route_scale, num_e, tile, ctas, act)
        if words:
            nt, la, lb = lanes
            _place_rows_kernel[(t,)](
                x.view(torch.int32), x.stride(0) // 2, ids, rank, start, aq, a_s, rs if nv else aq,
                w13.amax if nv else aq, w13.rcp if nv else aq, src2dst, dst2src, KA=ka, KB=kb, TOPK=top_k,
                FMT=FMT[w13.kind], TILE=tile, NT=nt, LA=la, LB=lb, HW=hw, Active=act, num_warps=nt // 32,
                enable_fp_fusion=False, **pdl(x))
        else:
            _place_quant_kernel[(t,)](
                x, x.stride(0), ids, rank, start, aq, a_s, rs if nv else aq, w13.amax if nv else aq,
                w13.rcp if nv else aq, src2dst, dst2src, t, KA=ka, KB=kb, TOPK=top_k, FMT=FMT[w13.kind], TILE=tile,
                BR=1, HW=hw, Active=act, num_warps=8 if hid_in >= 2048 else 4, enable_fp_fusion=False, **pdl(x))
    gu = operand(rows, 2 * inter, dtype=torch.bfloat16, device=dev)
    _bmm(w13, 0, tile, ctas, aq.view(w13.bmm_data.dtype) if not nv else aq,
         a_s.view(torch.float8_e4m3fn) if nv else a_s, rs, tiles, gu)
    # SwiGLU x routing weight, quantized for the down GEMM
    ia, ib = split_k(inter)
    hq = operand(rows, inter // pk, dtype=torch.uint8, device=dev)
    hs = operand(rows * (inter // g), dtype=torch.uint8, device=dev)
    hr = operand(rows, dtype=torch.float32, device=dev) if nv else None
    lanes = _row_lanes(ia, ib, 16, 8) if nv else None
    if lanes is not None:
        nt, la, lb = lanes
        persist = SWIGLU_PROGRAMS and rows > SWIGLU_PROGRAMS
        _swiglu_nvfp4_rows_kernel[(SWIGLU_PROGRAMS if persist else rows,)](
            gu.view(torch.int32), gu.stride(0) // 2, dst2src, gam, tiles, hq, hs, hr, w2.amax, w2.rcp, ctas, IA=ia,
            IB=ib, GATE_CAP=float(gate_cap), UP_CAP=float(up_cap), TILE=tile, NT=nt, LA=la, LB=lb, HW=hw,
            PRE=T_OPS.preload("swiglu"), APPROX=approx, PERSIST=bool(persist), num_warps=nt // 32,
            enable_fp_fusion=False, **pdl(gu))
    else:
        br = 2
        _swiglu_quant_kernel[(cdiv(rows, br),)](
            gu.view(torch.int32), gu.stride(0) // 2, dst2src, gam, tiles, hq, hs, hr if nv else hq,
            w2.amax if nv else hq, w2.rcp if nv else hq, ctas, IA=ia, IB=ib, GATE_CAP=float(gate_cap),
            UP_CAP=float(up_cap), FMT=FMT[w2.kind], TILE=tile, BR=br, HW=hw, APPROX=approx, num_warps=4,
            enable_fp_fusion=False, **pdl(gu))
    down = operand(rows, hid, dtype=torch.bfloat16, device=dev)
    _bmm(w2, 1, tile, ctas, hq.view(w2.bmm_data.dtype) if not nv else hq,
         hs.view(torch.float8_e4m3fn) if nv else hs, hr, tiles, down)
    if return_routing:
        return down, src2dst, (ids, gam)
    return down, src2dst
