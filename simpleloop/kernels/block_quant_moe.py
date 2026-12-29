"""MoE at checkpoint precision: block-quantized experts with quantized activations
(NVFP4 x NVFP4, MXFP8 x MXFP8), fp32 accumulation. Oracle: ``layers/block_quant.py``.

* ``quantize_rows``: one program per row (several rows in K chunks for prefill sizes);
  NVFP4 with the per-row amax and the fouroversix (6 or 4) block-scale choice, MXFP8
  with power-of-two block scales. The float operations follow the reference one by one
  and the kernels are compiled without FMA contraction, so equal inputs give equal codes
  and scales. Blackwell consumes the packed codes; Hopper the dequantized values (exact
  in 16 bits). Decode routing (``route_quantize_align``) folds the quantization into
  the top-k launch.
* Blackwell (``_qmoe_sm100_kernel``): ``tl.dot_scaled`` on the block-scaled tensor
  cores (``tcgen05.mma ... kind::mxf4nvf4`` / ``mxf8f6f4``), expert weights through TMA.
* Hopper (``_qmoe_codes8_kernel``): no block-scaled tensor cores. Each weight code is
  stored as one e4m3 byte (``codes8``: every E2M1 value is an e4m3 value, so NVFP4 is
  re-encoded losslessly at load; MXFP8 is e4m3 already). The GEMM converts bytes with
  the hardware e4m3 -> fp16 conversion and multiplies by the block scale (NVFP4: fp16,
  exact for E2M1 x e4m3; MXFP8: bf16 times 2^k), against activations quantized to
  16-bit values the same way, so wgmma forms exactly the block-scaled MMA's products and
  the outer scales follow in the epilogue. One byte per weight streams half of bf16 at
  one conversion per element (expanding 4-bit nibbles in Triton measured 0.9-1.4 TB/s).
* Both: small batches swap the operands (weight rows fill the MMA's M, the routed
  tokens are its N). w13 keeps the checkpoint's row order, gate and up interleaved
  (g0, u0, g1, u1, ...), so one weight tile holds both halves of its output columns and
  the epilogue applies the outer scales, the model-dtype rounding and the softcapped
  SwiGLU times the routing weight; the down GEMM writes each expert's output rounded to
  the model dtype.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from simpleloop.kernels.inkling_triton import _p2, _tanh_f32, active_rows, moe_align, router_topk
from simpleloop.kernels.triton_ops import _pdl_wait, _round_to, pdl
from simpleloop.kernels import lane_scratch
from simpleloop.kernels import triton_ops as T_OPS
from simpleloop.layers.block_quant import pack_split4  # noqa: F401 (re-exported: the Hopper kernels' layout)

FMT = {"nvfp4": 0, "mxfp8": 1}
_FLT_MAX: tl.constexpr = tl.constexpr(3.4028234663852886e38)


# ============================================================ block quantization
@triton.jit
def _e2m1_index(y):
    """|y| -> E2M1 magnitude index 0..7 (0, .5, 1, 1.5, 2, 3, 4, 6), nearest-even,
    saturating (``cvt.rn.satfinite.e2m1x2.f32``)."""
    a = tl.abs(y)
    i = (a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
    i += (a >= 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32) + (a > 5.0).to(tl.int32)
    return i


@triton.jit
def _e2m1_value(i):
    f = i.to(tl.float32)
    return tl.where(i <= 4, f * 0.5, tl.where(i == 7, 6.0, f - 2.0))


@triton.jit
def _block_sum16(e):
    """[NB, 16] -> [NB]: adjacent pairs, then pairs of pairs (the reference's order)."""
    nb: tl.constexpr = e.shape[0]
    for w in tl.static_range(3, -1, -1):
        lo, hi = tl.split(tl.reshape(e, (nb, 1 << w, 2)))
        e = lo + hi
    return tl.reshape(e, (nb,))


@triton.jit
def _nvfp4_blocks(xb, amax):
    """xb [NB, 16] fp32 with the amax of each block's row ([NB]) -> (codes int32
    [NB, 16], signed E2M1 values fp32 [NB, 16], e4m3 scales fp8 [NB]): each block scaled
    to 6 and to 4, the smaller summed |error| wins."""
    enc = tl.minimum(tl.div_rn(1536.0, amax), _FLT_MAX)
    dec = tl.div_rn(1.0, enc)
    outer = (amax * (1.0 / 1536.0))[:, None]
    bmax = tl.max(tl.abs(xb), 1)
    s6 = tl.minimum(bmax * (enc * (1.0 / 6.0)), 448.0).to(tl.float8e4nv)
    s4 = tl.minimum(bmax * (enc * 0.25), 448.0).to(tl.float8e4nv)
    f6 = s6.to(tl.float32)
    f4 = s4.to(tl.float32)
    y6 = xb * tl.minimum(tl.div_rn(1.0, f6 * dec), _FLT_MAX)[:, None]
    y4 = xb * tl.minimum(tl.div_rn(1.0, f4 * dec), _FLT_MAX)[:, None]
    i6 = _e2m1_index(y6)
    i4 = _e2m1_index(y4)
    r6 = tl.where(y6 < 0, -_e2m1_value(i6), _e2m1_value(i6))
    r4 = tl.where(y4 < 0, -_e2m1_value(i4), _e2m1_value(i4))
    e6 = _block_sum16(tl.abs((r6 * f6[:, None]) * outer - xb))
    e4 = _block_sum16(tl.abs((r4 * f4[:, None]) * outer - xb))
    four = e4 < e6
    code = tl.where(four[:, None], i4 | ((y4 < 0).to(tl.int32) << 3), i6 | ((y6 < 0).to(tl.int32) << 3))
    return code, tl.where(four[:, None], r4, r6), tl.where(four, s4, s6)


@triton.jit
def _e2m1x2_hw(lo, hi):
    """Pairs of fp32 -> (byte ``lo | hi << 4`` as int32, E2M1 value of lo, of hi):
    Blackwell's ``cvt.rn.satfinite.e2m1x2.f32`` (nearest-even, saturating: ``_e2m1_index``'s
    rule) and its inverse ``cvt.rn.f16x2.e2m1x2``."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b8 q;
        .reg .b16 l, h;
        .reg .b32 v;
        cvt.rn.satfinite.e2m1x2.f32 q, $4, $3;
        cvt.rn.f16x2.e2m1x2 v, q;
        mov.b32 {l, h}, v;
        cvt.f32.f16 $1, l;
        cvt.f32.f16 $2, h;
        cvt.u32.u8 $0, q;
        }""",
        constraints="=r,=f,=f,f,f",
        args=[lo, hi],
        dtype=(tl.int32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _block_sum8(e):
    """[NB, 8] -> [NB]: the last three levels of ``_block_sum16``."""
    nb: tl.constexpr = e.shape[0]
    for w in tl.static_range(2, -1, -1):
        lo, hi = tl.split(tl.reshape(e, (nb, 1 << w, 2)))
        e = lo + hi
    return tl.reshape(e, (nb,))


@triton.jit
def _nvfp4_packed(xb, amax, HW: tl.constexpr):
    """``_nvfp4_blocks`` as packed bytes [NB, 8] (int32, low nibble first) and e4m3 scales
    [NB]. HW (Blackwell): the E2M1 rounding and decoding in hardware conversions, ~3x
    fewer instructions, same bits (exact zeros keep code 0 as in the reference; the
    conversion would keep the sign of -0.0)."""
    nb: tl.constexpr = xb.shape[0]
    if not HW:
        code, _, scale = _nvfp4_blocks(xb, amax)
        lo, hi = tl.split(tl.reshape(code, (nb, 8, 2)))
        return lo | (hi << 4), scale
    enc = tl.minimum(tl.div_rn(1536.0, amax), _FLT_MAX)
    dec = tl.div_rn(1.0, enc)
    outer = (amax * (1.0 / 1536.0))[:, None]
    bmax = tl.max(tl.abs(xb), 1)
    s6 = tl.minimum(bmax * (enc * (1.0 / 6.0)), 448.0).to(tl.float8e4nv)
    s4 = tl.minimum(bmax * (enc * 0.25), 448.0).to(tl.float8e4nv)
    f6 = s6.to(tl.float32)
    f4 = s4.to(tl.float32)
    inv6 = tl.minimum(tl.div_rn(1.0, f6 * dec), _FLT_MAX)[:, None]
    inv4 = tl.minimum(tl.div_rn(1.0, f4 * dec), _FLT_MAX)[:, None]
    xl, xh = tl.split(tl.reshape(xb, (nb, 8, 2)))
    yl6, yh6 = xl * inv6, xh * inv6
    yl4, yh4 = xl * inv4, xh * inv4
    q6, vl6, vh6 = _e2m1x2_hw(yl6, yh6)
    q4, vl4, vh4 = _e2m1x2_hw(yl4, yh4)
    q6 = tl.where(yl6 == 0.0, q6 & 0xF0, q6)
    q6 = tl.where(yh6 == 0.0, q6 & 0x0F, q6)
    q4 = tl.where(yl4 == 0.0, q4 & 0xF0, q4)
    q4 = tl.where(yh4 == 0.0, q4 & 0x0F, q4)
    g6 = f6[:, None]
    g4 = f4[:, None]
    e6 = _block_sum8(tl.abs((vl6 * g6) * outer - xl) + tl.abs((vh6 * g6) * outer - xh))
    e4 = _block_sum8(tl.abs((vl4 * g4) * outer - xl) + tl.abs((vh4 * g4) * outer - xh))
    four = e4 < e6
    return tl.where(four[:, None], q4, q6), tl.where(four, s4, s6)


@triton.jit
def _mxfp8_blocks(xb):
    """xb [NB, 32] fp32 -> (e4m3 values [NB, 32], e8m0 exponent codes int32 [NB])."""
    tiny = tl.full((), 2.0**-127, tl.float32)
    raw = tl.max(tl.abs(xb), 1) * (1.0 / 448.0)
    ex = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
    ex = tl.where(raw <= tiny, 0, tl.minimum(ex, 254))
    scale = tl.maximum((ex << 23).to(tl.float32, bitcast=True), tiny)
    inv = tl.where(ex == 0, 2.0**127, tl.div_rn(1.0, scale))
    v = tl.minimum(tl.maximum(xb * inv[:, None], -448.0), 448.0)
    return v.to(tl.float8e4nv), ex


@triton.jit
def _ue8m0(ex):
    return tl.where(ex == 0, 2.0**-127, (ex.to(tl.int32) << 23).to(tl.float32, bitcast=True))


@triton.jit
def _quant_rows_kernel(X, s_x, Q, S, A, K, FMT: tl.constexpr, VALUES: tl.constexpr, BK: tl.constexpr,
                       HW: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    _quant_row(X, s_x, Q, S, A, tl.program_id(0).to(tl.int64), K, FMT, VALUES, BK, HW)


@triton.jit
def _quant_row(X, s_x, Q, S, A, r, K, FMT: tl.constexpr, VALUES: tl.constexpr, BK: tl.constexpr,
               HW: tl.constexpr):
    """Row r. VALUES = False: codes (NVFP4: two per byte) and scale bytes. VALUES = True:
    the dequantized values without NVFP4's outer scale (exact in bf16). NVFP4 also
    writes the row amax."""
    k = tl.arange(0, BK)
    x = tl.load(X + r * s_x + k, mask=k < K, other=0.0).to(tl.float32)
    if FMT == 0:
        amax = tl.max(tl.abs(x), 0)
        blk_amax = tl.zeros([BK // 16], tl.float32) + amax
        j = tl.arange(0, BK // 2)
        if VALUES:
            code, val, scale = _nvfp4_blocks(tl.reshape(x, (BK // 16, 16)), blk_amax)
            v = tl.reshape(val * scale.to(tl.float32)[:, None], (BK,))
            tl.store(Q + r * K + k, v.to(Q.dtype.element_ty), mask=k < K)
        else:
            packed, scale = _nvfp4_packed(tl.reshape(x, (BK // 16, 16)), blk_amax, HW)
            tl.store(Q + r * (K // 2) + j, tl.reshape(packed, (BK // 2,)).to(tl.uint8), mask=j < K // 2)
            g = tl.arange(0, BK // 16)
            tl.store(S + r * (K // 16) + g, scale.to(tl.uint8, bitcast=True), mask=g < K // 16)
        tl.store(A + r, amax)
    else:
        v, ex = _mxfp8_blocks(tl.reshape(x, (BK // 32, 32)))
        if VALUES:
            val = tl.reshape(v.to(tl.float32) * _ue8m0(ex)[:, None], (BK,))
            tl.store(Q + r * K + k, val.to(Q.dtype.element_ty), mask=k < K)
        else:
            tl.store(Q + r * K + k, tl.reshape(v, (BK,)).to(tl.uint8, bitcast=True), mask=k < K)
            g = tl.arange(0, BK // 32)
            tl.store(S + r * (K // 32) + g, ex.to(tl.uint8), mask=g < K // 32)


@triton.jit
def _atom_offset(rows, cols, C4):
    """Byte offset of (row, scale column) in tcgen05's block-scale layout
    [R / 128, C4, 32, 4, 4] (CUTLASS's Sm1xx layout, ``scale_atoms``)."""
    r = rows % 128
    return ((rows // 128) * C4)[:, None] * 512 + (cols // 4)[None, :] * 512 + ((r % 32) * 16 + (r // 32) * 4)[:, None] \
        + (cols % 4)[None, :]


@triton.jit
def _r8c4_offset(rows, cols, C4):
    """Byte offset of (row, scale column) in the R8c4 layout [R / 8, C4, 8, 4]."""
    return ((rows // 8) * C4)[:, None] * 32 + (cols // 4)[None, :] * 32 + ((rows % 8) * 4)[:, None] + (cols % 4)[None, :]


@triton.jit
def _quant_rows_chunked_kernel(X, s_x, Q, S, A, R, K, SortedIds, num_valid, FMT: tl.constexpr, VALUES: tl.constexpr,
                               BR: tl.constexpr, BKC: tl.constexpr, SORTED: tl.constexpr, HW: tl.constexpr,
                               USE_PDL: tl.constexpr, SCALE_TILE: tl.constexpr = 128):
    """BR rows per program, K in chunks of BKC (a multiple of 32 dividing K): the row
    amax in a first pass, then quantize chunk by chunk (no padding of K to a power of 2).
    SORTED: rows are expert-sorted positions and the scales go to the atom layout; padding
    rows (SortedIds >= num_valid) are written as zeros next to valid rows, and programs
    with no valid row return at once (decode batches: most of a 128-row expert block is
    padding; an output row depends only on its own input row, and padding rows are never
    read back)."""
    _pdl_wait(USE_PDL)
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < R
    if SORTED:
        rm = rm & (tl.load(SortedIds + r, mask=rm, other=num_valid) < num_valid)
        if tl.max(rm.to(tl.int32), 0) == 0:
            return
    r64 = r.to(tl.int64)
    rs = tl.program_id(0) * BR + tl.arange(0, BR) < R  # rows to write
    c = tl.arange(0, BKC)
    if FMT == 0:
        amax = tl.zeros([BR], tl.float32)
        for k0 in range(0, K, BKC):
            x = tl.load(X + r64[:, None] * s_x + (k0 + c)[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
        tl.store(A + r64, amax, mask=rs)
        blk_amax = tl.reshape(tl.broadcast_to(amax[:, None], (BR, BKC // 16)), (BR * BKC // 16,))
    for k0 in range(0, K, BKC):
        x = tl.load(X + r64[:, None] * s_x + (k0 + c)[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        if FMT == 0:
            if VALUES:
                code, val, scale = _nvfp4_blocks(tl.reshape(x, (BR * BKC // 16, 16)), blk_amax)
                v = tl.reshape(val * scale.to(tl.float32)[:, None], (BR, BKC))
                tl.store(Q + r64[:, None] * K + (k0 + c)[None, :], v.to(Q.dtype.element_ty), mask=rs[:, None])
            else:
                packed, scale = _nvfp4_packed(tl.reshape(x, (BR * BKC // 16, 16)), blk_amax, HW)
                j = tl.arange(0, BKC // 2)
                tl.store(Q + r64[:, None] * (K // 2) + (k0 // 2 + j)[None, :],
                         tl.reshape(packed, (BR, BKC // 2)).to(tl.uint8), mask=rs[:, None])
                g = k0 // 16 + tl.arange(0, BKC // 16)
                sb = tl.reshape(scale.to(tl.uint8, bitcast=True), (BR, BKC // 16))
                if SORTED and SCALE_TILE == 8:  # R8c4 (TRT-LLM-gen GEMMs with token tiles < 128)
                    tl.store(S + _r8c4_offset(r64, g, K // 64), sb, mask=rs[:, None])
                elif SORTED:
                    tl.store(S + _atom_offset(r64, g, K // 64), sb, mask=rs[:, None])
                else:
                    tl.store(S + r64[:, None] * (K // 16) + g[None, :], sb, mask=rs[:, None])
        else:
            v, ex = _mxfp8_blocks(tl.reshape(x, (BR * BKC // 32, 32)))
            if VALUES:
                val = tl.reshape(v.to(tl.float32) * _ue8m0(ex)[:, None], (BR, BKC))
                tl.store(Q + r64[:, None] * K + (k0 + c)[None, :], val.to(Q.dtype.element_ty), mask=rs[:, None])
            else:
                tl.store(Q + r64[:, None] * K + (k0 + c)[None, :], tl.reshape(v, (BR, BKC)).to(tl.uint8, bitcast=True),
                         mask=rs[:, None])
                g = k0 // 32 + tl.arange(0, BKC // 32)
                eb = tl.reshape(ex.to(tl.uint8), (BR, BKC // 32))
                if SORTED and SCALE_TILE == 8:
                    tl.store(S + _r8c4_offset(r64, g, K // 128), eb, mask=rs[:, None])
                elif SORTED:
                    tl.store(S + _atom_offset(r64, g, K // 128), eb, mask=rs[:, None])
                else:
                    tl.store(S + r64[:, None] * (K // 32) + g[None, :], eb, mask=rs[:, None])


CHUNKED_QUANT_MIN_ROWS = 4096
_HW_E2M1: dict = {}


def hw_e2m1(device) -> bool:
    """E2M1 conversions in hardware (``cvt ... e2m1x2``: sm_100 and newer); the env
    ``SIMPLELOOP_SOFT_E2M1=1`` forces the software rounding (same bits)."""
    import os

    hit = _HW_E2M1.get(device)
    if hit is None:
        hit = _HW_E2M1[device] = (torch.cuda.get_device_capability(device)[0] >= 10
                                  and os.environ.get("SIMPLELOOP_SOFT_E2M1", "0") != "1")
    return hit


def quantize_rows(x: torch.Tensor, fmt: str, values: bool = False, sorted_ids=None, num_valid: int = 0,
                  scale_tile: int = 128):
    """x [R, K] (unit stride over K) at checkpoint precision.

    values=False -> (codes uint8 [R, K/2] (NVFP4, low nibble first) or [R, K] (MXFP8
    e4m3 bits), scale bytes uint8 [R, K/16] (e4m3) or [R, K/32] (e8m0), NVFP4 row amax
    fp32 [R] or None). values=True -> (dequantized values without the outer scale, exact
    in 16 bits: fp16 [R, K] (NVFP4) or bf16 [R, K] (MXFP8), None, amax or None)."""
    r, k = x.shape
    assert x.stride(1) == 1
    nv = fmt == "nvfp4"
    if values:
        q = torch.empty(r, k, dtype=torch.float16 if nv else torch.bfloat16, device=x.device)
        s = None
    else:
        q = torch.empty(r, k // 2 if nv else k, dtype=torch.uint8, device=x.device)
        s = torch.empty(r, k // (16 if nv else 32), dtype=torch.uint8, device=x.device)
    a = torch.empty(r if nv else 1, dtype=torch.float32, device=x.device)
    bkc = next((b for b in (128, 64, 32) if k % b == 0), None)
    if sorted_ids is not None:  # expert-sorted rows, atom-layout (R128c4) or R8c4 scales
        assert bkc is not None and r % scale_tile == 0
        if not values:
            s = torch.empty(max(r * (k // (16 if nv else 32)), 1), dtype=torch.uint8, device=x.device)
        _quant_rows_chunked_kernel[(triton.cdiv(r, 4),)](
            x, x.stride(0), q, s if s is not None else q, a, r, k, sorted_ids, num_valid, FMT=FMT[fmt], VALUES=values,
            BR=4, BKC=bkc,
            SORTED=True, HW=hw_e2m1(x.device), SCALE_TILE=8 if scale_tile < 128 else 128, num_warps=4,
            enable_fp_fusion=False, **pdl(x))
    elif r >= CHUNKED_QUANT_MIN_ROWS and bkc is not None:
        br = 4
        _quant_rows_chunked_kernel[(triton.cdiv(r, br),)](
            x, x.stride(0), q, s if s is not None else q, a, r, k, q, 0, FMT=FMT[fmt], VALUES=values, BR=br, BKC=bkc,
            SORTED=False, HW=hw_e2m1(x.device), num_warps=4, enable_fp_fusion=False, **pdl(x))
    elif r:
        bk = _p2(k)
        _quant_rows_kernel[(r,)](x, x.stride(0), q, s if s is not None else q, a, k, FMT=FMT[fmt], VALUES=values,
                                 BK=bk, HW=hw_e2m1(x.device), num_warps=8 if bk >= 2048 else 4,
                                 enable_fp_fusion=False, **pdl(x))
    return q, s, a if nv else None


# ================================================= Hopper 4-bit GEMMs: activation rows
@triton.jit
def _gather_rows_kernel(AV, s_av, Out, SortedIds, ExpertIds, K, cap, num_valid, num_experts, bm,
                        DIV: tl.constexpr, BR: tl.constexpr, BK: tl.constexpr, USE_PDL: tl.constexpr):
    """Rows of AV at moe_align's sorted positions: Out[p] = AV[SortedIds[p] // DIV]. Positions
    without a routed row are left unwritten (the GEMM never stores their columns)."""
    _pdl_wait(USE_PDL)
    p = tl.program_id(0) * BR + tl.arange(0, BR)
    pm = p < cap
    rid = tl.load(SortedIds + p, mask=pm, other=num_valid)
    used = tl.load(ExpertIds + p // bm, mask=pm, other=num_experts) < num_experts
    valid = pm & used & (rid >= 0) & (rid < num_valid)
    if tl.max(valid.to(tl.int32), 0) == 0:
        return
    row = tl.where(valid, rid // DIV, 0).to(tl.int64)
    p64 = p.to(tl.int64)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        m = valid[:, None] & (k < K)[None, :]
        x = tl.load(AV + row[:, None] * s_av + k[None, :], mask=m, other=0.0)
        tl.store(Out + p64[:, None] * K + k[None, :], x, mask=m)


def gather_rows(values: torch.Tensor, sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_valid: int, div: int,
                bm: int, num_experts: int) -> torch.Tensor:
    """fp16 activation values [R, K] -> the ``moe_align`` blocks' rows (row id // div) in sorted
    order, [blocks * bm, K], for the Hopper 4-bit GEMM (``hopper_moe.gemm``)."""
    k = values.shape[1]
    assert values.dtype == torch.float16 and values.stride(1) == 1
    cap = sorted_ids.numel()
    out = torch.empty(cap, k, dtype=torch.float16, device=values.device)
    br = 32
    _gather_rows_kernel[(triton.cdiv(cap, br),)](values, values.stride(0), out, sorted_ids, expert_ids, k, cap,
                                                 num_valid, num_experts, bm, DIV=div, BR=br, BK=256, num_warps=4,
                                                 **pdl(values))
    return out


# ============================================================== decode routing
@triton.jit
def _router_gemv_kernel(X, s_x, RW, Logits, K, E, BE: tl.constexpr, BKR: tl.constexpr, USE_PDL: tl.constexpr,
                        PRE: tl.constexpr = False):
    """fp32 router logits of one token x BE experts, reading the model-dtype row directly
    (decode passes BKR >= K: one round of loads per program). PRE (BKR >= K): the weights
    are loaded before the PDL wait (``triton_ops.PDL_PRELOAD``)."""
    if not PRE:  # the load-after-wait kernel, statement for statement
        _pdl_wait(USE_PDL)
    ne = tl.cdiv(E, BE)
    t = (tl.program_id(0) // ne).to(tl.int64)
    oe = (tl.program_id(0) % ne) * BE + tl.arange(0, BE)
    em = oe < E
    if PRE:
        kk = tl.arange(0, BKR)
        km = kk < K
        w = tl.load(RW + oe[:, None].to(tl.int64) * K + kk[None, :], mask=em[:, None] & km[None, :], other=0.0)
        _pdl_wait(USE_PDL)
        x = tl.load(X + t * s_x + kk, mask=km, other=0.0).to(tl.float32)
        acc = tl.zeros((BE, BKR), dtype=tl.float32)
        acc += w * x[None, :]
    else:
        acc = tl.zeros((BE, BKR), dtype=tl.float32)
        for k0 in range(0, K, BKR):
            kk = k0 + tl.arange(0, BKR)
            km = kk < K
            x = tl.load(X + t * s_x + kk, mask=km, other=0.0).to(tl.float32)
            w = tl.load(RW + oe[:, None].to(tl.int64) * K + kk[None, :], mask=em[:, None] & km[None, :], other=0.0)
            acc += w * x[None, :]
    tl.store(Logits + t * E + oe, tl.sum(acc, 1), mask=em)


@triton.jit
def _topk_quant_kernel(Logits, Bias, Ids, Wts, E, s_lt, route_scale, X, s_x, Q, S, A, K, T,
                       SortedIds, ExpertIds,
                       TOPK: tl.constexpr, TOPKP: tl.constexpr, EP: tl.constexpr, HAS_BIAS: tl.constexpr,
                       FMT: tl.constexpr, VALUES: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                       ONE_TOKEN: tl.constexpr, HW: tl.constexpr, USE_PDL: tl.constexpr, Active=None):
    """Programs [0, T): ``inkling_triton.router_topk`` (``Active`` too); [T, 2T): quantize the token rows.
    ONE_TOKEN: the top-k experts are distinct, so ``moe_align`` is block k = expert ids[k]
    holding row k, written here directly."""
    pid = tl.program_id(0)
    if Active is not None:  # (written before the forward: read before the wait, ``inkling_triton.active_rows``)
        live = tl.load(Active + pid, mask=pid < T, other=0) != 0
    _pdl_wait(USE_PDL)
    if pid >= T:
        _quant_row(X, s_x, Q, S, A, (pid - T).to(tl.int64), K, FMT, VALUES, BK, HW)
        return
    t = pid.to(tl.int64)
    oe = tl.arange(0, EP)
    em = oe < E
    lm = em  # (the logits read)
    if Active is not None:
        lm = em & live
    sg = tl.sigmoid(tl.load(Logits + t * s_lt + oe, mask=lm, other=0.0))
    ch = sg
    if HAS_BIAS:
        ch = sg + tl.load(Bias + oe, mask=em, other=0.0)
    ch = tl.where(em, ch, float("-inf"))
    ok = tl.arange(0, TOPKP)
    wv = tl.zeros([TOPKP], tl.float32)
    iv = tl.zeros([TOPKP], tl.int32)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(ch, 0)
        sel = oe == idx
        wv = tl.where(ok == k, tl.sum(tl.where(sel, sg, 0.0), 0), wv)
        iv = tl.where(ok == k, idx, iv)
        ch = tl.where(sel, float("-inf"), ch)
    km = ok < TOPK
    tl.store(Ids + t * TOPK + ok, iv, mask=km)
    tl.store(Wts + t * TOPK + ok, wv / (tl.sum(wv, 0) + 1e-20) * route_scale, mask=km)
    if ONE_TOKEN:
        tl.store(ExpertIds + ok, iv, mask=km)
        om = tl.arange(0, BM)
        rows = tl.where(om[None, :] == 0, ok[:, None], TOPK)  # row k first in block k, then sentinels
        tl.store(SortedIds + ok[:, None] * BM + om[None, :], rows, mask=km[:, None])


FUSED_ROUTE_MAX_TOKENS = 64
ROUTER_GEMV_MAX_TOKENS = 8


def route_quantize_align(x, router_w, router_b, top_k: int, route_scale: float, block_m: int, num_experts: int,
                         fmt: str, values: bool, router_w3=None, active=None):
    """Decode routing: (ids, weights, sorted_ids, expert_ids, quantized x) with the
    contracts of ``router_topk`` (``active`` too), ``moe_align`` and ``quantize_rows``; the top-k and the
    row quantization share a launch, small batches skip the fp32 copy of x."""
    t, k = x.shape
    dev = x.device
    e = num_experts
    nv = fmt == "nvfp4"
    if values:
        q, s = torch.empty(t, k, dtype=torch.float16 if nv else torch.bfloat16, device=dev), None
    else:
        q = torch.empty(t, k // 2 if nv else k, dtype=torch.uint8, device=dev)
        s = torch.empty(t, k // (16 if nv else 32), dtype=torch.uint8, device=dev)
    a = torch.empty(t if nv else 1, dtype=torch.float32, device=dev)
    if t <= ROUTER_GEMV_MAX_TOKENS:
        logits = torch.empty(t, e, dtype=torch.float32, device=dev)
        be = 2  # many short programs, each one round of loads: latency-bound at decode sizes
        _router_gemv_kernel[(t * triton.cdiv(e, be),)](x, x.stride(0), router_w, logits, k, e, BE=be, BKR=_p2(k),
                                                       PRE=T_OPS.preload("router"), num_warps=4, **pdl(x))
    else:
        from simpleloop.kernels.split3 import router_logits

        logits = router_logits(x, router_w, router_w3)
    ids = torch.empty(t, top_k, dtype=torch.int32, device=dev)
    w = torch.empty(t, top_k, dtype=torch.float32, device=dev)
    one = t == 1 and top_k <= e
    if one:  # moe_align of one token: block k = its k-th expert (see _topk_quant_kernel)
        sorted_ids = torch.empty(top_k * block_m, dtype=torch.int32, device=dev)
        expert_ids = torch.empty(top_k, dtype=torch.int32, device=dev)
    else:
        sorted_ids = expert_ids = ids
    bk = _p2(k)
    _topk_quant_kernel[(2 * t,)](
        logits, router_b if router_b is not None else logits, ids, w, e, logits.stride(0), float(route_scale),
        x, x.stride(0), q, s if s is not None else q, a, k, t, sorted_ids, expert_ids,
        TOPK=top_k, TOPKP=_p2(top_k), EP=_p2(e), HAS_BIAS=router_b is not None, FMT=FMT[fmt], VALUES=values,
        BK=bk, BM=block_m, ONE_TOKEN=one, HW=hw_e2m1(x.device), Active=active_rows(active),
        num_warps=8 if bk >= 2048 else 4, enable_fp_fusion=False, **pdl(logits))
    if not one:
        sorted_ids, expert_ids = moe_align(ids, block_m, e)
    return ids, w, sorted_ids, expert_ids, (q, s, a if nv else None)


# ===================================================================== epilogue
@triton.jit
def _sigmoid_approx(x):
    """sigmoid(x) as 1 / (1 + 2^(-x log2 e)) on the approximate instructions ``ex2.approx`` and
    ``rcp.approx`` (``swiglu_math="approx"``; the formula and the instruction sequence of vLLM's
    Inkling kernels: vllm/models/inkling2/nvidia/ops/activation.py, Apache-2.0, copyright the vLLM
    project's contributors)."""
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 $0, t; }", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _tanh_approx(x):
    """tanh(x) on ``tanh.approx.f32`` (as vLLM's Inkling kernels, see ``_sigmoid_approx``)."""
    return tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _qmoe_epilogue(acc, Out, AA, WA, WR, Gam, ids, rows, valid, e, pid_n, N, s_out, gate_cap, up_cap,
                   FMT: tl.constexpr, GATED: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   APPROX: tl.constexpr = False):
    """acc [BM, BN] fp32 of w rows pid_n * BN + [0, BN) -> outputs (see module doc). APPROX: the
    SwiGLU's tanh, exponential and reciprocal on the approximate instructions."""
    dt = Out.dtype.element_ty
    if FMT == 0:
        s = (tl.load(AA + rows, mask=valid, other=0.0) * tl.load(WA + e)) * tl.load(WR)
        acc = acc * s[:, None]
    if GATED:  # interleaved rows: columns 2c, 2c + 1 are gate and up of output c
        gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = _round_to(gate, dt)
        u = _round_to(up, dt)
        if APPROX:
            sig = _sigmoid_approx(g)
            h = ((gate_cap * _tanh_approx(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_approx(tl.div_rn(u, up_cap)))
        else:
            sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
            h = ((gate_cap * _tanh_f32(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_f32(tl.div_rn(u, up_cap)))
        out = h * tl.load(Gam + ids, mask=valid, other=0.0)[:, None]
        n = pid_n * (BN // 2) + tl.arange(0, BN // 2)
    else:
        out = acc
        n = pid_n * BN + tl.arange(0, BN)
    tl.store(Out + ids[:, None].to(tl.int64) * s_out + n[None, :], out.to(dt), mask=valid[:, None] & (n < N)[None, :])


@triton.jit
def _qmoe_rows(SortedIds, ExpertIds, num_valid, num_experts, TOP_K: tl.constexpr, GATED: tl.constexpr,
               BM: tl.constexpr):
    pid_m = tl.program_id(0)
    e = tl.load(ExpertIds + pid_m)
    ids = tl.load(SortedIds + pid_m * BM + tl.arange(0, BM))
    valid = ids < num_valid
    if GATED:  # the gate/up GEMM reads the token's activation row
        rows = tl.where(valid, ids // TOP_K, 0).to(tl.int64)
    else:
        rows = tl.where(valid, ids, 0).to(tl.int64)
    return e, ids, valid, rows


# =================================================================== split-K
@triton.jit
def _splitk_fixup(acc, Part, Cnt, tile, pid_s, SPLIT: tl.constexpr):
    """Split-K over SPLIT programs of one output tile: each stores its partial, and the
    last to arrive (atomic counter, acq_rel at gpu scope) sums all partials in split order
    (deterministic whatever the arrival order), resets the counter and continues to the
    epilogue; the others stop. Returns (acc, is_last)."""
    r0: tl.constexpr = acc.shape[0]
    r1: tl.constexpr = acc.shape[1]
    offs = tl.arange(0, r0)[:, None] * r1 + tl.arange(0, r1)[None, :]
    tl.store(Part + (tile * SPLIT + pid_s) * (r0 * r1) + offs, acc)
    tl.debug_barrier()  # every thread's partial before the release below
    n = tl.atomic_add(Cnt + tile, 1, sem="acq_rel", scope="gpu")
    last = n == SPLIT - 1
    if last:
        acc = tl.zeros((r0, r1), dtype=tl.float32)
        for s in tl.static_range(SPLIT):
            acc += tl.load(Part + (tile * SPLIT + s) * (r0 * r1) + offs, cache_modifier=".cg")
        tl.store(Cnt + tile, 0)
    return acc, last


# ==================================================================== Blackwell
@triton.jit
def _qmoe_sm100_kernel(
    AQ, AS, AA, Wd, WS, WA, WR, Out, Gam, SortedIds, ExpertIds, Part, Cnt,
    N, K, num_valid, num_experts, s_out, gate_cap, up_cap,
    TOP_K: tl.constexpr, GATED: tl.constexpr, FMT: tl.constexpr, SWAP: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, WATOMS: tl.constexpr,
    USE_PDL: tl.constexpr, APPROX: tl.constexpr = False,
):
    """WATOMS: WS holds the weight scales in the atom layout (``scale_atoms``; BN = 128),
    read as one contiguous chunk per K step (B200 decode: 6-22% faster than row-major)."""
    _pdl_wait(USE_PDL)
    PK: tl.constexpr = 2 if FMT == 0 else 1
    G: tl.constexpr = 16 if FMT == 0 else 32
    e, ids, valid, rows = _qmoe_rows(SortedIds, ExpertIds, num_valid, num_experts, TOP_K, GATED, BM)
    if e >= num_experts:
        return
    pid_n = tl.program_id(1)
    NW = 2 * N if GATED else N
    w_row0 = e * NW + pid_n * BN
    w_rows = w_row0.to(tl.int64) + tl.arange(0, BN)
    # rows past this expert's (only when BN does not divide its row count): their outputs
    # are masked, their scales must not be read past the last expert
    wm = (pid_n * BN + tl.arange(0, BN) < NW)[:, None]
    shape: tl.constexpr = (BN, BM) if SWAP else (BM, BN)
    acc = tl.zeros(shape, dtype=tl.float32)
    pid_s = tl.program_id(2)
    ks_len = tl.cdiv(tl.cdiv(K, SPLIT), BK) * BK
    if WATOMS:
        KA: tl.constexpr = BK // G // 4
        w_at = WS + (w_row0 // 128).to(tl.int64) * (K // G // 4) * 512 + tl.arange(0, KA * 512)
    for k0 in range(pid_s * ks_len, tl.minimum(K, (pid_s + 1) * ks_len), BK):
        kq = k0 // PK + tl.arange(0, BK // PK)
        ks = k0 // G + tl.arange(0, BK // G)
        qm = (kq < K // PK)[None, :]
        sm = (ks < K // G)[None, :]
        # past K: zero codes and zero scales (TMA zero-fills the weight tile), so the tail
        # of a K that BK does not divide adds nothing
        aq = tl.load(AQ + rows[:, None] * (K // PK) + kq[None, :], mask=valid[:, None] & qm, other=0)
        a_s = tl.load(AS + rows[:, None] * (K // G) + ks[None, :], mask=valid[:, None] & sm, other=0)
        wq = Wd.load([w_row0, k0 // PK])
        if WATOMS:
            ws = tl.load(w_at + (k0 // G // 4) * 512).reshape(1, KA, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BN, BK // G)
        else:
            ws = tl.load(WS + w_rows[:, None] * (K // G) + ks[None, :], mask=wm & sm, other=0)
        if FMT == 0:
            ws = ws.to(tl.float8e4nv, bitcast=True)
            a_s = a_s.to(tl.float8e4nv, bitcast=True)
            if SWAP:
                acc = tl.dot_scaled(wq, ws, "e2m1", tl.trans(aq), a_s, "e2m1", acc)
            else:
                acc = tl.dot_scaled(aq, a_s, "e2m1", tl.trans(wq), ws, "e2m1", acc)
        else:
            if SWAP:
                acc = tl.dot_scaled(wq, ws, "e4m3", tl.trans(aq), a_s, "e4m3", acc)
            else:
                acc = tl.dot_scaled(aq, a_s, "e4m3", tl.trans(wq), ws, "e4m3", acc)
    if SPLIT > 1:
        acc, last = _splitk_fixup(acc, Part, Cnt, tl.program_id(0) * tl.num_programs(1) + pid_n, pid_s, SPLIT)
        if last == 0:  # another split finishes this tile
            return
    if SWAP:
        acc = tl.trans(acc)
    _qmoe_epilogue(acc, Out, AA, WA, WR, Gam, ids, rows, valid, e, pid_n, N, s_out, gate_cap, up_cap,
                   FMT, GATED, BM, BN, APPROX)


# ===================================================== Blackwell, sorted prefill
def scale_atoms(scale: torch.Tensor) -> torch.Tensor:
    """[E, R, C] block-scale bytes -> tcgen05's layout [E, R / 128, C / 4, 32, 4, 4]: row r,
    column c of a 128-row block lands in atom c // 4 at (r % 32) * 16 + (r // 32) * 4 + c % 4."""
    e, r, c = scale.shape
    return scale.view(torch.uint8).view(e, r // 128, 4, 32, c // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous()


@triton.jit
def _permute_rows_kernel(XQ, XS, XA, SortedIds, ExpertIds, AQ, AS, AA, num_valid, num_experts, cap,
                         KQ: tl.constexpr, KS: tl.constexpr, TOP_K: tl.constexpr, HAS_AMAX: tl.constexpr,
                         BR: tl.constexpr, BQ: tl.constexpr, BS: tl.constexpr, USE_PDL: tl.constexpr):
    """Token-ordered quantized rows (codes [T, KQ] bytes, scales [T, KS], amax) copied to
    their expert-sorted positions, scales into the atom layout; padding rows zero next to
    valid rows, programs without a valid row return at once (see _quant_rows_chunked_kernel).
    Blocks past the last expert segment (expert id E) may hold stale ids and count as padding."""
    _pdl_wait(USE_PDL)
    p = tl.program_id(0) * BR + tl.arange(0, BR)
    pm = p < cap
    ids = tl.load(SortedIds + p, mask=pm, other=num_valid)
    used = tl.load(ExpertIds + p // 128, mask=pm, other=num_experts) < num_experts
    valid = (ids < num_valid) & used
    if tl.max(valid.to(tl.int32), 0) == 0:
        return
    tok = tl.where(valid, ids // TOP_K, 0).to(tl.int64)
    p64 = p.to(tl.int64)
    for c0 in range(0, KQ, BQ):
        c = c0 + tl.arange(0, BQ)
        cm = (c < KQ)[None, :]
        v = tl.load(XQ + tok[:, None] * KQ + c[None, :], mask=valid[:, None] & cm, other=0)
        tl.store(AQ + p64[:, None] * KQ + c[None, :], v, mask=pm[:, None] & cm)
    for g0 in range(0, KS, BS):
        g = g0 + tl.arange(0, BS)
        gm = (g < KS)[None, :]
        sv = tl.load(XS + tok[:, None] * KS + g[None, :], mask=valid[:, None] & gm, other=0)
        tl.store(AS + _atom_offset(p64, g, KS // 4), sv, mask=pm[:, None] & gm)
    if HAS_AMAX:
        tl.store(AA + p64, tl.load(XA + tok, mask=valid, other=0.0), mask=pm)


@triton.jit
def _qmoe_sorted_kernel(
    Ad, AS, AA, Wd, WS, WA, WR, Out, Gam, SortedIds, ExpertIds,
    N, K, num_valid, num_experts, s_out, gate_cap, up_cap,
    GATED: tl.constexpr, FMT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SCALE_TMA: tl.constexpr,
    WSPEC: tl.constexpr, N_FIRST: tl.constexpr, USE_PDL: tl.constexpr, APPROX: tl.constexpr = False,
):
    """One 128-row block of expert-sorted activations (TMA) x one N tile of its expert's
    weights (TMA); both scale operands in the atom layout, reshaped into the MMA's scale
    view. SCALE_TMA: AS / WS are 5-D descriptors [1, row blocks, K atoms, 2, 256] (the scales
    go global -> shared -> tensor memory without registers), else pointers. WSPEC: warp-
    specialized K loop. N_FIRST: N tiles vary fastest (one A block shared by its N tiles).
    GATED writes h in sorted order; the down GEMM writes each row back to its assignment."""
    _pdl_wait(USE_PDL)
    BM: tl.constexpr = 128
    PK: tl.constexpr = 2 if FMT == 0 else 1
    G: tl.constexpr = 16 if FMT == 0 else 32
    KA: tl.constexpr = BK // G // 4  # scale atoms per K step
    RB: tl.constexpr = BN // 128  # weight atom rows per tile
    if N_FIRST:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(ExpertIds + pid_m)
    if e >= num_experts:
        return
    NW = 2 * N if GATED else N
    C4 = K // G // 4
    a_row0 = pid_m * BM
    w_row0 = e * NW + pid_n * BN
    w_atom0 = e * (NW // 128) + pid_n * RB
    if not SCALE_TMA:
        inner = tl.arange(0, KA * 512)
        a_s = AS + pid_m.to(tl.int64) * C4 * 512 + inner
        w_s = WS + (w_atom0.to(tl.int64) + tl.arange(0, RB))[:, None] * C4 * 512 + inner[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, K, BK, warp_specialize=WSPEC):
        a = Ad.load([a_row0, k0 // PK])
        b = Wd.load([w_row0, k0 // PK])
        if SCALE_TMA:
            sa = AS.load([0, pid_m, k0 // G // 4, 0, 0])
            sb = WS.load([0, w_atom0, k0 // G // 4, 0, 0])
        else:
            kk = (k0 // G // 4) * 512
            sa = tl.load(a_s + kk)
            sb = tl.load(w_s + kk)
            if FMT == 0:
                sa = sa.to(tl.float8e4nv, bitcast=True)
                sb = sb.to(tl.float8e4nv, bitcast=True)
        sa = sa.reshape(1, KA, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BM, BK // G)
        sb = sb.reshape(RB, KA, 32, 4, 4).trans(0, 3, 2, 1, 4).reshape(BN, BK // G)
        if FMT == 0:
            acc = tl.dot_scaled(a, sa, "e2m1", tl.trans(b), sb, "e2m1", acc)
        else:
            acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc)
    _sorted_epilogue(acc, Out, AA, WA, WR, Gam, SortedIds, a_row0, pid_n, e, N, num_valid, s_out, gate_cap, up_cap,
                     GATED, FMT, BN, APPROX)


@triton.jit
def _sorted_epilogue(acc, Out, AA, WA, WR, Gam, SortedIds, a_row0, pid_n, e, N, num_valid, s_out, gate_cap, up_cap,
                     GATED: tl.constexpr, FMT: tl.constexpr, BN: tl.constexpr, APPROX: tl.constexpr = False):
    """Outer scales, rounding and SwiGLU of a sorted 128-row block: GATED writes h at the
    sorted rows, the down GEMM writes each row to its assignment."""
    BM: tl.constexpr = 128
    rows = a_row0 + tl.arange(0, BM)
    ids = tl.load(SortedIds + rows)
    valid = ids < num_valid
    dt = Out.dtype.element_ty
    if FMT == 0:
        acc = acc * ((tl.load(AA + rows) * tl.load(WA + e)) * tl.load(WR))[:, None]
    if GATED:  # interleaved rows: columns 2c, 2c + 1 are gate and up of output c
        gate, up = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = _round_to(gate, dt)
        u = _round_to(up, dt)
        if APPROX:
            sig = _sigmoid_approx(g)
            h = ((gate_cap * _tanh_approx(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_approx(tl.div_rn(u, up_cap)))
        else:
            sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
            h = ((gate_cap * _tanh_f32(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_f32(tl.div_rn(u, up_cap)))
        h = h * tl.load(Gam + ids, mask=valid, other=0.0)[:, None]
        n = pid_n * (BN // 2) + tl.arange(0, BN // 2)
        tl.store(Out + rows[:, None].to(tl.int64) * s_out + n[None, :], h.to(dt), mask=valid[:, None] & (n < N)[None, :])
    else:
        n = pid_n * BN + tl.arange(0, BN)
        tl.store(Out + ids[:, None].to(tl.int64) * s_out + n[None, :], acc.to(dt),
                 mask=valid[:, None] & (n < N)[None, :])


@triton.jit
def _qmoe_codes8_sorted_kernel(
    Ad, AA, Wd, WS, WA, WR, Out, Gam, SortedIds, ExpertIds,
    N, K, num_valid, num_experts, s_out, gate_cap, up_cap,
    GATED: tl.constexpr, FMT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, N_FIRST: tl.constexpr,
    USE_PDL: tl.constexpr, PACK4: tl.constexpr = False, APPROX: tl.constexpr = False,
):
    """``_qmoe_sorted_kernel`` for byte-code experts (Hopper): expert-sorted activation
    values through TMA (instead of a pointer gather), weight codes through TMA, expanded
    to fp16 / bf16 by the e4m3 conversion and one exact multiply by the block scale.
    PACK4: 4-bit codes (``pack_split4``) and activation tiles of 32 columns (Ad's block)."""
    _pdl_wait(USE_PDL)
    BM: tl.constexpr = 128
    G: tl.constexpr = 16 if FMT == 0 else 32
    if N_FIRST:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
    else:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
    e = tl.load(ExpertIds + pid_m)
    if e >= num_experts:
        return
    NW = 2 * N if GATED else N
    a_row0 = pid_m * BM
    w_row0 = e * NW + pid_n * BN
    w_rows = w_row0.to(tl.int64) + tl.arange(0, BN)
    wm = (pid_n * BN + tl.arange(0, BN) < NW)[:, None]
    g = tl.arange(0, BK // G)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        if PACK4:
            for c in tl.static_range(BK // 64):
                kc = k0 + c * 64
                wlo, whi = _split4_weights(Wd, WS, w_row0, w_rows, wm, kc, K, BN)
                acc = tl.dot(Ad.load([a_row0, kc]), tl.trans(wlo), acc)
                acc = tl.dot(Ad.load([a_row0, kc + 32]), tl.trans(whi), acc)
        else:
            x = Ad.load([a_row0, k0])
            w8 = Wd.load([w_row0, k0]).to(tl.float8e4nv, bitcast=True)  # zero past K
            sc = tl.load(WS + w_rows[:, None] * (K // G) + (k0 // G + g)[None, :], mask=wm & (k0 // G + g < K // G)[None, :],
                         other=0)
            if FMT == 0:
                sc = tl.reshape(tl.broadcast_to(sc.to(tl.float8e4nv, bitcast=True).to(tl.float16)[:, :, None],
                                                (BN, BK // 16, 16)), (BN, BK))
                w = w8.to(tl.float16) * sc
            else:
                sc = tl.reshape(tl.broadcast_to(_ue8m0(sc)[:, :, None], (BN, BK // 32, 32)), (BN, BK))
                w = (w8.to(tl.float32) * sc).to(tl.bfloat16)
            acc = tl.dot(x, tl.trans(w), acc)
    _sorted_epilogue(acc, Out, AA, WA, WR, Gam, SortedIds, a_row0, pid_n, e, N, num_valid, s_out, gate_cap, up_cap,
                     GATED, FMT, BN, APPROX)


SORTED_TILES: dict = {}


def _sorted_tiles(fmt: int, gated: bool, k: int) -> dict:
    """Launch config of the sorted prefill GEMM (``_qmoe_sorted_kernel``)."""
    hit = SORTED_TILES.get((fmt, gated))
    if hit:
        return hit
    bk = _bk(k, 256 if fmt == 0 else 128)
    # B200 sweep, 8192 tokens x top-8 over 128 experts (sorted_sweep2): N-first grids
    # everywhere; TMA scales except the NVFP4 down GEMM. NVFP4 gate_up 553 us (pointer
    # scales, M-first: 610), down 218 (244); MXFP8 gate_up 817 (1137), down 363 (465).
    # Warp-specialized K loops were 15-45% slower.
    return dict(bn=128, bk=bk, warps=8 if gated else 4, stages=3, scale_tma=gated or fmt == 1, wspec=False,
                n_first=True)


def _scale_desc(flat: torch.Tensor, rows: int, c4: int, block_rows: int, ka: int, fmt: int):
    """5-D TMA descriptor [1, rows / 128, C / 4, 2, 256] over atom-layout scale bytes."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    v = flat.view(torch.float8_e4m3fn if fmt == 0 else torch.uint8).view(1, rows // 128, c4, 2, 256)
    return TensorDescriptor.from_tensor(v, [1, block_rows, ka, 2, 256])


def sorted_prefill_ok(w13, w2) -> bool:
    """Shapes the sorted prefill path handles: 128-row weight tiles; packed experts need
    whole scale atoms (``scale_atoms``), byte-code experts 16-byte TMA rows."""
    g = 16 if w13.kind == "nvfp4" else 32
    _, r13, k13 = w13.shape
    _, r2, k2 = w2.shape
    if r13 % 256 or r2 % 128:
        return False
    if w13.expanded:
        return w2.expanded and k13 % 64 == 0 and k2 % 64 == 0
    return (k13 % (4 * g) == 0 and k2 % (4 * g) == 0 and w13.atoms is not None and w2.atoms is not None)


def _sorted_gemm(aq, a_s, aa, w, out, gam, sorted_ids, expert_ids, num_valid, gated, gate_cap=0.0, up_cap=0.0,
                 approx=False):
    from triton.tools.tensor_descriptor import TensorDescriptor

    e, rows_w, cols = w.shape
    n = rows_w // 2 if gated else rows_w
    fmt = FMT[w.kind]
    if w.expanded:  # Hopper byte codes: activation values through TMA
        # H200 sweep, 8192 tokens x top-8: 4 stages, 8 warps for gate/up and 4 for down (MoE call
        # 4375 -> 3604 us NVFP4, 4090 -> 3524 us MXFP8 against the gathered kernel)
        p4 = w.pack4
        bn, bk, nw, ns = SORTED_TILES.get(("pack4" if p4 else "codes8", fmt, gated),
                                          (128, 64, 8 if gated else 4, 4 if gated and fmt == 0 or not gated else 3))
        ad = TensorDescriptor.from_tensor(aq, [128, 32 if p4 else bk])
        dummy = aa if aa is not None else out
        wa, wr = (w.amax, w.rcp) if w.kind == "nvfp4" else (dummy, dummy)
        nblk, ntile = expert_ids.numel(), triton.cdiv(rows_w, bn)
        return _qmoe_codes8_sorted_kernel[(ntile, nblk)](
            ad, dummy, _weight_desc(w, bn, 32 if p4 else bk), w.scale.view(torch.uint8), wa, wr, out, gam, sorted_ids,
            expert_ids, n, cols, num_valid, e, out.stride(0), float(gate_cap), float(up_cap), GATED=gated, FMT=fmt,
            BN=bn, BK=bk, N_FIRST=True, PACK4=p4, APPROX=approx, num_warps=nw, num_stages=ns, enable_fp_fusion=False,
            **pdl(out))
    cfg = _sorted_tiles(fmt, gated, cols)
    bn, bk = cfg["bn"], cfg["bk"]
    pk = 2 if fmt == 0 else 1
    g = 16 if fmt == 0 else 32
    ad = TensorDescriptor.from_tensor(aq, [128, bk // pk])
    dummy = aa if aa is not None else out
    wa, wr = (w.amax, w.rcp) if w.kind == "nvfp4" else (dummy, dummy)
    a_sc, w_sc = a_s, w.atoms
    if cfg["scale_tma"]:
        c4, ka = cols // g // 4, bk // g // 4
        a_sc = _scale_desc(a_s, aq.shape[0], c4, 1, ka, fmt)
        key = ("scales", w.atoms.data_ptr(), bn, bk)
        w_sc = _DESC.get(key)
        if w_sc is None:
            w_sc = _DESC[key] = _scale_desc(w.atoms, e * rows_w, c4, bn // 128, ka, fmt)
    nblk, ntile = expert_ids.numel(), triton.cdiv(rows_w, bn)
    return _qmoe_sorted_kernel[(ntile, nblk) if cfg["n_first"] else (nblk, ntile)](
        ad, a_sc, dummy, _weight_desc(w, bn, bk // pk), w_sc, wa, wr, out, gam, sorted_ids, expert_ids,
        n, cols, num_valid, e, out.stride(0), float(gate_cap), float(up_cap),
        GATED=gated, FMT=fmt, BN=bn, BK=bk, SCALE_TMA=cfg["scale_tma"], WSPEC=cfg["wspec"], N_FIRST=cfg["n_first"],
        APPROX=approx, num_warps=cfg["warps"], num_stages=cfg["stages"], enable_fp_fusion=False, **pdl(out))


def _sorted_moe(x, ids, gam, top_k, w13, w2, gate_cap, up_cap, approx=False):
    """Prefill MoE over expert-sorted rows: TMA for both GEMM operands, atom-layout scales."""
    t, hid_in = x.shape
    tk = t * top_k
    num_e = w13.shape[0]
    _, hid, inter = w2.shape
    sorted_ids, expert_ids = moe_align(ids, 128, num_e)
    cap = sorted_ids.numel()
    fmt = w13.kind
    nv = fmt == "nvfp4"
    values = w13.expanded  # byte-code experts (Hopper) take 16-bit activation values
    xq, xs, xa = quantize_rows(x, fmt, values)
    vdt = xq.dtype
    if values:
        xq = xq.view(torch.uint8)  # rows permuted as bytes; no scale operand
    kq, ks = xq.shape[1], 0 if values else xs.shape[1]
    aq = torch.empty(cap, kq, dtype=torch.uint8, device=x.device)
    a_s = torch.empty(max(cap * ks, 1), dtype=torch.uint8, device=x.device)
    aa = torch.empty(cap, dtype=torch.float32, device=x.device) if nv else None
    br = 32
    _permute_rows_kernel[(triton.cdiv(cap, br),)](
        xq, xs if xs is not None else xq, xa if nv else xq, sorted_ids, expert_ids, aq, a_s, aa if nv else aq, tk,
        num_e, cap, KQ=kq, KS=ks, TOP_K=top_k, HAS_AMAX=nv, BR=br, BQ=256, BS=64, num_warps=4, **pdl(xq))
    if values:
        aq = aq.view(vdt)
    h = torch.empty(cap, inter, dtype=x.dtype, device=x.device)
    _sorted_gemm(aq, a_s, aa, w13, h, gam.reshape(-1), sorted_ids, expert_ids, tk, True, gate_cap, up_cap, approx)
    hq, hs, ha = quantize_rows(h, w2.kind, values, sorted_ids=sorted_ids, num_valid=tk)
    down = torch.empty(tk, hid, dtype=x.dtype, device=x.device)
    _sorted_gemm(hq, hs, ha, w2, down, gam, sorted_ids, expert_ids, tk, False)
    return down.view(t, top_k, hid)


# ======================================================================= Hopper
@triton.jit
def _qmoe_codes8_kernel(
    AV, AA, Wd, WS, WA, WR, Out, Gam, SortedIds, ExpertIds, Part, Cnt,
    N, K, num_valid, num_experts, s_out, gate_cap, up_cap,
    TOP_K: tl.constexpr, GATED: tl.constexpr, FMT: tl.constexpr, SWAP: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, USE_PDL: tl.constexpr,
    PACK4: tl.constexpr = False, APPROX: tl.constexpr = False,
):
    """AV: activation values ([R, K], fp16 NVFP4 / bf16 MXFP8); Wd: TMA descriptor of the
    e4m3 weight codes [E * rows, K] (PACK4: the 4-bit codes of ``pack_split4`` [E * rows,
    K / 2]); WS: block scales (e4m3 per 16 / e8m0 per 32)."""
    _pdl_wait(USE_PDL)
    e, ids, valid, rows = _qmoe_rows(SortedIds, ExpertIds, num_valid, num_experts, TOP_K, GATED, BM)
    if e >= num_experts:
        return
    G: tl.constexpr = 16 if FMT == 0 else 32
    pid_n = tl.program_id(1)
    NW = 2 * N if GATED else N
    w_row0 = e * NW + pid_n * BN
    w_rows = w_row0.to(tl.int64) + tl.arange(0, BN)
    wm = (pid_n * BN + tl.arange(0, BN) < NW)[:, None]  # see _qmoe_sm100_kernel
    shape: tl.constexpr = (BN, BM) if SWAP else (BM, BN)
    acc = tl.zeros(shape, dtype=tl.float32)
    kk = tl.arange(0, BK)
    g = tl.arange(0, BK // G)
    pid_s = tl.program_id(2)
    ks_len = tl.cdiv(tl.cdiv(K, SPLIT), BK) * BK
    for k0 in range(pid_s * ks_len, tl.minimum(K, (pid_s + 1) * ks_len), BK):
        if PACK4:  # 4-bit codes (pack_split4): BK / 64 chunks, two K = 32 halves each
            h32 = tl.arange(0, 32)
            for c in tl.static_range(BK // 64):
                kc = k0 + c * 64
                wlo, whi = _split4_weights(Wd, WS, w_row0, w_rows, wm, kc, K, BN)
                xa = tl.load(AV + rows[:, None] * K + (kc + h32)[None, :], mask=valid[:, None] & (kc + h32 < K)[None, :],
                             other=0.0)
                xb = tl.load(AV + rows[:, None] * K + (kc + 32 + h32)[None, :],
                             mask=valid[:, None] & (kc + 32 + h32 < K)[None, :], other=0.0)
                if SWAP:
                    acc = tl.dot(wlo, tl.trans(xa), acc)
                    acc = tl.dot(whi, tl.trans(xb), acc)
                else:
                    acc = tl.dot(xa, tl.trans(wlo), acc)
                    acc = tl.dot(xb, tl.trans(whi), acc)
        else:
            x = tl.load(AV + rows[:, None] * K + (k0 + kk)[None, :], mask=valid[:, None] & (k0 + kk < K)[None, :],
                        other=0.0)
            w8 = Wd.load([w_row0, k0]).to(tl.float8e4nv, bitcast=True)  # zero past K
            sm = (k0 // G + g < K // G)[None, :]
            sc = tl.load(WS + w_rows[:, None] * (K // G) + (k0 // G + g)[None, :], mask=wm & sm, other=0)
            if FMT == 0:
                sc = tl.reshape(tl.broadcast_to(sc.to(tl.float8e4nv, bitcast=True).to(tl.float16)[:, :, None],
                                                (BN, BK // 16, 16)), (BN, BK))
                w = w8.to(tl.float16) * sc
            else:
                sc = tl.reshape(tl.broadcast_to(_ue8m0(sc)[:, :, None], (BN, BK // 32, 32)), (BN, BK))
                w = (w8.to(tl.float32) * sc).to(tl.bfloat16)
            if SWAP:
                acc = tl.dot(w, tl.trans(x), acc)
            else:
                acc = tl.dot(x, tl.trans(w), acc)
    if SPLIT > 1:
        acc, last = _splitk_fixup(acc, Part, Cnt, tl.program_id(0) * tl.num_programs(1) + pid_n, pid_s, SPLIT)
        if last == 0:  # another split finishes this tile
            return
    if SWAP:
        acc = tl.trans(acc)
    _qmoe_epilogue(acc, Out, AA, WA, WR, Gam, ids, rows, valid, e, pid_n, N, s_out, gate_cap, up_cap,
                   FMT, GATED, BM, BN, APPROX)


# ====================================================================== launch
# (arch, swap, fmt, gated) -> (BN, BK, num_warps, num_stages); overridable for tuning
QMOE_TILES: dict = {}


def qmoe_block_m(swap: bool, tokens_times_k: int = 0, num_experts: int = 0, hopper: bool = False) -> int:
    """Rows per ``moe_align`` block (both GEMMs of a call use the same alignment). Swapped
    tiles stay at 16 tokens: a sweep over decode batches (uniform top-8 routing, B200)
    found wider token tiles slower at every batch (T = 64: 40 vs 54 us for the down
    GEMM), the extra MMA columns and activation loads cost more than the weight passes
    they save. Hopper's byte-code experts take 32 once an expert averages more than 8
    rows (see ``use_swap``)."""
    hit = QMOE_TILES.get(("block_m", swap))
    if hit:
        return hit
    if swap and hopper and tokens_times_k > 8 * num_experts:
        return 32
    return 16 if swap else 128


def _bk(k: int, widest: int) -> int:
    """The widest K tile <= widest that divides k (the kernels mask a ragged tail too)."""
    for bk in (256, 128, 64):
        if bk <= widest and k % bk == 0:
            return bk
    return 64


def qmoe_tiles(native: bool, swap: bool, fmt: int, gated: bool, k: int) -> tuple[int, int, int, int]:
    """(BN, BK, num_warps, num_stages)."""
    hit = QMOE_TILES.get((native, swap, fmt, gated))
    if hit:
        return hit
    if native:
        if swap:  # B200 sweep with atom-layout weight scales: 4 warps, 3-4 stages
            return (128, _bk(k, 256 if fmt == 0 else 128), 4, 3)
        return (128, _bk(k, 256 if fmt == 0 else 128), 8, 3 if fmt == 0 else 2)
    if swap:  # H200 sweep (codes8, uniform top-8): 64 x 128 tiles, 3 stages, at every decode batch
        return (64, _bk(k, 128), 4, 3)
    return (128, _bk(k, 64), 8, 3)


_DESC: dict = {}
# split K while a GEMM has this few routed rows: one token (B200, NVFP4: a whole MoE call
# 27.3 -> 24.8 us at 2 splits; no gain from two tokens on); the split sums run in a fixed
# order, so results stay deterministic
SPLITK_MAX_TOKENS_X_K = 8
SPLITK = 2
SPLITK_COUNTERS = 65536  # split-K tile counters (``_split_counters``), for this module's and ``split3``'s GEMMs


def _split_counters(device) -> torch.Tensor | None:
    """Zeroed tile counters for split-K (``lane_scratch``; None: capturing before their first eager use, so no
    split); each split-K GEMM's last programs reset what they used."""
    return lane_scratch("split_k", device, (SPLITK_COUNTERS,), torch.int32)


def _weight_desc(w, bn: int, bk: int):
    """TMA descriptor of an expert stack's bytes as [E * rows, row bytes] (cached: weights
    are static)."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    key = (w.data.data_ptr(), tuple(w.data.shape), bn, bk)
    d = _DESC.get(key)
    if d is None:
        e, rows, cols = w.data.shape
        d = _DESC[key] = TensorDescriptor.from_tensor(w.data.view(torch.uint8).view(e * rows, cols), [bn, bk])
    return d


def _launch_gemm(act, w, out, gam, sorted_ids, expert_ids, num_valid, top_k, gated, swap, bm,
                 gate_cap=0.0, up_cap=0.0, approx=False):
    """act: (codes, scales, amax) for packed weights, (values, None, amax) for codes8."""
    aq, a_s, aa = act
    e, rows_w, cols = w.shape
    n = rows_w // 2 if gated else rows_w
    fmt = FMT[w.kind]
    bn, bk, nw, ns = qmoe_tiles(not w.expanded, swap, fmt, gated, cols)
    if w.pack4 and bk % 64:
        bk = 64
    dummy = aa if aa is not None else out
    wa, wr = (w.amax, w.rcp) if w.kind == "nvfp4" else (dummy, dummy)
    tiles = expert_ids.numel() * triton.cdiv(rows_w, bn)
    split = SPLITK if swap and num_valid <= SPLITK_MAX_TOKENS_X_K and cols >= SPLITK * bk else 1
    cnt = _split_counters(out.device) if split > 1 else None
    if cnt is None or tiles > cnt.numel():
        split = 1
    part = torch.empty(tiles * split * bm * bn if split > 1 else 1, dtype=torch.float32, device=out.device)
    cnt = cnt if split > 1 else part
    grid = (expert_ids.numel(), triton.cdiv(rows_w, bn), split)
    common = dict(TOP_K=top_k, GATED=gated, FMT=fmt, SWAP=swap, BM=bm, BN=bn, BK=bk, SPLIT=split, APPROX=approx,
                  num_warps=nw, num_stages=ns, enable_fp_fusion=False, **pdl(out))
    if w.expanded:
        _qmoe_codes8_kernel[grid](aq, dummy, _weight_desc(w, bn, 32 if w.pack4 else bk), w.scale.view(torch.uint8), wa,
                                  wr, out, gam, sorted_ids, expert_ids, part, cnt, n, cols, num_valid, e, out.stride(0),
                                  float(gate_cap), float(up_cap), PACK4=w.pack4, **common)
    else:
        desc = _weight_desc(w, bn, bk // 2 if fmt == 0 else bk)
        g = 16 if fmt == 0 else 32
        watoms = (swap and w.atoms is not None and bn == 128 and cols % bk == 0 and bk % (4 * g) == 0
                  and rows_w % 128 == 0)
        _qmoe_sm100_kernel[grid](aq, a_s, dummy, desc, w.atoms if watoms else w.scale.view(torch.uint8), wa, wr, out,
                                 gam, sorted_ids, expert_ids, part, cnt, n, cols, num_valid, e, out.stride(0),
                                 float(gate_cap), float(up_cap), WATOMS=watoms, **common)


@triton.jit
def _split4_to_f16(q):
    """Bytes of the split 4-bit layout (``pack_split4``: low nibble = code j, high = code
    j + 32 of a 64-code chunk) -> (low, high) E2M1 values as fp16, exact. A code s.e1e0.m
    placed at fp16 bits 15 and 11:9 reads as its value times 2^-14 (the E = 0 codes as
    subnormals); one exact multiply by 2^14 restores it. Per 4 bytes: 2 byte permutes, then
    per half2 two shifts, an and, a lop3 and a multiply (~3.3 instructions per weight; the
    e4m3 byte codes take 1, at twice the bytes)."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 z, r01, r23, t, u, s, mm, sm, k14, s01, s23;
        mov.b32 z, 0;
        mov.b32 mm, 0x0E000E00;
        mov.b32 sm, 0x80008000;
        mov.b32 k14, 0x74007400;
        mov.b32 s01, 0x4140;
        mov.b32 s23, 0x4342;
        prmt.b32 r01, $4, z, s01;
        prmt.b32 r23, $4, z, s23;
        shl.b32 t, r01, 9; shl.b32 u, r01, 12; and.b32 s, u, sm; lop3.b32 t, t, mm, s, 0xEA;
        mul.rn.f16x2 $0, t, k14;
        shl.b32 t, r23, 9; shl.b32 u, r23, 12; and.b32 s, u, sm; lop3.b32 t, t, mm, s, 0xEA;
        mul.rn.f16x2 $1, t, k14;
        shl.b32 t, r01, 5; shl.b32 u, r01, 8; and.b32 s, u, sm; lop3.b32 t, t, mm, s, 0xEA;
        mul.rn.f16x2 $2, t, k14;
        shl.b32 t, r23, 5; shl.b32 u, r23, 8; and.b32 s, u, sm; lop3.b32 t, t, mm, s, 0xEA;
        mul.rn.f16x2 $3, t, k14;
        }""",
        constraints="=r,=r,=r,=r,r",
        args=[q],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _split4_weights(Wd, WS, w_row0, w_rows, wm, kc, K, BN: tl.constexpr):
    """One 64-code chunk at K offset kc of BN weight rows: (codes kc..kc+31, kc+32..kc+63) as
    fp16 values times their block scales (exact: E2M1 x e4m3), each [BN, 32]."""
    lo, hi = _split4_to_f16(Wd.load([w_row0, kc // 2]))
    g = tl.arange(0, 2)
    sm = wm & ((kc // 16 + g) < K // 16)[None, :]
    sa = tl.load(WS + w_rows[:, None] * (K // 16) + (kc // 16 + g)[None, :], mask=sm, other=0)
    sb = tl.load(WS + w_rows[:, None] * (K // 16) + (kc // 16 + 2 + g)[None, :], mask=sm, other=0)
    sa = tl.reshape(tl.broadcast_to(sa.to(tl.float8e4nv, bitcast=True).to(tl.float16)[:, :, None], (BN, 2, 16)),
                    (BN, 32))
    sb = tl.reshape(tl.broadcast_to(sb.to(tl.float8e4nv, bitcast=True).to(tl.float16)[:, :, None], (BN, 2, 16)),
                    (BN, 32))
    return lo * sa, hi * sb


def hopper_pack4(w) -> bool:
    """NVFP4 experts on Hopper keep 4 bits per code (``pack_split4``) with
    ``SIMPLELOOP_HOPPER_PACK4=1``; by default one e4m3 byte per code (``expand_experts``).
    H200, Inkling 2 Mini, decode step at batch 32 / 64 / 128 / 256: 12.3 / 16.4 / 24.4 / 45.2
    -> 13.5 / 17.8 / 27.4 / 42.6 ms, the 8 x 1024 prefill's expert GEMMs 139 -> 162 ms: the
    decoding's ALU work outweighs the halved weight bytes except at batch 256. It saves
    about 10 GiB of expert memory."""
    import os

    return (w.kind == "nvfp4" and (2 * w.data.shape[2]) % 64 == 0
            and os.environ.get("SIMPLELOOP_HOPPER_PACK4", "0") == "1")


def expand_experts(w):
    """Packed NVFP4 ``ExpertWeights`` data -> one e4m3 byte per code (``codes8``; exact:
    E2M1 values are e4m3 values), for GPUs without block-scaled tensor cores. MXFP8 data
    is e4m3 already."""
    if w.kind != "nvfp4":
        return w.data
    from simpleloop.layers.block_quant import E2M1_VALUES

    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), device=w.data.device).to(torch.float8_e4m3fn)
    b = w.data.long()
    return torch.stack((lut[b & 15], lut[b >> 4]), dim=-1).flatten(-2).contiguous()


def use_swap(tokens_times_k: int, num_experts: int, hopper: bool = False) -> bool:
    """Swap A/B while the routed rows per expert are few (decode, small prefills): up to 8
    per expert on average, on Hopper's byte-code experts up to 32. There the sorted GEMM
    pads every expert's rows to 128 on fp16 MMAs, compute the decode batches do not have:
    H200, Inkling 2 Mini (128 experts, top-8, uniform routing), one MoE call at 192 / 256 /
    384 / 512 tokens 637 / 643 / 679 / 730 us sorted, 368 / 404 / 503 / 615 swapped with
    32-token blocks (16-token blocks: 402 / 465 / 610 / 789; equal at 128 tokens)."""
    return tokens_times_k <= (32 if hopper else 8) * num_experts


def _nib4_moe(x, router_w, router_b, top_k, route_scale, w13, w2, gate_cap, up_cap, router_w3, approx=False,
              active=None):
    """MoE on Hopper's 4-bit GEMMs (``kernels/hopper_moe.py``): the routing, quantization and
    epilogue arithmetic of the byte-code path, weights read at 4 bits per code, both GEMMs'
    activations as rows in ``moe_align``'s sorted order. The gate / up GEMM writes h in that order
    (row = block * bm + slot), where the second quantization reads it."""
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.kernels.split3 import router_logits

    t = x.shape[0]
    tk = t * top_k
    num_e = w13.shape[0]
    _, hid, inter = w2.shape
    bm = HM.block_rows(tk, num_e)
    if t <= FUSED_ROUTE_MAX_TOKENS or not HM.rows_ok(x) or top_k > 8:
        if t <= FUSED_ROUTE_MAX_TOKENS:  # few kernels: routing and quantization in one, then the rows placed
            ids, gam, sorted_ids, expert_ids, (aq, _, aa) = route_quantize_align(
                x, router_w, router_b, top_k, route_scale, bm, num_e, "nvfp4", True, router_w3, active)
        else:
            ids, gam = router_topk(router_logits(x, router_w, router_w3), router_b, top_k, route_scale, active)
            sorted_ids, expert_ids = moe_align(ids, bm, num_e)
            aq, _, aa = quantize_rows(x, "nvfp4", True)
        act = gather_rows(aq, sorted_ids, expert_ids, tk, top_k, bm, num_e)
    else:  # each token row quantized once, written at its top_k positions
        ids, gam = router_topk(router_logits(x, router_w, router_w3), router_b, top_k, route_scale, active)
        sorted_ids, expert_ids = moe_align(ids, bm, num_e)
        act, aa = HM.quantize_sorted(x, sorted_ids, expert_ids, tk, bm, num_e, copies=top_k)
    gamf = gam.reshape(-1)
    h = torch.empty(sorted_ids.numel(), inter, dtype=x.dtype, device=x.device)
    HM.gemm(act, aa, w13.nib4, w13.shape[1], w13.amax, w13.rcp, h, gamf, sorted_ids, expert_ids, tk, top_k, True, bm,
            gate_cap, up_cap, out_sorted=True, approx=approx)
    hq, ha = HM.quantize_sorted(h, sorted_ids, expert_ids, tk, bm, num_e)
    down = torch.empty(tk, hid, dtype=x.dtype, device=x.device)
    HM.gemm(hq, ha, w2.nib4, w2.shape[1], w2.amax, w2.rcp, down, gamf, sorted_ids, expert_ids, tk, 1, False, bm,
            amax_sorted=True)
    return down.view(t, top_k, hid)


def _codes8_split(tk: int, num_e: int, w, gated: bool, device) -> int:
    """The stage at which the Triton byte-code GEMM (``_launch_gemm``) would split this call's K in two
    (``hopper_moe.gemm8``'s split_stage), 0 where it would not."""
    if tk > SPLITK_MAX_TOKENS_X_K or not use_swap(tk, num_e, True):
        return 0
    _, rows_w, cols = w.shape
    bn, bk, _, _ = qmoe_tiles(False, True, FMT[w.kind], gated, cols)
    if cols < SPLITK * bk:
        return 0
    cnt = _split_counters(device)
    if cnt is None or tk * triton.cdiv(rows_w, bn) > cnt.numel():  # (tk >= blocks: one row each at most)
        return 0
    ks = triton.cdiv(triton.cdiv(cols, SPLITK), bk) * bk
    assert SPLITK == 2 and ks % 64 == 0 and ks < cols
    return ks // 64


def _c8_moe(x, router_w, router_b, top_k, route_scale, w13, w2, gate_cap, up_cap, router_w3, approx=False,
            active=None):
    """MXFP8 MoE on Hopper's CUDA byte-code GEMMs (``hopper_moe.gemm8``): the routing, quantization and
    activation values of the Triton byte-code path, both GEMMs' activations as rows in ``moe_align``'s
    sorted order, outputs by id; the GEMMs' accumulators are the Triton GEMM's, so the outputs are too
(NaN codes aside)."""
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.kernels.split3 import router_logits

    t = x.shape[0]
    tk = t * top_k
    num_e = w13.shape[0]
    _, hid, inter = w2.shape
    bm = HM.block_rows(tk, num_e)
    if t <= FUSED_ROUTE_MAX_TOKENS and x.is_contiguous():
        ids, gam, sorted_ids, expert_ids, (xq, _, _) = route_quantize_align(
            x, router_w, router_b, top_k, route_scale, bm, num_e, "mxfp8", True, router_w3, active)
    else:
        ids, gam = router_topk(router_logits(x, router_w, router_w3), router_b, top_k, route_scale, active)
        sorted_ids, expert_ids = moe_align(ids, bm, num_e)
        xq = quantize_rows(x, "mxfp8", True)[0]
    one = t == 1  # every block's routed row is the token's, at slot 0: the kernel reads x's one row (no gather)
    if one:
        act = xq.view(torch.bfloat16)
    else:
        act = gather_rows(xq.view(torch.float16), sorted_ids, expert_ids, tk, top_k, bm, num_e).view(torch.bfloat16)
    gamf = gam.reshape(-1)
    # small calls: h written in sorted order and quantized there, one launch fewer (padding rows are quantized too,
    # from whatever they hold; their columns are never stored)
    srt = t <= C8_SORTED_H_MAX_TOKENS
    h = torch.empty(sorted_ids.numel() if srt else tk, inter, dtype=x.dtype, device=x.device)
    HM.gemm8(act, w13.c8, w13.shape[1], h, gamf, sorted_ids, expert_ids, tk, top_k, True, bm, gate_cap, up_cap,
             out_sorted=srt, split_stage=_codes8_split(tk, num_e, w13, True, x.device), approx=approx, act_one=one)
    hq = quantize_rows(h, "mxfp8", True)[0]
    if not srt:
        hq = gather_rows(hq.view(torch.float16), sorted_ids, expert_ids, tk, 1, bm, num_e).view(torch.bfloat16)
    down = torch.empty(tk, hid, dtype=x.dtype, device=x.device)
    HM.gemm8(hq, w2.c8, w2.shape[1], down, gamf, sorted_ids, expert_ids, tk, 1, False, bm,
             split_stage=_codes8_split(tk, num_e, w2, False, x.device))
    return down.view(t, top_k, hid)


# MXFP8 experts with the packed copy (``ExpertWeights.c8``) take the CUDA byte-code GEMMs (False: the Triton ones,
# where the byte codes are kept too; benchmarks)
C8_GEMM = True
# calls of up to this many tokens write h in sorted order (_c8_moe: no second gather)
C8_SORTED_H_MAX_TOKENS = 8


def quantized_moe(
    x: torch.Tensor, router_w: torch.Tensor, router_b: torch.Tensor | None, top_k: int, route_scale: float,
    w13, w2, gate_cap: float, up_cap: float, router_w3: torch.Tensor | None = None, approx: bool = False,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Checkpoint-precision MoE without the top-k sum: [T, top_k, H] in x.dtype (each
    expert's output, routing weight applied before the down GEMM). approx: the SwiGLU on the
    GPU's approximate instructions (``ServerArgs.swiglu_math``).
    w13 [E, 2I, H] (gate and up rows interleaved), w2 [E, H, I]: ``ExpertWeights`` of one
    format, packed (Blackwell) or expanded (``expand_experts``; Hopper), on Hopper with NVFP4 also
    or only as ``hopper_moe.pack_nib4``'s 4-bit stream (``.nib4``). router_w3: optional
    ``split3(router_w)`` (fp32 router logits on bf16 tensor cores, ``kernels/split3.py``).
    ``active`` (``ForwardBatch.active_rows``, or None: every row): the rows whose output is used. The others are
    routed from zero logits (``inkling_triton.router_topk``), so they take valid experts whatever x holds there (a
    masked forward may leave it unwritten); their outputs are computed, and not used. A used row's output is the one
    without the mask, bit for bit (its expert GEMM rows do not depend on the other rows)."""
    from simpleloop.kernels.split3 import router_logits

    assert w13.kind == w2.kind and w13.kind in FMT and gate_cap > 0 and up_cap > 0
    t = x.shape[0]
    tk = t * top_k
    num_e = w13.shape[0]
    _, hid, inter = w2.shape
    hopper = w13.expanded  # byte-code (or split 4-bit) experts on fp16 MMAs
    if hopper and (w13.data is None or w2.data is None):  # only as the 4-bit stream: both stacks must be
        assert ((getattr(w13, "nib4", None) is not None and getattr(w2, "nib4", None) is not None)
                or (getattr(w13, "c8", None) is not None and getattr(w2, "c8", None) is not None))
        if x.dtype not in (torch.bfloat16, torch.float32):
            what, knob = (("CUDA byte-code", "SIMPLELOOP_HOPPER_C8") if getattr(w13, "c8", None) is not None
                          else ("4-bit", "SIMPLELOOP_HOPPER_NIB4"))
            raise ValueError(f"Hopper {what} expert GEMMs: model dtype {x.dtype} unsupported (bfloat16 / float32); "
                             f"{knob}=0 keeps the Triton byte-code GEMMs")
    if (hopper and getattr(w13, "c8", None) is not None and getattr(w2, "c8", None) is not None
            and x.dtype in (torch.bfloat16, torch.float32) and (C8_GEMM or w13.data is None or w2.data is None)):
        return _c8_moe(x, router_w, router_b, top_k, route_scale, w13, w2, gate_cap, up_cap, router_w3, approx,
                       active)
    if (hopper and getattr(w13, "nib4", None) is not None and getattr(w2, "nib4", None) is not None
            and x.dtype in (torch.bfloat16, torch.float32)):
        from simpleloop.kernels import hopper_moe

        if w13.data is None or w2.data is None or (hopper_moe.takes(tk, num_e) and x.is_contiguous()):
            return _nib4_moe(x.contiguous(), router_w, router_b, top_k, route_scale, w13, w2, gate_cap, up_cap,
                             router_w3, approx, active)
    swap = use_swap(tk, num_e, hopper)
    bm = qmoe_block_m(swap, tk, num_e, hopper)
    values = w13.expanded
    if not swap and sorted_prefill_ok(w13, w2) and x.is_contiguous():
        ids, gam = router_topk(router_logits(x, router_w, router_w3), router_b, top_k, route_scale, active)
        return _sorted_moe(x, ids, gam, top_k, w13, w2, gate_cap, up_cap, approx)
    if t <= FUSED_ROUTE_MAX_TOKENS and x.is_contiguous():
        ids, gam, sorted_ids, expert_ids, xq = route_quantize_align(
            x, router_w, router_b, top_k, route_scale, bm, num_e, w13.kind, values, router_w3, active)
    else:
        ids, gam = router_topk(router_logits(x, router_w, router_w3), router_b, top_k, route_scale, active)
        sorted_ids, expert_ids = moe_align(ids, bm, num_e)
        xq = quantize_rows(x, w13.kind, values)
    h = torch.empty(tk, inter, dtype=x.dtype, device=x.device)
    _launch_gemm(xq, w13, h, gam.reshape(-1), sorted_ids, expert_ids, tk, top_k, True, swap, bm, gate_cap, up_cap,
                 approx)
    down = torch.empty(tk, hid, dtype=x.dtype, device=x.device)
    _launch_gemm(quantize_rows(h, w2.kind, values), w2, down, gam, sorted_ids, expert_ids, tk, 1, False, swap, bm)
    return down.view(t, top_k, hid)


def align_block_rows(tk: int, w13, w2) -> int:
    """The block size ``quantized_moe`` gives ``moe_align`` for tk routed rows on these experts (a bf16 / fp32
    contiguous activation), for the start-up's warm-up of its kernels (``inkling_triton.warm_up_align``)."""
    from simpleloop.kernels import hopper_moe as HM

    num_e = w13.shape[0]
    hopper = w13.expanded
    if (hopper and getattr(w13, "c8", None) is not None and getattr(w2, "c8", None) is not None
            and (C8_GEMM or w13.data is None or w2.data is None)):
        return HM.block_rows(tk, num_e)
    if (hopper and getattr(w13, "nib4", None) is not None and getattr(w2, "nib4", None) is not None
            and (w13.data is None or w2.data is None or HM.takes(tk, num_e))):
        return HM.block_rows(tk, num_e)
    swap = use_swap(tk, num_e, hopper)
    if not swap and sorted_prefill_ok(w13, w2):
        return 128  # (_sorted_moe)
    return qmoe_block_m(swap, tk, num_e, hopper)
