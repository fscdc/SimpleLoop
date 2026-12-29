"""Fused Triton kernels for the CUDA path of Inkling 2 (``models/inkling2.py``).

The reference path spends ~250 small kernels on each layer visit (48 visits per token),
so decode was launch-bound and prefill was bound by fp32 intermediates. These kernels
cover one visit in ~20 launches; each reproduces the reference's intermediate
roundings (bf16 GEMM outputs, the bf16 bias table, conv outputs rounded before the
residual), so fused and reference paths differ only by float reassociation.

* ``attn_res``: the depth softmax over [blocks..., partial], optionally followed by
  the weighted RMSNorm of its consumer and/or the unweighted norm a message gate reads
* ``gate_combine``: (1 - tanh f) h + tanh(g) m of a message gate, then its RMSNorm
* ``attn_prologue``: q / rel scale-clip (log-scaled in full layers), the k/v short
  convolutions (static or dynamic taps) with their state writes, k L2-clip, v norm and
  the paged KV writes, one launch per visit
* ``rel_attn_decode``: one query per request; the query heads of a KV head share each
  K/V load, the relative bias is computed in-kernel (rel_states @ rel_proj columns),
  the KV range is split across programs, sink and output gate are in the epilogue
* ``conv_residual``: the hidden-size short conv (+ state write) fused with the
  residual add (and, in decode, with the top-k sum of the expert outputs)
* ``router_topk`` / ``moe_align`` / ``moe_gemm_act``: sigmoid top-k routing in one
  kernel, expert alignment without a sort (histogram + atomics: the order inside an
  expert block does not change any row's result), gate/up GEMM with the softcapped
  SwiGLU in its epilogue

Conv windows read history from the state slots except for tokens of the same forward
(prefill chunks, verify drafts), which come straight from the input rows; that is
what lets each conv write its own state in the same launch.
"""

from __future__ import annotations

import functools
import math
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from simpleloop.kernels.triton_ops import _pdl_wait, _prefetch_l2, _round_to, cdiv, next_power_of_2, pdl
from simpleloop.kernels import lane_scratch
from simpleloop.kernels import triton_ops as T_OPS
from simpleloop.utils.device import cuda_major

try:
    from triton.language.extra import libdevice

    @triton.jit
    def _tanh_f32(x):
        return libdevice.tanh(x)

except ImportError:  # pragma: no cover - older Triton

    @triton.jit
    def _tanh_f32(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0


def _p2(n: int) -> int:
    return next_power_of_2(max(int(n), 1))


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


# ===================================================================== AttnRes
# A row kernel takes the mask of used rows only for a launch of at least this many waves of programs (x SMs): a smaller
# launch takes about one program's time whatever the other rows do, and the mask's test only lengthens every program's
# start (B200, TML depth graphs, every row running: later loops +2% at 16 rows with the test in every launch)
ACTIVE_MIN_WAVES = 2


def active_rows(active: torch.Tensor | None, programs: int | None = None) -> torch.Tensor | None:
    """The ``Active`` argument of the decode-size kernels here and in ``split3`` / ``trtllm_moe``:
    ``ForwardBatch.active_rows`` (bool [T] on the device: the rows whose output the forward uses; None:
    every row) as uint8. Their programs for the other rows return at once (a tile's when none of its
    rows is used) and leave those rows' outputs unwritten; a used row's values are computed as
    without the mask. ``programs``: the launch's, None for kernels that need the mask whatever their
    size; below ``ACTIVE_MIN_WAVES`` x SMs None is returned, and every row is computed (correct: the
    others' outputs are only not used).

    What the writer of the mask (``DepthGraphs``, ``StageGraphs``) guarantees:

    * it is written before the forward (an H2D copy before a graph's replay), never by a kernel of the
      forward: the kernels read it before their PDL wait, beside their static inputs;
    * a launch with no used row has its outputs, and those of the launches its stale reads feed, dropped.
      Kernels here load data written two launches back before their own wait (the PRE / XPRE preloads), which
      is safe where the launch in between has a used row: it lets them start only after it has waited for that
      writer. A launch whose programs all return at once lets its dependent start, and preload, while the
      writer two back still runs: stale reads (B200, a slow writer, a fully masked launch, a reader that loads
      before its wait: 60 of 60 runs read stale data; with one used row: 0 of 60). Loads after the wait stay
      ordered either way, and so do plain PyTorch kernels. Where a
      launch has no used row: stage graphs never (a part has one request at least; capture warm-ups mark row
      0); depth graphs in the loops past a batch's deepest depth, which a stand-in replay masks for every row
      (``DepthGraphs.stand_in``; elsewhere the batch's deepest row runs every loop): the stale reads stay
      within those loops, whose rows write no KV or state row (or the dummy row) and whose states
      ``LoopRunner.run_masked`` drops for the copy it kept before the loop (``torch.where``, a plain kernel at
      each loop boundary)."""
    if active is None or (programs is not None
                          and programs < ACTIVE_MIN_WAVES * _num_sms(active.device.index or 0)):
        return None
    return active.view(torch.uint8)


@triton.jit
def _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt):
    """[NBP, BLOCK_H] fp32: rows 0..NB-1 = blocks, row NB = partial, rest 0."""
    xb = tl.load(Blk + t * s_bt + on[:, None] * s_bn + oh[None, :], mask=(on < NB)[:, None] & hm[None, :], other=0.0)
    xp = tl.load(Par + t * s_pt + oh, mask=hm, other=0.0)
    return tl.where((on == NB)[:, None], xp.to(tl.float32)[None, :], xb.to(tl.float32))


@triton.jit
def _attn_res_kernel(
    Blk, Par, Qry, NormW, Out32, OutN, OutW,
    H, NB, s_bt, s_bn, s_pt, s_qq, s_wq,
    s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt,
    scale, eps, norm_eps,
    NQ: tl.constexpr, NQP: tl.constexpr, NBP: tl.constexpr, BLOCK_H: tl.constexpr,
    W32: tl.constexpr, WN: tl.constexpr, WW: tl.constexpr, USE_PDL: tl.constexpr,
):
    # one program per (token, query): small decode batches still fill the GPU; the
    # stack rows are re-read per query (they stay in L1/L2)
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    qi = tl.program_id(1).to(tl.int64)
    Qry += qi * s_qq
    NormW += qi * s_wq
    Out32 += qi * s_o32q
    OutN += qi * s_onq
    OutW += qi * s_owq
    on = tl.arange(0, NBP)
    oq = tl.arange(0, NQP)
    qm = oq < NQ
    sumsq = tl.zeros([NBP], tl.float32)
    dots = tl.zeros([NQP, NBP], tl.float32)
    for h0 in range(0, H, BLOCK_H):
        oh = h0 + tl.arange(0, BLOCK_H)
        hm = oh < H
        x = _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt)
        sumsq += tl.sum(x * x, 1)
        q = tl.load(Qry + oq[:, None] * s_qq + oh[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        dots += tl.sum(q[:, None, :] * x[None, :, :], 2)
    r = tl.math.rsqrt(sumsq / H + eps)
    logits = tl.where((on <= NB)[None, :], dots * r[None, :] * scale, float("-inf"))
    p = tl.exp(logits - tl.max(logits, 1)[:, None])
    c = p / tl.sum(p, 1)[:, None] * r[None, :]  # weight of each raw (un-normalised) row
    if WN or WW:
        osq = tl.zeros([NQP], tl.float32)
        for h0 in range(0, H, BLOCK_H):
            oh = h0 + tl.arange(0, BLOCK_H)
            hm = oh < H
            x = _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt)
            o = tl.sum(c[:, :, None] * x[None, :, :], 1)
            osq += tl.sum(o * o, 1)
            if W32:
                tl.store(Out32 + oq[:, None] * s_o32q + t * s_o32t + oh[None, :], o, mask=qm[:, None] & hm[None, :])
        rn = tl.math.rsqrt(osq / H + norm_eps)
        for h0 in range(0, H, BLOCK_H):
            oh = h0 + tl.arange(0, BLOCK_H)
            hm = oh < H
            m2 = qm[:, None] & hm[None, :]
            x = _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt)
            on_ = tl.sum(c[:, :, None] * x[None, :, :], 1) * rn[:, None]
            if WN:
                tl.store(OutN + oq[:, None] * s_onq + t * s_ont + oh[None, :], on_.to(OutN.dtype.element_ty), mask=m2)
            if WW:
                w = tl.load(NormW + oq[:, None] * s_wq + oh[None, :], mask=m2, other=0.0).to(tl.float32)
                tl.store(OutW + oq[:, None] * s_owq + t * s_owt + oh[None, :], (w * on_).to(OutW.dtype.element_ty), mask=m2)
    else:
        for h0 in range(0, H, BLOCK_H):
            oh = h0 + tl.arange(0, BLOCK_H)
            hm = oh < H
            x = _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt)
            o = tl.sum(c[:, :, None] * x[None, :, :], 1)
            tl.store(Out32 + oq[:, None] * s_o32q + t * s_o32t + oh[None, :], o, mask=qm[:, None] & hm[None, :])


@triton.jit
def _attn_res_tile_x(Blk, Par, t64, b, oh, m2, s_bt, s_bn, s_pt, NB: tl.constexpr):
    """[BT, BH] fp32 rows of stack entry b (b == NB: the partial)."""
    if b < NB:
        x = tl.load(Blk + t64[:, None] * s_bt + b * s_bn + oh[None, :], mask=m2, other=0.0)
    else:
        x = tl.load(Par + t64[:, None] * s_pt + oh[None, :], mask=m2, other=0.0)
    return x.to(tl.float32)


@triton.jit
def _attn_res_tile_mix(Blk, Par, c, t64, oh, m2, s_bt, s_bn, s_pt, NB: tl.constexpr, NBP: tl.constexpr):
    """[BT, NQP, BH] fp32 mix sum_b c[t, q, b] x_b[t] of one H chunk."""
    ob = tl.arange(0, NBP)
    mix = tl.zeros([c.shape[0], c.shape[1], oh.shape[0]], tl.float32)
    for b in tl.static_range(NB + 1):
        x = _attn_res_tile_x(Blk, Par, t64, b, oh, m2, s_bt, s_bn, s_pt, NB)
        cb = tl.sum(tl.where((ob == b)[None, None, :], c, 0.0), 2)
        mix += cb[:, :, None] * x[:, None, :]
    return mix


@triton.jit
def _attn_res_tile_kernel(
    Blk, Par, Qry, NormW, Out32, OutN, OutW,
    T, H, s_bt, s_bn, s_pt, s_qq, s_wq,
    s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt,
    scale, eps, norm_eps,
    NB: tl.constexpr, NQ: tl.constexpr, NQP: tl.constexpr, NBP: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
    W32: tl.constexpr, WN: tl.constexpr, WW: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Prefill AttnRes: BT tokens x every query per program (stack entries b < NB from Blk,
    entry NB the partial). Reductions over H are [BT]-vector reductions, and the queries
    and norm weights are read once per token tile rather than once per token."""
    _pdl_wait(USE_PDL)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    t64 = t.to(tl.int64)
    oq = tl.arange(0, NQP)
    qm = oq < NQ
    ob = tl.arange(0, NBP)
    sumsq = tl.zeros([BT, NBP], tl.float32)
    dots = tl.zeros([BT, NQP, NBP], tl.float32)
    for h0 in range(0, H, BH):
        oh = h0 + tl.arange(0, BH)
        hm = oh < H
        m2 = tm[:, None] & hm[None, :]
        qc = tl.load(Qry + oq[:, None] * s_qq + oh[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        for b in tl.static_range(NB + 1):
            x = _attn_res_tile_x(Blk, Par, t64, b, oh, m2, s_bt, s_bn, s_pt, NB)
            sumsq += tl.where((ob == b)[None, :], tl.sum(x * x, 1)[:, None], 0.0)
            d = tl.sum(x[:, None, :] * qc[None, :, :], 2)
            dots += tl.where((ob == b)[None, None, :], d[:, :, None], 0.0)
    r = tl.math.rsqrt(sumsq / H + eps)
    logits = tl.where((ob <= NB)[None, None, :], dots * r[:, None, :] * scale, float("-inf"))
    p = tl.exp(logits - tl.max(logits, 2)[:, :, None])
    c = p / tl.sum(p, 2)[:, :, None] * r[:, None, :]  # weight of each raw (un-normalised) row
    om = tm[:, None, None] & qm[None, :, None]
    if WN or WW:
        osq = tl.zeros([BT, NQP], tl.float32)
        for h0 in range(0, H, BH):
            oh = h0 + tl.arange(0, BH)
            hm = oh < H
            mix = _attn_res_tile_mix(Blk, Par, c, t64, oh, tm[:, None] & hm[None, :], s_bt, s_bn, s_pt, NB, NBP)
            osq += tl.sum(mix * mix, 2)
            if W32:
                tl.store(Out32 + oq[None, :, None] * s_o32q + t64[:, None, None] * s_o32t + oh[None, None, :], mix,
                         mask=om & hm[None, None, :])
        rn = tl.math.rsqrt(osq / H + norm_eps)
        for h0 in range(0, H, BH):
            oh = h0 + tl.arange(0, BH)
            hm = oh < H
            m3 = om & hm[None, None, :]
            mix = _attn_res_tile_mix(Blk, Par, c, t64, oh, tm[:, None] & hm[None, :], s_bt, s_bn, s_pt, NB, NBP)
            on_ = mix * rn[:, :, None]
            if WN:
                tl.store(OutN + oq[None, :, None] * s_onq + t64[:, None, None] * s_ont + oh[None, None, :],
                         on_.to(OutN.dtype.element_ty), mask=m3)
            if WW:
                w = tl.load(NormW + oq[:, None] * s_wq + oh[None, :], mask=qm[:, None] & hm[None, :], other=0.0)
                tl.store(OutW + oq[None, :, None] * s_owq + t64[:, None, None] * s_owt + oh[None, None, :],
                         (w.to(tl.float32)[None, :, :] * on_).to(OutW.dtype.element_ty), mask=m3)
    else:
        for h0 in range(0, H, BH):
            oh = h0 + tl.arange(0, BH)
            hm = oh < H
            mix = _attn_res_tile_mix(Blk, Par, c, t64, oh, tm[:, None] & hm[None, :], s_bt, s_bn, s_pt, NB, NBP)
            tl.store(Out32 + oq[None, :, None] * s_o32q + t64[:, None, None] * s_o32t + oh[None, None, :], mix,
                     mask=om & hm[None, None, :])


ATTN_RES_TILE_MIN_TOKENS = 256
ATTN_RES_TILE: dict = {}  # (nb, nq) -> (BT, BH, num_warps), tuned overrides
# prefill, one warp per program: (queries, fp32 + norm outputs) -> (kernel, BT, BLOCK_H). B200 sweep
# at 8192 tokens (us, against the 4-warp programs): messages (4 queries) 245 -> 159, attention
# inputs with messages (3) 326 -> 199, MLP input with messages (1) 164 -> 129, weighted (1) 217 ->
# 150, weighted (3) 303 -> 180; the traffic floor at 7 TB/s is 38-81 us
ATTN_RES_PREFILL: dict = {
    (4, True): ("tile", 2, 512), (3, True): ("tile", 2, 256), (1, True): ("token", 1, 512),
    (1, False): ("tile", 4, 512), (3, False): ("tile", 2, 256),
}
# the same with one finished block: one token per program, the same bits on B200 (8192 tokens, the captured calls of a
# forward: messages (4 queries) 145.2 -> 132.5 us per call, 24 per forward; 3 queries 134.7 -> 131.5). With more
# blocks the token tile changed bits (4 blocks), and on H200 (sm_90) the 4-query tile changes bits even with one block:
# compute capability majors ATTN_RES_ONE_BLOCK_ARCHS only.
ATTN_RES_PREFILL_ONE_BLOCK: dict = {(4, True): ("tile", 1, 512), (3, True): ("tile", 1, 256)}
ATTN_RES_ONE_BLOCK_ARCHS = (10,)


@functools.cache
def _cc_major(device_index: int) -> int:
    return torch.cuda.get_device_capability(device_index)[0]


@triton.jit
def _attn_res_row_kernel(
    Blk, Par, Qry, NormW, Out32, OutN, OutW,
    H, NB, s_bt, s_bn, s_pt, s_qq, s_wq,
    s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt,
    scale, eps, norm_eps,
    NBP: tl.constexpr, BLOCK_H: tl.constexpr,
    W32: tl.constexpr, WN: tl.constexpr, WW: tl.constexpr, USE_PDL: tl.constexpr, PRE: tl.constexpr = False,
    STACK: tl.constexpr = False, Active=None,
):
    """``_attn_res_kernel`` for BLOCK_H >= H (decode): the stack is loaded once and kept
    in registers through the softmax, the mix and the RMSNorm. PRE: the query and the norm
    weight are loaded before the PDL wait (``triton_ops.PDL_PRELOAD``). STACK (with PRE): the
    finished blocks too; the kernel before this one wrote only the partial (the blocks are
    written at least two launches back, by kernels of ours that let their dependents start
    only after their own wait, or before them). ``Active``: see ``active_rows`` (loaded beside the
    static inputs, tested before the wait)."""
    if Active is not None:
        unused = tl.load(Active + tl.program_id(0)) == 0
    if not PRE:  # the load-after-wait kernel, statement for statement
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    qi = tl.program_id(1).to(tl.int64)
    oh = tl.arange(0, BLOCK_H)
    hm = oh < H
    on = tl.arange(0, NBP)
    if PRE:
        q = tl.load(Qry + qi * s_qq + oh, mask=hm, other=0.0).to(tl.float32)
        if WW:
            w = tl.load(NormW + qi * s_wq + oh, mask=hm, other=0.0).to(tl.float32)
        if STACK:
            xb = tl.load(Blk + t * s_bt + on[:, None] * s_bn + oh[None, :], mask=(on < NB)[:, None] & hm[None, :],
                         other=0.0)
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    if STACK:
        xp = tl.load(Par + t * s_pt + oh, mask=hm, other=0.0)
        x = tl.where((on == NB)[:, None], xp.to(tl.float32)[None, :], xb.to(tl.float32))
    else:
        x = _load_stack(Blk, Par, t, oh, hm, on, NB, s_bt, s_bn, s_pt)
    if not PRE:
        q = tl.load(Qry + qi * s_qq + oh, mask=hm, other=0.0).to(tl.float32)
    r = tl.math.rsqrt(tl.sum(x * x, 1) / H + eps)
    logits = tl.where(on <= NB, tl.sum(q[None, :] * x, 1) * r * scale, float("-inf"))
    p = tl.exp(logits - tl.max(logits, 0))
    c = p / tl.sum(p, 0) * r
    o = tl.sum(c[:, None] * x, 0)
    if W32:
        tl.store(Out32 + qi * s_o32q + t * s_o32t + oh, o, mask=hm)
    if WN or WW:
        on_ = o * tl.math.rsqrt(tl.sum(o * o, 0) / H + norm_eps)
        if WN:
            tl.store(OutN + qi * s_onq + t * s_ont + oh, on_.to(OutN.dtype.element_ty), mask=hm)
        if WW:
            if not PRE:
                w = tl.load(NormW + qi * s_wq + oh, mask=hm, other=0.0).to(tl.float32)
            tl.store(OutW + qi * s_owq + t * s_owt + oh, (w * on_).to(OutW.dtype.element_ty), mask=hm)


def pow2_split(n: int) -> tuple[int, int] | None:
    """n as (A, B): the largest power of two <= n and a power-of-two rest (or 0), the two
    register tiles a row is held in (Inkling: 2304 = 2048 + 256, 1152 = 1024 + 128); None
    if n has no such split."""
    a = 1 << (max(int(n), 1).bit_length() - 1)
    b = n - a
    if b and b & (b - 1):
        return None
    return a, b


@triton.jit
def _stack_part(Blk, Par, t, oh, NB, s_bt, s_bn, s_pt, NBP: tl.constexpr):
    """[NBP, W] fp32 stack rows at columns oh: blocks 0..NB-1, the partial at NB, rest 0."""
    on = tl.arange(0, NBP)
    xb = tl.load(Blk + t * s_bt + on[:, None] * s_bn + oh[None, :], mask=(on < NB)[:, None], other=0.0)
    xp = tl.load(Par + t * s_pt + oh)
    return tl.where((on == NB)[:, None], xp.to(tl.float32)[None, :], xb.to(tl.float32))


@triton.jit
def _attn_res_store(Out32, OutN, OutW, NormW, q, t, oh, m, rn, s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt, s_wq,
                    W32: tl.constexpr, WN: tl.constexpr, WW: tl.constexpr):
    if W32:
        tl.store(Out32 + q * s_o32q + t * s_o32t + oh, m)
    if WN:
        tl.store(OutN + q * s_onq + t * s_ont + oh, (m * rn).to(OutN.dtype.element_ty))
    if WW:
        w = tl.load(NormW + q * s_wq + oh).to(tl.float32)
        tl.store(OutW + q * s_owq + t * s_owt + oh, (w * (m * rn)).to(OutW.dtype.element_ty))


@triton.jit
def _attn_res_full_kernel(
    Blk, Par, Qry, NormW, Out32, OutN, OutW,
    NB, s_bt, s_bn, s_pt, s_qq, s_wq,
    s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt,
    scale, eps, norm_eps,
    HA: tl.constexpr, HB: tl.constexpr, NQ: tl.constexpr, NBP: tl.constexpr,
    W32: tl.constexpr, WN: tl.constexpr, WW: tl.constexpr, USE_PDL: tl.constexpr,
):
    """Prefill AttnRes, one token per program and every query: the stack is loaded once
    and kept in registers (H as two power-of-two parts, no padding columns) through the
    norms, each query's softmax and mix, and the outputs' RMSNorm (one pass over memory;
    the chunked kernels read the stack two or three times)."""
    _pdl_wait(USE_PDL)
    H: tl.constexpr = HA + HB
    t = tl.program_id(0).to(tl.int64)
    on = tl.arange(0, NBP)
    oa = tl.arange(0, HA)
    xa = _stack_part(Blk, Par, t, oa, NB, s_bt, s_bn, s_pt, NBP)
    ssq = tl.sum(xa * xa, 1)
    if HB > 0:
        ob = HA + tl.arange(0, HB)
        xb = _stack_part(Blk, Par, t, ob, NB, s_bt, s_bn, s_pt, NBP)
        ssq += tl.sum(xb * xb, 1)
    r = tl.math.rsqrt(ssq / H + eps)
    for q in tl.static_range(NQ):
        d = tl.sum(xa * tl.load(Qry + q * s_qq + oa).to(tl.float32)[None, :], 1)
        if HB > 0:
            d += tl.sum(xb * tl.load(Qry + q * s_qq + ob).to(tl.float32)[None, :], 1)
        logits = tl.where(on <= NB, d * r * scale, float("-inf"))
        p = tl.exp(logits - tl.max(logits, 0))
        c = p / tl.sum(p, 0) * r  # weight of each raw (un-normalised) row
        ma = tl.sum(c[:, None] * xa, 0)
        osq = tl.sum(ma * ma, 0)
        if HB > 0:
            mb = tl.sum(c[:, None] * xb, 0)
            osq += tl.sum(mb * mb, 0)
        rn = tl.math.rsqrt(osq / H + norm_eps)
        _attn_res_store(Out32, OutN, OutW, NormW, q, t, oa, ma, rn, s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt, s_wq,
                        W32, WN, WW)
        if HB > 0:
            _attn_res_store(Out32, OutN, OutW, NormW, q, t, ob, mb, rn, s_o32q, s_o32t, s_onq, s_ont, s_owq, s_owt,
                            s_wq, W32, WN, WW)


# token range of the one-pass kernel: B200, graphs, batch 256: 12 us per call against 26-61 us
# for the chunked kernels; from ~1k tokens on its low occupancy (one token per program, the
# stack in registers) loses to them (8k tokens: 1.1-1.9x slower)
ATTN_RES_FULL_MIN_TOKENS = 64
ATTN_RES_FULL_MAX_TOKENS = 512
# up to this many tokens the (token, query) row kernel is the fastest: B200 / H200, inside CUDA
# graphs, Inkling's stacks of 1-4 blocks with 1-4 queries, 16-512 tokens: 2.3-33 us per call
# against 4.8-61 us for the per-token chunked and one-pass kernels (8-17 us at batch 16-48,
# where it ran only up to t * nq * 4 <= SMs). Beyond, it stays ahead for one query up to 1024
# tokens, and for stacks of at most 3 rows (NBP <= 4) up to 2048 tokens, with one query at
# every size (8192 tokens: 86-88 us against 107-124 for the one-warp tile kernels)
ATTN_RES_ROW_MAX_TOKENS = 512


def _attn_res_row_ok(t: int, nq: int, nbp: int, h: int) -> bool:
    """Whether ``attn_res`` runs the (token, query) row kernel (see ATTN_RES_ROW_MAX_TOKENS)."""
    m = ATTN_RES_ROW_MAX_TOKENS
    return nbp * _p2(h) <= 32768 and (t <= m or (nq == 1 and t <= 2 * m) or (nbp <= 4 and (nq == 1 or t <= 4 * m)))


def _qt_strides(x: torch.Tensor | None) -> tuple[int, int]:
    """(query stride, token stride) of an output [NQ, T, H] (unit stride over H)."""
    if x is None:
        return 0, 0
    assert x.dim() == 3 and x.stride(-1) == 1
    return x.stride(0), x.stride(1)


def attn_res(
    blocks: torch.Tensor,
    partial: torch.Tensor,
    queries: torch.Tensor,
    *,
    eps: float,
    out32: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    norm_weight: torch.Tensor | None = None,
    out_weighted: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
) -> None:
    """blocks [T, NB, H] (any strides over T/NB), partial [T, H], queries [NQ, H] (rows
    may be stride 0). Writes, each [NQ, T, H] with unit stride over H:
    ``out32`` the fp32 mix (= reference ``attn_res(...).transpose(0, 1)``), ``out_norm``
    its unweighted RMSNorm, ``out_weighted`` ``norm_weight[q] * rmsnorm(mix)``.
    ``active``: ``ForwardBatch.active_rows`` (see ``active_rows``)."""
    t, nb, h = blocks.shape
    nq = queries.shape[0]
    assert partial.stride(-1) == 1 and queries.stride(-1) == 1 and (nb == 0 or blocks.stride(-1) == 1)
    assert out32 is not None or out_norm is not None or out_weighted is not None
    dummy = partial
    s_o32 = _qt_strides(out32)
    s_on = _qt_strides(out_norm)
    s_ow = _qt_strides(out_weighted)
    nbp = _p2(nb + 1)
    args = (blocks, partial, queries, norm_weight if norm_weight is not None else dummy,
            out32 if out32 is not None else dummy, out_norm if out_norm is not None else dummy,
            out_weighted if out_weighted is not None else dummy,
            h, nb, blocks.stride(0), blocks.stride(1), partial.stride(0), queries.stride(0),
            0 if norm_weight is None else norm_weight.stride(0), *s_o32, *s_on, *s_ow, h**-0.5, eps, norm_eps)
    flags = dict(W32=out32 is not None, WN=out_norm is not None, WW=out_weighted is not None)
    split = pow2_split(h)
    n_sms = _num_sms(partial.device.index or 0)
    if _attn_res_row_ok(t, nq, nbp, h):
        # one program per (token, query), the stack loaded once and kept in registers
        nw = 4 if nbp != 4 and t * nq > n_sms else 8
        pre = T_OPS.preload("attn_res")
        _attn_res_row_kernel[(t, nq)](*args, NBP=nbp, BLOCK_H=_p2(h), **flags, PRE=pre, num_warps=nw,
                                      STACK=pre and nb > 0 and T_OPS.preload("attn_res_stack"),
                                      Active=active_rows(active, t * nq), **pdl(blocks))
        return
    if ATTN_RES_FULL_MIN_TOKENS <= t <= ATTN_RES_FULL_MAX_TOKENS and nq <= 8 and nbp <= 8 and split is not None \
            and split[0] >= 64 \
            and partial.is_contiguous() and blocks.stride(-1) == 1:
        # prefill: one pass over the stack per token, all queries (see _attn_res_full_kernel)
        _attn_res_full_kernel[(t,)](*args[:7], *args[8:], HA=split[0], HB=split[1], NQ=nq, NBP=nbp, **flags,
                                    num_warps=8 if nbp * h <= 16384 else 16, **pdl(blocks))
        return
    if t > ATTN_RES_FULL_MAX_TOKENS and nq <= 4 and nbp <= 8:
        # prefill: one warp per program, so the reductions over H stay inside a warp (B200,
        # 8k tokens: 1.3-1.65x over 4-warp programs; see ATTN_RES_PREFILL)
        key = (nq, out32 is not None)
        one_block = nb == 1 and _cc_major(partial.device.index or 0) in ATTN_RES_ONE_BLOCK_ARCHS
        kind, bt, bh = (one_block and ATTN_RES_PREFILL_ONE_BLOCK.get(key)) or ATTN_RES_PREFILL.get(key, ("tile", 2, 512))
        nqp = _p2(nq)
        if kind == "tile":
            _attn_res_tile_kernel[(cdiv(t, bt),)](
                blocks, partial, queries, *args[3:7], t, h, *args[9:], NB=nb, NQ=nq, NQP=nqp, NBP=nbp, BT=bt, BH=bh,
                **flags, num_warps=1, **pdl(blocks))
        else:
            _attn_res_kernel[(t, 1)](*args, NQ=nq, NQP=nqp, NBP=nbp, BLOCK_H=bh, **flags, num_warps=1, **pdl(blocks))
        return
    if t * nq * 4 <= n_sms or nq > 4:
        # one program per (token, query)
        block_h = max(128, min(2048, 8192 // nbp, _p2(h)))
        _attn_res_kernel[(t, nq)](*args, NQ=1, NQP=1, NBP=nbp, BLOCK_H=block_h, **flags,
                                  num_warps=8 if block_h >= 1024 else 4, **pdl(blocks))
        return
    if (t >= ATTN_RES_TILE_MIN_TOKENS and nb <= 8 and out32 is None and out_norm is None
            and (nb >= 4 or nb == 2 or (nb, nq) in ATTN_RES_TILE)):
        # prefill, weighted output only: token tiles x every query (_attn_res_tile_kernel).
        # B200 / H200, 8k tokens: nb = 4 1.4x / 1.4x (1 query), 1.5x / 1.2x (3); nb = 2, 5
        # ~1.1x. The per-token kernel stays ahead for nb = 1, 3 and for the fp32 + norm
        # outputs of the message path (tile 0.6-0.9x there).
        bt, bh, nw = ATTN_RES_TILE.get((nb, nq), (16 if nq == 1 else 8, 256, 4))
        _attn_res_tile_kernel[(cdiv(t, bt),)](
            blocks, partial, queries, *args[3:7], t, h, *args[9:], NB=nb, NQ=nq, NQP=_p2(nq), NBP=nbp, BT=bt, BH=bh,
            **flags, num_warps=nw, **pdl(blocks))
        return
    # prefill: every query of a token in one program, so the stack is read once for all of
    # them (B200, 8k tokens, 3 queries: 730 -> 307 us; 1 query: 248 -> 152 us)
    nqp = _p2(nq)
    block_h = 1024 if 1 < nqp and nqp * nbp <= 16 else 512
    _attn_res_kernel[(t, 1)](*args, NQ=nq, NQP=nqp, NBP=nbp, BLOCK_H=block_h, **flags, num_warps=4, **pdl(blocks))


# ======================================================== plain weighted RMSNorm
@triton.jit
def _rmsnorm_kernel(X, W, Y, H, s_xt, s_yt, eps, BLOCK_H: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    sq = tl.zeros([BLOCK_H], tl.float32)
    for h0 in range(0, H, BLOCK_H):
        oh = h0 + tl.arange(0, BLOCK_H)
        x = tl.load(X + t * s_xt + oh, mask=oh < H, other=0.0).to(tl.float32)
        sq += x * x
    r = tl.math.rsqrt(tl.sum(sq, 0) / H + eps)
    for h0 in range(0, H, BLOCK_H):
        oh = h0 + tl.arange(0, BLOCK_H)
        hm = oh < H
        x = tl.load(X + t * s_xt + oh, mask=hm, other=0.0).to(tl.float32)
        w = tl.load(W + oh, mask=hm, other=0.0).to(tl.float32)
        tl.store(Y + t * s_yt + oh, (w * (x * r)).to(Y.dtype.element_ty), mask=hm)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype=None) -> torch.Tensor:
    """``InklingRMSNorm`` (fp32 math), returned in ``out_dtype`` (default x.dtype)."""
    t, h = x.shape
    y = torch.empty(t, h, dtype=out_dtype or x.dtype, device=x.device)
    _rmsnorm_kernel[(t,)](x, weight, y, h, x.stride(0), y.stride(0), eps, BLOCK_H=min(1024, _p2(h)), num_warps=4, **pdl(x))
    return y


# ================================================================ message gate
@triton.jit
def _gate_combine_kernel(
    Hx, Msg, FG, NormW, Out, H,
    s_hg, s_ht, s_mg, s_mt, s_fg, s_ft, s_wg, s_og, s_ot, eps, BLOCK_H: tl.constexpr, USE_PDL: tl.constexpr,
):
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    sq = tl.zeros([BLOCK_H], tl.float32)
    for h0 in range(0, H, BLOCK_H):
        oh = h0 + tl.arange(0, BLOCK_H)
        hm = oh < H
        hx = tl.load(Hx + g * s_hg + t * s_ht + oh, mask=hm, other=0.0)
        m = tl.load(Msg + g * s_mg + t * s_mt + oh, mask=hm, other=0.0)
        f = tl.load(FG + g * s_fg + t * s_ft + oh, mask=hm, other=0.0)
        gn = tl.load(FG + g * s_fg + t * s_ft + H + oh, mask=hm, other=0.0)
        x = (1.0 - _tanh_f32(f)) * hx + _tanh_f32(gn) * m
        sq += x * x
    r = tl.math.rsqrt(tl.sum(sq, 0) / H + eps)
    for h0 in range(0, H, BLOCK_H):
        oh = h0 + tl.arange(0, BLOCK_H)
        hm = oh < H
        hx = tl.load(Hx + g * s_hg + t * s_ht + oh, mask=hm, other=0.0)
        m = tl.load(Msg + g * s_mg + t * s_mt + oh, mask=hm, other=0.0)
        f = tl.load(FG + g * s_fg + t * s_ft + oh, mask=hm, other=0.0)
        gn = tl.load(FG + g * s_fg + t * s_ft + H + oh, mask=hm, other=0.0)
        x = (1.0 - _tanh_f32(f)) * hx + _tanh_f32(gn) * m
        w = tl.load(NormW + g * s_wg + oh, mask=hm, other=0.0).to(tl.float32)
        tl.store(Out + g * s_og + t * s_ot + oh, (w * (x * r)).to(Out.dtype.element_ty), mask=hm)


@triton.jit
def _gate_combine_row_kernel(
    Hx, Msg, FG, NormW, Out, H,
    s_hg, s_ht, s_mg, s_mt, s_fg, s_ft, s_wg, s_og, s_ot, eps, BLOCK_H: tl.constexpr, USE_PDL: tl.constexpr,
    PRE: tl.constexpr = False, First=None, Plain=None, s_pg=0, s_pt=0, SEL: tl.constexpr = False,
    Active=None,
):
    """``_gate_combine_kernel`` for BLOCK_H >= H: one pass, the row stays in registers. PRE
    (``triton_ops.PDL_PRELOAD``): before the PDL wait, the norm weight and the two gate
    inputs are loaded: h and the message were written two or more launches back (the message
    at the pass boundary: it has left L2 since), and the launches in between, kernels of
    ours or cuBLAS's, let this one start only after they have waited for those writers.
    Only the gate pre-activations (the predecessor's output) follow the wait. SEL: rows whose
    ``First`` (int8 [T]) is set store their ``Plain`` row instead (a mixed-stage pass's rows at
    their first pass, ``message_gates``' ``first``). ``Active``: see ``active_rows`` (loaded
    beside the static inputs, tested before the wait)."""
    if Active is not None:
        unused = tl.load(Active + tl.program_id(0)) == 0
    if not PRE:  # the load-after-wait kernel, statement for statement
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    oh = tl.arange(0, BLOCK_H)
    hm = oh < H
    if PRE:
        w = tl.load(NormW + g * s_wg + oh, mask=hm, other=0.0).to(tl.float32)
        hx = tl.load(Hx + g * s_hg + t * s_ht + oh, mask=hm, other=0.0)
        m = tl.load(Msg + g * s_mg + t * s_mt + oh, mask=hm, other=0.0)
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    if not PRE:
        hx = tl.load(Hx + g * s_hg + t * s_ht + oh, mask=hm, other=0.0)
        m = tl.load(Msg + g * s_mg + t * s_mt + oh, mask=hm, other=0.0)
    f = tl.load(FG + g * s_fg + t * s_ft + oh, mask=hm, other=0.0)
    gn = tl.load(FG + g * s_fg + t * s_ft + H + oh, mask=hm, other=0.0)
    if not PRE:
        w = tl.load(NormW + g * s_wg + oh, mask=hm, other=0.0).to(tl.float32)
    x = (1.0 - _tanh_f32(f)) * hx + _tanh_f32(gn) * m
    r = tl.math.rsqrt(tl.sum(x * x, 0) / H + eps)
    y = (w * (x * r)).to(Out.dtype.element_ty)
    if SEL:
        y = tl.where(tl.load(First + t) != 0, tl.load(Plain + g * s_pg + t * s_pt + oh, mask=hm, other=0.0), y)
    tl.store(Out + g * s_og + t * s_ot + oh, y, mask=hm)


@triton.jit
def _msg_down_kernel(GIn, Down, Gout, T, K, R, s_gg, s_gt, s_dg, s_dr, BR: tl.constexpr, BKC: tl.constexpr,
                     USE_PDL: tl.constexpr, PRE: tl.constexpr = False, PL: tl.constexpr = 1, LINE: tl.constexpr = 64,
                     XL: tl.constexpr = 1, XLINE: tl.constexpr = 64, KC: tl.constexpr = 0):
    """Gout[g, t, r] = round(GIn[g, t] . Down[g, r]) (fp32 holding the model dtype, as the
    batched GEMM rounds its output), BR rank rows per program. PRE: the program's weight
    rows (PL lines of LINE elements each, too many values to hold in registers) are
    prefetched into L2 before the PDL wait, so the K loop's rounds of loads, one after the
    other, are L2 hits (``triton_ops.PDL_PRELOAD``); the loop itself is unchanged. The input
    row is prefetched too (XL lines of XLINE elements): its message half was written at the
    pass boundary and has left L2 since. KC > 0 (= K, ``MSG_DOWN_UNROLL``): the K loop unrolled,
    every chunk's loads issued at once, the statements per chunk unchanged (the same bits)."""
    if not PRE:  # the load-after-wait kernel, statement for statement
        _pdl_wait(USE_PDL)
    g = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    orr = tl.program_id(2) * BR + tl.arange(0, BR)
    if PRE:
        ol = tl.arange(0, PL) * LINE
        _prefetch_l2(Down + g * s_dg + orr[:, None] * s_dr + ol[None, :], (orr < R)[:, None] & (ol < K)[None, :])
        ox = tl.arange(0, XL) * XLINE
        _prefetch_l2(GIn + g * s_gg + t * s_gt + ox, ox < K)
        _pdl_wait(USE_PDL)
    acc = tl.zeros((BR, BKC), dtype=tl.float32)
    if KC > 0:  # K = KC a constant (``MSG_DOWN_UNROLL``): the loop unrolled, the same statements per chunk
        for k0 in tl.static_range(0, KC, BKC):
            k = k0 + tl.arange(0, BKC)
            km = k < KC
            x = tl.load(GIn + g * s_gg + t * s_gt + k, mask=km, other=0.0).to(tl.float32)
            w = tl.load(Down + g * s_dg + orr[:, None] * s_dr + k[None, :], mask=(orr < R)[:, None] & km[None, :],
                        other=0.0).to(tl.float32)
            acc += w * x[None, :]
    else:
        for k0 in range(0, K, BKC):
            k = k0 + tl.arange(0, BKC)
            km = k < K
            x = tl.load(GIn + g * s_gg + t * s_gt + k, mask=km, other=0.0).to(tl.float32)
            w = tl.load(Down + g * s_dg + orr[:, None] * s_dr + k[None, :], mask=(orr < R)[:, None] & km[None, :],
                        other=0.0).to(tl.float32)
            acc += w * x[None, :]
    out = _round_to(tl.sum(acc, 1), GIn.dtype.element_ty)
    tl.store(Gout + (g * T + t) * R + orr, out, mask=orr < R)


@triton.jit
def _msg_up_kernel(Gin, Up, FG, T, R: tl.constexpr, N, s_ug, s_un, s_fg, s_ft, BC: tl.constexpr,
                   USE_PDL: tl.constexpr, PRE: tl.constexpr = False):
    """FG[g, t, c] = Gin[g, t] . Up[g, c] (fp32, rank R), BC columns per program. PRE: the
    weights are loaded before the PDL wait (``triton_ops.PDL_PRELOAD``)."""
    if not PRE:  # the load-after-wait kernel, statement for statement
        _pdl_wait(USE_PDL)
    g = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64)
    oc = tl.program_id(2) * BC + tl.arange(0, BC)
    orr = tl.arange(0, R)
    if PRE:
        w = tl.load(Up + g * s_ug + oc[:, None] * s_un + orr[None, :], mask=(oc < N)[:, None], other=0.0)
        _pdl_wait(USE_PDL)
    x = tl.load(Gin + (g * T + t) * R + orr)
    if not PRE:
        w = tl.load(Up + g * s_ug + oc[:, None] * s_un + orr[None, :], mask=(oc < N)[:, None], other=0.0)
    tl.store(FG + g * s_fg + t * s_ft + oc, tl.sum(w * x[None, :], 1), mask=oc < N)


MSG_TRITON_MAX_TOKENS = 8
# the decode gates' down GEMV with its K loop unrolled (K a compile-time constant, every chunk's loads issued at once;
# the same statements per chunk, the same bits) where validated: sm_100 (B200, message_gates at 1-8 tokens, Inkling 2
# Mini's K 4608: 8.4-10.5 -> 5.3-8.1 us per call) and sm_90 (H200, round 16). SIMPLELOOP_MSG_DOWN_UNROLL=0: the loop
MSG_DOWN_UNROLL = os.environ.get("SIMPLELOOP_MSG_DOWN_UNROLL", "1") != "0"
MSG_DOWN_UNROLL_MAX_K = 8192  # at most 8 chunks of 1024 unrolled
MSG_DOWN_UNROLL_ARCHS = (9, 10)  # compute capability majors the unrolled loop is validated on (bit for bit)


@functools.cache
def _unroll_arch() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] in MSG_DOWN_UNROLL_ARCHS
# static loads move before the PDL wait up to this many tokens (decode-size launches)
PRELOAD_MAX_TOKENS = 512


# Prefill gates whose up weights hold bf16 values (one split term, kernels/split3.py): the up GEMM
# (K = the gate rank: one MMA) and the blend in one kernel, which writes the blended rows instead
# of the fp32 [G, T, 2H] gate pre-activations; ``_gate_norm_row_kernel`` then normalizes them (the
# combine kernel's code with h = message = the blended row and zero pre-activations: its blend returns
# the row unchanged, and everything after it is the same: the same bits). B200, GPU time per call
# (CUDA graph replays, against the split GEMM and the combine kernel), 3 gates: 1024 tokens 62 -> 59 us,
# 3072 176 -> 153, 8192 437 -> 382; 1 gate: 1024 27 -> 27, 2048 47 -> 43, 8192 156 -> 141 (with the
# combine kernel as the norm: ``_gate_norm_row_kernel`` takes a further 109 / 38 us off at 8192).
GATE_BLEND_ARCHS = (10,)  # compute capability majors (H200: other MMA shapes for the blend's tile)
GATE_BLEND_TILE = (32, 64, 4)  # tokens, columns, warps
# token tiles per program, pipeline stages of their loads (a program per tile: B200, 16k tokens, 3 gates 345 -> 230 us,
# 1 gate 126 -> 86 us; 8k 175 -> 121 / 68 -> 64; the same bits)
GATE_BLEND_LOOP = (8, 3)
GATE_BLEND_MIN_TOKENS = {3: 1024, 1: 2048}  # by number of gates in the call (q / k / v together, the MLP's)


def gate_blend_ok(ng: int, t: int, h: int, rank: int, up3, g: torch.Tensor) -> bool:
    if up3 is None or up3.shape[0] != 1 or os.environ.get("SIMPLELOOP_GATE_BLEND", "1") == "0":
        return False
    if t < GATE_BLEND_MIN_TOKENS[3 if ng >= 3 else 1] or not g.is_cuda:
        return False
    bm, bn, _ = GATE_BLEND_TILE
    return (cuda_major(g.device) in GATE_BLEND_ARCHS and h % bn == 0 and rank % 16 == 0
            and rank <= 128 and g.is_contiguous() and up3.is_contiguous())


@triton.jit
def _gate_blend_kernel(Gd, Wd, Hd, Md, Xd, T, TPAD, HX_G, zero,
                       NH: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, TPP: tl.constexpr, STAGES: tl.constexpr,
                       USE_PDL: tl.constexpr):
    """x[g, t, c] = (1 - tanh f) h + tanh(gn) m for BM tokens and BN columns of gate g, with
    f / gn the gate input row times the forget / gain rows of the one-term up weight: one MMA
    each, started from a runtime zero and added to one as ``gemm_split3``'s chunk does (the
    same values, signed zeros included); the blend is ``_gate_combine_row_kernel``'s statement.
    HX_G: rows from one gate's h to the next (0: one h for every gate). A program keeps its
    column tile of the up weights and walks TPP token tiles, each tile's statements as above, the
    loop's loads pipelined over STAGES (``GATE_BLEND_LOOP``). The tile count comes from TPAD (a multiple of
    BM): an argument of its own would add an integer that Triton specializes on (divisible by 16 or not), a
    new compile in the middle of serving for some prompt lengths."""
    _pdl_wait(USE_PDL)
    g = tl.program_id(0)
    i0 = tl.program_id(1) * TPP
    c0 = tl.program_id(2) * BN
    wf = Wd.load([g * 2 * NH + c0, 0])
    wg = Wd.load([g * 2 * NH + NH + c0, 0])
    for i in tl.range(i0, tl.minimum(i0 + TPP, TPAD // BM), num_stages=STAGES):
        t0 = i * BM
        gt = Gd.load([g * T + t0, 0])
        z = tl.zeros([BM, BN], dtype=tl.float32) + zero
        f = z + tl.dot(gt, tl.trans(wf), z)
        gn = z + tl.dot(gt, tl.trans(wg), z)
        hx = Hd.load([g * HX_G + t0, c0])
        m = Md.load([g * T + t0, c0])
        x = (1.0 - _tanh_f32(f)) * hx + _tanh_f32(gn) * m
        Xd.store([g * TPAD + t0, c0], x)


@triton.jit
def _gate_norm_row_kernel(X, NormW, Out, H, s_xg, s_xt, s_wg, s_og, s_ot, eps, zero, BLOCK_H: tl.constexpr,
                          USE_PDL: tl.constexpr, First=None, Plain=None, s_pg=0, s_pt=0, SEL: tl.constexpr = False):
    """The blended rows' RMSNorm: ``_gate_combine_row_kernel`` (load after the wait) called with h = message =
    the blended row X[g, t] and zero gate pre-activations, statement for statement (the same row layout and
    reduction: the same bits), except that the row is loaded once and the factors 1 - tanh(0) and tanh(0) come
    from one runtime zero (``zero``: the compiler cannot see that they are 1 and 0, so it keeps the blend), not
    from a row of zeros, one tanh pair per element: those had made the norm compute-bound (B200, 16k tokens,
    3 gates: 331 -> 118 us, 1 gate: 115 -> 42 us). The blend then returns the row (an infinity: NaN, as there).
    SEL: as ``_gate_combine_row_kernel``'s."""
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    oh = tl.arange(0, BLOCK_H)
    hm = oh < H
    w = tl.load(NormW + g * s_wg + oh, mask=hm, other=0.0).to(tl.float32)
    z = tl.zeros([BLOCK_H], dtype=tl.float32) + zero
    a = 1.0 - _tanh_f32(z)
    b = _tanh_f32(z)
    hx = tl.load(X + g * s_xg + t * s_xt + oh, mask=hm, other=0.0)
    x = a * hx + b * hx
    r = tl.math.rsqrt(tl.sum(x * x, 0) / H + eps)
    y = (w * (x * r)).to(Out.dtype.element_ty)
    if SEL:
        y = tl.where(tl.load(First + t) != 0, tl.load(Plain + g * s_pg + t * s_pt + oh, mask=hm, other=0.0), y)
    tl.store(Out + g * s_og + t * s_ot + oh, y, mask=hm)


def _gate_blend(x32: torch.Tensor, msg32: torch.Tensor, g: torch.Tensor, up1: torch.Tensor) -> torch.Tensor:
    """The blended rows [G, TPAD, H] fp32 (rows past T unspecified): ``_gate_blend_kernel``."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    ng, t, h = msg32.shape
    rank = g.shape[-1]
    bm, bn, warps = GATE_BLEND_TILE
    tpad = cdiv(t, bm) * bm
    x = torch.empty(ng, tpad, h, dtype=torch.float32, device=g.device)
    shared = x32.stride(0) == 0  # one h for every gate (q / k / v of a sliding-window layer)
    hx2 = x32[0] if shared else x32.reshape(ng * t, h)
    gd = TensorDescriptor.from_tensor(g.view(ng * t, rank), [bm, rank])
    wd = TensorDescriptor.from_tensor(up1.reshape(ng * 2 * h, rank), [bn, rank])
    hd = TensorDescriptor.from_tensor(hx2, [bm, bn])
    md = TensorDescriptor.from_tensor(msg32.reshape(ng * t, h), [bm, bn])
    xd = TensorDescriptor.from_tensor(x.view(ng * tpad, h), [bm, bn])
    tpp, stages = GATE_BLEND_LOOP
    ntiles = tpad // bm
    _gate_blend_kernel[(ng, cdiv(ntiles, tpp), h // bn)](
        gd, wd, hd, md, xd, t, tpad, 0 if shared else t, 0.0, NH=h, BM=bm, BN=bn, TPP=tpp, STAGES=stages,
        num_warps=warps, **pdl(g))
    return x


def _bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``torch.bmm(a, b)``, written into an output of its own (``out=``): the same ATen kernel (cuBLAS), without the
    Python router that torch puts in front of ``aten::bmm`` for its outer-product override (``torch._native``), which
    tests each call and took about 70 us of host time a call (B200, Inkling 2 Mini prefill: 5,232 calls in two offline
    loads, 0.37 s); none of these products is an outer product (their inner dimension is the rank or 2H)."""
    return torch.bmm(a, b, out=torch.empty(a.shape[0], a.shape[1], b.shape[2], dtype=a.dtype, device=a.device))


def message_gates(
    x32: torch.Tensor,
    msg32: torch.Tensor,
    g_in: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype,
    up3: torch.Tensor | None = None,
    first: torch.Tensor | None = None,
    plain: torch.Tensor | None = None,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """G stacked message gates followed by their RMSNorms.

    x32 / msg32 [G, T, H] fp32 (gate inputs h and m); g_in [G, T, 2H] holds
    [norm(h); norm(m)] in the model dtype; down [G, rank, 2H]; up [G, 2H, rank] fp32
    (forget rows, then gain rows); norm_weight [G, H] (rows may be stride 0); up3:
    optional ``split3(up)`` [3, G, 2H, rank] (the fp32 up GEMM on bf16 tensor cores).
    Returns norm_weight[g] * rmsnorm((1 - tanh f) h + tanh(g) m) as [G, T, H]; with ``first``
    (int8 [T]) and ``plain`` ([G, T, H] in ``out_dtype``, rows may be stride 0), ``plain``'s rows
    where ``first`` is set (a mixed-stage pass, ``InklingLayer.forward_fused``), in the norm's kernel.
    ``active``: ``ForwardBatch.active_rows`` (see ``active_rows``)."""
    sel = {} if first is None else dict(First=first, Plain=plain, s_pg=plain.stride(0), s_pt=plain.stride(1), SEL=True)
    ng, t, h = x32.shape
    rank = down.shape[1]
    if t <= MSG_TRITON_MAX_TOKENS and _p2(rank) == rank and g_in.stride(-1) == 1:
        # decode: two GEMV kernels instead of cuBLAS's batched GEMV + split-K reduce + cast
        g = torch.empty(ng, t, rank, dtype=torch.float32, device=x32.device)
        br, line = 4, 128 // down.element_size()  # elements per 128-byte line
        unroll = MSG_DOWN_UNROLL and down.shape[2] <= MSG_DOWN_UNROLL_MAX_K and _unroll_arch()
        _msg_down_kernel[(ng, t, cdiv(rank, br))](
            g_in, down, g, t, down.shape[2], rank, g_in.stride(0), g_in.stride(1), down.stride(0), down.stride(1),
            BR=br, BKC=1024, PRE=T_OPS.preload("msg_down") and down.stride(2) == 1,
            PL=_p2(cdiv(down.shape[2], line)), LINE=line,
            XL=_p2(cdiv(down.shape[2], 128 // g_in.element_size())), XLINE=128 // g_in.element_size(),
            KC=down.shape[2] if unroll else 0, num_warps=4, **pdl(g_in))
        fg = torch.empty(ng, t, up.shape[1], dtype=torch.float32, device=x32.device)
        bc = 128
        _msg_up_kernel[(ng, t, cdiv(up.shape[1], bc))](
            g, up, fg, t, rank, up.shape[1], up.stride(0), up.stride(1), fg.stride(0), fg.stride(1),
            BC=bc, PRE=T_OPS.preload("msg_up"), num_warps=4, **pdl(g))
    elif up3 is not None and g_in.dtype == torch.bfloat16 and up3.stride(-1) == 1:
        # prefill: the fp32 up GEMM on bf16 tensor cores (B200, 8k tokens, 3 gates: 429 -> 167 us;
        # fusing it into the combine measured slower, 553 us: every token tile re-reads the weights)
        from simpleloop.kernels.split3 import gemm_split3

        g = _bmm(g_in, down.transpose(1, 2))  # bf16, as F.linear rounds it
        if gate_blend_ok(ng, t, h, rank, up3, g) and _p2(h) <= 4096 and msg32.is_contiguous() \
                and (x32.stride(0) == 0 or x32.is_contiguous()):
            x = _gate_blend(x32, msg32, g, up3[0])
            out = torch.empty(ng, t, h, dtype=out_dtype, device=x32.device)
            _gate_norm_row_kernel[(t, ng)](x, norm_weight, out, h, x.stride(0), x.stride(1), norm_weight.stride(0),
                                           out.stride(0), out.stride(1), eps, 0.0, BLOCK_H=_p2(h), num_warps=8,
                                           **sel, **pdl(x))
            return out
        fg = gemm_split3(g, up3, active=active)  # [G, T, 2H] fp32
    else:
        g = _bmm(g_in, down.transpose(1, 2)).float()  # bf16 GEMM output, as F.linear rounds it
        fg = _bmm(g, up.transpose(1, 2))  # [G, T, 2H] fp32
    out = torch.empty(ng, t, h, dtype=out_dtype, device=x32.device)
    args = (x32, msg32, fg, norm_weight, out, h, x32.stride(0), x32.stride(1), msg32.stride(0), msg32.stride(1),
            fg.stride(0), fg.stride(1), norm_weight.stride(0), out.stride(0), out.stride(1), eps)
    if _p2(h) <= 4096:  # one pass, the row in registers (prefill: half the traffic of two passes)
        # (decode sizes only: a prefill's early-launched programs would hold SMs of the GEMM before them)
        _gate_combine_row_kernel[(t, ng)](*args, BLOCK_H=_p2(h), PRE=T_OPS.preload("gate") and t <= PRELOAD_MAX_TOKENS,
                                          num_warps=8, Active=active_rows(active, t * ng), **sel, **pdl(x32))
    else:
        _gate_combine_kernel[(t, ng)](*args, BLOCK_H=min(1024, _p2(h)), num_warps=4, **pdl(x32))
        if first is not None:
            out = torch.where(first[None, :, None] != 0, plain, out)
    return out


# ====================================================== short-conv window helper
@triton.jit
def _conv_window_value(X, S, s_xt, t, j, ext, pos, slot, C, oc, cm, X_TOPK: tl.constexpr, XRows=None,
                       HAS_ROWS: tl.constexpr = False):
    """fp32 conv input of the token ``j`` steps back: from X if it is in this forward,
    else from its state slot (0 before the start of the request). With X_TOPK the X row
    is the sum of X_TOPK fp32 rows, rounded to the state dtype like the reference
    (HAS_ROWS: row k of token u is X row XRows[u * X_TOPK + k])."""
    use_x = j <= ext
    use_s = (j > ext) & (pos - j >= 0)
    if X_TOPK > 0:
        xs = tl.zeros(oc.shape, tl.float32)
        for k in tl.static_range(X_TOPK):
            if HAS_ROWS:
                row = tl.load(XRows + (t - j) * X_TOPK + k, mask=use_x, other=0).to(tl.int64)
                xs += tl.load(X + row * C + oc, mask=cm & use_x, other=0.0).to(tl.float32)
            else:
                xs += tl.load(X + (t - j) * s_xt + k * C + oc, mask=cm & use_x, other=0.0)
        xv = _round_to(xs, S.dtype.element_ty)
    else:
        xv = tl.load(X + (t - j) * s_xt + oc, mask=cm & use_x, other=0.0).to(tl.float32)
    sv = tl.load(S + slot * C + oc, mask=cm & use_s, other=0.0).to(tl.float32)
    return tl.where(use_x, xv, sv)


# ================================================== hidden conv + residual add
@triton.jit
def _conv_x_value(X, S, s_xt, t, j, ext, C, oc, cm, X_TOPK: tl.constexpr, XRows=None, HAS_ROWS: tl.constexpr = False):
    """``_conv_window_value``'s input-row part (for the pre-wait variants): the token ``j``
    steps back if it is in this forward (0 otherwise)."""
    use_x = j <= ext
    if X_TOPK > 0:
        xs = tl.zeros(oc.shape, tl.float32)
        for k in tl.static_range(X_TOPK):
            if HAS_ROWS:
                row = tl.load(XRows + (t - j) * X_TOPK + k, mask=use_x, other=0).to(tl.int64)
                xs += tl.load(X + row * C + oc, mask=cm & use_x, other=0.0).to(tl.float32)
            else:
                xs += tl.load(X + (t - j) * s_xt + k * C + oc, mask=cm & use_x, other=0.0)
        xv = _round_to(xs, S.dtype.element_ty)
    else:
        xv = tl.load(X + (t - j) * s_xt + oc, mask=cm & use_x, other=0.0).to(tl.float32)
    return xv


@triton.jit
def _conv_state_value(S, j, ext, pos, slot, C, oc, cm):
    """``_conv_window_value``'s state part: the row an earlier forward wrote for the token
    ``j`` steps back (0 if that token is in this forward or before the request's start)."""
    use_s = (j > ext) & (pos - j >= 0)
    return tl.load(S + slot * C + oc, mask=cm & use_s, other=0.0).to(tl.float32)


# ================================================== hidden conv + residual add
@triton.jit
def _conv_res_kernel(
    X, S, Res, Out, W, Loc, Slots, Pos, Ext, XRows,
    C, s_xt, s_rt, s_ot, div,
    KW: tl.constexpr, X_TOPK: tl.constexpr, HAS_RES: tl.constexpr, BLOCK_C: tl.constexpr, HAS_ROWS: tl.constexpr,
    USE_PDL: tl.constexpr, PRE: tl.constexpr = False, RPRE: tl.constexpr = False, Active=None,
):
    """PRE (KW == 4, ``triton_ops.PDL_PRELOAD``): what the predecessor does not write is
    loaded before the PDL wait: the taps, the step's positions and window slots, and the
    window's state rows (written by earlier forwards); the input rows follow the wait.
    RPRE (with PRE): the residual row too (written two or more launches back, with a kernel
    of ours in between). ``Active``: see ``active_rows`` (an unused row writes no state row; loaded
    beside the static inputs, tested before the wait)."""
    if Active is not None:
        unused = tl.load(Active + tl.program_id(0)) == 0
    if not PRE:  # the load-after-wait kernel, statement for statement
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    oc = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = oc < C
    if PRE:
        pos = tl.load(Pos + t)
        ext = tl.load(Ext + t)
        loc = tl.load(Loc + t)
        tap0 = tl.load(W + oc * KW + (KW - 1), mask=cm, other=0.0).to(tl.float32)
        tap1 = tl.load(W + oc * KW + (KW - 2), mask=cm, other=0.0).to(tl.float32)
        tap2 = tl.load(W + oc * KW + (KW - 3), mask=cm, other=0.0).to(tl.float32)
        tap3 = tl.load(W + oc * KW + (KW - 4), mask=cm, other=0.0).to(tl.float32)
        sv0 = _conv_state_value(S, 0, ext, pos, tl.load(Slots + t * KW), C, oc, cm)
        sv1 = _conv_state_value(S, 1, ext, pos, tl.load(Slots + t * KW + 1), C, oc, cm)
        sv2 = _conv_state_value(S, 2, ext, pos, tl.load(Slots + t * KW + 2), C, oc, cm)
        sv3 = _conv_state_value(S, 3, ext, pos, tl.load(Slots + t * KW + 3), C, oc, cm)
        if RPRE:
            rv = tl.load(Res + t * s_rt + oc, mask=cm, other=0.0)
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    else:
        pos = tl.load(Pos + t)
        ext = tl.load(Ext + t)
        loc = tl.load(Loc + t)
    acc = tl.zeros([BLOCK_C], tl.float32)
    x0 = tl.zeros([BLOCK_C], tl.float32)
    for j in tl.static_range(KW):
        if PRE:
            if j == 0:
                sv = sv0
                tap = tap0
            elif j == 1:
                sv = sv1
                tap = tap1
            elif j == 2:
                sv = sv2
                tap = tap2
            else:
                sv = sv3
                tap = tap3
            win = tl.where(j <= ext, _conv_x_value(X, S, s_xt, t, j, ext, C, oc, cm, X_TOPK, XRows, HAS_ROWS), sv)
        else:
            slot = tl.load(Slots + t * KW + j)
            win = _conv_window_value(X, S, s_xt, t, j, ext, pos, slot, C, oc, cm, X_TOPK, XRows, HAS_ROWS)
            tap = tl.load(W + oc * KW + (KW - 1 - j), mask=cm, other=0.0).to(tl.float32)
        acc += win * tap
        if j == 0:
            x0 = win
    tl.store(S + loc * C + oc, x0.to(S.dtype.element_ty), mask=cm & (loc != 0))  # (row 0: no row, ``state_rows``)
    y = _round_to(((acc + x0) / div), S.dtype.element_ty)
    if RPRE:
        y = rv.to(tl.float32) + y
    elif HAS_RES:
        y = tl.load(Res + t * s_rt + oc, mask=cm, other=0.0).to(tl.float32) + y
    tl.store(Out + t * s_ot + oc, y.to(Out.dtype.element_ty), mask=cm)


@triton.jit
def _conv_tile_state(S, Slots, t64, tm, j, ext, pos, C, oc, m2, KW: tl.constexpr):
    """The state rows [BT, BC] of the tokens ``j`` steps back of a tile (0 where that token is in
    this forward or before the request's start): ``_conv_res_tile_kernel``'s state loads."""
    slot = tl.load(Slots + t64 * KW + j, mask=tm, other=0).to(tl.int64)
    use_s = ((j > ext) & (pos - j >= 0))[:, None] & m2
    return tl.load(S + slot[:, None] * C + oc[None, :], mask=use_s, other=0.0).to(tl.float32)


@triton.jit
def _conv_res_tile_kernel(
    X, S, Res, Out, W, Loc, Slots, Pos, Ext, XRows,
    T, C, s_xt, s_rt, s_ot, div,
    KW: tl.constexpr, X_TOPK: tl.constexpr, HAS_RES: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr,
    HAS_ROWS: tl.constexpr, USE_PDL: tl.constexpr, PRE: tl.constexpr = False, RPRE: tl.constexpr = False,
    Active=None,
):
    """``_conv_res_kernel`` over BT consecutive tokens x BC channels per program (prefill):
    the per-token indices load as vectors, and a row read for lag j of token t is the lag
    j + 1 row of token t + 1 (served from L1 within the tile). PRE (KW == 4,
    ``triton_ops.PDL_PRELOAD``): the taps, the step's positions and window slots and the
    window's state rows are loaded before the PDL wait, as in ``_conv_res_kernel``.
    ``Active``: see ``active_rows`` (a tile of unused rows only; loaded beside the static inputs,
    tested before the wait)."""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    if Active is not None:
        unused = tl.max(tl.load(Active + t, mask=tm, other=0), 0) == 0
    if not PRE:  # the load-after-wait kernel, statement for statement
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    t64 = t.to(tl.int64)
    oc = tl.program_id(1) * BC + tl.arange(0, BC)
    cm = oc < C
    m2 = tm[:, None] & cm[None, :]
    if PRE:
        pos = tl.load(Pos + t, mask=tm, other=0)
        ext = tl.load(Ext + t, mask=tm, other=0)
        loc = tl.load(Loc + t, mask=tm, other=0).to(tl.int64)
        tap0 = tl.load(W + oc * KW + (KW - 1), mask=cm, other=0.0).to(tl.float32)
        tap1 = tl.load(W + oc * KW + (KW - 2), mask=cm, other=0.0).to(tl.float32)
        tap2 = tl.load(W + oc * KW + (KW - 3), mask=cm, other=0.0).to(tl.float32)
        tap3 = tl.load(W + oc * KW + (KW - 4), mask=cm, other=0.0).to(tl.float32)
        sv0 = _conv_tile_state(S, Slots, t64, tm, 0, ext, pos, C, oc, m2, KW)
        sv1 = _conv_tile_state(S, Slots, t64, tm, 1, ext, pos, C, oc, m2, KW)
        sv2 = _conv_tile_state(S, Slots, t64, tm, 2, ext, pos, C, oc, m2, KW)
        sv3 = _conv_tile_state(S, Slots, t64, tm, 3, ext, pos, C, oc, m2, KW)
        if RPRE:
            rv = tl.load(Res + t64[:, None] * s_rt + oc[None, :], mask=m2, other=0.0)
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    else:
        pos = tl.load(Pos + t, mask=tm, other=0)
        ext = tl.load(Ext + t, mask=tm, other=0)
        loc = tl.load(Loc + t, mask=tm, other=0).to(tl.int64)
    acc = tl.zeros([BT, BC], tl.float32)
    x0 = tl.zeros([BT, BC], tl.float32)
    for j in tl.static_range(KW):
        if not PRE:
            slot = tl.load(Slots + t64 * KW + j, mask=tm, other=0).to(tl.int64)
        use_x = (j <= ext)[:, None] & m2
        use_s = ((j > ext) & (pos - j >= 0))[:, None] & m2
        rows = (t64 - j)[:, None] * s_xt + oc[None, :]
        if X_TOPK > 0:
            xs = tl.zeros([BT, BC], tl.float32)
            for k in tl.static_range(X_TOPK):
                if HAS_ROWS:
                    row = tl.load(XRows + (t64 - j) * X_TOPK + k, mask=tm & (j <= ext), other=0).to(tl.int64)
                    xs += tl.load(X + row[:, None] * C + oc[None, :], mask=use_x, other=0.0).to(tl.float32)
                else:
                    xs += tl.load(X + rows + k * C, mask=use_x, other=0.0).to(tl.float32)
            xv = _round_to(xs, S.dtype.element_ty)
        else:
            xv = tl.load(X + rows, mask=use_x, other=0.0).to(tl.float32)
        if PRE:
            if j == 0:
                sv = sv0
                tap = tap0
            elif j == 1:
                sv = sv1
                tap = tap1
            elif j == 2:
                sv = sv2
                tap = tap2
            else:
                sv = sv3
                tap = tap3
        else:
            sv = tl.load(S + slot[:, None] * C + oc[None, :], mask=use_s, other=0.0).to(tl.float32)
        win = tl.where(use_x, xv, sv)
        if not PRE:
            tap = tl.load(W + oc * KW + (KW - 1 - j), mask=cm, other=0.0).to(tl.float32)
        acc += win * tap[None, :]
        if j == 0:
            x0 = win
    tl.store(S + loc[:, None] * C + oc[None, :], x0.to(S.dtype.element_ty), mask=m2 & (loc != 0)[:, None])
    y = _round_to(((acc + x0) / div), S.dtype.element_ty)
    if RPRE:
        y = rv.to(tl.float32) + y
    elif HAS_RES:
        y = tl.load(Res + t64[:, None] * s_rt + oc[None, :], mask=m2, other=0.0).to(tl.float32) + y
    tl.store(Out + t64[:, None] * s_ot + oc[None, :], y.to(Out.dtype.element_ty), mask=m2)


CONV_TILE_MIN_TOKENS = 64
# (BT, BC, num_warps) by X_TOPK; B200, 8k tokens, C 2304: 99.8 -> 56.9 us (plain input),
# 164 -> 122 us with the top-k sum fused (torch's sum alone: 89 us)
CONV_TILE = {False: (8, 128, 4), True: (4, 128, 4)}


def conv_residual(
    x: torch.Tensor,
    weight: torch.Tensor,
    fb,
    slot: int,
    residual: torch.Tensor | None,
    out_dtype,
    topk: int = 0,
    x_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``residual + static_short_conv(x)`` (conv output rounded to the model dtype first,
    as the reference does) in ``out_dtype``. ``topk > 0``: x is the [T, topk, C] expert
    output and the conv input is its sum over top-k (fp32), rounded to the model dtype;
    with ``x_rows`` [T * topk], x is [rows, C] and token t's k-th row is x[x_rows[t * topk + k]].
    ``fb.active_rows``: see ``active_rows``."""
    state = fb.kv_pool.state_buffers[slot]
    c = state.shape[1]
    t = fb.num_tokens if x_rows is not None else x.shape[0]
    kw = weight.shape[-1]
    slots, _ = fb.token_window(kw, fb.state_family(slot))
    loc = fb.loc_of_state(slot)
    out = torch.empty(t, c, dtype=out_dtype, device=x.device)
    pre = T_OPS.preload("conv") and kw == 4
    # the residual row before the wait too: it was written two or more launches back (the layer's input, or the
    # attention conv's output), with a kernel of ours in between (``RPRE``)
    rpre = pre and residual is not None and T_OPS.preload("conv_res")
    if t >= CONV_TILE_MIN_TOKENS:
        bt, bc, nw = CONV_TILE[topk > 0]
        _conv_res_tile_kernel[(cdiv(t, bt), cdiv(c, bc))](
            x, state, residual if residual is not None else x, out, weight, loc, slots, fb.positions,
            fb.extend_offsets(), x_rows if x_rows is not None else loc, t, c, x.stride(0),
            0 if residual is None else residual.stride(0), out.stride(0),
            math.sqrt(kw + 1), KW=kw, X_TOPK=topk, HAS_RES=residual is not None, BT=bt, BC=bc,
            HAS_ROWS=x_rows is not None, PRE=pre and t <= PRELOAD_MAX_TOKENS,
            RPRE=rpre and t <= PRELOAD_MAX_TOKENS,
            Active=active_rows(fb.active_rows, cdiv(t, bt) * cdiv(c, bc)), num_warps=nw, **pdl(x),
        )
        return out
    # many short programs hide the dependent loads (slot, then window row): one per 128
    # channels at t = 1; 256-channel blocks at prefill sizes (8k tokens: 309 -> 98 us on B200)
    block_c = 256 if t >= 8 else 128
    _conv_res_kernel[(t, cdiv(c, block_c))](
        x, state, residual if residual is not None else x, out, weight, loc, slots, fb.positions,
        fb.extend_offsets(), x_rows if x_rows is not None else loc, c, x.stride(0),
        0 if residual is None else residual.stride(0), out.stride(0),
        math.sqrt(kw + 1), KW=kw, X_TOPK=topk, HAS_RES=residual is not None, BLOCK_C=block_c,
        HAS_ROWS=x_rows is not None, PRE=pre, RPRE=rpre,
        Active=active_rows(fb.active_rows, t * cdiv(c, block_c)), num_warps=4 if block_c == 256 else 1,
        **pdl(x),
    )
    return out


# =========================================================== attention prologue
@triton.jit
def _scale_clip(Y, s_yt, col0, Scale, Out, t, tau, thr,
                NH: tl.constexpr, NHP: tl.constexpr, DH: tl.constexpr, DHP: tl.constexpr, LOG: tl.constexpr):
    oh = tl.arange(0, NHP)
    od = tl.arange(0, DHP)
    m2 = (oh < NH)[:, None] & (od < DH)[None, :]
    c = oh[:, None] * DH + od[None, :]
    x = tl.load(Y + t * s_yt + col0 + c, mask=m2, other=0.0).to(tl.float32)
    x = x * tl.load(Scale + c, mask=m2, other=0.0).to(tl.float32)
    f = tl.minimum(thr / (tl.sqrt(tl.sum(x * x, 1)) + 1e-6), 1.0)
    y = x * f[:, None]
    if LOG:
        y = _round_to(y, Out.dtype.element_ty) * tau
    tl.store(Out + t * (NH * DH) + c, y.to(Out.dtype.element_ty), mask=m2)


@triton.jit
def _scale_load(Scale, NH: tl.constexpr, NHP: tl.constexpr, DH: tl.constexpr, DHP: tl.constexpr):
    """The per-head scales of ``_scale_clip`` [NHP, DHP] in fp32."""
    oh = tl.arange(0, NHP)
    od = tl.arange(0, DHP)
    m2 = (oh < NH)[:, None] & (od < DH)[None, :]
    return tl.load(Scale + oh[:, None] * DH + od[None, :], mask=m2, other=0.0).to(tl.float32)


@triton.jit
def _scale_clip_x(Y, s_yt, col0, sc, Out, t, tau, thr,
                  NH: tl.constexpr, NHP: tl.constexpr, DH: tl.constexpr, DHP: tl.constexpr, LOG: tl.constexpr):
    """``_scale_clip`` with the scales ``sc`` already loaded (``_scale_load``)."""
    oh = tl.arange(0, NHP)
    od = tl.arange(0, DHP)
    m2 = (oh < NH)[:, None] & (od < DH)[None, :]
    c = oh[:, None] * DH + od[None, :]
    x = tl.load(Y + t * s_yt + col0 + c, mask=m2, other=0.0).to(tl.float32)
    x = x * sc
    f = tl.minimum(thr / (tl.sqrt(tl.sum(x * x, 1)) + 1e-6), 1.0)
    y = x * f[:, None]
    if LOG:
        y = _round_to(y, Out.dtype.element_ty) * tau
    tl.store(Out + t * (NH * DH) + c, y.to(Out.dtype.element_ty), mask=m2)


@triton.jit
def _kv_conv(Y, s_yt, dyn_col, S, Kc, Wst, Wdyn, Loc, KvLoc, Slots, t, pos, ext, thr, eps, div,
             IS_V: tl.constexpr, DYN: tl.constexpr, KW: tl.constexpr,
             NH: tl.constexpr, NHP: tl.constexpr, DH: tl.constexpr, Kd, DENSE: tl.constexpr):
    oh = tl.arange(0, NHP)
    od = tl.arange(0, DH)
    hm = oh < NH
    m2 = hm[:, None] & (od < DH)[None, :]
    c = oh[:, None] * DH + od[None, :]
    C = NH * DH
    acc = tl.zeros([NHP, DH], tl.float32)
    x0 = tl.zeros([NHP, DH], tl.float32)
    for j in tl.static_range(KW):
        slot = tl.load(Slots + t * KW + j)
        win = _conv_window_value(Y, S, s_yt, t, j, ext, pos, slot, C, c, m2, 0)
        # taps [KW, C], row j = the token j steps back (coalesced): the dynamic convs'
        # static_w, or a static conv1d weight [C, 1, KW] flipped and transposed
        tap = tl.load(Wst + j * C + c, mask=m2, other=0.0).to(tl.float32)
        if DYN:  # + per-token, per-head taps
            dyn = tl.load(Y + t * s_yt + dyn_col + oh * KW + j, mask=hm, other=0.0).to(tl.float32)
            tap = tap + dyn[:, None]
        acc += win * tap
        if j == 0:
            x0 = win
    loc = tl.load(Loc + t)
    tl.store(S + loc * C + c, x0.to(S.dtype.element_ty), mask=m2 & (loc != 0))
    y = _round_to(((acc + x0) / div), Kc.dtype.element_ty)
    if IS_V:  # unweighted RMSNorm per head
        y = y * tl.math.rsqrt(tl.sum(y * y, 1) / DH + eps)[:, None]
    else:  # L2-clip per head
        y = y * tl.minimum(thr / (tl.sqrt(tl.sum(y * y, 1)) + 1e-6), 1.0)[:, None]
    kv_loc = tl.load(KvLoc + t)
    tl.store(Kc + kv_loc * C + c, y.to(Kc.dtype.element_ty), mask=m2)
    if DENSE:  # the same row at the token's index too (a fresh prefill's keys, read without a gather)
        tl.store(Kd + t * C + c, y.to(Kc.dtype.element_ty), mask=m2)


@triton.jit
def _kv_conv_pre(Y, s_yt, dyn_col, S, Kc, Wst, Loc, KvLoc, Slots, t, pos, ext, thr, eps, div,
                 USE_PDL: tl.constexpr, IS_V: tl.constexpr, DYN: tl.constexpr, KW: tl.constexpr,
                 NH: tl.constexpr, NHP: tl.constexpr, DH: tl.constexpr):
    """``_kv_conv`` for KW == 4 with what the predecessor does not write loaded before the PDL
    wait (``triton_ops.PDL_PRELOAD``): the static taps, the window's slots and state rows
    (earlier forwards wrote them), the write locations. The projected row (and its dynamic
    taps) follow the wait. The same operations in the same order."""
    oh = tl.arange(0, NHP)
    od = tl.arange(0, DH)
    hm = oh < NH
    m2 = hm[:, None] & (od < DH)[None, :]
    c = oh[:, None] * DH + od[None, :]
    C = NH * DH
    tap0 = tl.load(Wst + c, mask=m2, other=0.0).to(tl.float32)
    tap1 = tl.load(Wst + C + c, mask=m2, other=0.0).to(tl.float32)
    tap2 = tl.load(Wst + 2 * C + c, mask=m2, other=0.0).to(tl.float32)
    tap3 = tl.load(Wst + 3 * C + c, mask=m2, other=0.0).to(tl.float32)
    sv0 = _conv_state_value(S, 0, ext, pos, tl.load(Slots + t * KW), C, c, m2)
    sv1 = _conv_state_value(S, 1, ext, pos, tl.load(Slots + t * KW + 1), C, c, m2)
    sv2 = _conv_state_value(S, 2, ext, pos, tl.load(Slots + t * KW + 2), C, c, m2)
    sv3 = _conv_state_value(S, 3, ext, pos, tl.load(Slots + t * KW + 3), C, c, m2)
    loc = tl.load(Loc + t)
    kv_loc = tl.load(KvLoc + t)
    _pdl_wait(USE_PDL)
    acc = tl.zeros([NHP, DH], tl.float32)
    x0 = tl.zeros([NHP, DH], tl.float32)
    for j in tl.static_range(KW):
        if j == 0:
            sv = sv0
            tap = tap0
        elif j == 1:
            sv = sv1
            tap = tap1
        elif j == 2:
            sv = sv2
            tap = tap2
        else:
            sv = sv3
            tap = tap3
        win = tl.where(j <= ext, _conv_x_value(Y, S, s_yt, t, j, ext, C, c, m2, 0), sv)
        if DYN:  # + per-token, per-head taps
            dyn = tl.load(Y + t * s_yt + dyn_col + oh * KW + j, mask=hm, other=0.0).to(tl.float32)
            tap = tap + dyn[:, None]
        acc += win * tap
        if j == 0:
            x0 = win
    tl.store(S + loc * C + c, x0.to(S.dtype.element_ty), mask=m2 & (loc != 0))
    y = _round_to(((acc + x0) / div), Kc.dtype.element_ty)
    if IS_V:  # unweighted RMSNorm per head
        y = y * tl.math.rsqrt(tl.sum(y * y, 1) / DH + eps)[:, None]
    else:  # L2-clip per head
        y = y * tl.minimum(thr / (tl.sqrt(tl.sum(y * y, 1)) + 1e-6), 1.0)[:, None]
    tl.store(Kc + kv_loc * C + c, y.to(Kc.dtype.element_ty), mask=m2)


@triton.jit
def _attn_prologue_kernel(
    Yq, Yk, Yv, s_qt, s_kt, s_vt, rel_col, k_dyn_col, v_dyn_col,
    QScale, RScale, Qo, Ro,
    Sk, Sv, Kc, Vc, Wk, Wv,
    Loc, KvLoc, Slots, Pos, Ext,
    q_thr, r_thr, k_thr, v_eps, alpha, n_floor, div,
    H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, DR: tl.constexpr, DRP: tl.constexpr,
    HKV: tl.constexpr, HKVP: tl.constexpr, KW: tl.constexpr, LOG: tl.constexpr, DYN: tl.constexpr, USE_PDL: tl.constexpr,
    PRE: tl.constexpr = False, Kd=None, Vd=None, DENSE: tl.constexpr = False, Active=None,
):
    """PRE (KW == 4, ``triton_ops.PDL_PRELOAD``): the scales, the static taps, the step's
    positions and window slots and the convs' state rows are loaded before the PDL wait,
    the projected rows after it. DENSE (not with PRE): the final k / v rows also to row t
    of Kd / Vd [T, HKV * D]. ``Active``: see ``active_rows`` (an unused row writes no K / V
    and no state row; loaded beside the position, tested before the rest)."""
    if Active is not None:
        unused = tl.load(Active + tl.program_id(0)) == 0
    if not PRE:  # the load-after-wait kernel, statement for statement
        if Active is not None:
            if unused:
                return
        _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    which = tl.program_id(1)
    if PRE:
        pos = tl.load(Pos + t)
        if Active is not None:
            if unused:
                return
        if which == 0:
            qs = _scale_load(QScale, H, HP, D, D)
            rsc = _scale_load(RScale, H, HP, DR, DRP)
            _pdl_wait(USE_PDL)
            tau = 1.0
            if LOG:
                tau = 1.0 + alpha * tl.log(tl.maximum((pos + 1).to(tl.float32) / n_floor, 1.0))
            _scale_clip_x(Yq, s_qt, 0, qs, Qo, t, tau, q_thr, H, HP, D, D, LOG)
            _scale_clip_x(Yq, s_qt, rel_col, rsc, Ro, t, tau, r_thr, H, HP, DR, DRP, LOG)
        elif which == 1:
            ext = tl.load(Ext + t)
            _kv_conv_pre(Yk, s_kt, k_dyn_col, Sk, Kc, Wk, Loc, KvLoc, Slots, t, pos, ext, k_thr, v_eps, div,
                         USE_PDL, False, DYN, KW, HKV, HKVP, D)
        else:
            ext = tl.load(Ext + t)
            _kv_conv_pre(Yv, s_vt, v_dyn_col, Sv, Vc, Wv, Loc, KvLoc, Slots, t, pos, ext, k_thr, v_eps, div,
                         USE_PDL, True, DYN, KW, HKV, HKVP, D)
    else:
        pos = tl.load(Pos + t)
        if which == 0:
            tau = 1.0
            if LOG:
                tau = 1.0 + alpha * tl.log(tl.maximum((pos + 1).to(tl.float32) / n_floor, 1.0))
            _scale_clip(Yq, s_qt, 0, QScale, Qo, t, tau, q_thr, H, HP, D, D, LOG)
            _scale_clip(Yq, s_qt, rel_col, RScale, Ro, t, tau, r_thr, H, HP, DR, DRP, LOG)
        elif which == 1:
            ext = tl.load(Ext + t)
            _kv_conv(Yk, s_kt, k_dyn_col, Sk, Kc, Wk, Wk, Loc, KvLoc, Slots, t, pos, ext, k_thr, v_eps, div,
                     False, DYN, KW, HKV, HKVP, D, Kd, DENSE)
        else:
            ext = tl.load(Ext + t)
            _kv_conv(Yv, s_vt, v_dyn_col, Sv, Vc, Wv, Wv, Loc, KvLoc, Slots, t, pos, ext, k_thr, v_eps, div,
                     True, DYN, KW, HKV, HKVP, D, Vd, DENSE)


def attn_prologue(
    yq: torch.Tensor, yk: torch.Tensor, yv: torch.Tensor, *, rel_col: int, dyn_col: int,
    q_scale: torch.Tensor, rel_scale: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor,
    fb, k_state_slot: int, v_state_slot: int, kv_slot: int,
    heads: int, kv_heads: int, head_dim: int, d_rel: int,
    q_thr: float, rel_thr: float, k_thr: float, v_eps: float, log_scaling, dynamic: bool, kv_dense=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of yq: [q | ... | rel at rel_col]; of yk / yv: [x | dynamic taps at dyn_col].
    k_weight / v_weight: taps [KW, C], row j for the token j steps back (the dynamic convs'
    ``static_w``; a static conv1d weight [C, 1, KW] flipped and transposed, as
    ``InklingLayer.refresh_derived`` prepares it).
    Writes k/v conv inputs to their state slots and the final k/v to KV slot ``kv_slot``;
    with ``kv_dense`` (k, v [T, kv_heads, head_dim]) also to row t of those, in token order.
    Returns q [T, H, D] and rel_states [T, H, d_rel] in the model dtype. ``fb.active_rows``:
    see ``active_rows``."""
    t = yq.shape[0]
    pool = fb.kv_pool
    kc, vc = pool.get_kv(kv_slot)
    sk, sv = pool.state_buffers[k_state_slot], pool.state_buffers[v_state_slot]
    assert sk.dtype == yk.dtype and kc.is_contiguous() and vc.is_contiguous()
    kw = k_weight.shape[0]
    assert k_weight.dim() == 2 and k_weight.is_contiguous() and v_weight.is_contiguous()
    fam = fb.state_family(k_state_slot)
    assert fb.state_family(v_state_slot) == fam
    slots, _ = fb.token_window(kw, fam)
    q = torch.empty(t, heads, head_dim, dtype=yq.dtype, device=yq.device)
    rel = torch.empty(t, heads, d_rel, dtype=yq.dtype, device=yq.device)
    alpha, n_floor = log_scaling if log_scaling is not None else (0.0, 1.0)
    pre = T_OPS.preload("prologue") and kw == 4 and t <= PRELOAD_MAX_TOKENS
    if kv_dense is not None:
        kd, vd = kv_dense
        assert not pre and kd.shape == vd.shape == (t, kv_heads, head_dim) and kd.dtype == vd.dtype == kc.dtype
        assert kd.is_contiguous() and vd.is_contiguous()
    _attn_prologue_kernel[(t, 3)](
        yq, yk, yv, yq.stride(0), yk.stride(0), yv.stride(0), rel_col, dyn_col, dyn_col,
        q_scale, rel_scale, q, rel, sk, sv, kc, vc, k_weight, v_weight,
        fb.loc_of_state(k_state_slot), fb.loc_of_slot(kv_slot), slots, fb.positions, fb.extend_offsets(),
        q_thr, rel_thr, k_thr, v_eps, float(alpha), float(n_floor), math.sqrt((2 * kw + 1) if dynamic else (kw + 1)),
        H=heads, HP=_p2(heads), D=head_dim, DR=d_rel, DRP=_p2(d_rel), HKV=kv_heads, HKVP=_p2(kv_heads), KW=kw,
        LOG=log_scaling is not None, DYN=dynamic, PRE=pre, Kd=kv_dense[0] if kv_dense is not None else None,
        Vd=kv_dense[1] if kv_dense is not None else None, DENSE=kv_dense is not None,
        Active=active_rows(fb.active_rows, 3 * t), num_warps=4, **pdl(yq),
    )
    return q, rel


# ============================================================ decode attention
@triton.jit
def _prefetch_kv_block(K, V, KvIdx, start, hi, g, s_kn, s_kh, s_vn, s_vh, D: tl.constexpr, BLOCK_N: tl.constexpr,
                       LINE: tl.constexpr):
    """Pull the K and V rows of the key block at ``start`` (keys ``start`` .. ``hi`` - 1 at most) of KV head g
    into L2: one prefetch per 128-byte line (LINE elements). A prefetch changes no value, and L2 is where the
    prologue's write of the current token's row lands, so it may run before the PDL wait."""
    offs = start + tl.arange(0, BLOCK_N)
    mn = offs < hi
    slot = tl.load(KvIdx + offs, mask=mn, other=0).to(tl.int64)
    ol = tl.arange(0, (D + LINE - 1) // LINE) * LINE  # (a row shorter than a line: one prefetch)
    m2 = mn[:, None] & (ol < D)[None, :]
    _prefetch_l2(K + slot[:, None] * s_kn + g * s_kh + ol[None, :], m2)
    _prefetch_l2(V + slot[:, None] * s_vn + g * s_vh + ol[None, :], m2)


@triton.jit
def _rel_attn_decode_kernel(
    Q, Rel, K, V, Proj, Sinks, Gate, O, Opart, Lpart,
    KvIdx, KvIndptr, KvPos0, QPos0,
    s_kn, s_kh, s_vn, s_vh, s_pr, s_st, s_gt, s_ot,
    scale, extent,
    H: tl.constexpr, WINDOW: tl.constexpr, GROUP: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
    DR: tl.constexpr, DRP: tl.constexpr, BLOCK_N: tl.constexpr, SPLITS: tl.constexpr, IEEE: tl.constexpr, USE_PDL: tl.constexpr,
    DYN: tl.constexpr = False, S0: tl.constexpr = 1, MINB: tl.constexpr = 1, PF: tl.constexpr = 0,
    PW: tl.constexpr = 0, LINE: tl.constexpr = 64, Active=None,
):
    """DYN (full-attention layers, ``DECODE_DYN_MINB``): SPLITS is the grid's split count, and a request with n key
    blocks uses max(S0, min(SPLITS, n // MINB)) of them (the rest return at once): S0, the batch's configured count,
    up to S0 * MINB blocks, so short contexts are split as without DYN. With S0 = 1 (large batches,
    ``DECODE_DYN_BIG_MINB``) a request of one split writes its output here, as without DYN.

    PF > 0 or PW > 0 (``DECODE_PREFETCH``): the K / V rows of the program's first PW key blocks are prefetched
    into L2 before the PDL wait, and each iteration prefetches the block PF ahead; the tables, the sink and
    the gate rows (written two launches back, the prologue in between) are read before the wait too. The
    loop's statements are the same, so are the values. ``Active``: see ``active_rows`` (a used row's split 0 always
    runs, so a launch with a used row has a program that waits)."""
    b = tl.program_id(0).to(tl.int64)  # request = token (one query each)
    g = tl.program_id(1)
    sp = tl.program_id(2)
    if Active is not None:  # (loaded beside the tables; written before the forward, as they are)
        used = tl.load(Active + b) != 0
    kv0 = tl.load(KvIndptr + b)
    kv1 = tl.load(KvIndptr + b + 1)
    if Active is not None:
        if not used:
            return
    if DYN:
        # (before the wait: the batch's tables are written before its forward, not by the previous kernel; the
        # programs of splits a request does not take leave at once instead of holding a slot through the wait)
        nblk = tl.cdiv(kv1 - kv0, BLOCK_N)
        ns = tl.maximum(tl.minimum(nblk // MINB, SPLITS), S0)
        if sp >= ns:
            return
    if PF > 0 or PW > 0:
        om = tl.arange(0, GP)
        mm = om < GROUP
        heads = g * GROUP + om
        od = tl.arange(0, D)
        kpos0 = tl.load(KvPos0 + b)
        qpos = tl.load(QPos0 + b)
        if DYN:
            per = tl.cdiv(nblk, ns) * BLOCK_N
        else:
            per = tl.cdiv(tl.cdiv(kv1 - kv0, BLOCK_N), SPLITS) * BLOCK_N
        lo = kv0 + sp * per
        hi = tl.minimum(kv1, lo + per)
        for j in tl.static_range(PW):
            if lo + j * BLOCK_N < hi:
                _prefetch_kv_block(K, V, KvIdx, lo + j * BLOCK_N, hi, g, s_kn, s_kh, s_vn, s_vh, D, BLOCK_N, LINE)
        og = tl.arange(0, (D + LINE - 1) // LINE) * LINE
        _prefetch_l2(Gate + b * s_gt + heads[:, None] * D + og[None, :], mm[:, None] & (og < D)[None, :])
        if sp == 0:  # the sink: a zero-value logit, folded in as the initial max
            m_i = tl.load(Sinks + b * s_st + heads, mask=mm, other=0.0).to(tl.float32)
            l_i = tl.full([GP], 1.0, tl.float32)
        else:
            m_i = tl.full([GP], float("-inf"), tl.float32)
            l_i = tl.zeros([GP], tl.float32)
    if USE_PDL:
        gdc_wait()  # the previous grid finished and its writes are visible
    if PF == 0 and PW == 0:
        om = tl.arange(0, GP)
        mm = om < GROUP
        heads = g * GROUP + om
        od = tl.arange(0, D)
    q = tl.load(Q + b * (H * D) + heads[:, None] * D + od[None, :], mask=mm[:, None], other=0.0)
    orr = tl.arange(0, DRP)
    rel = tl.load(Rel + b * (H * DR) + heads[:, None] * DR + orr[None, :], mask=mm[:, None] & (orr < DR)[None, :], other=0.0)
    if PF == 0 and PW == 0:
        kpos0 = tl.load(KvPos0 + b)
        qpos = tl.load(QPos0 + b)
        if DYN:
            per = tl.cdiv(nblk, ns) * BLOCK_N
        else:
            per = tl.cdiv(tl.cdiv(kv1 - kv0, BLOCK_N), SPLITS) * BLOCK_N
        lo = kv0 + sp * per
        hi = tl.minimum(kv1, lo + per)
        if sp == 0:  # the sink: a zero-value logit, folded in as the initial max
            m_i = tl.load(Sinks + b * s_st + heads, mask=mm, other=0.0).to(tl.float32)
            l_i = tl.full([GP], 1.0, tl.float32)
        else:
            m_i = tl.full([GP], float("-inf"), tl.float32)
            l_i = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    for start in range(lo, hi, BLOCK_N):
        if PF > 0:
            if start + PF * BLOCK_N < hi:
                _prefetch_kv_block(K, V, KvIdx, start + PF * BLOCK_N, hi, g, s_kn, s_kh, s_vn, s_vh, D, BLOCK_N, LINE)
        offs_n = start + tl.arange(0, BLOCK_N)
        mn = offs_n < hi
        slot = tl.load(KvIdx + offs_n, mask=mn, other=0).to(tl.int64)
        k = tl.load(K + slot[:, None] * s_kn + g * s_kh + od[None, :], mask=mn[:, None], other=0.0)
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        else:
            s = tl.dot(q, tl.trans(k)) * scale
        dist = qpos - (kpos0 + (offs_n - kv0))
        valid = mn & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        inb = valid & (dist < extent)
        pc = tl.load(Proj + orr[:, None] * s_pr + dist[None, :], mask=(orr < DR)[:, None] & inb[None, :], other=0.0)
        if IEEE:
            bias = tl.dot(rel, pc, input_precision="ieee")
        else:
            bias = tl.dot(rel, pc)
        bias = _round_to(bias, Rel.dtype.element_ty)  # the reference's bias table dtype
        s = tl.where(valid[None, :], s + tl.where(inb[None, :], bias, 0.0), float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + slot[:, None] * s_vn + g * s_vh + od[None, :], mask=mn[:, None], other=0.0)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    if USE_PDL:
        # only now may the next kernel (the split merge) launch: launched from the top, its waiting
        # CTAs sit on the SMs while the splits run (B200, batch 16 / 32: 3% of the call)
        gdc_launch_dependents()
    if SPLITS == 1:
        _decode_store_out(O, Gate, acc, l_i, b, heads, od, mm, s_gt, s_ot, D)
    elif DYN and S0 == 1:
        if ns == 1:  # (large batches: a short context's one split, as without DYN)
            _decode_store_out(O, Gate, acc, l_i, b, heads, od, mm, s_gt, s_ot, D)
        else:
            _decode_store_part(Opart, Lpart, acc, l_i, m_i, b, sp, heads, od, mm, SPLITS, H, D)
    else:
        _decode_store_part(Opart, Lpart, acc, l_i, m_i, b, sp, heads, od, mm, SPLITS, H, D)


@triton.jit
def _decode_store_out(O, Gate, acc, l_i, b, heads, od, mm, s_gt, s_ot, D: tl.constexpr):
    """A request's attention output of one split, gated (``_rel_attn_decode_kernel``)."""
    o = _round_to((acc / l_i[:, None]), O.dtype.element_ty)
    gate = tl.load(Gate + b * s_gt + heads[:, None] * D + od[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
    tl.store(O + b * s_ot + heads[:, None] * D + od[None, :], (o * tl.sigmoid(gate)).to(O.dtype.element_ty),
             mask=mm[:, None])


@triton.jit
def _decode_store_part(Opart, Lpart, acc, l_i, m_i, b, sp, heads, od, mm, SPLITS: tl.constexpr, H: tl.constexpr,
                       D: tl.constexpr):
    """One split's partial output and log-sum-exp (``_rel_attn_combine_kernel`` merges them)."""
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    row = (b * SPLITS + sp) * H + heads
    tl.store(Opart + row[:, None] * D + od[None, :], acc / l_safe[:, None], mask=mm[:, None])
    tl.store(Lpart + row, tl.where(l_i > 0, m_i + tl.log(l_safe), float("-inf")), mask=mm)


@triton.jit
def _combine_splits(Opart, Lpart, Gate, O, s_gt, s_ot, b, h, ns, STRIDE: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                    SP: tl.constexpr):
    """Merge the first ``ns`` (at most SP) split partials of (request b, head h); STRIDE: splits per request in the
    partial buffers."""
    os_ = tl.arange(0, SP)
    sm = os_ < ns
    row = (b * STRIDE + os_) * H + h
    lse = tl.load(Lpart + row, mask=sm, other=float("-inf"))
    w = tl.exp(lse - tl.max(lse, 0))
    w = tl.where(sm, w, 0.0)
    od = tl.arange(0, D)
    o = tl.sum(tl.load(Opart + row[:, None] * D + od[None, :], mask=sm[:, None], other=0.0) * w[:, None], 0) / tl.sum(w, 0)
    o = _round_to(o, O.dtype.element_ty)
    gate = tl.load(Gate + b * s_gt + h * D + od).to(tl.float32)
    tl.store(O + b * s_ot + h * D + od, (o * tl.sigmoid(gate)).to(O.dtype.element_ty))


@triton.jit
def _rel_attn_combine_kernel(Opart, Lpart, Gate, O, s_gt, s_ot,
                             H: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, SP: tl.constexpr, USE_PDL: tl.constexpr,
                             KvIndptr=None, DYN: tl.constexpr = False, S0: tl.constexpr = 1, SP0: tl.constexpr = 1,
                             MINB: tl.constexpr = 1, BLOCK_N: tl.constexpr = 64, Active=None):
    """DYN: the request's split count as the split kernel chose it; at S0 (short contexts) the merge of S0 lanes
    without DYN, value for value (S0 = 1: nothing to merge, the split kernel wrote the output; such a program still
    waits, so the launch ends after the split kernel). ``Active``: see ``active_rows`` (a used row's programs wait)."""
    b = tl.program_id(0).to(tl.int64)
    if Active is not None:
        if tl.load(Active + b) == 0:
            return
    _pdl_wait(USE_PDL)
    h = tl.program_id(1)
    if DYN:
        nblk = tl.cdiv(tl.load(KvIndptr + b + 1) - tl.load(KvIndptr + b), BLOCK_N)
        ns = tl.maximum(tl.minimum(nblk // MINB, SPLITS), S0)
        if ns == S0:
            if S0 > 1:
                _combine_splits(Opart, Lpart, Gate, O, s_gt, s_ot, b, h, S0, SPLITS, H, D, SP0)
        else:
            _combine_splits(Opart, Lpart, Gate, O, s_gt, s_ot, b, h, ns, SPLITS, H, D, SP)
    else:
        _combine_splits(Opart, Lpart, Gate, O, s_gt, s_ot, b, h, SPLITS, SPLITS, H, D, SP)


REL_DECODE_CFG: dict = {}  # batch -> (BLOCK_N, num_warps, num_stages, splits): overrides for tuning and tests
# Key blocks the decode attention prefetches into L2 ahead of its loads (``_rel_attn_decode_kernel``'s PF; 0: off),
# and before its PDL wait (PW), by launch config (num_warps, num_stages) -> (PF, PW).
DECODE_PREFETCH = int(os.environ.get("SIMPLELOOP_DECODE_PREFETCH", "1"))
DECODE_PREFETCH_CFG = {(2, 3): (3, 3), (4, 5): (0, 1)}
for _v in filter(None, os.environ.get("SIMPLELOOP_DECODE_PREFETCH_CFG", "").split(";")):  # "w/s=pf/pw;..." (A/B)
    _k, _p = _v.split("=")
    DECODE_PREFETCH_CFG[tuple(int(u) for u in _k.split("/"))] = tuple(int(u) for u in _p.split("/"))
DECODE_PREFETCH_ARCHS = (9, 10)  # compute capability majors (the same bits on both: tests/test_rel_attn_decode.py)


def _decode_prefetch_args(warps: int, stages: int, elem_size: int) -> dict:
    pf, pw = DECODE_PREFETCH_CFG.get((warps, stages), (0, 0))
    return dict(PF=pf, PW=pw, LINE=128 // elem_size) if pf or pw else {}


@functools.cache
def _decode_prefetch_arch(device_index: int) -> bool:
    return _cc_major(device_index) in DECODE_PREFETCH_ARCHS


@functools.cache
def _decode_prefetch_fits(groups: int, device_index: int) -> bool:
    """On sm_90 the prefetch pays only while a launch's (request, KV head) groups fit DECODE_CTAS_PER_SM per SM (Inkling 2 Mini on H200:
    batch 1-49; batch 16 1.082 -> 1.056 ms of decode attention per step); past that the prefetched blocks compete with
    the resident programs' own loads (batch 64, the 2-warp kernel: 4.02 -> 4.51 ms; batch 256 14.00 -> 14.17)."""
    return _cc_major(device_index) != 9 or groups <= DECODE_CTAS_PER_SM * _num_sms(device_index)


def decode_prefetch(device: torch.device) -> bool:
    """Whether the decode attention prefetches its K / V rows (``DECODE_PREFETCH``). Its prefetch variant also reads
    the tables and the sinks before the PDL wait, so ``SIMPLELOOP_PDL_PRELOAD=0`` (everything after the wait) turns
    it off too."""
    return DECODE_PREFETCH > 0 and T_OPS.PDL_PRELOAD and _decode_prefetch_arch(
        device.index if device.index is not None else torch.cuda.current_device())
# An SM's shared memory (sm_90 / sm_100) and how many CTAs of each launch config it holds (the compiled
# kernels' registers and shared memory, and the wave edges measured on B200 and H200): the 4-warp kernel
# three (136 registers; 39 KB at 3-4 stages, 71 KB at 5-6 with a second staged copy of the 64-key x 128
# bf16 K / V tiles, 103 KB at 7-8), the 2-warp kernel at 3 stages four.
DECODE_SMEM_BYTES = 228 << 10
DECODE_CTAS_PER_SM = 3
DECODE_CTAS_PER_SM_2W = 4
# Split cost model: a wave of programs costs 1 plus 0.5 per key block of a split; merging the
# splits costs 0.9 (the second launch). Fitted on every decode batch class of B200 and H200 at
# 1024-key contexts (the pick is within 3% of the best measured split count). Up to 2% more
# programs than slots still run as one wave (the first programs to finish make room: B200, batch
# 8, 448 programs over 444 slots); 13% more (H200, 448 over 396) take a second one.
DECODE_BLOCK_COST = 0.5
DECODE_MERGE_COST = 0.9
DECODE_WAVE_SLACK = 0.02


@functools.cache
def _decode_splits(groups: int, slots: int, blocks: int) -> int:
    """The split count (1-16) of least cost for ``groups`` (request, KV head) pairs, ``slots``
    resident programs and ``blocks`` key blocks per request (see ``decode_config``)."""
    best, splits = None, 1
    for sp in range(1, 17):
        waves = max(1, math.ceil(groups * sp / slots - DECODE_WAVE_SLACK))
        cost = waves * (1.0 + DECODE_BLOCK_COST * blocks / sp) + (DECODE_MERGE_COST if sp > 1 else 0.0)
        if best is None or cost < best - 1e-9:
            best, splits = cost, sp
    return splits


def decode_config(batch: int, kv_heads: int, head_dim: int, elem_size: int, device: torch.device,
                  window: int | None = None) -> tuple[int, int, int, int]:
    """(BLOCK_N, num_warps, num_stages, splits) of the decode attention.

    The kernel is compute / latency bound, not memory bound (B200, batch 16, 1032-token
    contexts: 26 us per call, 18.5 with every key served from cache), so what counts is how
    many key blocks are in flight and how the programs fill the SMs. A program runs per
    (request, KV head, split); with G = batch x KV heads groups, three regimes:

    * G <= 3 x SMs (one wave of the 4-warp kernel holds every group): 4 warps, the keys split
      to fill the wave. The split count minimises ``waves x (1 + 0.5 x blocks per split)``, plus
      0.9 for the merge launch when there is more than one split (a few programs more than the
      SMs hold add a nearly empty wave: B200, 512 programs over 444 slots cost 15-25% at batch
      8-64); 5 stages once a split has 4 key blocks or more and three CTAs still fit (bf16 at
      head_dim 128; fp32 tiles are twice as large: 3 stages).
    * 3 x SMs < G <= 4 x SMs: 2 warps, 3 stages, no split: one wave of the 2-warp kernel (four
      CTAs per SM) holds every group, and there is no merge launch (B200 batch 56-72, H200 56-64).
    * G > 4 x SMs: 4 warps, 5 stages, no split: several waves whatever the split count, and a
      split only adds programs and the merge launch.

    The choice depends on the batch only (one CUDA graph serves every context length). A split
    costs most at short contexts: with one key block any split config takes about 3 us more than
    one launch, which the second and third regimes avoid. Kernel alone in CUDA graphs (24 / 8
    heads), us per call at 64 / 264 / 776 / 1024 keys of a 1024 window, the earlier rule (3
    stages, about 4 programs per SM) -> this one: B200 batch 8 5.9 / 6.4 / 10.8 / 15.0 -> 5.9 /
    6.2 / 10.6 / 13.0, 16 6.1 / 10.7 / 20.4 / 25.9 -> 6.7 / 9.9 / 16.8 / 19.5, 64 10.6 / 25.4 /
    56.0 / 68.4 -> 8.2 / 22.0 / 51.6 / 62.7, 256 27.4 / 74.1 / 178.0 / 221.8 -> 26.6 / 71.5 /
    155.3 / 186.9; summed over the 35 decode batch classes -4% / -8% / -16% / -18% (H200 in
    docs/design/inkling_kernels.md). Given up: 64-key contexts at batch 16-32 (+0.5-0.6 us, the
    5-stage kernel's fixed cost at one key block)."""
    hit = REL_DECODE_CFG.get(batch)
    if hit:
        return hit
    block_n = 64 if head_dim <= 128 else 32
    sms = _num_sms(device.index if device.index is not None else torch.cuda.current_device())
    groups = batch * kv_heads
    blocks = cdiv(min(window or 1024, 4096), block_n)
    tile = 2 * block_n * head_dim * elem_size  # one staged K tile + one V tile
    small_tiles = DECODE_CTAS_PER_SM * (2 * tile + (8 << 10)) <= DECODE_SMEM_BYTES
    if groups <= DECODE_CTAS_PER_SM * sms:
        splits = _decode_splits(groups, DECODE_CTAS_PER_SM * sms, blocks)
        # the second staged copy pays from about 4 key blocks per split (batch 1-8 run 1-3: 3 stages)
        return block_n, 4, 5 if small_tiles and blocks >= 4 * splits else 3, splits
    if small_tiles and groups <= DECODE_CTAS_PER_SM_2W * sms:
        return block_n, 2, 3, 1
    return block_n, 4, 5 if small_tiles and blocks >= 4 else 3, 1


def rel_attn_decode(
    q: torch.Tensor, rel: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, rel_proj: torch.Tensor,
    sinks: torch.Tensor, gate: torch.Tensor, *, kv_indices, kv_indptr, kv_pos0, q_pos0, scale: float,
    window: int | None, splits: int | None = None, active: torch.Tensor | None = None, **_,
) -> torch.Tensor:
    """One query per request. q [B, H, D], rel [B, H, d_rel] contiguous; sinks [B, H] and
    gate [B, H * D] may be row-strided. Returns sigmoid(gate) * attention, [B, H * D].
    ``splits`` overrides the launch config's KV split count (``decode_config``). ``active``:
    ``ForwardBatch.active_rows`` (see ``active_rows``)."""
    b, h, d = q.shape
    hkv = k_buf.shape[1]
    dr = rel.shape[-1]
    out = torch.empty(b, h * d, dtype=q.dtype, device=q.device)
    ieee = q.dtype == torch.float32
    block_n, warps, stages, cfg_splits = decode_config(b, hkv, d, q.element_size(), q.device, window)
    full = splits is None and window is None and DECODE_DYN_MINB > 0
    dyn = full and cfg_splits > 1 and b * hkv <= DECODE_DYN_MAX_GROUPS
    big = (full and b * hkv > DECODE_DYN_MAX_GROUPS and DECODE_DYN_BIG_MINB > 0
           and DECODE_DYN_BIG_SPLITS > cfg_splits)
    minb = DECODE_DYN_MINB if dyn else DECODE_DYN_BIG_MINB
    if splits is None:
        splits = (max(cfg_splits, dyn_grid_splits(b * hkv, q.device)) if dyn else DECODE_DYN_BIG_SPLITS if big
                  else cfg_splits)
    if dyn and q.element_size() == 2:
        stages = max(stages, DECODE_DYN_STAGES)  # (the pipeline's depth: the same operations, the same values)
    dyn = dyn or big
    act = active_rows(active)
    if splits > 1:
        opart = torch.empty(b * splits * h, d, dtype=torch.float32, device=q.device)
        lpart = torch.empty(b * splits * h, dtype=torch.float32, device=q.device)
    else:
        opart = lpart = out
    _rel_attn_decode_kernel[(b, hkv, splits)](
        q, rel, k_buf, v_buf, rel_proj, sinks, gate, out, opart, lpart,
        kv_indices, kv_indptr, kv_pos0, q_pos0,
        k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1), rel_proj.stride(0),
        sinks.stride(0), gate.stride(0), out.stride(0), scale, rel_proj.shape[1],
        H=h, WINDOW=window or 0, GROUP=h // hkv, GP=max(16, _p2(h // hkv)), D=d, DR=dr, DRP=max(16, _p2(dr)),
        BLOCK_N=block_n, SPLITS=splits, IEEE=ieee, num_warps=warps, num_stages=stages,
        **(dict(DYN=True, S0=cfg_splits, MINB=minb) if dyn else {}),
        **(_decode_prefetch_args(warps, stages, k_buf.element_size()) if decode_prefetch(q.device) and
           _decode_prefetch_fits(b * hkv, q.device.index if q.device.index is not None else torch.cuda.current_device())
           else {}), Active=act, **pdl(q),
    )
    if splits > 1:
        extra = dict(KvIndptr=kv_indptr, DYN=True, S0=cfg_splits, SP0=_p2(cfg_splits), MINB=minb,
                     BLOCK_N=block_n) if dyn else {}
        _rel_attn_combine_kernel[(b, h)](opart, lpart, gate, out, gate.stride(0), out.stride(0),
                                         H=h, D=d, SPLITS=splits, SP=_p2(splits), num_warps=4, Active=act, **extra,
                                         **pdl(opart))
    return out


# Full-attention layers at long contexts (``_rel_attn_decode_kernel``'s DYN): the configured split count suits the
# 1024-key windows (``decode_config``); a full layer's request with more than S0 x DECODE_DYN_MINB key blocks is split
# further, one split per DECODE_DYN_MINB blocks, up to DECODE_DYN_MAX_SPLITS, for batches of at most
# DECODE_DYN_MAX_GROUPS (request, KV head) pairs. One CUDA graph per batch still serves every context length (the
# count is chosen on the device); short contexts run as before, value for value. B200, 24 / 8 heads, us per call at
# the configured count -> 48 splits: batch 1, 32k keys 115 -> 86, 128k 277 -> 160, 1M 1755 -> 834; batch 4, 128k
# 604 -> 436; batch 8, 8k 124 -> 112, 32k 328 -> 243, 128k 1176 -> 756; batch 16 and 32 gained 0-4% (left as they
# were). 0: off.
DECODE_DYN_MINB = int(os.environ.get("SIMPLELOOP_DECODE_DYN_MINB", "8"))
DECODE_DYN_MAX_SPLITS = 55
DECODE_DYN_MAX_GROUPS = 64
# The grid's split count: as many as DECODE_DYN_WAVES waves of the 4-warp kernel hold (at most DECODE_DYN_MAX_SPLITS).
# Round 9's 48 for every batch left a partial last wave; B200, us per call, 48 -> this count: batch 1 (55) at 128k /
# 256k keys 139.9 / 218.0 -> 135.6 / 212.6; batch 2 (55) 222.9 / 380.5 -> 212.8 / 358.0; batch 4 (27) 374.3 / 679.4
# -> 357.2 / 647.4; batch 8 (13) at 32k 221.2 -> 212.7, 256k 1260 -> 1244. One wave was slower from batch 4 (batch 4,
# 13 splits: 471.9 at 128k); at batch 2 one wave (27) was 2-3% faster at 32k-128k (208.2 at 128k), level at 256k.
DECODE_DYN_WAVES = 2


def dyn_grid_splits(groups: int, device: torch.device) -> int:
    """The DYN grid's split count for ``groups`` (request, KV head) pairs (``DECODE_DYN_WAVES``)."""
    sms = _num_sms(device.index if device.index is not None else torch.cuda.current_device())
    return max(1, min(DECODE_DYN_MAX_SPLITS, DECODE_DYN_WAVES * DECODE_CTAS_PER_SM * sms // groups))
# ... and 5 pipeline stages (bf16; a second staged copy of the K / V tiles), which pay once splits are long: B200, us
# per call with the run-time split count, 3 -> 5 stages: batch 1, 128k keys 168 -> 144, 1M 849 -> 684; batch 4, 128k
# 448 -> 386; batch 8, 32k 253 -> 226, 256k 1456 -> 1259; 1k-8k keys level (bit-identical outputs).
DECODE_DYN_STAGES = 5
# Larger batches (more than DECODE_DYN_MAX_GROUPS pairs, whose configured count of 1-3 splits suits the 1024-key
# windows) split a full layer's request one way per DECODE_DYN_BIG_MINB key blocks (2048 keys), up to
# DECODE_DYN_BIG_SPLITS, so a request below (S0 + 1) x 2048 keys runs as before, value for value (one split writes
# its output in the split kernel), and a long request no longer streams its whole context in one program while the
# shorter ones are done (the offline backlog's tail: 64 requests of 8-32k keys). B200, us per call, lengths uniform
# in [L/4, L], configured launch -> this: batch 64 at L = 32k 1385 -> 966, 16k 704 -> 549; batch 48 at 32k 901 -> 645;
# batch 32 575 -> 481; batch 16 352 -> 296. The configured warps and stages stay: 4 warps instead of the 2 of batches
# 56-74 (6% faster) split a block's row sums across other warps and changed short contexts' values; 5 stages instead
# of their 3 (batch 64 at 32k: 880) cost 1024-token contexts at batch 64 1.5% of decode throughput. 0: off.
DECODE_DYN_BIG_MINB = int(os.environ.get("SIMPLELOOP_DECODE_DYN_BIG_MINB", "32"))
DECODE_DYN_BIG_SPLITS = int(os.environ.get("SIMPLELOOP_DECODE_DYN_BIG_SPLITS", "12"))


# ===================================================================== MoE
@triton.jit
def _router_topk_kernel(Logits, Bias, Ids, Wts, E, s_lt, route_scale,
                        TOPK: tl.constexpr, TOPKP: tl.constexpr, EP: tl.constexpr, HAS_BIAS: tl.constexpr, USE_PDL: tl.constexpr,
                        Active=None):
    """``Active`` (uint8 [T], ``router_topk``'s ``active``): a row where it is 0 is routed from zero logits."""
    if Active is not None:  # (written before the forward: read before the wait, ``active_rows``)
        live = tl.load(Active + tl.program_id(0)) != 0
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    oe = tl.arange(0, EP)
    em = oe < E
    lm = em  # (the logits read)
    if Active is not None:
        lm = em & live
    s = tl.sigmoid(tl.load(Logits + t * s_lt + oe, mask=lm, other=0.0))
    ch = s
    if HAS_BIAS:
        ch = s + tl.load(Bias + oe, mask=em, other=0.0)
    ch = tl.where(em, ch, float("-inf"))
    ok = tl.arange(0, TOPKP)
    wv = tl.zeros([TOPKP], tl.float32)
    iv = tl.zeros([TOPKP], tl.int32)
    for k in tl.static_range(TOPK):
        idx = tl.argmax(ch, 0)
        sel = oe == idx
        wv = tl.where(ok == k, tl.sum(tl.where(sel, s, 0.0), 0), wv)
        iv = tl.where(ok == k, idx, iv)
        ch = tl.where(sel, float("-inf"), ch)
    km = ok < TOPK
    tl.store(Ids + t * TOPK + ok, iv, mask=km)
    tl.store(Wts + t * TOPK + ok, wv / (tl.sum(wv, 0) + 1e-20) * route_scale, mask=km)


def router_topk(logits: torch.Tensor, bias: torch.Tensor | None, top_k: int, scale: float,
                active: torch.Tensor | None = None):
    """``layers.moe.sigmoid_topk_route`` after its GEMM: ids [T, k] int32, weights fp32.

    ``active`` (``ForwardBatch.active_rows``: bool [T] on the device, or None: every row): a row where it is False is
    routed from zero logits, whatever its row of ``logits`` holds (a masked forward may leave it unwritten,
    ``active_rows``: NaN picks no expert, or one past E when the expert count is no power of two), so its experts
    are valid ones; a used row's route is the one without the mask, bit for bit."""
    t, e = logits.shape
    ids = torch.empty(t, top_k, dtype=torch.int32, device=logits.device)
    w = torch.empty(t, top_k, dtype=torch.float32, device=logits.device)
    _router_topk_kernel[(t,)](logits, bias if bias is not None else logits, ids, w, e, logits.stride(0), float(scale),
                              TOPK=top_k, TOPKP=_p2(top_k), EP=_p2(e), HAS_BIAS=bias is not None,
                              Active=active_rows(active), num_warps=4, **pdl(logits))
    return ids, w


@triton.jit
def _moe_count_kernel(Ids, Cursor, ExpertIds, SortedIds, tk, cap, nblk,
                      E: tl.constexpr, EP: tl.constexpr, BM: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
                      BMP: tl.constexpr):
    _pdl_wait(USE_PDL)
    oe = tl.arange(0, EP)
    counts = tl.zeros([EP], tl.int32)
    for i0 in range(0, tk, BLOCK):
        oi = i0 + tl.arange(0, BLOCK)
        e = tl.load(Ids + oi, mask=oi < tk, other=EP)
        counts += tl.sum((e[:, None] == oe[None, :]).to(tl.int32), 0)
    padded = (counts + BM - 1) // BM * BM
    pad_end = tl.cumsum(padded, 0)
    start = pad_end - padded
    tl.store(Cursor + oe, start, mask=oe < E)
    # sentinels only in each segment's last block, past its rows (blocks after the last
    # segment name expert E and are skipped whole): the cost does not grow with BM * E
    om = tl.arange(0, BMP)  # BM rounded up to a power of two
    tail = start[:, None] + (padded - BM)[:, None] + om[None, :]
    tl.store(SortedIds + tail, tk, mask=(oe < E)[:, None] & (padded > 0)[:, None] & (tail >= (start + counts)[:, None])
             & (om < BM)[None, :])
    pad_end = tl.where(oe < E, pad_end, 2147483647)
    for b0 in range(0, nblk, BLOCK):
        ob = b0 + tl.arange(0, BLOCK)
        e_of = tl.sum((pad_end[None, :] <= (ob * BM)[:, None]).to(tl.int32), 1)
        tl.store(ExpertIds + ob, tl.minimum(e_of, E), mask=ob < nblk)


@triton.jit
def _moe_align_small_kernel(Ids, ExpertIds, SortedIds, tk, cap, nblk,
                            E: tl.constexpr, EP: tl.constexpr, BM: tl.constexpr, BLOCK: tl.constexpr,
                            USE_PDL: tl.constexpr, BMP: tl.constexpr):
    """``_moe_count_kernel`` + the placement in one program (decode sizes): each row's
    rank within its expert counts the earlier rows of that expert (deterministic order,
    as the parallel prefill path), so no second launch and no atomics."""
    _pdl_wait(USE_PDL)
    oe = tl.arange(0, EP)
    counts = tl.zeros([EP], tl.int32)
    for i0 in range(0, tk, BLOCK):
        oi = i0 + tl.arange(0, BLOCK)
        e = tl.load(Ids + oi, mask=oi < tk, other=EP)
        counts += tl.sum((e[:, None] == oe[None, :]).to(tl.int32), 0)
    padded = (counts + BM - 1) // BM * BM
    pad_end = tl.cumsum(padded, 0)
    start = pad_end - padded
    om = tl.arange(0, BMP)  # BM rounded up to a power of two
    tail = start[:, None] + (padded - BM)[:, None] + om[None, :]
    tl.store(SortedIds + tail, tk, mask=(oe < E)[:, None] & (padded > 0)[:, None] & (tail >= (start + counts)[:, None])
             & (om < BM)[None, :])
    pad_end = tl.where(oe < E, pad_end, 2147483647)
    for b0 in range(0, nblk, BLOCK):
        ob = b0 + tl.arange(0, BLOCK)
        e_of = tl.sum((pad_end[None, :] <= (ob * BM)[:, None]).to(tl.int32), 1)
        tl.store(ExpertIds + ob, tl.minimum(e_of, E), mask=ob < nblk)
    seen = tl.zeros([EP], tl.int32)
    for i0 in range(0, tk, BLOCK):
        oi = i0 + tl.arange(0, BLOCK)
        m = oi < tk
        e = tl.load(Ids + oi, mask=m, other=EP)
        hot = (e[:, None] == oe[None, :]).to(tl.int32)
        rank = tl.sum(hot * (tl.cumsum(hot, 0) - 1 + seen[None, :]), 1)
        dst = tl.sum(hot * start[None, :], 1) + rank
        tl.store(SortedIds + dst, oi, mask=m)
        seen += tl.sum(hot, 0)


ALIGN_SMALL_MAX = 1024


@triton.jit
def _moe_scatter_kernel(Ids, Cursor, SortedIds, tk, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    oi = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = oi < tk
    e = tl.load(Ids + oi, mask=m, other=0)
    dst = tl.atomic_add(Cursor + e, 1, mask=m)
    tl.store(SortedIds + dst, oi, mask=m)


@triton.jit
def _moe_hist_kernel(Ids, Partial, tk, CH: tl.constexpr, EP: tl.constexpr, BC: tl.constexpr, USE_PDL: tl.constexpr):
    """Expert histogram of assignments [g * CH, (g + 1) * CH) -> Partial[g]."""
    _pdl_wait(USE_PDL)
    g = tl.program_id(0)
    oe = tl.arange(0, EP)
    counts = tl.zeros([EP], tl.int32)
    for i0 in range(0, CH, BC):
        i = g * CH + i0 + tl.arange(0, BC)
        e = tl.load(Ids + i, mask=i < tk, other=EP)
        counts += tl.sum((e[:, None] == oe[None, :]).to(tl.int32), 0)
    tl.store(Partial + g * EP + oe, counts)


@triton.jit
def _moe_offsets_kernel(Partial, Base, ExpertIds, G, nblk, E: tl.constexpr, EP: tl.constexpr, GP: tl.constexpr,
                        BM: tl.constexpr, BC: tl.constexpr, USE_PDL: tl.constexpr):
    """Expert segments (padded to BM) from the chunk histograms; Base[g, e] = where chunk
    g's first row of expert e goes (deterministic order: chunk, then position)."""
    _pdl_wait(USE_PDL)
    oe = tl.arange(0, EP)
    og = tl.arange(0, GP)
    part = tl.load(Partial + og[:, None] * EP + oe[None, :], mask=(og < G)[:, None], other=0)
    counts = tl.sum(part, 0)
    padded = (counts + BM - 1) // BM * BM
    end = tl.cumsum(padded, 0)
    start = end - padded
    tl.store(Base + og[:, None] * EP + oe[None, :], start[None, :] + tl.cumsum(part, 0) - part, mask=(og < G)[:, None])
    end = tl.where(oe < E, end, 2147483647)
    for b0 in range(0, nblk, BC):
        ob = b0 + tl.arange(0, BC)
        e_of = tl.sum((end[None, :] <= (ob * BM)[:, None]).to(tl.int32), 1)
        tl.store(ExpertIds + ob, tl.minimum(e_of, E), mask=ob < nblk)


@triton.jit
def _moe_place_kernel(Ids, Base, SortedIds, tk, CH: tl.constexpr, EP: tl.constexpr, BC: tl.constexpr,
                      USE_PDL: tl.constexpr):
    """Rows of chunk g at Base[g, e] + their rank among the chunk's rows of expert e."""
    _pdl_wait(USE_PDL)
    g = tl.program_id(0)
    oe = tl.arange(0, EP)
    run = tl.load(Base + g * EP + oe)
    for i0 in range(0, CH, BC):
        i = g * CH + i0 + tl.arange(0, BC)
        im = i < tk
        e = tl.load(Ids + i, mask=im, other=EP)
        oh = (e[:, None] == oe[None, :]).to(tl.int32)
        dst = tl.sum(oh * (tl.cumsum(oh, 0) - 1 + run[None, :]), 1)
        tl.store(SortedIds + dst, i, mask=im)
        run += tl.sum(oh, 0)


@triton.jit
def _align_count_kernel(Ids, Counts, Rank, tk, E: tl.constexpr, EP: tl.constexpr, BLOCK: tl.constexpr,
                        USE_PDL: tl.constexpr):
    """BLOCK assignments: their count per expert added to Counts (one atomic per expert and
    program) and each one's rank among its expert's rows (the atomic's base plus the earlier
    assignments of this program)."""
    _pdl_wait(USE_PDL)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < tk
    e = tl.load(Ids + i, mask=m, other=EP)
    oe = tl.arange(0, EP)
    hot = (e[:, None] == oe[None, :]).to(tl.int32)
    local = tl.sum(hot, 0)
    base = tl.atomic_add(Counts + oe, local, mask=(oe < E) & (local > 0))
    base = tl.where(local > 0, base, 0)
    tl.store(Rank + i, tl.sum(hot * (tl.cumsum(hot, 0) - hot + base[None, :]), 1), mask=m)


@triton.jit
def _align_offsets_kernel(Counts, Start, ExpertIds, SortedIds, tk, nblk, E: tl.constexpr, EP: tl.constexpr,
                          BM: tl.constexpr, NBP: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
                          BMP: tl.constexpr):
    """One program: segments padded to BM (Start), the sentinel tk in each segment's padding
    rows (all in its last block), each block's expert (E past the last segment: each expert
    writes its own, at most NBP blocks); the counters reset for the next call. Launched with
    no more threads than experts: with 8 warps over E = 128, the per-expert vectors are
    replicated across threads and their broadcast to [E, BM] lost the experts >= 64
    (Triton 3.9, H200: their padding sentinels were never written)."""
    _pdl_wait(USE_PDL)
    oe = tl.arange(0, EP)
    em = oe < E
    counts = tl.load(Counts + oe, mask=em, other=0)
    # with more threads than experts the counts are replicated across warps: every copy is read before any thread
    # resets them (the race of trtllm_moe._bmm_offsets_kernel; very likely the H200 failure described above)
    tl.debug_barrier()
    tl.store(Counts + oe, tl.zeros([EP], tl.int32), mask=em)
    nb = (counts + BM - 1) // BM
    b0e = tl.cumsum(nb, 0) - nb
    start = b0e * BM
    tl.store(Start + oe, start, mask=em)
    om = tl.arange(0, BMP)  # BM rounded up to a power of two
    tail = start[:, None] + (nb * BM - BM)[:, None] + om[None, :]
    tl.store(SortedIds + tail, tk, mask=em[:, None] & (nb > 0)[:, None] & (tail >= (start + counts)[:, None])
             & (om < BM)[None, :])
    oj = tl.arange(0, NBP)
    tl.store(ExpertIds + b0e[:, None] + oj[None, :], tl.broadcast_to(oe[:, None], (EP, NBP)),
             mask=em[:, None] & (oj[None, :] < nb[:, None]))
    used = tl.sum(nb, 0)
    for b0 in range(0, nblk, BLOCK):
        ob = b0 + tl.arange(0, BLOCK)
        tl.store(ExpertIds + ob, tl.full([BLOCK], E, tl.int32), mask=(ob >= used) & (ob < nblk))


@triton.jit
def _align_place_kernel(Ids, Rank, Start, SortedIds, tk, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < tk
    e = tl.load(Ids + i, mask=m, other=0)
    tl.store(SortedIds + tl.load(Start + e, mask=m, other=0) + tl.load(Rank + i, mask=m, other=0), i, mask=m)


PARALLEL_ALIGN_MIN = 4096
ATOMIC_ALIGN_MIN = 64  # below: one program (_moe_align_small_kernel) is as fast as three launches
# blocks of one expert on the atomic path (a constant: no compile per batch shape); its rows are at
# most the batch's tokens. From PARALLEL_ALIGN_MIN assignments the atomic path still runs while an
# expert's rows fit (H200, Inkling 2 Mini's 44 NVFP4 calls of a forward on real text: 512-1024 tokens
# 0.8-1.0 ms faster than the chunked path, 1024-3072 with 64-row blocks 1.1-1.4 ms, 4096-8192 level; B200,
# one call at 512-2048 tokens: 8.6-9.0 against 23-26 us); past that the chunked one.
ALIGN_MAX_BLOCKS_PER_EXPERT = 64


def align_parallel(tk: int, rows_max: int, block_m: int) -> bool:
    """moe_align takes the chunked (parallel, ordered) path: many assignments whose expert rows
    exceed the atomic path's blocks per expert."""
    return tk >= PARALLEL_ALIGN_MIN and cdiv(rows_max, block_m) > ALIGN_MAX_BLOCKS_PER_EXPERT


def align_path(tk: int, rows_max: int, block_m: int, atomic: bool) -> str:
    """The path ``moe_align`` takes for ``tk`` assignments of at most ``rows_max`` rows per expert:
    "parallel" (chunked, ordered), "atomic", "small" (one program, ordered) or "count" (count, then
    an atomic scatter). ``atomic``: the expert counters may be used (eager, or captured after the
    warm-up). The atomic path writes at most ALIGN_MAX_BLOCKS_PER_EXPERT blocks per expert; an expert
    that may need more goes elsewhere (top-8 Inkling never does below PARALLEL_ALIGN_MIN: its experts
    hold under 512 rows; top-k <= 4 models can)."""
    fits = cdiv(rows_max, block_m) <= ALIGN_MAX_BLOCKS_PER_EXPERT
    if tk >= PARALLEL_ALIGN_MIN and (not atomic or not fits):
        return "parallel"
    if tk >= ATOMIC_ALIGN_MIN and atomic and fits:
        return "atomic"
    return "small" if tk <= ALIGN_SMALL_MAX else "count"


def moe_align(ids: torch.Tensor, block_m: int, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Same contract as ``fused_moe_triton.moe_align``, without a sort. Tiny batches: one
    program; decode sizes: per-program expert counts with one atomic per expert, segment
    offsets in one program, then a parallel placement (rows of an expert in no particular
    order across programs: no row's result depends on it; B200, 1-2k assignments: one
    program took 17-55 us), also prefill while an expert's rows fit its blocks; past that
    (``align_parallel``): chunk histograms, segment offsets and a placement by prefix counts
    (parallel over chunks, deterministic)."""
    flat = ids.reshape(-1)
    tk = flat.numel()
    dev = flat.device
    rows_max = ids.shape[0] if ids.dim() == 2 else tk  # rows of one expert (top-k experts are distinct)
    # the atomic path's expert counters, zero between calls (``_align_offsets_kernel`` resets them): None while
    # capturing before their first eager use (the warm-up forward runs first), then another path
    counts = lane_scratch("moe_align", dev, (num_experts,), torch.int32) if dev.type == "cuda" else None
    # sum over experts of ceil(count / block_m) <= tk // block_m + (non-empty experts):
    # decode grids get one block per routed expert instead of one per expert
    nblk = tk // block_m + min(num_experts, tk)
    cap = nblk * block_m
    path = align_path(tk, rows_max, block_m, counts is not None)
    if path == "parallel":
        ch, ep = max(512, _p2(cdiv(tk, 128))), _p2(num_experts)  # <= 128 chunks
        g = cdiv(tk, ch)
        sorted_ids = torch.full((cap,), tk, dtype=torch.int32, device=dev)
        expert_ids = torch.empty(nblk, dtype=torch.int32, device=dev)
        partial = torch.empty(g, ep, dtype=torch.int32, device=dev)
        base = torch.empty(g, ep, dtype=torch.int32, device=dev)
        _moe_hist_kernel[(g,)](flat, partial, tk, CH=ch, EP=ep, BC=128, num_warps=4, **pdl(flat))
        _moe_offsets_kernel[(1,)](partial, base, expert_ids, g, nblk, E=num_experts, EP=ep, GP=_p2(g), BM=block_m,
                                  BC=128, num_warps=8, **pdl(flat))
        _moe_place_kernel[(g,)](flat, base, sorted_ids, tk, CH=ch, EP=ep, BC=128, num_warps=4, **pdl(flat))
        return sorted_ids, expert_ids
    sorted_ids = torch.empty(cap, dtype=torch.int32, device=dev)
    expert_ids = torch.empty(nblk, dtype=torch.int32, device=dev)
    if path == "atomic":
        rank = torch.empty(tk, dtype=torch.int32, device=dev)
        start = torch.empty(num_experts, dtype=torch.int32, device=dev)
        ep = _p2(num_experts)
        _align_count_kernel[(cdiv(tk, 128),)](flat, counts, rank, tk, E=num_experts, EP=ep, BLOCK=128,
                                                     num_warps=4, **pdl(flat))
        _align_offsets_kernel[(1,)](counts, start, expert_ids, sorted_ids, tk, nblk, E=num_experts, EP=ep, BM=block_m,
                                    NBP=ALIGN_MAX_BLOCKS_PER_EXPERT, BLOCK=128, BMP=_p2(block_m),
                                    num_warps=max(1, min(4, ep // 32)), **pdl(flat))
        _align_place_kernel[(cdiv(tk, 1024),)](flat, rank, start, sorted_ids, tk, BLOCK=1024, num_warps=4,
                                                      **pdl(flat))
        return sorted_ids, expert_ids
    if path == "small":
        _moe_align_small_kernel[(1,)](flat, expert_ids, sorted_ids, tk, cap, nblk, E=num_experts, EP=_p2(num_experts),
                                      BM=block_m, BLOCK=128, BMP=_p2(block_m), num_warps=8, **pdl(flat))
        return sorted_ids, expert_ids
    cursor = torch.empty(num_experts, dtype=torch.int32, device=dev)
    _moe_count_kernel[(1,)](flat, cursor, expert_ids, sorted_ids, tk, cap, nblk,
                            E=num_experts, EP=_p2(num_experts), BM=block_m, BLOCK=128, BMP=_p2(block_m), num_warps=8,
                            **pdl(flat))
    _moe_scatter_kernel[(cdiv(tk, 1024),)](flat, cursor, sorted_ids, tk, BLOCK=1024, num_warps=4, **pdl(flat))
    return sorted_ids, expert_ids


def warm_up_align(device, num_experts: int, top_k: int, max_tokens: int, block_rows, min_tokens: int = 1) -> int:
    """Run ``moe_align`` eagerly once per kernel configuration that forwards of ``min_tokens`` to ``max_tokens`` tokens
    take (the path, the block size ``block_rows(tk)`` for tk routed rows, the chunked path's chunk and program counts),
    on synthetic routing (top_k distinct experts per token), so that its kernels are built at start-up: the start-up's
    own runs reach the small sizes only (H200, Inkling 2 Mini on a cold Triton cache: 128-row blocks, and the chunked
    path past 8192 tokens, built at a server's first long prompts, 0.5-0.9 s each). ``jit_variants`` compiles the
    other classes of their token counts. Outputs are discarded; the expert counters end at zero, as after any call.
    Returns the calls run."""
    if max_tokens < min_tokens or top_k > num_experts:
        return 0
    seen = set()
    for t in range(max(1, min_tokens), max_tokens + 1):
        tk = t * top_k
        bm = block_rows(tk)
        path = align_path(tk, t, bm, True)
        key = (path, bm)
        if path == "parallel":
            ch = max(512, _p2(cdiv(tk, 128)))
            key += (ch, _p2(cdiv(tk, ch)))
        if key in seen:
            continue
        seen.add(key)
        rows = torch.arange(t, dtype=torch.int32, device=device)[:, None] * top_k
        moe_align((rows + torch.arange(top_k, dtype=torch.int32, device=device)) % num_experts, bm, num_experts)
    torch.cuda.synchronize(device)
    return len(seen)


@triton.jit
def _dot(a, b, IEEE: tl.constexpr):
    if IEEE:  # fp32 inputs: no tf32 rounding
        r = tl.dot(a, b, input_precision="ieee")
    else:
        r = tl.dot(a, b)
    return r


@triton.jit
def _kxn_tile(B, e, offs_n, mask_n, k0, K, s_be, s_bn, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    """[BLOCK_K, BLOCK_N] tile of expert e's weight^T."""
    k = k0 + tl.arange(0, BLOCK_K)
    m = (k < K)[:, None] & mask_n[None, :]
    rows = e.to(tl.int64) * s_be + offs_n[None, :].to(tl.int64) * s_bn
    return tl.load(B + rows + k[:, None], mask=m, other=0.0)


@triton.jit
def _moe_gemm_act(
    A, B, C, SortedIds, ExpertIds, N, K, num_valid, num_experts,
    stride_am, s_be, s_bn, stride_cm, gate_cap, up_cap,
    TOP_K: tl.constexpr, IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr,
):
    """h = softcap(g) * sigmoid(g) * softcap(u) for [g | u] = x @ w13[e]^T (N = I)."""
    _pdl_wait(USE_PDL)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(ExpertIds + pid_m)
    if e >= num_experts:
        return
    ids = tl.load(SortedIds + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    mask_m = ids < num_valid
    a_row = A + (ids // TOP_K)[:, None].to(tl.int64) * stride_am
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    dt = A.dtype.element_ty
    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_row + (k0 + offs_k)[None, :], mask=mask_m[:, None] & ((k0 + offs_k) < K)[None, :], other=0.0)
        acc_g += _dot(a, _kxn_tile(B, e, offs_n, mask_n, k0, K, s_be, s_bn, BLOCK_K, BLOCK_N), IEEE)
        acc_u += _dot(a, _kxn_tile(B, e, offs_n + N, mask_n, k0, K, s_be, s_bn, BLOCK_K, BLOCK_N), IEEE)
    g = _round_to(acc_g, dt)  # the reference rounds gate_up to the dtype
    u = _round_to(acc_u, dt)
    h = (_tanh_f32(g / gate_cap) * gate_cap) * tl.sigmoid(g) * (_tanh_f32(u / up_cap) * up_cap)
    tl.store(C + ids[:, None].to(tl.int64) * stride_cm + offs_n[None, :], h.to(C.dtype.element_ty),
             mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _moe_gemm_down(
    A, B, C, SortedIds, ExpertIds, TopkW, N, K, num_valid, num_experts,
    stride_am, s_be, s_bn, stride_cm,
    IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr,
):
    """C[i] = round(h[i] @ w2[e]^T) * topk_weight[i] (fp32), i = assignment index."""
    _pdl_wait(USE_PDL)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(ExpertIds + pid_m)
    if e >= num_experts:
        return
    ids = tl.load(SortedIds + pid_m * BLOCK_M + tl.arange(0, BLOCK_M))
    mask_m = ids < num_valid
    a_row = A + ids[:, None].to(tl.int64) * stride_am
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    dt = A.dtype.element_ty
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_row + (k0 + offs_k)[None, :], mask=mask_m[:, None] & ((k0 + offs_k) < K)[None, :], other=0.0)
        acc += _dot(a, _kxn_tile(B, e, offs_n, mask_n, k0, K, s_be, s_bn, BLOCK_K, BLOCK_N), IEEE)
    w = tl.load(TopkW + ids, mask=mask_m, other=0.0)
    acc = _round_to(acc, dt) * w[:, None]  # bf16 GEMM output, then the weight
    tl.store(C + ids[:, None].to(tl.int64) * stride_cm + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


def moe_experts(
    x: torch.Tensor, router_w: torch.Tensor, router_b: torch.Tensor | None, top_k: int, route_scale: float,
    w13: torch.Tensor, w2: torch.Tensor, gate_cap: float, up_cap: float, active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inkling MoE with dense experts (w13 [E, 2I, H]: gate rows, then up rows;
    w2 [E, H, I]) without the top-k sum: fp32 [T, top_k, H] (weights applied). ``active``: ``router_topk``'s (the
    rows not used take valid experts whatever x holds there; their outputs are computed, and not used)."""
    t = x.shape[0]
    ids, w = router_topk(torch.nn.functional.linear(x.float(), router_w), router_b, top_k, route_scale, active)
    tk = t * top_k
    block_m = 16 if tk <= 1024 else 64
    num_e, rows13, k13 = w13.shape
    _, hid, inter = w2.shape
    assert w13.is_contiguous() and w2.is_contiguous()
    sorted_ids, expert_ids = moe_align(ids, block_m, num_e)
    h = torch.empty(tk, inter, dtype=x.dtype, device=x.device)
    ieee = x.dtype == torch.float32
    bn, bk, nw, ns = moe_tiles(block_m, "act")
    _moe_gemm_act[(expert_ids.numel(), cdiv(inter, bn))](
        x, w13, h, sorted_ids, expert_ids, inter, k13, tk, num_e,
        x.stride(0), w13.stride(0), w13.stride(1), h.stride(0), float(gate_cap), float(up_cap),
        TOP_K=top_k, IEEE=ieee, BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns, **pdl(x),
    )
    down = torch.empty(tk, hid, dtype=torch.float32, device=x.device)
    bn, bk, nw, ns = moe_tiles(block_m, "down")
    _moe_gemm_down[(expert_ids.numel(), cdiv(hid, bn))](
        h, w2, down, sorted_ids, expert_ids, w.reshape(-1), hid, inter, tk, num_e,
        h.stride(0), w2.stride(0), w2.stride(1), down.stride(0),
        IEEE=ieee, BLOCK_M=block_m, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=ns, **pdl(h),
    )
    return down.view(t, top_k, -1)


# (block_m, gemm) -> (BLOCK_N, BLOCK_K, num_warps, num_stages); overridable for tuning
MOE_TILES: dict = {}


def moe_tiles(block_m: int, which: str) -> tuple[int, int, int, int]:
    hit = MOE_TILES.get((block_m, which)) or MOE_TILES.get(block_m)
    if hit:
        return hit
    return (64, 64, 4, 3) if block_m <= 16 else (128, 64, 4, 3)
