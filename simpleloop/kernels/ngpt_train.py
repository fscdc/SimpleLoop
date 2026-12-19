"""Triton kernels of the training forward and backward of Dory's nGPT ops (``train/ngpt.py``): the rope + q / k
normalisation, the slerp residual, the gated output norm, and the MLP activation's backward.

Each kernel computes the reference formula of ``models/dory.py`` (forward) or autograd's gradient of it (backward,
recomputed from the Function's saved inputs) with the reference's roundings (``triton_ops._round_to``) and no product
fused into an add (``enable_fp_fusion=False``): the reference's operations, up to the order of the row reductions. A
scale's gradient (when it trains) is summed per program into a [programs, width] fp32 buffer, which the launcher sums
(deterministic for a given GPU).

Rope + q / k norms: a program takes a block of tokens of one head (a query head with its ``sqk`` scale, or a key head):
the neox rope (``RotaryEmbedding._apply_rope``), the per-head ``justnorm`` and the query scaling; everything stays in
registers (a head is 256 values). B200, Dory1.0-4B's 16 + 4 heads of 256 at 16k tokens: forward 75 us, backward 117 us
(194 us with ``sqk``'s gradient) against Inductor's 137 / 434 / 570 us for the same formulas.

Slerp residual and gated output norm: persistent programs each take one row at a time and hold it whole in registers
(as two power-of-two chunks: Dory1.0-4B's 2560-wide rows are 2048 + 512, no padded lanes), so the row reductions
(the slerp's backward chains five) cost no memory traffic; the next rows' loads are pipelined (``tl.range``
stages) behind the current row's math. B200, 16k rows, per call (L2 flushed), against the compiled formulas: slerp
forward 51 against 88 us (with the next layer's norm 64 against 100), backward 105 against 211 us (148 against 266;
with alpha's gradient 162 / 196 against 286 / 456); gated norm forward 74 against 121 us, backward 135 against 182
(with the scale's gradient 163 against 261).

MLP activation backward: its 7168-wide rows do not fit in registers, so a program streams over a row twice in column
blocks: the row reductions, then the gradients, recomputed (the second read of the inputs mostly from L2); the gate and
up halves' gradients are written into one [T, 2I] tensor (no concatenation), and SiLU's and the sigmoid's shared
``1 / (1 + exp(-x))`` is computed once (one exp and one reciprocal per element instead of two each): 358 us against
579 us for the compiled formulas and their concatenation. With the scales' gradients the row reductions and the
gradients are two kernels (a column block per program, its column sums over a group of rows): 488 against 967 us.
Its forward keeps the compiled formula (a kernel of the same two-pass design was no faster than Inductor's).
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from simpleloop.kernels.triton_ops import _round_to


@triton.jit
def _ngrad(x, r, g, dot):
    """Autograd's gradient of ``x * r``, ``r = rsqrt(sum(x^2) + eps)`` over the row, at ``g``; ``dot``: sum(g x)."""
    return g * r + (-0.5 * dot * (r * r * r)) * (2.0 * x)


@triton.jit
def _rows(M, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    return rows.to(tl.int64), rows < M


# ------------------------------------------------------------------------------------- rope + q / k normalisation
@triton.jit
def _qk_load(x, sx, rows, rmask, head, cs, sn, scs, HALF: tl.constexpr):
    """One head's halves of rows of ``x`` and the rows' cos / sin."""
    d = tl.arange(0, HALF)
    base = x + rows[:, None] * sx + head * (2 * HALF) + d[None, :]
    m = rmask[:, None]
    x1 = tl.load(base, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(base + HALF, mask=m, other=0.0).to(tl.float32)
    c = tl.load(cs + rows[:, None] * scs + d[None, :], mask=m, other=0.0)
    s = tl.load(sn + rows[:, None] * scs + d[None, :], mask=m, other=0.0)
    return x1, x2, c, s


@triton.jit
def _qk_fwd_kernel(q, k, cs, sn, sqk, qo, ko, M, H, HKV, sq, sk, scs, factor, eps, BR: tl.constexpr,
                   HALF: tl.constexpr):
    DT: tl.constexpr = qo.dtype.element_ty
    rows, rmask = _rows(M, BR)
    head = tl.program_id(1)
    is_q = head < H
    if is_q:
        x, sx, hh, out, n_out = q, sq, head, qo, H
    else:
        x, sx, hh, out, n_out = k, sk, head - H, ko, HKV
    x1, x2, c, s = _qk_load(x, sx, rows, rmask, hh, cs, sn, scs, HALF)
    r1 = _round_to(x1 * c - x2 * s, DT)  # (RotaryEmbedding._apply_rope, neox halves, rounded to the dtype)
    r2 = _round_to(x2 * c + x1 * s, DT)
    rn = tl.math.rsqrt(tl.sum(r1 * r1, axis=1) + tl.sum(r2 * r2, axis=1) + eps)[:, None]
    n1 = _round_to(r1 * rn, DT)
    n2 = _round_to(r2 * rn, DT)
    d = tl.arange(0, HALF)
    if is_q:
        s1 = tl.load(sqk + hh * (2 * HALF) + d).to(tl.float32) * factor
        s2 = tl.load(sqk + hh * (2 * HALF) + HALF + d).to(tl.float32) * factor
        n1 = (s1 * s1)[None, :] * n1
        n2 = (s2 * s2)[None, :] * n2
    dst = out + rows[:, None] * (n_out * 2 * HALF) + hh * (2 * HALF) + d[None, :]
    m = rmask[:, None]
    tl.store(dst, n1.to(DT), mask=m)
    tl.store(dst + HALF, n2.to(DT), mask=m)


@triton.jit
def _qk_bwd_kernel(q, k, cs, sn, sqk, gq, gk, dq, dk, part, M, H, HKV, sq, sk, scs, sgq, sgk, factor, eps,
                   NEED_S: tl.constexpr, BR: tl.constexpr, HALF: tl.constexpr):
    DT: tl.constexpr = dq.dtype.element_ty
    rows, rmask = _rows(M, BR)
    head = tl.program_id(1)
    is_q = head < H
    if is_q:
        x, sx, hh, gx, sgx, dx, n_out = q, sq, head, gq, sgq, dq, H
    else:
        x, sx, hh, gx, sgx, dx, n_out = k, sk, head - H, gk, sgk, dk, HKV
    x1, x2, c, s = _qk_load(x, sx, rows, rmask, hh, cs, sn, scs, HALF)
    r1 = _round_to(x1 * c - x2 * s, DT)
    r2 = _round_to(x2 * c + x1 * s, DT)
    rn = tl.math.rsqrt(tl.sum(r1 * r1, axis=1) + tl.sum(r2 * r2, axis=1) + eps)[:, None]
    d = tl.arange(0, HALF)
    m = rmask[:, None]
    gbase = gx + rows[:, None] * sgx + hh * (2 * HALF) + d[None, :]
    g1 = tl.load(gbase, mask=m, other=0.0).to(tl.float32)
    g2 = tl.load(gbase + HALF, mask=m, other=0.0).to(tl.float32)
    if is_q:  # (the gradient at justnorm(q)'s rounded output; sqk's from the same products)
        s1 = tl.load(sqk + hh * (2 * HALF) + d).to(tl.float32) * factor
        s2 = tl.load(sqk + hh * (2 * HALF) + HALF + d).to(tl.float32) * factor
        if NEED_S:
            pbase = part + tl.program_id(0).to(tl.int64) * (H * 2 * HALF) + hh * (2 * HALF) + d
            tl.store(pbase, tl.sum(g1 * _round_to(r1 * rn, DT), axis=0))
            tl.store(pbase + HALF, tl.sum(g2 * _round_to(r2 * rn, DT), axis=0))
        g1 = _round_to(g1 * (s1 * s1)[None, :], DT)
        g2 = _round_to(g2 * (s2 * s2)[None, :], DT)
    dot = (tl.sum(g1 * r1, axis=1) + tl.sum(g2 * r2, axis=1))[:, None]
    h1 = _round_to(_ngrad(r1, rn, g1, dot), DT)
    h2 = _round_to(_ngrad(r2, rn, g2, dot), DT)
    dst = dx + rows[:, None] * (n_out * 2 * HALF) + hh * (2 * HALF) + d[None, :]
    tl.store(dst, (h1 * c + h2 * s).to(DT), mask=m)  # (the rotation transposed)
    tl.store(dst + HALF, (h2 * c - h1 * s).to(DT), mask=m)


# ---------------------------------------------------------------------------------------------- row kernels: helpers
@triton.jit
def _ld(p, rows, stride, cols, m):
    return tl.load(p + rows[:, None] * stride + cols[None, :], mask=m, other=0.0).to(tl.float32)


@triton.jit
def _st(p, rows, stride, cols, m, v):
    tl.store(p + rows[:, None] * stride + cols[None, :], v.to(p.dtype.element_ty), mask=m)


@triton.jit
def _rsq2(x0, x1, eps):
    """rsqrt(sum(x^2) + eps) over rows held as two chunks."""
    return libdevice.rsqrt(tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + eps)[:, None]


@triton.jit
def _dot2(x0, y0, x1, y1):
    return (tl.sum(x0 * y0, axis=1) + tl.sum(x1 * y1, axis=1))[:, None]


@triton.jit
def _tile_rows(tile, M, BR: tl.constexpr):
    rows = tile * BR + tl.arange(0, BR)
    return rows.to(tl.int64), (rows < M)[:, None]


@triton.jit
def _cols(N: tl.constexpr, C0: tl.constexpr, C1: tl.constexpr):
    """A row of N values as two power-of-two chunks: C0 (whole) and C1 (masked where it passes N)."""
    c0 = tl.arange(0, C0)
    c1 = C0 + tl.arange(0, C1)
    return c0, c1, (c1 < N)[None, :]


# ------------------------------------------------------------------------------------------------- slerp residual
@triton.jit
def _slerp_z(av, bv, ra, rb, rate, DT: tl.constexpr):
    """ya + rate (yb - ya) of the rounded norms ya, yb (``slerp_fwd``), and yb - ya."""
    ya = _round_to(av * ra, DT)
    yb = _round_to(bv * rb, DT)
    d = yb - ya
    return ya + rate * d, d


@triton.jit
def _slerp_fwd_kernel(a, b, alpha, y, M, sa, sb, sy, scale, eps, N: tl.constexpr, C0: tl.constexpr,
                      C1: tl.constexpr, RENORM: tl.constexpr, BR: tl.constexpr, NS: tl.constexpr):
    DT: tl.constexpr = y.dtype.element_ty
    c0, c1, cm1 = _cols(N, C0, C1)
    rate0 = tl.abs(tl.load(alpha + c0).to(tl.float32) * scale)[None, :]
    rate1 = tl.abs(tl.load(alpha + c1, mask=c1 < N, other=0.0).to(tl.float32) * scale)[None, :]
    for tile in tl.range(tl.program_id(0), tl.cdiv(M, BR), tl.num_programs(0), num_stages=NS):
        rows, rm = _tile_rows(tile, M, BR)
        m1 = rm & cm1
        a0 = _ld(a, rows, sa, c0, rm)
        b0 = _ld(b, rows, sb, c0, rm)
        a1 = _ld(a, rows, sa, c1, m1)
        b1 = _ld(b, rows, sb, c1, m1)
        ra = _rsq2(a0, a1, eps)
        rb = _rsq2(b0, b1, eps)
        z0, _ = _slerp_z(a0, b0, ra, rb, rate0, DT)
        z1, _ = _slerp_z(a1, b1, ra, rb, rate1, DT)
        rz = _rsq2(z0, z1, eps)
        o0 = z0 * rz
        o1 = z1 * rz
        if RENORM:  # (the next layer's input norm of the rounded output)
            o0 = _round_to(o0, DT)
            o1 = _round_to(o1, DT)
            ro = _rsq2(o0, o1, eps)
            o0 = o0 * ro
            o1 = o1 * ro
        _st(y, rows, sy, c0, rm, o0)
        _st(y, rows, sy, c1, m1, o1)


@triton.jit
def _slerp_bwd_kernel(a, b, alpha, g, ga, gb, part, M, sa, sb, sg, so, scale, eps, N: tl.constexpr,
                      C0: tl.constexpr, C1: tl.constexpr, RENORM: tl.constexpr, NEED_ALPHA: tl.constexpr,
                      BR: tl.constexpr, NS: tl.constexpr):
    DT: tl.constexpr = ga.dtype.element_ty
    c0, c1, cm1 = _cols(N, C0, C1)
    rate0 = tl.abs(tl.load(alpha + c0).to(tl.float32) * scale)[None, :]
    rate1 = tl.abs(tl.load(alpha + c1, mask=c1 < N, other=0.0).to(tl.float32) * scale)[None, :]
    acc0 = tl.zeros([C0], tl.float32)
    acc1 = tl.zeros([C1], tl.float32)
    for tile in tl.range(tl.program_id(0), tl.cdiv(M, BR), tl.num_programs(0), num_stages=NS):
        rows, rm = _tile_rows(tile, M, BR)
        m1 = rm & cm1
        a0 = _ld(a, rows, sa, c0, rm)
        b0 = _ld(b, rows, sb, c0, rm)
        g0 = _ld(g, rows, sg, c0, rm)
        a1 = _ld(a, rows, sa, c1, m1)
        b1 = _ld(b, rows, sb, c1, m1)
        g1 = _ld(g, rows, sg, c1, m1)
        ra = _rsq2(a0, a1, eps)
        rb = _rsq2(b0, b1, eps)
        z0, d0 = _slerp_z(a0, b0, ra, rb, rate0, DT)
        z1, d1 = _slerp_z(a1, b1, ra, rb, rate1, DT)
        rz = _rsq2(z0, z1, eps)
        if RENORM:  # (through the outer norm of the rounded output; its input gradient rounded)
            o0 = _round_to(z0 * rz, DT)
            o1 = _round_to(z1 * rz, DT)
            ro = _rsq2(o0, o1, eps)
            dot_o = _dot2(g0, o0, g1, o1)
            g0 = _round_to(_ngrad(o0, ro, g0, dot_o), DT)
            g1 = _round_to(_ngrad(o1, ro, g1, dot_o), DT)
        dot_z = _dot2(g0, z0, g1, z1)
        gz0 = _ngrad(z0, rz, g0, dot_z)
        gz1 = _ngrad(z1, rz, g1, dot_z)
        gd0 = gz0 * rate0
        gd1 = gz1 * rate1
        pa0 = _round_to(gz0 - gd0, DT)
        pa1 = _round_to(gz1 - gd1, DT)
        pb0 = _round_to(gd0, DT)
        pb1 = _round_to(gd1, DT)
        dot_a = _dot2(pa0, a0, pa1, a1)
        dot_b = _dot2(pb0, b0, pb1, b1)
        _st(ga, rows, so, c0, rm, _ngrad(a0, ra, pa0, dot_a))
        _st(ga, rows, so, c1, m1, _ngrad(a1, ra, pa1, dot_a))
        _st(gb, rows, so, c0, rm, _ngrad(b0, rb, pb0, dot_b))
        _st(gb, rows, so, c1, m1, _ngrad(b1, rb, pb1, dot_b))
        if NEED_ALPHA:
            acc0 += tl.sum(gz0 * d0, axis=0)
            acc1 += tl.sum(gz1 * d1, axis=0)
    if NEED_ALPHA:
        pbase = part + tl.program_id(0).to(tl.int64) * N
        tl.store(pbase + c0, acc0)
        tl.store(pbase + c1, acc1, mask=c1 < N)


# ------------------------------------------------------------------------------------------- gated output norm
@triton.jit
def _gated_fwd_kernel(o, gt, s, y, M, so, sgt, sy, factor, eps, N: tl.constexpr, C0: tl.constexpr,
                      C1: tl.constexpr, BR: tl.constexpr, NS: tl.constexpr):
    DT: tl.constexpr = y.dtype.element_ty
    c0, c1, cm1 = _cols(N, C0, C1)
    s0 = tl.load(s + c0).to(tl.float32) * factor
    s1 = tl.load(s + c1, mask=c1 < N, other=0.0).to(tl.float32) * factor
    q0 = (s0 * s0)[None, :]
    q1 = (s1 * s1)[None, :]
    for tile in tl.range(tl.program_id(0), tl.cdiv(M, BR), tl.num_programs(0), num_stages=NS):
        rows, rm = _tile_rows(tile, M, BR)
        m1 = rm & cm1
        p0 = _round_to(_ld(o, rows, so, c0, rm) * tl.sigmoid(_ld(gt, rows, sgt, c0, rm) * q0), DT)
        p1 = _round_to(_ld(o, rows, so, c1, m1) * tl.sigmoid(_ld(gt, rows, sgt, c1, m1) * q1), DT)
        r = _rsq2(p0, p1, eps)
        _st(y, rows, sy, c0, rm, p0 * r)
        _st(y, rows, sy, c1, m1, p1 * r)


@triton.jit
def _gated_bwd_kernel(o, gt, s, g, go, ggt, part, M, so, sgt, sg, sgo, factor, eps, N: tl.constexpr,
                      C0: tl.constexpr, C1: tl.constexpr, NEED_S: tl.constexpr, BR: tl.constexpr, NS: tl.constexpr):
    DT: tl.constexpr = go.dtype.element_ty
    c0, c1, cm1 = _cols(N, C0, C1)
    s0 = tl.load(s + c0).to(tl.float32) * factor
    s1 = tl.load(s + c1, mask=c1 < N, other=0.0).to(tl.float32) * factor
    q0 = (s0 * s0)[None, :]
    q1 = (s1 * s1)[None, :]
    acc0 = tl.zeros([C0], tl.float32)
    acc1 = tl.zeros([C1], tl.float32)
    for tile in tl.range(tl.program_id(0), tl.cdiv(M, BR), tl.num_programs(0), num_stages=NS):
        rows, rm = _tile_rows(tile, M, BR)
        m1 = rm & cm1
        o0 = _ld(o, rows, so, c0, rm)
        o1 = _ld(o, rows, so, c1, m1)
        t0 = _ld(gt, rows, sgt, c0, rm)
        t1 = _ld(gt, rows, sgt, c1, m1)
        g0 = _ld(g, rows, sg, c0, rm)
        g1 = _ld(g, rows, sg, c1, m1)
        sig0 = tl.sigmoid(t0 * q0)
        sig1 = tl.sigmoid(t1 * q1)
        p0 = _round_to(o0 * sig0, DT)
        p1 = _round_to(o1 * sig1, DT)
        r = _rsq2(p0, p1, eps)
        dot = _dot2(g0, p0, g1, p1)
        gp0 = _round_to(_ngrad(p0, r, g0, dot), DT)
        gp1 = _round_to(_ngrad(p1, r, g1, dot), DT)
        gl0 = gp0 * o0 * (1.0 - sig0) * sig0  # (sigmoid's backward in PyTorch's order: g (1 - y) y)
        gl1 = gp1 * o1 * (1.0 - sig1) * sig1
        _st(go, rows, sgo, c0, rm, gp0 * sig0)
        _st(go, rows, sgo, c1, m1, gp1 * sig1)
        _st(ggt, rows, sgo, c0, rm, gl0 * q0)
        _st(ggt, rows, sgo, c1, m1, gl1 * q1)
        if NEED_S:
            acc0 += tl.sum(gl0 * t0, axis=0)
            acc1 += tl.sum(gl1 * t1, axis=0)
    if NEED_S:
        pbase = part + tl.program_id(0).to(tl.int64) * N
        tl.store(pbase + c0, acc0)
        tl.store(pbase + c1, acc1, mask=c1 < N)


# ------------------------------------------------------------------------------------ MLP activation's backward
@triton.jit
def _scales(sg_, su_, cols, factor, N: tl.constexpr):
    cm = cols < N
    fg = (tl.load(sg_ + cols, mask=cm, other=0.0).to(tl.float32) * factor)[None, :]
    fu = (tl.load(su_ + cols, mask=cm, other=0.0).to(tl.float32) * factor)[None, :]
    return fg, fu


@triton.jit
def _act_h(gu, rows, sgu, cols, m, fg, fu, N: tl.constexpr, DT: tl.constexpr):
    """One column block: g fg, u fu, the sigmoid s = 1 / (1 + exp(-g fg)), SiLU = g fg s (F.silu's x / (1 + exp(-x)),
    through the reciprocal), and the rounded product h = SiLU(g fg) u fu."""
    gs = _ld(gu, rows, sgu, cols, m) * fg
    us = _ld(gu, rows, sgu, cols + N, m) * fu
    sig = 1.0 / (1.0 + libdevice.exp(-gs))
    sl = gs * sig
    return gs, us, sig, sl, _round_to(sl * us, DT)


@triton.jit
def _act_stats(gu, sg_, su_, g, rows, rm, sgu, sg, factor, eps, N: tl.constexpr, BC: tl.constexpr,
               BR: tl.constexpr, DT: tl.constexpr):
    """The rows' norm factor rsqrt(sum(h^2) + eps) and sum(g h) (g: the output's gradient)."""
    ss = tl.zeros([BR, BC], tl.float32)
    sd = tl.zeros([BR, BC], tl.float32)
    for c in tl.range(0, N, BC):
        cols = c + tl.arange(0, BC)
        m = rm & (cols < N)[None, :]
        fg, fu = _scales(sg_, su_, cols, factor, N)
        h = _act_h(gu, rows, sgu, cols, m, fg, fu, N, DT)[4]
        ss += h * h
        sd += _ld(g, rows, sg, cols, m) * h
    return libdevice.rsqrt(tl.sum(ss, axis=1) + eps), tl.sum(sd, axis=1)


@triton.jit
def _act_grad(gu, g, dgu, rows, sgu, sg, sd, cols, m, fg, fu, r, dot, N: tl.constexpr, DT: tl.constexpr):
    """One column block of the input gradients (stored) from the rows' r and sum(g h); returns SiLU's input gradient
    and the up half's, before their scales (the scales' column sums)."""
    gs, us, sig, sl, h = _act_h(gu, rows, sgu, cols, m, fg, fu, N, DT)
    gh = _round_to(_ngrad(h, r, _ld(g, rows, sg, cols, m), dot), DT)
    gsl = gh * us
    gus = gh * sl
    ggs = gsl * sig * (1.0 + gs * (1.0 - sig))  # (SiLU's backward in PyTorch's order)
    _st(dgu, rows, sd, cols, m, ggs * fg)
    _st(dgu, rows, sd, cols + N, m, gus * fu)
    return ggs, gus


@triton.jit
def _act_bwd_kernel(gu, sg_, su_, g, dgu, M, sgu, sg, sd, factor, eps, N: tl.constexpr, BC: tl.constexpr,
                    BR: tl.constexpr):
    """Both passes over a row tile (no scale gradients)."""
    DT: tl.constexpr = dgu.dtype.element_ty
    rows, rm = _tile_rows(tl.program_id(0), M, BR)
    r, dot = _act_stats(gu, sg_, su_, g, rows, rm, sgu, sg, factor, eps, N, BC, BR, DT)
    r = r[:, None]
    dot = dot[:, None]
    for c in tl.range(0, N, BC):
        cols = c + tl.arange(0, BC)
        m = rm & (cols < N)[None, :]
        fg, fu = _scales(sg_, su_, cols, factor, N)
        _act_grad(gu, g, dgu, rows, sgu, sg, sd, cols, m, fg, fu, r, dot, N, DT)


@triton.jit
def _act_stats_kernel(gu, sg_, su_, g, stats, M, sgu, sg, factor, eps, N: tl.constexpr, BC: tl.constexpr,
                      BR: tl.constexpr):
    DT: tl.constexpr = gu.dtype.element_ty
    rows, rm = _tile_rows(tl.program_id(0), M, BR)
    r, dot = _act_stats(gu, sg_, su_, g, rows, rm, sgu, sg, factor, eps, N, BC, BR, DT)
    tl.store(stats + rows * 2, r, mask=rows < M)
    tl.store(stats + rows * 2 + 1, dot, mask=rows < M)


@triton.jit
def _act_grad_kernel(gu, sg_, su_, g, stats, dgu, part, M, sgu, sg, sd, factor, N: tl.constexpr, BC: tl.constexpr,
                     RG: tl.constexpr, BR: tl.constexpr):
    """A column block of the gradients over a group of RG rows (BR at a time) from ``_act_stats_kernel``'s (r,
    sum(g h)) per row, and the scales' column sums over the group."""
    DT: tl.constexpr = dgu.dtype.element_ty
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    cm = (cols < N)[None, :]
    fg, fu = _scales(sg_, su_, cols, factor, N)
    ag = tl.zeros([BR, BC], tl.float32)
    au = tl.zeros([BR, BC], tl.float32)
    start = tl.program_id(1) * RG
    for r0 in tl.range(start, tl.minimum(start + RG, M), BR):
        rows = r0 + tl.arange(0, BR)
        rmask = rows < M
        rows = rows.to(tl.int64)
        r = tl.load(stats + rows * 2, mask=rmask, other=0.0)[:, None]
        dot = tl.load(stats + rows * 2 + 1, mask=rmask, other=0.0)[:, None]
        m = rmask[:, None] & cm
        ggs, gus = _act_grad(gu, g, dgu, rows, sgu, sg, sd, cols, m, fg, fu, r, dot, N, DT)
        ag += ggs * _ld(gu, rows, sgu, cols, m)
        au += gus * _ld(gu, rows, sgu, cols + N, m)
    pbase = part + tl.program_id(1).to(tl.int64) * (2 * N)
    tl.store(pbase + cols, tl.sum(ag, axis=0), mask=cols < N)
    tl.store(pbase + N + cols, tl.sum(au, axis=0), mask=cols < N)


# ---------------------------------------------------------------------------------------------------- launchers
# (tokens per program, warps) of each kernel (B200 sweep at Dory1.0-4B's shapes)
CONFIG = {"qk_fwd": (8, 2), "qk_bwd": (8, 4), "qk_bwd_sqk": (8, 2)}
_OPTS = dict(enable_fp_fusion=False)


def qk_supported(head_dim: int, rotary_dim: int, neox: bool) -> bool:
    """The kernels' rope: neox halves over the whole head, a power-of-two head size."""
    return neox and rotary_dim == head_dim and head_dim >= 32 and head_dim & (head_dim - 1) == 0


def _rows2d(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def qk_fwd(q, k, cos, sin, sqk, factor: float, heads: int, kv_heads: int, head_dim: int, eps: float):
    """``train/ngpt.py``'s ``qk_fwd`` for [T, heads x head_dim] q and [T, kv_heads x head_dim] k (rows may be strided:
    views of the qkv projection) and [T, head_dim / 2] fp32 cos / sin: the rotated, normalised q (scaled) and k."""
    t = q.shape[0]
    q, k, cos, sin = _rows2d(q), _rows2d(k), cos.contiguous(), sin.contiguous()
    qo = torch.empty((t, heads * head_dim), dtype=q.dtype, device=q.device)
    ko = torch.empty((t, kv_heads * head_dim), dtype=k.dtype, device=k.device)
    rows, warps = CONFIG["qk_fwd"]
    if t:
        _qk_fwd_kernel[(triton.cdiv(t, rows), heads + kv_heads)](
            q, k, cos, sin, sqk, qo, ko, t, heads, kv_heads, q.stride(0), k.stride(0), cos.stride(0), factor, eps,
            BR=rows, HALF=head_dim // 2, num_warps=warps, **_OPTS)
    return qo, ko


def qk_bwd(q, k, cos, sin, sqk, gq, gk, factor: float, heads: int, kv_heads: int, head_dim: int, need_s: bool,
           eps: float):
    """``train/ngpt.py``'s ``qk_bwd``: the gradients of q, k and (``need_s``; else None) ``sqk``."""
    t = q.shape[0]
    q, k, gq, gk = _rows2d(q), _rows2d(k), _rows2d(gq), _rows2d(gk)
    cos, sin = cos.contiguous(), sin.contiguous()
    dq = torch.empty((t, heads * head_dim), dtype=q.dtype, device=q.device)
    dk = torch.empty((t, kv_heads * head_dim), dtype=k.dtype, device=k.device)
    rows, warps = CONFIG["qk_bwd_sqk" if need_s else "qk_bwd"]
    part = torch.zeros((max(triton.cdiv(t, rows), 1), heads * head_dim) if need_s else (1,), dtype=torch.float32,
                       device=q.device)
    if t:
        _qk_bwd_kernel[(triton.cdiv(t, rows), heads + kv_heads)](
            q, k, cos, sin, sqk, gq, gk, dq, dk, part, t, heads, kv_heads, q.stride(0), k.stride(0), cos.stride(0),
            gq.stride(0), gk.stride(0), factor, eps, NEED_S=need_s, BR=rows, HALF=head_dim // 2, num_warps=warps,
            **_OPTS)
    if not need_s:
        return dq, dk, None
    sv = sqk.float() * factor  # (s^2 per head: square's 2 s, then the factor)
    return dq, dk, (part.sum(0) * (2 * sv) * factor).to(sqk.dtype)


# (rows per tile, warps, programs per SM, pipeline stages) of the slerp and gated-norm kernels; "_r": with the next
# layer's norm, "_s": with the scale's gradient (B200 sweeps at Dory1.0-4B's shapes: two warps a row beat four though
# they spill, but in the renorm backward)
ROW_CONFIG = {
    "slerp_fwd": (1, 2, 16, 3), "slerp_bwd": (1, 2, 8, 3), "slerp_bwd_s": (1, 2, 8, 3),
    "slerp_fwd_r": (1, 2, 16, 4), "slerp_bwd_r": (1, 4, 8, 3), "slerp_bwd_r_s": (1, 4, 8, 3),
    "gated_fwd": (1, 4, 16, 3), "gated_bwd": (1, 4, 4, 3), "gated_bwd_s": (1, 4, 8, 3),
}
# (rows per tile, warps, columns per step) of the MLP activation's backward (act_grad: also rows per group)
ACT_CONFIG = {"act_bwd": (1, 4, 1024), "act_stats": (1, 4, 1024), "act_grad": (2, 8, 1024, 128)}
ROW_MAX = 16384  # widest row the slerp / gated-norm kernels take (registers); wider rows keep the compiled formulas


@functools.cache
def _sms(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def _split(n: int) -> tuple[int, int]:
    """A row of n values as two power-of-two chunks (``_cols``)."""
    if n & (n - 1) == 0:
        return n // 2, n // 2
    c0 = 1 << (n.bit_length() - 1)
    return c0, triton.next_power_of_2(n - c0)


def rows_supported(n: int) -> bool:
    """Whether the slerp / gated-norm kernels take rows of n values (two chunks of at least a warp)."""
    return 64 <= n <= ROW_MAX


def act_supported(n: int) -> bool:
    """Whether the MLP activation's backward kernels take n-wide halves."""
    return n >= 32


def _row_launch(name: str, m: int, n: int, device) -> tuple[int, dict]:
    br, warps, per_sm, stages = ROW_CONFIG[name]
    c0, c1 = _split(n)
    grid = min(triton.cdiv(m, br), _sms(device.index or 0) * per_sm)
    # (no more threads than the narrower chunk has values: replicated layouts mis-broadcast, see triton_ops)
    warps = max(1, min(warps, c1 // 32))
    return max(grid, 1), dict(N=n, C0=c0, C1=c1, BR=br, NS=stages, num_warps=warps, **_OPTS)


def slerp_fwd(a, b, alpha, scale: float, renorm: bool, eps: float):
    """``train/ngpt.py``'s ``slerp_fwd`` for [T, N] rows."""
    a, b = _rows2d(a), _rows2d(b)
    m, n = a.shape
    y = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if m:
        grid, kw = _row_launch("slerp_fwd_r" if renorm else "slerp_fwd", m, n, a.device)
        _slerp_fwd_kernel[(grid,)](a, b, alpha, y, m, a.stride(0), b.stride(0), y.stride(0), scale, eps,
                                   RENORM=renorm, **kw)
    return y


def slerp_bwd(a, b, alpha, g, scale: float, renorm: bool, need_alpha: bool, eps: float):
    """``train/ngpt.py``'s ``slerp_bwd``: the gradients of a, b and (``need_alpha``; else None) alpha."""
    a, b, g = _rows2d(a), _rows2d(b), _rows2d(g)
    m, n = a.shape
    ga = torch.empty((m, n), dtype=a.dtype, device=a.device)
    gb = torch.empty((m, n), dtype=b.dtype, device=b.device)
    grid, kw = _row_launch("slerp_bwd" + "_r" * renorm + "_s" * need_alpha, m, n, a.device)
    part = torch.zeros((grid, n) if need_alpha else (1,), dtype=torch.float32, device=a.device)
    if m:
        _slerp_bwd_kernel[(grid,)](a, b, alpha, g, ga, gb, part, m, a.stride(0), b.stride(0), g.stride(0),
                                   ga.stride(0), scale, eps, RENORM=renorm, NEED_ALPHA=need_alpha, **kw)
    if not need_alpha:
        return ga, gb, None
    v = alpha.float() * scale  # (rate = |v|: abs's sgn, then the scale)
    return ga, gb, (part.sum(0) * v.sgn() * scale).to(alpha.dtype)


def gated_fwd(out, gate, s_gate, factor: float, eps: float):
    """``train/ngpt.py``'s ``gated_fwd``."""
    out, gate = _rows2d(out), _rows2d(gate)
    m, n = out.shape
    y = torch.empty((m, n), dtype=out.dtype, device=out.device)
    if m:
        grid, kw = _row_launch("gated_fwd", m, n, out.device)
        _gated_fwd_kernel[(grid,)](out, gate, s_gate, y, m, out.stride(0), gate.stride(0), y.stride(0), factor, eps,
                                   **kw)
    return y


def gated_bwd(out, gate, s_gate, g, factor: float, need_s: bool, eps: float):
    """``train/ngpt.py``'s ``gated_bwd``: the gradients of out, gate and (``need_s``; else None) s_gate."""
    out, gate, g = _rows2d(out), _rows2d(gate), _rows2d(g)
    m, n = out.shape
    dout = torch.empty((m, n), dtype=out.dtype, device=out.device)
    dgate = torch.empty((m, n), dtype=gate.dtype, device=gate.device)
    grid, kw = _row_launch("gated_bwd_s" if need_s else "gated_bwd", m, n, out.device)
    part = torch.zeros((grid, n) if need_s else (1,), dtype=torch.float32, device=out.device)
    if m:
        _gated_bwd_kernel[(grid,)](out, gate, s_gate, g, dout, dgate, part, m, out.stride(0), gate.stride(0),
                                   g.stride(0), dout.stride(0), factor, eps, NEED_S=need_s, **kw)
    if not need_s:
        return dout, dgate, None
    sv = s_gate.float() * factor  # (sg = sv^2: square's 2 sv, then the factor)
    return dout, dgate, (part.sum(0) * (2 * sv) * factor).to(s_gate.dtype)


def _act_launch(name: str, n: int) -> tuple:
    """(rows per tile, launch options, columns per step[, rows per group]) of an MLP activation kernel."""
    br, warps, bc, *rg = ACT_CONFIG[name]
    bc = min(bc, triton.next_power_of_2(n))
    # (no more threads than a column block has values, as in _row_launch)
    kw = dict(N=n, BC=bc, BR=br, num_warps=max(1, min(warps, bc // 32)), num_stages=1, **_OPTS)
    return (br, kw, bc, *rg)


def act_bwd(gu, suv_gate, suv_up, g, factor: float, need_s: bool, eps: float):
    """``train/ngpt.py``'s ``act_bwd`` for [T, 2I] gate / up rows: their [T, 2I] gradient (both halves written in
    place) and (``need_s``; else None) the scales'."""
    gu, g = _rows2d(gu), _rows2d(g)
    m, n = gu.shape[0], gu.shape[1] // 2
    dgu = torch.empty((m, 2 * n), dtype=gu.dtype, device=gu.device)
    if not need_s:
        br, kw, _ = _act_launch("act_bwd", n)
        if m:
            _act_bwd_kernel[(triton.cdiv(m, br),)](gu, suv_gate, suv_up, g, dgu, m, gu.stride(0), g.stride(0),
                                                   dgu.stride(0), factor, eps, **kw)
        return dgu, None, None
    stats = torch.empty((max(m, 1), 2), dtype=torch.float32, device=gu.device)
    br, kw, _ = _act_launch("act_stats", n)
    if m:
        _act_stats_kernel[(triton.cdiv(m, br),)](gu, suv_gate, suv_up, g, stats, m, gu.stride(0), g.stride(0), factor,
                                                 eps, **kw)
    br, kw, bc, rg = _act_launch("act_grad", n)
    assert rg % br == 0, "act_grad: rows per group must be whole tiles"
    groups = max(triton.cdiv(m, rg), 1)
    part = torch.zeros((groups, 2 * n), dtype=torch.float32, device=gu.device)
    if m:
        _act_grad_kernel[(triton.cdiv(n, bc), groups)](gu, suv_gate, suv_up, g, stats, dgu, part, m, gu.stride(0),
                                                       g.stride(0), dgu.stride(0), factor, RG=rg, **kw)
    p = part.sum(0)
    return dgu, (p[:n] * factor).to(suv_gate.dtype), (p[n:] * factor).to(suv_up.dtype)
