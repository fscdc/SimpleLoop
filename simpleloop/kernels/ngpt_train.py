"""Triton kernels of the training forward and backward of Dory's rope + q/k normalisation (``train/ngpt.py``).

A program takes a block of tokens of one head (a query head with its ``sqk`` scale, or a key head): the neox rope
(``RotaryEmbedding._apply_rope``), the per-head ``justnorm`` and the query scaling, forward; backward, autograd's
gradient of that chain, recomputed from the unrotated q / k. Everything stays in registers (a head is 256 values), the
reference's roundings are kept (``triton_ops._round_to``) and no product is fused into an add
(``enable_fp_fusion=False``): the reference's operations, up to the order of the per-head reduction. ``sqk``'s
gradient (when it trains) is summed over each program's tokens into a [programs, heads x head_dim] fp32 buffer, which
the launcher sums (deterministic). B200, Dory1.0-4B's 16 + 4 heads of 256 at 16k tokens: forward 75 us, backward
117 us (194 us with ``sqk``'s gradient) against Inductor's 137 / 434 / 570 us for the same formulas.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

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
