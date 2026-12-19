"""Training versions of two compiled elementwise ops of ``train/fused.py`` as Triton kernels: the SiLU-and-mul's
backward, and the q / k rope (forward and backward).

``out = silu(gate) * up`` over ``x = [gate | up]`` (``[T, 2I]``); its gradient ``[dgate | dup]`` from the output's
gradient ``g`` (``[T, I]``). Compiled through autograd, Inductor computes it as one pointwise kernel over the ``[T, 2I]``
output whose halves are a ``cat``: every element loads the inputs of both halves under masks, ``gate`` and ``g`` once
per half, and the kernel ran at ~3.9 TB/s effective (B200, Ouro-1.4B at 16k tokens: 327 us per call). Here each
program loads ``gate``, ``up`` and ``g`` once and writes both halves: the formulas are Inductor's, operation by
operation (its ``sigmoid`` for ``dgate``, ``gate / (exp(-gate) + 1)`` for ``dup``, fp32, one rounding at the store),
so the gradients are the compiled backward's bit for bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch._inductor.runtime.triton_helpers import libdevice


@triton.jit
def _silu_mul_bwd_kernel(X, G, OUT, T, I: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = (rows[:, None] < T) & (cols[None, :] < I)
    r = rows.to(tl.int64)[:, None]
    c = cols[None, :]
    grad = tl.load(G + r * I + c, mask, other=0.0).to(tl.float32)
    gate = tl.load(X + r * (2 * I) + c, mask, other=0.0).to(tl.float32)
    up = tl.load(X + r * (2 * I) + I + c, mask, other=0.0).to(tl.float32)
    # dgate = g * up * silu'(gate), as Inductor's silu_backward: sigmoid, then (1 + gate * (1 - sigmoid))
    sig = tl.sigmoid(gate)
    t9 = grad * up
    t14 = t9 * sig
    t16 = 1.0 - sig
    t17 = gate * t16
    t18 = t17 + 1.0
    dgate = t14 * t18
    # dup = g * silu(gate), silu as Inductor's forward: gate / (exp(-gate) + 1)
    e = libdevice.exp(-gate)
    silu = gate / (e + 1.0)
    dup = grad * silu
    tl.store(OUT + r * (2 * I) + c, dgate.to(OUT.dtype.element_ty), mask)
    tl.store(OUT + r * (2 * I) + I + c, dup.to(OUT.dtype.element_ty), mask)


def _block(n: int) -> int:
    """Columns per program: the largest power of two up to 1024 dividing ``n`` (no masked tail), else 1024."""
    b = 1024
    while b > 64 and n % b:
        b //= 2
    return b if n % b == 0 else 1024


def silu_mul_backward(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """The gradient of ``silu(x[:, :I]) * x[:, I:]`` at ``x`` ([T, 2I]) for the output's gradient ``g`` ([T, I])."""
    x, g = x.contiguous(), g.contiguous()
    t, two_i = x.shape
    i = two_i // 2
    out = torch.empty_like(x)
    if t == 0:
        return out
    block = _block(i)
    rows = max(1, 2048 // block)
    grid = (triton.cdiv(t, rows), triton.cdiv(i, block))
    _silu_mul_bwd_kernel[grid](x, g, out, t, I=i, ROWS=rows, BLOCK=block, num_warps=4)
    return out


# ------------------------------------------------------------------------------------------------ rope (neox, full)
# ``train/fused.py``'s compiled rope rotates q and k in one kernel over their outputs, each element loading both of its
# pair's inputs under masks (the halves of a ``cat``), and its backward likewise: ~76 us each per call at Ouro-1.4B's
# 16k tokens (B200). Here a program loads each pair once and writes both halves; the formulas are the compiled
# kernels', operation by operation (fp32, one rounding at the store), so the values are theirs bit for bit.


@triton.jit
def _rope_rows(X, OUT, COS, SIN, rows, T, sx, H: tl.constexpr, HALF: tl.constexpr, HB: tl.constexpr,
               BACKWARD: tl.constexpr):
    r = rows.to(tl.int64)[:, None, None]
    h = tl.arange(0, HB)[None, :, None]
    c = tl.arange(0, HALF)[None, None, :]
    mask = (rows[:, None, None] < T) & (h < H)
    cos = tl.load(COS + r * HALF + c, rows[:, None, None] < T, other=0.0)
    sin = tl.load(SIN + r * HALF + c, rows[:, None, None] < T, other=0.0)
    if BACKWARD:  # X: the outputs' gradient, contiguous [T, H * 2 HALF]
        p = X + r * (H * 2 * HALF) + h * (2 * HALF) + c
        g1 = tl.load(p, mask, other=0.0).to(tl.float32)
        g2 = tl.load(p + HALF, mask, other=0.0).to(tl.float32)
        t10 = g2 * sin
        t14 = g1 * cos
        d1 = t10 + t14
        t24 = g2 * cos
        t27 = -g1
        t29 = t27 * sin
        d2 = t24 + t29
        o1 = 0.0 + d1  # (the compiled backward adds the untouched part's zero gradient: -0.0 becomes +0.0)
        o2 = 0.0 + d2
    else:  # X: rows of stride sx (q or k as views of the qkv projection's output)
        p = X + r * sx + h * (2 * HALF) + c
        x1 = tl.load(p, mask, other=0.0).to(tl.float32)
        x2 = tl.load(p + HALF, mask, other=0.0).to(tl.float32)
        t10 = x1 * cos
        t14 = x2 * sin
        o1 = t10 - t14
        t24 = x2 * cos
        t28 = x1 * sin
        o2 = t24 + t28
    q = OUT + r * (H * 2 * HALF) + h * (2 * HALF) + c
    tl.store(q, o1.to(OUT.dtype.element_ty), mask)
    tl.store(q + HALF, o2.to(OUT.dtype.element_ty), mask)


@triton.jit
def _rope_qk_kernel(Q, K, OQ, OK, COS, SIN, T, sq, sk, HQ: tl.constexpr, HK: tl.constexpr, HALF: tl.constexpr,
                    HBQ: tl.constexpr, HBK: tl.constexpr, ROWS: tl.constexpr, BACKWARD: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    if tl.program_id(1) == 0:
        _rope_rows(Q, OQ, COS, SIN, rows, T, sq, HQ, HALF, HBQ, BACKWARD)
    else:
        _rope_rows(K, OK, COS, SIN, rows, T, sk, HK, HALF, HBK, BACKWARD)


def _rope_launch(q, k, cos, sin, head_dim: int, backward: bool):
    t = q.shape[0]
    half = head_dim // 2
    hq, hk = q.shape[1] // head_dim, k.shape[1] // head_dim
    oq = torch.empty(t, hq * head_dim, dtype=q.dtype, device=q.device)
    ok = torch.empty(t, hk * head_dim, dtype=k.dtype, device=k.device)
    if t:
        hbq, hbk = triton.next_power_of_2(hq), triton.next_power_of_2(hk)
        rows = max(1, 4096 // (max(hbq, hbk) * head_dim))
        grid = (triton.cdiv(t, rows), 2)
        _rope_qk_kernel[grid](q, k, oq, ok, cos, sin, t, q.stride(0), k.stride(0), HQ=hq, HK=hk, HALF=half, HBQ=hbq,
                              HBK=hbk, ROWS=rows, BACKWARD=backward, num_warps=4)
    return oq, ok


def rope_fits(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int, rotary_dim: int,
              neox: bool) -> bool:
    """Whether ``rope_qk`` takes these: neox style over the whole head, q / k [T, heads x head_dim] with unit inner
    stride (row strides free), cos / sin fp32 [T, head_dim / 2] contiguous, a power-of-two half."""
    half = head_dim // 2
    return (neox and rotary_dim == head_dim and q.dim() == 2 and k.dim() == 2 and q.stride(1) == 1
            and k.stride(1) == 1 and q.shape[1] % head_dim == 0 and k.shape[1] % head_dim == 0 and q.dtype == k.dtype
            and q.dtype in (torch.bfloat16, torch.float16) and cos.dtype == sin.dtype == torch.float32
            and cos.is_contiguous() and sin.is_contiguous() and tuple(cos.shape) == (q.shape[0], half)
            and tuple(sin.shape) == (q.shape[0], half) and half >= 4 and half & (half - 1) == 0)


class RopeQK(torch.autograd.Function):
    """q and k rotated (neox style, the whole head): forward and backward one Triton kernel each, the compiled
    rope's values (``rope_fits`` says which inputs)."""

    @staticmethod
    def forward(ctx, q, k, cos, sin, head_dim: int):
        ctx.save_for_backward(cos, sin)
        ctx.head_dim, ctx.widths = head_dim, (q.shape[1], k.shape[1])
        return _rope_launch(q, k, cos, sin, head_dim, False)

    @staticmethod
    def backward(ctx, gq, gk):
        cos, sin = ctx.saved_tensors
        t = cos.shape[0]
        gq = gq.contiguous() if gq is not None else cos.new_zeros(t, ctx.widths[0], dtype=gk.dtype)
        gk = gk.contiguous() if gk is not None else cos.new_zeros(t, ctx.widths[1], dtype=gq.dtype)
        dq, dk = _rope_launch(gq, gk, cos, sin, ctx.head_dim, True)
        return dq, dk, None, None, None
