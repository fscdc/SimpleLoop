"""Compiled training versions of the layers' reference elementwise ops.

Under autograd the layers run their PyTorch reference ops (``layers/basic.py``, ``layers/rotary.py``): an
RMSNorm is ~8 kernels with fp32 intermediates, a rope ~10 on strided views, a SiLU-and-mul 3. On a B200
training step of the Qwen3 retrofit these took ~60% of the kernel time (casts, copies, non-vectorized
broadcasts), GEMMs ~35%. ``install`` points those modules' instances (not their classes: inference is
untouched) at ``torch.compile``d functions of the same formulas, taken only while autograd is on and on
CUDA; the casts stay where the reference has them. Without grad (a frozen teacher, evaluation) the
modules keep their own dispatch to the fused inference kernels.

A rope rotates q and k in one compiled call (one call's guards and wrappers cost the host tens of microseconds, and a
looped model's forwards wait for the host: 96 layer visits per forward of Ouro-1.4B at depth 4), on the same
formula per tensor. The sandwich norms of ``norm_add_norm`` stay two calls: one kernel for both would not round
the inner norm's output to bf16 before the residual add, which the reference does.

The SiLU-and-mul's backward and the q / k rope (neox style over the whole head) run Triton kernels instead of the
compiled ones (``kernels/train_elementwise.py``): the compiled kernels' formulas and values bit for bit, without their
masked loads of both halves of a ``cat`` per output element (B200, Ouro-1.4B at 16k tokens: 31 -> 15 ms and 15 -> 9 ms
of a step).

Dory's nGPT layers (normalisations, slerp residuals, the gated output norm and the scaled MLP activation, written
inline in ``models/dory.py``) take autograd Functions with compiled forwards and backwards instead
(``train/ngpt.py``): there the saved fp32 intermediates mattered as much as the kernel count.
"""

from __future__ import annotations

import functools
import types

import torch
import torch.nn.functional as F


@functools.cache
def _compiled():
    def rms(x, w, eps: float):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return w * xf.to(x.dtype)

    def add_rms(x, residual, w, eps: float):
        s = x + residual
        sf = s.float()
        sf = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + eps)
        return w * sf.to(s.dtype), s

    def silu_mul(x):
        g, u = x.chunk(2, dim=-1)
        return F.silu(g) * u

    def rope(x, cos, sin, head_dim: int, rotary_dim: int, neox: bool):
        t = x.shape[0]
        x = x.view(t, -1, head_dim)
        rot, rest = x[..., :rotary_dim].float(), x[..., rotary_dim:]
        cos, sin = cos[:, None, :], sin[:, None, :]
        if neox:
            x1, x2 = rot.chunk(2, dim=-1)
            out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        else:
            x1, x2 = rot[..., 0::2], rot[..., 1::2]
            out = torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)
        return torch.cat([out.to(x.dtype), rest], dim=-1).view(t, -1)

    def rope_qk(q, k, cos, sin, head_dim: int, rotary_dim: int, neox: bool):
        # ``RotaryEmbedding.forward``'s two rotations in one compiled call
        return rope(q, cos, sin, head_dim, rotary_dim, neox), rope(k, cos, sin, head_dim, rotary_dim, neox)

    c = functools.partial(torch.compile, dynamic=False)
    return types.SimpleNamespace(rms=c(rms), add_rms=c(add_rms), silu_mul=c(silu_mul), rope=c(rope), rope_qk=c(rope_qk))


def _training(x: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and x.is_cuda


class _SiluMul(torch.autograd.Function):
    """The compiled SiLU-and-mul forward, and its gradient from ``kernels/train_elementwise.py``: the compiled backward's
    values, without its masked ``cat`` over the gradient's two halves (B200, Ouro-1.4B at 16k tokens: ~31 ms of a
    0.47 s LoRA step). Keeps its input, as the compiled function's backward does."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _compiled().silu_mul(x)

    @staticmethod
    def backward(ctx, g):
        from simpleloop.kernels.train_elementwise import silu_mul_backward

        (x,) = ctx.saved_tensors
        return silu_mul_backward(x, g)


def _rmsnorm_forward(self, x, residual=None, _orig=None, **kw):
    if type(x) is not torch.Tensor or not _training(x):
        return _orig(x, residual, **kw)  # (inference: ``RMSNorm.forward``'s ``residual_ready`` too)
    k = _compiled()
    if residual is None:
        return k.rms(x, self.weight, self.eps)
    return k.add_rms(x, residual, self.weight, self.eps)


def _silu_forward(self, x, _orig=None):
    if not _training(x):
        return _orig(x)
    if x.dim() == 2 and x.dtype in (torch.bfloat16, torch.float16) and x.shape[1] % 2 == 0:
        return _SiluMul.apply(x)
    return _compiled().silu_mul(x)


def _rope_apply(self, x, cos, sin, _orig=None):
    if not _training(x):
        return _orig(x, cos, sin)
    return _compiled().rope(x, cos, sin, self.head_dim, self.rotary_dim, self.is_neox_style)


def _rope_forward(self, positions, q, k, scratch=None, _orig=None):
    if not _training(q):
        return _orig(positions, q, k, scratch)
    from simpleloop.kernels.train_elementwise import RopeQK, rope_fits

    cos, sin = self._cos_sin(positions, scratch)
    if rope_fits(q, k, cos, sin, self.head_dim, self.rotary_dim, self.is_neox_style):
        return RopeQK.apply(q, k, cos, sin, self.head_dim)  # (the compiled kernels' values, a third less time)
    return _compiled().rope_qk(q, k, cos, sin, self.head_dim, self.rotary_dim, self.is_neox_style)


def install(model: torch.nn.Module) -> int:
    """Route the training forwards of ``model``'s RMSNorm, SiLU-and-mul and rope modules through the
    compiled functions, and those of Dory's layers through ``train/ngpt.py``'s; returns how many modules were
    patched."""
    from simpleloop.layers.basic import RMSNorm, SiluAndMul
    from simpleloop.layers.rotary import RotaryEmbedding
    from simpleloop.train import ngpt

    n = ngpt.install(model)
    for m in model.modules():
        if type(m) is RMSNorm:
            m.forward = types.MethodType(functools.partial(_rmsnorm_forward, _orig=m.forward), m)
        elif type(m) is SiluAndMul:
            m.forward = types.MethodType(functools.partial(_silu_forward, _orig=m.forward), m)
        elif type(m) is RotaryEmbedding:
            m._apply_rope = types.MethodType(functools.partial(_rope_apply, _orig=m._apply_rope), m)
            m.forward = types.MethodType(functools.partial(_rope_forward, _orig=m.forward), m)
        else:
            continue
        n += 1
    return n
