"""Training versions of Dory's nGPT elementwise ops (``models/dory.py``): autograd Functions that keep their inputs
only, and compute their output (forward) and their gradients (backward) in one kernel each on CUDA.

Under autograd ``models/dory.py`` runs its PyTorch reference ops (its fused Triton kernels are inference-only): a
``justnorm`` is 6 kernels with fp32 intermediates, the slerp residual about 25, the q/k normalisation, the gated
output norm and the MLP activation about 10 each, several of them broadcasts that PyTorch runs unvectorized, and
autograd keeps their fp32 intermediates. On a B200 step of Dory1.0-4B (16k tokens per micro-batch, depth 2, LoRA)
those took three quarters of the GPU time, and a layer visit saved 2.4 GB of tensors (Ouro-1.4B's: 1.2 GB), so that
``recompute auto`` recomputed 64 of the 112 visits.

Each Function below computes the reference formula of ``models/dory.py`` with its roundings, keeps its inputs (bf16
tensors that mostly are kept anyway: the projections' inputs and outputs) and in backward recomputes the elementwise
math and applies autograd's gradient of that formula: the same products and sums, rounded to the low dtype where
autograd rounds them (where the forward converts a bf16 tensor to fp32), up to the order of the reductions. The
``*_fwd`` / ``*_bwd`` functions are that math in plain PyTorch (the CPU path, and the tests' second reference). On
CUDA the rope + q/k norms, the slerp residuals, the gated output norm and the MLP activation's backward run
``kernels/ngpt_train.py``'s Triton kernels, and the other ops (and widths or rope variants those kernels do not take)
the formulas ``torch.compile``d with ``emulate_precision_casts`` (Inductor otherwise keeps an fp32 intermediate across
an explicit ``.to(bfloat16)`` inside a fused kernel, which the reference rounds).

``install(model)`` (called by ``train/fused.py``'s ``install``) routes the training forwards of a Dory model's
layers through them; without autograd (evaluation, a frozen teacher) and off CUDA the layers keep their own forward.
"""

from __future__ import annotations

import functools
import os
import types

import torch
import torch.nn.functional as F

from simpleloop.models.dory import EPS


# ---------------------------------------------------------------------------------------- formulas (plain PyTorch)
def _rsq(xf):
    """rsqrt(sum(x^2) + eps) over the last dim of an fp32 tensor (``justnorm``'s factor)."""
    return torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + EPS)


def _norm(x):
    """``dory.justnorm`` (its reference path)."""
    xf = x.float()
    return (xf * _rsq(xf)).to(x.dtype)


def _norm_grad(xf, r, gf):
    """Autograd's gradient of ``xf * rsqrt(sum(xf^2) + eps)`` (fp32 ``xf``, ``r`` its factor ``_rsq(xf)``) at the
    output's gradient ``gf`` (fp32): the product's two terms, the rsqrt's ``-0.5 g r^3`` and the square's ``2 x``."""
    gs = -0.5 * (gf * xf).sum(-1, keepdim=True) * r.pow(3)
    return gf * r + gs * (2 * xf)


def _norm_grad_dot(xf, r, gf, dot):
    """``_norm_grad`` with the row reduction ``dot = sum(gf * xf)`` given."""
    return gf * r + (-0.5 * dot * r.pow(3)) * (2 * xf)


def _rows_sum(x):
    """Sum over every dim but the last (autograd's reduction of a [..., n] product to a broadcast [n] factor)."""
    return x.reshape(-1, x.shape[-1]).sum(0)


def norm_fwd(x):
    return _norm(x)


def norm_bwd(x, g):
    xf = x.float()
    return _norm_grad(xf, _rsq(xf), g.float()).to(x.dtype)


def slerp_fwd(a, b, alpha, scale: float, renorm: bool):
    """``dory.slerp_alpha``: ``justnorm(ya + |alpha scale| (yb - ya))`` of ``ya, yb = justnorm(a), justnorm(b)``,
    rounded to a's dtype; ``renorm``: its ``justnorm`` (the next layer's input norm)."""
    ya, yb = _norm(a).float(), _norm(b).float()
    rate = (alpha.float() * scale).abs()
    out = _norm(ya + rate * (yb - ya)).to(a.dtype)
    return _norm(out) if renorm else out


def slerp_bwd(a, b, alpha, g, scale: float, renorm: bool, need_alpha: bool):
    af, bf = a.float(), b.float()
    ra, rb = _rsq(af), _rsq(bf)
    ya, yb = (af * ra).to(a.dtype).float(), (bf * rb).to(b.dtype).float()
    v = alpha.float() * scale
    rate = v.abs()
    d = yb - ya
    z = ya + rate * d
    rz = _rsq(z)
    gf = g.float()
    if renorm:  # (through the outer justnorm of the rounded output: its input gradient rounded as autograd does)
        of = (z * rz).to(a.dtype).float()
        gf = _norm_grad(of, _rsq(of), gf).to(a.dtype).float()
    gz = _norm_grad(z, rz, gf)  # (z is fp32: its justnorm keeps fp32)
    gd = gz * rate
    ga = _norm_grad(af, ra, (gz - gd).to(a.dtype).float()).to(a.dtype)
    gb = _norm_grad(bf, rb, gd.to(b.dtype).float()).to(b.dtype)
    galpha = (_rows_sum(gz * d) * v.sgn() * scale).to(alpha.dtype) if need_alpha else None
    return ga, gb, galpha


def qk_fwd(q, k, cos, sin, sqk, factor: float, heads: int, kv_heads: int, head_dim: int, rotary_dim: int,
           neox: bool):
    """``DoryAttention``'s rope (``RotaryEmbedding._apply_rope``) and q/k normalisation: per head
    ``(sqk factor)^2 justnorm(rope(q))`` and ``justnorm(rope(k))``, each rounded as the reference rounds it."""
    t = q.shape[0]
    qr = _rope(q, cos, sin, head_dim, rotary_dim, neox).view(t, heads, head_dim)
    kr = _rope(k, cos, sin, head_dim, rotary_dim, neox).view(t, kv_heads, head_dim)
    s = (sqk.float() * factor).view(1, heads, head_dim)
    qo = (s.square() * _norm(qr).float()).to(q.dtype)
    return qo.view(t, -1), _norm(kr).view(t, -1)


def qk_bwd(q, k, cos, sin, sqk, gq, gk, factor: float, heads: int, kv_heads: int, head_dim: int, rotary_dim: int,
           neox: bool, need_sqk: bool):
    t = q.shape[0]
    qf = _rope(q, cos, sin, head_dim, rotary_dim, neox).view(t, heads, head_dim).float()
    kf = _rope(k, cos, sin, head_dim, rotary_dim, neox).view(t, kv_heads, head_dim).float()
    rq, rk = _rsq(qf), _rsq(kf)
    s = (sqk.float() * factor).view(1, heads, head_dim)
    gqf = gq.reshape(t, heads, head_dim).float()
    gqn = (gqf * s.square()).to(q.dtype).float()  # (the gradient at justnorm(q)'s rounded output)
    gqr = _norm_grad(qf, rq, gqn).to(q.dtype)
    gkr = _norm_grad(kf, rk, gk.reshape(t, kv_heads, head_dim).float()).to(k.dtype)
    gsqk = None
    if need_sqk:
        qn = (qf * rq).to(q.dtype).float()
        gsqk = (_rows_sum((gqf * qn).view(t, -1)).view(heads, head_dim) * (2 * s[0]) * factor).view(-1)
        gsqk = gsqk.to(sqk.dtype)
    return (_rope_grad(gqr.view(t, -1), cos, sin, head_dim, rotary_dim, neox),
            _rope_grad(gkr.view(t, -1), cos, sin, head_dim, rotary_dim, neox), gsqk)


def gated_fwd(out, gate, s_gate, factor: float):
    """``DoryAttention``'s output gate: ``justnorm(out sigmoid(gate (s_gate factor)^2))``, the product rounded to
    out's dtype first."""
    sg = (s_gate.float() * factor).square()
    return _norm((out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype))


def gated_bwd(out, gate, s_gate, g, factor: float, need_s: bool):
    sv = s_gate.float() * factor
    sg = sv.square()
    of, gt = out.float(), gate.float()
    sig = torch.sigmoid(gt * sg)
    pf = (of * sig).to(out.dtype).float()
    gp = _norm_grad(pf, _rsq(pf), g.float()).to(out.dtype).float()
    gout = (gp * sig).to(out.dtype)
    gl = gp * of * (1 - sig) * sig  # (sigmoid's backward, in PyTorch's order: g (1 - y) y)
    ggate = (gl * sg).to(gate.dtype)
    gs = (_rows_sum(gl * gt) * (2 * sv) * factor).to(s_gate.dtype) if need_s else None
    return gout, ggate, gs


def act_fwd(gu, suv_gate, suv_up, factor: float):
    """``DoryMLP``'s activation: ``justnorm(silu(g suv_gate factor) u suv_up factor)`` of the gate / up halves, the
    product rounded to their dtype first."""
    g, u = gu.chunk(2, dim=-1)
    g = g.float() * (suv_gate.float() * factor)
    u = u.float() * (suv_up.float() * factor)
    return _norm((F.silu(g) * u).to(gu.dtype))


def _act_parts(gu, suv_gate, suv_up, factor):
    g, u = gu.chunk(2, dim=-1)
    gf, uf = g.float(), u.float()
    sgv, suv = suv_gate.float() * factor, suv_up.float() * factor
    gs, us = gf * sgv, uf * suv
    sl = F.silu(gs)
    return gf, uf, sgv, suv, gs, us, sl, (sl * us).to(gu.dtype).float()


def act_stats(gu, suv_gate, suv_up, go, factor: float):
    """The MLP activation's backward, its row reductions: the norm's factor and sum(go h) of the rounded product h."""
    af = _act_parts(gu, suv_gate, suv_up, factor)[-1]
    return _rsq(af), (go.float() * af).sum(-1, keepdim=True)


def act_grad(gu, suv_gate, suv_up, go, r, dot, factor: float, need_s: bool):
    """The MLP activation's backward from its row reductions (``act_stats``): elementwise, and the scales' column
    sums."""
    gf, uf, sgv, suv, gs, us, sl, af = _act_parts(gu, suv_gate, suv_up, factor)
    sig = torch.sigmoid(gs)
    ga = _norm_grad_dot(af, r, go.float(), dot).to(gu.dtype).float()
    gsl, gus = ga * us, ga * sl
    ggs = gsl * sig * (1 + gs * (1 - sig))  # (silu's backward, in PyTorch's order)
    dg, du = (ggs * sgv).to(gu.dtype), (gus * suv).to(gu.dtype)
    if not need_s:
        return dg, du, None, None
    return dg, du, (_rows_sum(ggs * gf) * factor).to(suv_gate.dtype), (_rows_sum(gus * uf) * factor).to(suv_up.dtype)


def act_bwd(gu, suv_gate, suv_up, go, factor: float, need_s: bool):
    dg, du, dsg, dsu = act_grad(gu, suv_gate, suv_up, go, *act_stats(gu, suv_gate, suv_up, go, factor), factor, need_s)
    return torch.cat([dg, du], dim=-1), dsg, dsu


def _rope(x, cos, sin, head_dim: int, rotary_dim: int, neox: bool):
    """``RotaryEmbedding._apply_rope``."""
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


def _rope_grad(g, cos, sin, head_dim: int, rotary_dim: int, neox: bool):
    """Autograd's gradient of ``_rope`` at ``g`` (the transposed rotation in fp32, rounded to g's dtype; the
    unrotated part passed through)."""
    t = g.shape[0]
    g = g.view(t, -1, head_dim)
    rot, rest = g[..., :rotary_dim].float(), g[..., rotary_dim:]
    cos, sin = cos[:, None, :], sin[:, None, :]
    if neox:
        g1, g2 = rot.chunk(2, dim=-1)
        out = torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1)
    else:
        g1, g2 = rot[..., 0::2], rot[..., 1::2]
        out = torch.stack([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1).flatten(-2)
    return torch.cat([out.to(g.dtype), rest], dim=-1).view(t, -1)


_FUNCS = dict(norm_fwd=norm_fwd, norm_bwd=norm_bwd, slerp_fwd=slerp_fwd, slerp_bwd=slerp_bwd, qk_fwd=qk_fwd,
              qk_bwd=qk_bwd, gated_fwd=gated_fwd, gated_bwd=gated_bwd, act_fwd=act_fwd, act_bwd=act_bwd,
              act_stats=act_stats, act_grad=act_grad)
# the reference's roundings in the compiled kernels: without this, a fused kernel keeps an fp32 intermediate across an
# explicit .to(bfloat16) (B200, 16k rows at Dory1.0-4B's widths: 17-37% of the bf16 outputs and gradients differed
# from the reference ops, against ~1e-5 with it, the reduction order's share). (IEEE division as well,
# eager_numerics.division_rounding, changed no output and made the MLP activation 1.4-1.8x slower: off.)
COMPILE_OPTIONS = {"emulate_precision_casts": True}


# CUDA: ``kernels/ngpt_train.py``'s Triton kernels where they apply (SIMPLELOOP_NGPT_TRAIN_KERNELS=0: never) for the
# rope + q/k norms, the slerp residuals, the gated output norm and the MLP activation's backward (into one [T, 2I]
# tensor), the compiled formulas above for the rest (the norm, the MLP activation's forward: Inductor's kernel is as
# fast as a hand-written one there) and for widths the kernels do not take. Without the kernels the MLP activation's
# backward runs as two compiled calls, its row reductions and then the elementwise rest, whose two halves are
# concatenated after it: in one graph, and with the concatenation inside, Inductor wrote two fp32 [T, 7168]
# intermediates between its kernels (B200, 16k rows: 1.05 ms against 0.77 ms split)
TRITON_KERNELS = os.environ.get("SIMPLELOOP_NGPT_TRAIN_KERNELS", "1") == "1"


@functools.cache
def _compiled():
    c = functools.partial(torch.compile, dynamic=False, options=COMPILE_OPTIONS)
    k = types.SimpleNamespace(**{name: c(fn) for name, fn in _FUNCS.items()})
    out = types.SimpleNamespace(**vars(k))

    def act_bwd(gu, sg, su, g, f, need):  # (the halves' gradients from one kernel, concatenated apart: the same bits)
        dg, du, dsg, dsu = k.act_grad(gu, sg, su, g, *k.act_stats(gu, sg, su, g, f), f, need)
        return torch.cat([dg, du], dim=-1), dsg, dsu

    out.act_bwd = act_bwd
    return out


@functools.cache
def _triton():
    from simpleloop.kernels import ngpt_train as K

    c = _compiled()
    out = types.SimpleNamespace(**vars(c))

    def qk_fwd(q, k, cos, sin, sqk, factor, heads, kv_heads, head_dim, rotary_dim, neox):
        if not K.qk_supported(head_dim, rotary_dim, neox):
            return c.qk_fwd(q, k, cos, sin, sqk, factor, heads, kv_heads, head_dim, rotary_dim, neox)
        return K.qk_fwd(q, k, cos, sin, sqk, factor, heads, kv_heads, head_dim, EPS)

    def qk_bwd(q, k, cos, sin, sqk, gq, gk, factor, heads, kv_heads, head_dim, rotary_dim, neox, need_sqk):
        if not K.qk_supported(head_dim, rotary_dim, neox):
            return c.qk_bwd(q, k, cos, sin, sqk, gq, gk, factor, heads, kv_heads, head_dim, rotary_dim, neox, need_sqk)
        return K.qk_bwd(q, k, cos, sin, sqk, gq, gk, factor, heads, kv_heads, head_dim, need_sqk, EPS)

    out.qk_fwd, out.qk_bwd = qk_fwd, qk_bwd

    def routed(name, width):  # (the kernel where it takes the row width, else the compiled formula)
        kernel, compiled = getattr(K, name), getattr(c, name)
        ok = K.act_supported if name.startswith("act") else K.rows_supported
        return lambda x, *args: kernel(x, *args, EPS) if ok(width(x)) else compiled(x, *args)

    for name in ("slerp_fwd", "slerp_bwd", "gated_fwd", "gated_bwd"):
        setattr(out, name, routed(name, lambda x: x.shape[-1]))
    out.act_bwd = routed("act_bwd", lambda x: x.shape[-1] // 2)
    return out


_EAGER = types.SimpleNamespace(**_FUNCS)


def _k(x: torch.Tensor):
    if not x.is_cuda:
        return _EAGER
    return _triton() if TRITON_KERNELS else _compiled()


# ------------------------------------------------------------------------------------------------- the Functions
class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _k(x).norm_fwd(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return _k(x).norm_bwd(x, g)


class _Slerp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, alpha, scale, renorm):
        ctx.save_for_backward(a, b, alpha)
        ctx.scale, ctx.renorm = scale, renorm
        return _k(a).slerp_fwd(a, b, alpha, scale, renorm)

    @staticmethod
    def backward(ctx, g):
        a, b, alpha = ctx.saved_tensors
        ga, gb, galpha = _k(a).slerp_bwd(a, b, alpha, g, ctx.scale, ctx.renorm, ctx.needs_input_grad[2])
        return ga, gb, galpha, None, None


class _QKNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin, sqk, factor, heads, kv_heads, head_dim, rotary_dim, neox):
        ctx.save_for_backward(q, k, cos, sin, sqk)
        ctx.static = (factor, heads, kv_heads, head_dim, rotary_dim, neox)
        return _k(q).qk_fwd(q, k, cos, sin, sqk, *ctx.static)

    @staticmethod
    def backward(ctx, gq, gk):
        q, k, cos, sin, sqk = ctx.saved_tensors
        dq, dk, dsqk = _k(q).qk_bwd(q, k, cos, sin, sqk, gq, gk, *ctx.static, ctx.needs_input_grad[4])
        return dq, dk, None, None, dsqk, None, None, None, None, None, None


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, gate, s_gate, factor):
        ctx.save_for_backward(out, gate, s_gate)
        ctx.factor = factor
        return _k(out).gated_fwd(out, gate, s_gate, factor)

    @staticmethod
    def backward(ctx, g):
        out, gate, s_gate = ctx.saved_tensors
        dout, dgate, ds = _k(out).gated_bwd(out, gate, s_gate, g, ctx.factor, ctx.needs_input_grad[2])
        return dout, dgate, ds, None


class _MlpAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu, suv_gate, suv_up, factor):
        ctx.save_for_backward(gu, suv_gate, suv_up)
        ctx.factor = factor
        return _k(gu).act_fwd(gu, suv_gate, suv_up, factor)

    @staticmethod
    def backward(ctx, g):
        gu, suv_gate, suv_up = ctx.saved_tensors
        need = ctx.needs_input_grad
        dgu, dg, du = _k(gu).act_bwd(gu, suv_gate, suv_up, g, ctx.factor, need[1] or need[2])
        return dgu, dg, du, None


def justnorm(x: torch.Tensor) -> torch.Tensor:
    return _Norm.apply(x)


def slerp_alpha(a, b, alpha, alpha_scale: float, renorm: bool = False) -> torch.Tensor:
    return _Slerp.apply(a, b, alpha, float(alpha_scale), bool(renorm))


def rope_qk_norm(q, k, cos, sin, sqk, factor: float, heads: int, kv_heads: int, head_dim: int, rotary_dim: int,
                 neox: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return _QKNorm.apply(q, k, cos, sin, sqk, float(factor), heads, kv_heads, head_dim, rotary_dim, bool(neox))


def gated_l2norm(out, gate, s_gate, factor: float) -> torch.Tensor:
    return _GatedNorm.apply(out, gate, s_gate, float(factor))


def ngpt_mlp_act(gu, suv_gate, suv_up, factor: float) -> torch.Tensor:
    return _MlpAct.apply(gu, suv_gate, suv_up, float(factor))


# ------------------------------------------------------------------------------------- the layers' training forward
def _attention(a, positions, h, fb, loop_idx):
    """``DoryAttention.forward``'s reference path (no ``keep``) on the Functions above."""
    q, k, v = a.qkv_proj.split(a.qkv_proj(h))
    gate = a.g_proj(h)
    rope = a.rotary_emb
    cos, sin = rope._cos_sin(positions, fb.scratch)
    q, k = rope_qk_norm(q, k, cos, sin, a.sqk, a._sqk_factor, a.num_heads, a.num_kv_heads, a.head_dim,
                        rope.rotary_dim, rope.is_neox_style)
    out = a.attn(q, k, v, fb, loop_idx)
    return a.o_proj(gated_l2norm(out, gate, a.s_gate, a._s_gate_factor))


def _mlp(m, h):
    """``DoryMLP.forward``'s reference path (no ``rows``) on the Functions above."""
    return m.down_proj(ngpt_mlp_act(m.gate_up_proj(h), m.suv_gate, m.suv_up, m._suv_factor))


def layer_forward(layer, positions, h, fb, loop_idx=0, normed=False, renorm=False):
    """``DoryLayer.forward``'s reference path (no ``keep`` / ``rows``) on the Functions above."""
    if not normed:
        h = justnorm(h)
    if layer.is_attention:
        mixed, alpha = _attention(layer.mixer, positions, h, fb, loop_idx), layer.attn_alpha
    else:
        mixed, alpha = _mlp(layer.mixer, h), layer.mlp_alpha
    return slerp_alpha(h, mixed, alpha, layer._alpha_scale, renorm)


def _layer_forward(self, positions, h, fb, loop_idx=0, normed=False, renorm=False, keep=None, rows=False,
                   _orig=None):
    """``DoryLayer.forward`` in training forwards on CUDA (``layer_forward``); anything else (no autograd, the CPU, a
    pruned layer's ``keep`` / ``rows``) takes the layer's own forward."""
    if keep is not None or rows or type(h) is not torch.Tensor or not (torch.is_grad_enabled() and h.is_cuda):
        return _orig(positions, h, fb, loop_idx, normed=normed, renorm=renorm, keep=keep, rows=rows)
    return layer_forward(self, positions, h, fb, loop_idx, normed, renorm)


def install(model: torch.nn.Module) -> int:
    """Route the training forwards of ``model``'s Dory layers through the Functions above (their instances: inference
    is untouched); returns how many layers were patched."""
    from simpleloop.models.dory import DoryLayer

    n = 0
    for m in model.modules():
        if isinstance(m, DoryLayer):
            m.forward = types.MethodType(functools.partial(_layer_forward, _orig=m.forward), m)
            n += 1
    return n
