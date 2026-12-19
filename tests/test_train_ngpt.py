"""Dory's nGPT training ops (simpleloop/train/ngpt.py, kernels/ngpt_train.py): outputs and gradients against autograd
through the reference formulas (the PyTorch paths of models/dory.py), float32 and bfloat16. CPU: the plain-PyTorch
formulas op by op, what they keep for backward (their inputs only), and a Dory model's layers on them. CUDA (skipped
without it): the Triton and compiled kernels at Dory1.0-4B's widths, and a Dory model's training forward with
``train/fused.py`` installed against HF transformers' Dory (float32) and inside the bf16 envelope of the reference
ops."""

from __future__ import annotations

import functools

import pytest
import torch
import torch.nn.functional as F

from conftest import CONFIGS, checkpoint_for, hf_dory, hf_dory_to_checkpoint, random_prompts
from simpleloop.layers.rotary import RotaryEmbedding
from simpleloop.loop.runner import LoopRunner
from simpleloop.models import dory
from simpleloop.train import ngpt
from simpleloop.train.batch import TrainAttention, TrainBatch
from simpleloop.train.model_io import build_model, export_hf_state_dict

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
OPS = ["norm", "slerp", "slerp_renorm", "qk", "gated", "act"]
TINY = dict(hidden=64, heads=4, kv_heads=2, head_dim=16, inter=96)
DORY_4B = dict(hidden=2560, heads=16, kv_heads=4, head_dim=256, inter=7168)


# --------------------------------------------------------------------- the reference formulas (models/dory.py)
def _ref_qk(q, k, cos, sin, sqk, factor, w):
    """``DoryAttention.forward``'s reference rope and q/k normalisation."""
    h, hkv, d = w["heads"], w["kv_heads"], w["head_dim"]
    rope = RotaryEmbedding(d, d)
    t = q.shape[0]
    q, k = rope._apply_rope(q, cos, sin), rope._apply_rope(k, cos, sin)
    s = (sqk.float() * factor).view(1, h, d)
    q = (s.square() * dory.justnorm(q.view(t, h, d)).float()).to(q.dtype).view(t, -1)
    return q, dory.justnorm(k.view(t, hkv, d)).view(t, -1)


def _ref_gated(out, gate, s_gate, factor):
    """``DoryAttention.forward``'s reference output gate."""
    sg = (s_gate.float() * factor).square()
    return dory.justnorm((out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype))


def _ref_act(gu, suv_gate, suv_up, factor):
    """``DoryMLP.forward``'s reference activation."""
    g, u = gu.chunk(2, dim=-1)
    g = g.float() * (suv_gate.float() * factor)
    u = u.float() * (suv_up.float() * factor)
    return dory.justnorm((F.silu(g) * u).to(gu.dtype))


def _case(op, dtype, device, rows, w, params_train, seed=0):
    """(leaf inputs, extra saved inputs, reference fn, ngpt fn) of one op at widths ``w``."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def leaf(*shape, scale=1.0, grad=True):
        x = (torch.randn(*shape, generator=g) * scale).to(device=device, dtype=dtype)
        return x.requires_grad_(grad)

    hd, q_size = w["hidden"], w["heads"] * w["head_dim"]
    if op.startswith("slerp"):
        renorm = op == "slerp_renorm"
        a, b, alpha = leaf(rows, hd), leaf(rows, hd), leaf(hd, scale=0.02, grad=params_train)
        return ([a, b, alpha], [], lambda: dory.slerp_alpha(a, b, alpha, 2.5, renorm=renorm),
                lambda: ngpt.slerp_alpha(a, b, alpha, 2.5, renorm))
    if op == "gated":
        out, gate, s = leaf(rows, q_size), leaf(rows, q_size), leaf(q_size, scale=0.02, grad=params_train)
        return [out, gate, s], [], lambda: _ref_gated(out, gate, s, 60.0), lambda: ngpt.gated_l2norm(out, gate, s, 60.0)
    if op == "act":
        gu = leaf(rows, 2 * w["inter"])
        sg, su = leaf(w["inter"], grad=params_train), leaf(w["inter"], grad=params_train)
        return [gu, sg, su], [], lambda: _ref_act(gu, sg, su, 3.0), lambda: ngpt.ngpt_mlp_act(gu, sg, su, 3.0)
    if op == "qk":
        h, hkv, d = w["heads"], w["kv_heads"], w["head_dim"]
        qkv, sqk = leaf(rows, (h + 2 * hkv) * d), leaf(q_size, scale=0.02, grad=params_train)
        inv = 1.0 / (1e4 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
        freqs = (torch.arange(rows) % 300).float()[:, None] * inv.float()[None, :]
        cos, sin = freqs.cos().to(device), freqs.sin().to(device)

        def split():
            return qkv.split([h * d, hkv * d, hkv * d], dim=1)[:2]

        return ([qkv, sqk], [cos, sin], lambda: _ref_qk(*split(), cos, sin, sqk, 40.0, w),
                lambda: ngpt.rope_qk_norm(*split(), cos, sin, sqk, 40.0, h, hkv, d, d, True))
    x = leaf(rows, hd)
    return [x], [], lambda: dory.justnorm(x), lambda: ngpt.justnorm(x)


def _run(fn, leaves, seed=1):
    """Outputs and the leaves' gradients of ``fn`` for fixed random output gradients."""
    for t in leaves:
        t.grad = None
    out = fn()
    outs = out if isinstance(out, tuple) else (out,)
    g = torch.Generator(device="cpu").manual_seed(seed)
    gos = [torch.randn(o.shape, generator=g).to(o) for o in outs]
    torch.autograd.backward(outs, gos)
    return [o.detach() for o in outs] + [t.grad for t in leaves if t.requires_grad]


def _err(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-30))


# a scale's gradient is a column sum over every row: summed in another order (the kernels: per program, then over the
# programs) more of its bf16 roundings flip than a row reduction's do (the compiled formulas against autograd: up to
# 0.7% of alpha's elements at 16k rows), so the 1-D gradients get this share instead of ``mismatch``
SUM_MISMATCH = 1e-2


def _check(new, ref, dtype, tol32, tol16, mismatch=None):
    """Within ``tol`` x the reference's largest magnitude; ``mismatch`` (bf16): the largest fraction of elements that
    may differ at all (a reduction order flips a rounding now and then) among the tensors with 1000+ elements
    (``SUM_MISMATCH`` for the 1-D ones, the scales' gradients)."""
    for i, (a, b) in enumerate(zip(new, ref)):
        assert a.dtype == b.dtype and a.shape == b.shape, (i, a.dtype, b.dtype, a.shape, b.shape)
        assert _err(a, b) <= (tol32 if dtype == torch.float32 else tol16), (i, _err(a, b))
        if mismatch is not None and dtype != torch.float32 and b.numel() >= 1000:
            frac = float((a != b).float().mean())
            assert frac <= (max(mismatch, SUM_MISMATCH) if b.dim() == 1 else mismatch), (i, frac)


# ----------------------------------------------------------------------------------------------- CPU
@pytest.mark.parametrize("params_train", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("op", OPS)
def test_ops_match_the_reference_formulas(op, dtype, params_train):
    """Each Function's output and gradients (inputs and, when they train, the scales) are autograd's through the
    reference formula: the same products and roundings (float32 to its last bits; bfloat16 bit for bit but for a
    rounding that a last-bit difference may flip)."""
    leaves, _, ref, new = _case(op, dtype, "cpu", 37, TINY, params_train)
    _check(_run(new, leaves), _run(ref, leaves), dtype, 1e-6, 2 ** -8, mismatch=2e-3)


@pytest.mark.parametrize("op", OPS)
def test_ops_keep_their_inputs_only(op):
    """Backward recomputes the elementwise math: what a Function keeps is its input tensors (bf16 here, mostly kept
    by the projections around it anyway), no fp32 intermediate."""
    leaves, extra, _, new = _case(op, torch.bfloat16, "cpu", 37, TINY, True)
    inputs = {t.untyped_storage().data_ptr() for t in leaves + extra}
    kept = []

    def pack(t):
        kept.append(t)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        new()
    assert kept and all(t.untyped_storage().data_ptr() in inputs for t in kept), [(t.dtype, t.shape) for t in kept]


def _dory(dtype, device, **kw):
    cfg = CONFIGS["dory"](**kw)
    model, _, spec = build_model(config=cfg, load=False, device=device, dtype=dtype)
    model.load_weights(checkpoint_for("dory", cfg).items())
    return model, spec, cfg


def _train_forward(model, loops, seqs, layer_fn=None):
    """Logits and gradients (by checkpoint name) of a summed cross-entropy; ``layer_fn``: the layers' forward."""
    from simpleloop.models.dory import DoryLayer

    saved = {}
    if layer_fn is not None:
        for m in model.modules():
            if isinstance(m, DoryLayer):
                saved[m] = m.__dict__.get("forward")
                m.forward = functools.partial(layer_fn, m)
    try:
        model.zero_grad(set_to_none=True)
        dev = next(model.parameters()).device
        b = TrainBatch.from_sequences(seqs, model.cache_layout, TrainAttention("sdpa"), device=dev)
        states = LoopRunner().run_train(model, b, loops)
        logits = model.compute_logits(model.coda(states[-1], b)).float()
        F.cross_entropy(logits, b.labels, ignore_index=-100, reduction="sum").backward()
    finally:
        for m, f in saved.items():
            if f is None:
                del m.forward
            else:
                m.forward = f
    grads = export_hf_state_dict(model, {n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    return logits.detach(), grads


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dory_layers_on_the_functions_match_the_model_file(dtype):
    """A Dory model whose layers run ``ngpt.layer_forward`` (input norm, rope + q/k norms, gated output norm, MLP
    activation, slerp residuals on the Functions) gives the model file's logits and gradients, at depth 3."""
    model, _, _ = _dory(dtype, "cpu")
    seqs = random_prompts(3, 5, 12, seed=4)
    ref_logits, ref = _train_forward(model, 3, seqs)
    logits, got = _train_forward(model, 3, seqs, ngpt.layer_forward)
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    assert _err(logits, ref_logits) <= tol
    assert set(got) == set(ref)
    for k in ref:
        assert _err(got[k], ref[k]) <= tol, (k, _err(got[k], ref[k]))


# ---------------------------------------------------------------------------------------------- CUDA
@needs_cuda
@pytest.mark.parametrize("backend", ["triton", "compiled"])
@pytest.mark.parametrize("params_train", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("op", OPS)
def test_cuda_ops_match_the_reference_formulas(op, dtype, params_train, backend, monkeypatch):
    """The CUDA kernels (``kernels/ngpt_train.py``'s Triton kernels, and the compiled formulas they fall back to) at
    Dory1.0-4B's widths (an odd row count) against autograd through the reference ops on CUDA: float32 to its
    rounding, bfloat16 within a rounding where a reduction order differs (rarely: a fraction of a percent of the
    elements), and only the inputs kept for backward."""
    monkeypatch.setattr(ngpt, "TRITON_KERNELS", backend == "triton")
    leaves, extra, ref, new = _case(op, dtype, "cuda", 1531, DORY_4B, params_train)
    want = _run(ref, leaves)
    got = _run(new, leaves)
    _check(got, want, dtype, 2e-5, 8e-3, mismatch=None if dtype == torch.float32 else 2e-3)
    inputs = {t.untyped_storage().data_ptr() for t in leaves + extra}
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        new()
    assert all(t.untyped_storage().data_ptr() in inputs for t in kept)


@needs_cuda
@pytest.mark.parametrize("params_train", [False, True])
@pytest.mark.parametrize("op", ["slerp", "slerp_renorm", "gated", "act"])
def test_row_kernels_at_a_width_with_a_partial_chunk(op, params_train, monkeypatch):
    """The row kernels at a width that is not two powers of two (1000: chunks of 512 and 488 of 512, masked) and a row
    count that leaves the programs uneven tiles: the compiled formulas' outputs and gradients within a rounding, and
    the reference's."""
    w = dict(hidden=1000, heads=4, kv_heads=2, head_dim=250, inter=1000)
    leaves, _, ref, new = _case(op, torch.bfloat16, "cuda", 2777, w, params_train)
    monkeypatch.setattr(ngpt, "TRITON_KERNELS", False)
    compiled = _run(new, leaves)
    monkeypatch.setattr(ngpt, "TRITON_KERNELS", True)
    got = _run(new, leaves)
    _check(got, compiled, torch.bfloat16, 0.0, 8e-3, mismatch=2e-3)
    _check(got, _run(ref, leaves), torch.bfloat16, 0.0, 8e-3, mismatch=2e-3)


@needs_cuda
@pytest.mark.parametrize("neox,rotary", [(False, 1.0), (True, 0.5)])
def test_rope_variants_the_kernels_do_not_take_fall_back(neox, rotary):
    """Interleaved or partial rope (not Dory's): the compiled formulas take the rope + q/k normalisation."""
    from simpleloop.kernels import ngpt_train

    w = dict(TINY, head_dim=64)
    h, hkv, d = w["heads"], w["kv_heads"], w["head_dim"]
    rd = int(d * rotary)
    assert not ngpt_train.qk_supported(d, rd, neox)
    g = torch.Generator().manual_seed(0)
    qkv = torch.randn(70, (h + 2 * hkv) * d, generator=g).to("cuda", torch.bfloat16).requires_grad_(True)
    sqk = (0.02 * torch.randn(h * d, generator=g)).to("cuda", torch.bfloat16).requires_grad_(True)
    rope = RotaryEmbedding(d, rd, is_neox_style=neox).cuda()
    cos, sin = rope._cos_sin(torch.arange(70, device="cuda"), None)

    def ref():
        q, k = qkv.split([h * d, hkv * d, hkv * d], dim=1)[:2]
        q, k = rope._apply_rope(q, cos, sin), rope._apply_rope(k, cos, sin)
        s = (sqk.float() * 40.0).view(1, h, d)
        q = (s.square() * dory.justnorm(q.reshape(70, h, d)).float()).to(q.dtype).view(70, -1)
        return q, dory.justnorm(k.reshape(70, hkv, d)).view(70, -1)

    def new():
        q, k = qkv.split([h * d, hkv * d, hkv * d], dim=1)[:2]
        return ngpt.rope_qk_norm(q, k, cos, sin, sqk, 40.0, h, hkv, d, rd, neox)

    _check(_run(new, [qkv, sqk]), _run(ref, [qkv, sqk]), torch.bfloat16, 0.0, 8e-3, mismatch=5e-3)


@needs_cuda
def test_installed_training_layers_match_hf_transformers_on_cuda():
    """``train/fused.py``'s ``install`` on a Dory model on CUDA (its layers on ``train/ngpt.py``'s compiled
    Functions): float32 gradients equal HF transformers' Dory as the CPU check does (test_train.py)."""
    from simpleloop.train import fused

    cfg = CONFIGS["dory"]()
    hf = hf_dory(cfg).cuda()
    ids = random_prompts(1, 10, 10, seed=8)[0]
    t = torch.tensor([ids], device="cuda")
    hf(t, labels=t).loss.backward()
    ref = hf_dory_to_checkpoint({n: p.grad for n, p in hf.named_parameters()})
    model, _, _ = build_model(config=cfg, load=False, device="cuda")
    model.load_weights(hf_dory_to_checkpoint(hf.state_dict()).items())
    assert fused.install(model) >= cfg["num_hidden_layers"]
    _, got = _train_forward(model, cfg["n_recurrent_loops"], [ids])
    for k, g in got.items():
        g = g / (len(ids) - 1)  # (HF's loss is the mean over the shifted tokens)
        assert _err(g, ref[k]) <= 2e-4, (k, _err(g, ref[k]))


@needs_cuda
def test_installed_training_layers_in_bf16_stay_in_the_bf16_envelope():
    """bf16 on CUDA at a real head size: the installed training layers' logits and gradients are no further from the
    float32 model (reference ops) than the model file's own bf16 reference ops are (1.5 x their distance + a floor,
    the bf16 envelope rule of test_train_gpu.py), per gradient tensor."""
    from simpleloop.train import fused

    kw = dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2, intermediate_size=512)
    seqs = random_prompts(3, 40, 90, seed=2)
    exact = _train_forward(_dory(torch.float32, "cuda", **kw)[0], 2, seqs)
    model, _, _ = _dory(torch.bfloat16, "cuda", **kw)
    ref = _train_forward(model, 2, seqs)
    fused.install(model)
    got = _train_forward(model, 2, seqs)

    def dist(x, y):
        return float((x.float() - y.float()).abs().mean() / y.float().abs().mean())

    assert dist(got[0], exact[0]) <= 1.5 * dist(ref[0], exact[0]) + 1e-3
    for k in exact[1]:
        assert dist(got[1][k], exact[1][k]) <= 1.5 * dist(ref[1][k], exact[1][k]) + 1e-3, \
            (k, dist(got[1][k], exact[1][k]), dist(ref[1][k], exact[1][k]))
