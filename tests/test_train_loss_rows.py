"""The losses run the LM head on the labelled tokens only (simpleloop/train/losses.py: ``LossContext.exit_rows``,
``_RowsCE``): every loss kind gives the loss, metrics and gradients of the implementation before that change
(the head on every token, chunks of all rows recomputed in backward; kept here as the reference) within float32
rounding, at depth 1 and deeper, with and without a teacher, on models whose coda is nothing (Ouro), a norm
(Nanbeige) or attention layers (Dory, whose logits are fp32 with a trained scale). SFT-like batches: prompt spans,
documents' last tokens and a padding sequence labelled -100. CPU, float32."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from conftest import CONFIGS, VOCAB, checkpoint_for
from simpleloop.loop.runner import LoopRunner
from simpleloop.train.batch import TrainAttention, TrainBatch
from simpleloop.train.losses import (FinalCE, LossContext, PerLoopCE, RetrofitLoss, TeacherOutput, _ce_and_grad,
                                     _ScaledRowsCE, chunked_ce, loss_from_spec)
from simpleloop.train.model_io import build_model


# ------------------------------------------------------- the implementation before the change (all rows)
def _old_chunked(fn, chunk, labels, *tensors):
    n = (labels != -100).sum().clamp(min=1)
    total = None
    for s in range(0, labels.shape[0], chunk):
        args = [t[s : s + chunk] for t in tensors] + [labels[s : s + chunk]]
        part = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
        total = part if total is None else total + part
    return total / n


def _old_ce_sum(hidden, labels, logits_fn):
    return F.cross_entropy(logits_fn(hidden), labels, ignore_index=-100, reduction="sum")


def _old_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return (kl * (labels != -100)).sum()


def _old_ce_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    ce = F.nll_loss(logp, labels, ignore_index=-100, reduction="sum")
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return torch.stack([ce, (kl * (labels != -100)).sum()])


class OldContext(LossContext):
    """``LossContext`` as it was: every term over every token's exit."""

    def ce(self, r):
        return _old_chunked(lambda h, lab: _old_ce_sum(h, lab, self.logits), self.chunk, self.batch.labels,
                            self.exit_hidden(r))

    def ce_and_kl(self, r):
        t_logits = lambda x: self.teacher.logits_fn(x).float()  # noqa: E731
        both = _old_chunked(lambda h, th, lab: _old_ce_kl_sum(h, th, lab, self.logits, t_logits), self.chunk,
                            self.batch.labels, self.exit_hidden(r), self.teacher.hidden)
        return both[0], both[1]

    def kl_to_teacher(self, r):
        t_logits = lambda x: self.teacher.logits_fn(x).float()  # noqa: E731
        return _old_chunked(lambda h, th, lab: _old_kl_sum(h, th, lab, self.logits, t_logits), self.chunk,
                            self.batch.labels, self.exit_hidden(r), self.teacher.hidden)


# ------------------------------------------------------------------------------------- helpers
ARCHS = ["ouro", "nanbeige", "dory"]


def _model(arch, scale=1.0):
    cfg = CONFIGS[arch]()
    model, _, spec = build_model(config=cfg, load=False, device="cpu")
    model.load_weights(checkpoint_for(arch, cfg).items())
    if scale != 1.0:  # (a different model: the teacher)
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(scale)
    return model, spec


def _sft_batch(model, seed=0, labelled=True):
    """Documents with a prompt (labels -100) and a response (the next token), -100 at each document's last
    token, and a padding sequence with no label at all; ``labelled=False``: no label anywhere."""
    g = torch.Generator().manual_seed(seed)
    seqs, labels = [], []
    for n, p in ((13, 4), (9, 0), (17, 9), (6, 2)):
        ids = torch.randint(1, VOCAB, (n,), generator=g).tolist()
        lab = ids[1:] + [-100]
        lab[:p] = [-100] * p
        seqs.append(ids)
        labels.append(lab if labelled else [-100] * n)
    seqs.append([0] * 5)
    labels.append([-100] * 5)
    return TrainBatch.from_sequences(seqs, model.cache_layout, TrainAttention("sdpa"), labels=labels)


def _teacher_output(teacher, batch, depth):
    with torch.no_grad():
        tb = batch.replace(state=type(batch.state)())
        states = LoopRunner().run_train(teacher, tb, depth, keep_states=False)
        return TeacherOutput(teacher.coda(states[-1], tb), teacher.compute_logits)


def _run(model, batch, depth, loss_fn, teacher, chunk, ctx_cls):
    model.zero_grad(set_to_none=True)
    states = LoopRunner().run_train(model, batch, depth)
    ctx = ctx_cls(model, batch, states, depth, 0, teacher, chunk)
    loss, metrics = loss_fn(ctx)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    return float(loss.detach()), {k: float(v) for k, v in metrics.items()}, grads


def _close(a, b, tol=1e-5):
    return float((a - b).abs().max()) <= tol * max(float(b.abs().max()), 1e-6)


LOSSES = {
    "final": lambda: FinalCE(),
    "per_loop": lambda: PerLoopCE([0.5, 0.25, 1.0]),
    "retrofit_teacher": lambda: RetrofitLoss(exits={1: 0.3}, kd=0.1, kd_exit=1),  # CE + KL from one evaluation
    "retrofit_kd_exit2": lambda: loss_from_spec("retrofit:exit1=0.3,kd=0.2,kd_exit=2"),  # CE and KL apart at exit 2
    "retrofit_no_teacher": lambda: RetrofitLoss(exits={1: 0.3}, kd=0.0),
}


# --------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("kind", sorted(LOSSES))
@pytest.mark.parametrize("arch", ARCHS)
def test_labelled_rows_give_the_old_loss_and_gradients(arch, kind):
    model, spec = _model(arch)
    batch = _sft_batch(model)
    n = int((batch.labels != -100).sum())
    assert 0 < n < batch.num_tokens and torch.equal(batch.label_rows, (batch.labels != -100).nonzero().squeeze(1))
    teacher = _model(arch, 1.05)[0] if kind in ("retrofit_teacher", "retrofit_kd_exit2") else None
    for depth in sorted({spec.min_loops, 2, spec.max_loops}):
        tout = _teacher_output(teacher, batch, depth) if teacher is not None else None
        for chunk in (5, 8192):  # several chunks (5 rows; the new path's chunks are balanced), one chunk
            new = _run(model, batch, depth, LOSSES[kind](), tout, chunk, LossContext)
            old = _run(model, batch, depth, LOSSES[kind](), tout, chunk, OldContext)
            assert new[0] == pytest.approx(old[0], rel=1e-5), (depth, chunk)
            assert new[1].keys() == old[1].keys()
            for k in old[1]:
                assert new[1][k] == pytest.approx(old[1][k], rel=1e-5), (depth, chunk, k)
            assert new[2].keys() == old[2].keys(), (depth, chunk)
            for k in old[2]:
                assert _close(new[2][k], old[2][k]), (depth, chunk, k, float((new[2][k] - old[2][k]).abs().max()))
            if tout is not None:
                assert any(k.startswith("kl_exit") and v > 0 for k, v in new[1].items())


@pytest.mark.parametrize("arch", ARCHS)
def test_evaluation_loss_equals_the_old_one(arch):
    """Without autograd (``LoopTrainer.evaluate``) the CE takes the plain path over the labelled rows."""
    model, spec = _model(arch)
    batch = _sft_batch(model, seed=3)
    with torch.no_grad():
        states = LoopRunner().run_train(model, batch, spec.max_loops)
        for chunk in (3, 8192):
            new = LossContext(model, batch, states, spec.max_loops, 0, None, chunk).ce(spec.max_loops)
            old = OldContext(model, batch, states, spec.max_loops, 0, None, chunk).ce(spec.max_loops)
            assert float(new) == pytest.approx(float(old), rel=1e-6)


def test_a_micro_batch_without_labels_has_zero_loss_and_zero_gradients():
    model, spec = _model("ouro")
    batch = _sft_batch(model, labelled=False)
    assert batch.label_rows.numel() == 0
    new = _run(model, batch, 2, FinalCE(), None, 8192, LossContext)
    old = _run(model, batch, 2, FinalCE(), None, 8192, OldContext)
    assert new[0] == old[0] == 0.0
    assert new[2].keys() == old[2].keys() and all(float(g.abs().max()) == 0 for g in new[2].values())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ce_and_its_gradient_from_one_pass(dtype):
    """``_ce_and_grad`` (the kernel ``_RowsCE`` runs, compiled on CUDA): F.cross_entropy on the fp32 logits and
    autograd's gradient through ``logits.float()``, rows labelled -100 included."""
    g = torch.Generator().manual_seed(0)
    logits = (torch.randn(37, 301, generator=g) * 4).to(dtype).requires_grad_(True)
    labels = torch.randint(0, 301, (37,), generator=g)
    labels[[0, 5, 6, 36]] = -100
    scale = torch.tensor(1 / 33)
    ref = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum") * scale
    ref.backward()
    loss, grad = _ce_and_grad(logits.detach(), labels, scale)
    assert grad.dtype == dtype and float(loss) == pytest.approx(float(ref.detach()), rel=1e-6)
    assert float(grad[labels == -100].abs().max()) == 0
    if dtype == torch.float32:
        assert _close(grad, logits.grad, 1e-6)
    else:  # (rounded to bf16 once on both sides: at most one bf16 step apart)
        assert float((grad.float() - logits.grad.float()).abs().max()) <= 2**-8 * float(logits.grad.float().abs().max())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_ce_in_bf16_on_cuda():
    """The compiled kernel on CUDA in bf16: its loss and gradient equal the eager formulas', and the CE over the
    labelled rows (``_RowsCE``) has the old path's loss and is as close to an fp64 reference in its gradients."""
    from simpleloop.train.losses import _compiled, _rows_dynamic

    g = torch.Generator(device="cuda").manual_seed(0)
    T, H, V = 3000, 256, 5000
    h0 = torch.randn(T, H, device="cuda", generator=g).to(torch.bfloat16)
    w0 = (torch.randn(V, H, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    labels = torch.randint(0, V, (T,), device="cuda", generator=g)
    labels[torch.rand(T, device="cuda", generator=g) < 0.2] = -100
    rows = (labels != -100).nonzero().squeeze(1)
    logits = F.linear(h0[:700], w0)
    scale = torch.tensor(1 / 650, device="cuda")
    for n in (700, 333):  # (one compilation for both row counts)
        lab = labels[:n]
        le, ge = _ce_and_grad(logits[:n], lab, scale)
        _rows_dynamic(logits[:n], lab)
        lc, gc = _compiled()[0](logits[:n], lab, scale)
        assert float(lc) == pytest.approx(float(le), rel=1e-6) and gc.dtype == torch.bfloat16
        assert float((gc.float() - ge.float()).abs().max()) <= 2**-8 * float(ge.float().abs().max())
        go = torch.tensor(0.37, device="cuda")
        assert torch.equal(_compiled()[1](gc, go), (gc.float() * go).to(torch.bfloat16))

    def grads(new):
        h, w = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
        if new:
            loss = chunked_ce(h.index_select(0, rows), labels.index_select(0, rows), lambda x: F.linear(x, w), 1024)
        else:
            loss = _old_chunked(lambda x, lab: _old_ce_sum(x, lab, lambda y: F.linear(y, w).float()), 1024, labels, h)
        loss.backward()
        return float(loss.detach()), h.grad.float(), w.grad.float()

    hr, wr = h0.double().requires_grad_(True), w0.double().requires_grad_(True)
    ref = F.cross_entropy(hr @ wr.T, labels, ignore_index=-100)
    ref.backward()
    new, old = grads(True), grads(False)
    assert new[0] == pytest.approx(old[0], rel=1e-5) and new[0] == pytest.approx(float(ref), rel=1e-4)
    for i, r in ((1, hr.grad.float()), (2, wr.grad.float())):
        err_new, err_old = float((new[i] - r).norm() / r.norm()), float((old[i] - r).norm() / r.norm())
        assert err_new < 1e-2 and err_new <= 1.2 * err_old + 1e-6, (i, err_new, err_old)


def _rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scaled_rows_ce_matches_cross_entropy_on_scaled_logits(dtype, device):
    """``_ScaledRowsCE`` (Dory: the head's product and its fp32 column scale, the scale applied inside the kernel, the
    softmax recomputed in backward from the log-sum-exp) = autograd through ``F.cross_entropy(logits.float() * col)``:
    the loss, the product's gradient (in its dtype; bf16 within a rounding) and the scale's, with an outer factor on
    the loss (the backward's incoming gradient)."""
    g = torch.Generator().manual_seed(0)
    logits = (torch.randn(53, 301, generator=g) * 3).to(device=device, dtype=dtype).requires_grad_(True)
    col = (1 + 0.3 * torch.randn(301, generator=g)).to(device).requires_grad_(True)
    labels = torch.randint(0, 301, (53,), generator=g)
    labels[::5] = -100
    labels = labels.to(device)
    scale = 1.0 / (labels != -100).sum()
    outs = []
    for fused in (False, True):
        logits.grad = col.grad = None
        if fused:
            loss = _ScaledRowsCE.apply(logits, col, labels, scale)
        else:
            loss = F.cross_entropy(logits.float() * col, labels, ignore_index=-100, reduction="sum") * scale
        (0.7 * loss).backward()
        outs.append([loss.detach(), col.grad, logits.grad])
    (loss, dcol, dlogits), (ref_loss, ref_dcol, ref_dlogits) = outs[1], outs[0]
    assert dlogits.dtype == dtype and _rel(loss, ref_loss) <= 1e-5 and _rel(dcol, ref_dcol) <= 1e-5
    assert _rel(dlogits, ref_dlogits) <= (1e-5 if dtype == torch.float32 else 2 ** -8)
    if dtype != torch.float32:
        assert float((dlogits != ref_dlogits).float().mean()) <= 1e-3


def test_chunked_ce_takes_the_model_logits_parts():
    """``chunked_ce`` with Dory's ``compute_logits_parts`` = with its ``compute_logits``: the loss and the gradients of
    the hidden rows and of the head (weight and logit scale), in several chunks of rows; and the parts multiply to
    ``compute_logits`` bit for bit."""
    model, _ = _model("dory")
    cfg = model.config
    g = torch.Generator().manual_seed(3)
    hidden = torch.randn(41, cfg.get("hidden_size"), generator=g).requires_grad_(True)
    labels = torch.randint(0, cfg.get("vocab_size"), (41,), generator=g)
    labels[::4] = -100
    head = [model.lm_head.weight, model.lm_head.logit_scale]
    outs = []
    for parts in (None, model.compute_logits_parts):
        hidden.grad = None
        model.zero_grad(set_to_none=True)
        loss = chunked_ce(hidden, labels, model.compute_logits, chunk=16, parts_fn=parts)
        loss.backward()
        outs.append([loss.detach(), hidden.grad] + [p.grad for p in head])
    for a, b in zip(outs[1], outs[0]):
        assert _rel(a, b) <= 1e-5
    with torch.no_grad():
        logits, col = model.compute_logits_parts(hidden)
        assert torch.equal(logits.float() * col, model.compute_logits(hidden))


def test_chunked_ce_of_unfiltered_rows_skips_the_unlabelled_ones():
    """``chunked_ce`` itself still means the mean over the rows not labelled -100 of what it is given."""
    g = torch.Generator().manual_seed(1)
    h = torch.randn(23, 8, generator=g, requires_grad=True)
    w = torch.randn(11, 8, generator=g, requires_grad=True)
    labels = torch.randint(0, 11, (23,), generator=g)
    labels[3:9] = -100
    got = chunked_ce(h, labels, lambda x: x @ w.T, chunk=4)
    got.backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    ref = F.cross_entropy(h @ w.T, labels, ignore_index=-100)
    ref.backward()
    assert float(got.detach()) == pytest.approx(float(ref.detach()), rel=1e-6)
    assert _close(gh, h.grad, 1e-6) and _close(gw, w.grad, 1e-6) and float(gh[3:9].abs().max()) == 0


def test_trainer_batches_carry_the_labelled_rows_and_the_head_is_counted_on_them(tmp_path):
    """``make_batch`` computes ``label_rows`` on the host; the MFU counts the LM head on those rows only."""
    import numpy as np

    from test_train import _trainer, _write_checkpoint
    from test_train_chat_data import _packed_file

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    path, *_ = _packed_file(tmp_path, [13, 9, 17, 6, 21, 11, 8], [4, 0, 9, 2, 10, 3, 1])
    tr = _trainer(tmp_path, ckpt, path, "out", tokens_per_micro=48, max_seq_len=24, depth="fixed:2", grad_accum=1,
                  steps=1)
    try:
        mb = tr.data.micro_batch(0)
        batch = tr.make_batch(mb)
        want = np.flatnonzero(np.asarray(mb.labels) != -100)
        assert 0 < len(want) < batch.num_tokens and batch.label_rows.tolist() == want.tolist()
        every = batch.replace(label_rows=torch.arange(batch.num_tokens - batch.num_pad))
        assert batch.replace(labels=torch.full_like(batch.labels, -100)).label_rows.numel() == 0  # (not kept stale)
        head = cfg["vocab_size"] * cfg["hidden_size"] * tr._head_mult
        extra = tr._micro_batch_flops(every, 1, False) - tr._micro_batch_flops(batch, 1, False)
        assert extra == pytest.approx(head * (batch.num_tokens - batch.num_pad - len(want)))
        m = tr.train_step()
        assert np.isfinite(m["loss"]) and m["loss"] > 0
    finally:
        tr.close()
