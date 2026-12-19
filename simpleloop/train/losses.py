"""Pluggable training losses over the exits of a loop program (metrics are detached tensors).

A loss is a callable ``loss(ctx) -> (scalar tensor, {name: float})`` (``LossFn``). ``LossContext`` gives
it what the training forward produced: the state after every loop (``LoopRunner.run_train``), the
exit after loop r (``ctx.exit_hidden(r)``: the coda applied to that state, computed once), the labels,
the depth of this micro-batch, the step, and the frozen teacher's hidden states when the trainer has
a teacher. The built-in terms read only the labelled tokens (label != -100): ``ctx.exit_rows(r)`` gathers those
rows of an exit before the LM head, so prompt tokens, padding and every document's last token never reach it
(gradients flow back through the gather). Cross-entropy and KL are computed in chunks of those rows, so the
[tokens, vocab] logits never exist in full: under autograd the cross-entropy's gradient with respect to a chunk's
logits is computed in its forward from one read of the logits (``_RowsCE``; the same fp32 math as
``F.cross_entropy`` on the logits in fp32) and kept for backward, so the logits are neither kept nor recomputed;
the KL terms recompute their chunk in backward.

Built in: ``FinalCE`` (the LM loss at the final depth), ``PerLoopCE`` (weighted CE at every exit),
``RetrofitLoss`` (final CE + weighted CE at earlier exits + KL to the teacher at one exit; the gated
retrofit recipe). Adaptive-depth objectives (an exit distribution, an exit-gate loss) plug in as
further ``LossFn`` classes reading the same context; ``loss_from_spec`` maps CLI names to classes.
``router_load_balancing_loss`` is the sparse-MoE models' auxiliary term (the trainer adds it to any loss:
``TrainConfig.router_aux_loss_coef``).
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class TeacherOutput:
    hidden: torch.Tensor  # [T, H] the teacher's LM-head input at its exit
    logits_fn: Callable[[torch.Tensor], torch.Tensor]


@dataclass
class LossContext:
    model: object  # LoopCausalLM
    batch: object  # TrainBatch
    states: list  # LoopState after loop 1..num_loops
    num_loops: int
    step: int
    teacher: TeacherOutput | None = None
    chunk: int = 8192
    _exits: dict = field(default_factory=dict)
    _exit_rows: dict = field(default_factory=dict)
    _row_cache: dict = field(default_factory=dict)  # "rows", "labels", "teacher": rows, row_labels, the teacher's input

    def exit_hidden(self, r: int) -> torch.Tensor:
        """The LM head's input after loop ``r`` (1-based): the coda on that loop's state, every token."""
        if not 1 <= r <= self.num_loops:
            raise ValueError(f"exit {r} outside 1..{self.num_loops}")
        if r not in self._exits:
            self._exits[r] = self.model.coda(self.states[r - 1], self.batch)
        return self._exits[r]

    @property
    def rows(self) -> torch.Tensor:
        """The labelled tokens' indices (label != -100, ascending; ``TrainBatch.label_rows``): the rows a term
        over the labels reads."""
        if "rows" not in self._row_cache:
            rows = getattr(self.batch, "label_rows", None)
            self._row_cache["rows"] = label_rows(self.batch.labels) if rows is None else rows
        return self._row_cache["rows"]

    @property
    def row_labels(self) -> torch.Tensor:
        """The labels at ``rows`` (none of them -100)."""
        if "labels" not in self._row_cache:
            self._row_cache["labels"] = self.batch.labels.index_select(0, self.rows)
        return self._row_cache["labels"]

    def exit_rows(self, r: int) -> torch.Tensor:
        """``exit_hidden(r)`` at the labelled tokens only (``rows``): the LM head's input of every term that reads
        nothing but labelled tokens (gradients reach the exit through the gather)."""
        if r not in self._exit_rows:
            self._exit_rows[r] = self.exit_hidden(r).index_select(0, self.rows)
        return self._exit_rows[r]

    def _teacher_rows(self) -> torch.Tensor:
        if self.teacher is None:
            raise ValueError("this loss needs a teacher (TrainConfig.teacher)")
        if "teacher" not in self._row_cache:
            self._row_cache["teacher"] = self.teacher.hidden.index_select(0, self.rows)
        return self._row_cache["teacher"]

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.model.compute_logits(hidden).float()

    def ce(self, r: int) -> torch.Tensor:
        """Mean next-token cross-entropy at exit ``r`` over the labelled tokens."""
        return chunked_ce(self.exit_rows(r), self.row_labels, self.model.compute_logits, self.chunk,
                          parts_fn=getattr(self.model, "compute_logits_parts", None))

    def ce_and_kl(self, r: int) -> tuple[torch.Tensor, torch.Tensor]:
        """CE and KL(teacher || model) at exit ``r`` from one evaluation of its logits per chunk."""
        t_hidden = self._teacher_rows()
        both = _chunked(lambda h, th, lab: _ce_kl_sum(h, th, lab, self.logits, lambda x: self.teacher.logits_fn(x).float()),
                        self.chunk, self.row_labels, self.exit_rows(r), t_hidden)
        return both[0], both[1]

    def kl_to_teacher(self, r: int) -> torch.Tensor:
        """Mean forward KL(teacher || model) at exit ``r`` over the labelled tokens."""
        t_hidden = self._teacher_rows()
        return chunked_kl(self.exit_rows(r), t_hidden, self.row_labels, self.logits,
                          lambda h: self.teacher.logits_fn(h).float(), self.chunk)


class LossFn(Protocol):
    needs_teacher: bool

    def __call__(self, ctx: LossContext) -> tuple[torch.Tensor, dict[str, float]]: ...


# --------------------------------------------------------------------------- kernels
def label_rows(labels: torch.Tensor) -> torch.Tensor:
    """The indices of the labelled tokens (label != -100), ascending."""
    return (labels != -100).nonzero().squeeze(1)


def _ce_sum(hidden, labels, logits_fn):
    return F.cross_entropy(logits_fn(hidden).float(), labels, ignore_index=-100, reduction="sum")


def _kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logp = F.log_softmax(logits_fn(hidden), -1)
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return (kl * (labels != -100)).sum()


def _ce_kl_sum(hidden, t_hidden, labels, logits_fn, t_logits_fn):
    logits = logits_fn(hidden)
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp, labels, ignore_index=-100, reduction="sum")
    with torch.no_grad():
        logq = F.log_softmax(t_logits_fn(t_hidden), -1)
    kl = (logq.exp() * (logq - logp)).sum(-1)
    return torch.stack([ce, (kl * (labels != -100)).sum()])


def _ce_and_grad(logits, labels, scale):
    """``F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum") * scale`` and its gradient with
    respect to ``logits``, in their dtype: (softmax - one-hot) x scale per labelled row, 0 for a row labelled -100.
    The fp32 math of PyTorch's (max-shifted log-sum-exp); compiled, one read of the logits and one write."""
    x = logits.float()
    keep = labels != -100
    lab = torch.where(keep, labels, 0)
    m = x.amax(-1, keepdim=True)
    lse = m + (x - m).exp().sum(-1, keepdim=True).log()
    loss = torch.where(keep, (lse - x.gather(1, lab[:, None])).squeeze(1), 0.0).sum() * scale
    p = (x - lse).exp()
    hit = torch.arange(x.shape[1], device=x.device) == lab[:, None]
    grad = torch.where(keep[:, None], torch.where(hit, p - 1.0, p) * scale, 0.0)
    return loss, grad.to(logits.dtype)


def _scaled(grad, go):
    return (grad.float() * go).to(grad.dtype)  # (in fp32: ``grad * go`` would round the fp32 factor to bf16 first)


@functools.cache
def _compiled():
    """The CUDA versions of ``_ce_and_grad`` and of the backward's scaling (eager, a bf16 tensor times a 0-d fp32
    one takes a casting path at a quarter of the bandwidth). Compiled for any number of rows (``_rows_dynamic``)
    and the vocabulary's size: a dynamic vocabulary made the CE kernel 1.5x slower."""
    return torch.compile(_ce_and_grad), torch.compile(_scaled)


def _rows_dynamic(*tensors):
    for t in tensors:  # (chunks of the labelled rows: one compilation for every row count)
        torch._dynamo.maybe_mark_dynamic(t, 0)


class _RowsCE(torch.autograd.Function):
    """``_ce_and_grad``'s loss of a chunk of logits; the gradient it computes in forward is kept for backward, which
    only scales it by the incoming gradient. A chunk's logits are read once and freed after forward, not kept or
    recomputed (the LM head's GEMM runs twice per chunk, not three times). The gradient is rounded to the logits'
    dtype once, as autograd through ``logits.float()`` rounds it."""

    @staticmethod
    def forward(ctx, logits, labels, scale):
        if logits.is_cuda:
            _rows_dynamic(logits, labels)
            loss, grad = _compiled()[0](logits, labels, scale)
        else:
            loss, grad = _ce_and_grad(logits, labels, scale)
        ctx.save_for_backward(grad)
        return loss

    @staticmethod
    def backward(ctx, go):
        (grad,) = ctx.saved_tensors
        if grad.is_cuda:
            _rows_dynamic(grad)
            return _compiled()[1](grad, go), None, None
        return _scaled(grad, go), None, None


def _ce_lse_scaled(logits, col, labels, scale):
    """``_ce_and_grad``'s loss of the logits ``logits.float() * col`` (a model whose logits are its head's product times
    an fp32 column scale: Dory) and each row's log-sum-exp, from one read of ``logits``: the fp32 logits are never
    written. ``_ScaledRowsCE``'s backward computes the gradient from the log-sum-exp."""
    x = logits.float() * col
    keep = labels != -100
    lab = torch.where(keep, labels, 0)
    m = x.amax(-1, keepdim=True)
    lse = m + (x - m).exp().sum(-1, keepdim=True).log()
    loss = torch.where(keep, (lse - x.gather(1, lab[:, None])).squeeze(1), 0.0).sum() * scale
    return loss, lse


def _ce_scaled_grad(logits, col, labels, lse, scale, go, need_col: bool):
    """The gradients of ``go`` x ``_ce_lse_scaled``'s loss: ``_ce_and_grad``'s fp32 gradient at the fp32 logits
    ((softmax - one-hot) x scale per labelled row, the softmax from the forward's log-sum-exp) times ``go``
    (``_scaled``), then autograd's through ``logits.float() * col``: times ``col``, rounded to the logits' dtype, and
    for ``col`` the column sums of its products with the logits (``need_col``; else None)."""
    x = logits.float() * col
    keep = labels != -100
    lab = torch.where(keep, labels, 0)
    p = (x - lse).exp()
    hit = torch.arange(x.shape[1], device=x.device) == lab[:, None]
    g = torch.where(keep[:, None], torch.where(hit, p - 1.0, p) * scale, 0.0) * go
    dcol = (g * logits.float()).sum(0) if need_col else None
    return (g * col).to(logits.dtype), dcol


@functools.cache
def _compiled_scaled():
    """The CUDA versions of ``_ce_lse_scaled`` and ``_ce_scaled_grad`` (any number of rows: ``_rows_dynamic``)."""
    return torch.compile(_ce_lse_scaled), torch.compile(_ce_scaled_grad)


class _ScaledRowsCE(torch.autograd.Function):
    """``_RowsCE`` for the logits ``logits.float() * col`` (``compute_logits_parts``: Dory's head product and fp32
    column scale) without fp32 logits: forward reads the head's product once for the loss and the rows' log-sum-exp
    and keeps the product (half the bytes of the fp32 gradient ``_RowsCE`` keeps), backward recomputes the softmax
    from it and writes the product's gradient in its dtype. The values of ``F.cross_entropy`` on the fp32 logits and of
    autograd through the scale, up to the order of the reductions."""

    @staticmethod
    def forward(ctx, logits, col, labels, scale):
        if logits.is_cuda:
            _rows_dynamic(logits, labels)
            loss, lse = _compiled_scaled()[0](logits, col, labels, scale)
        else:
            loss, lse = _ce_lse_scaled(logits, col, labels, scale)
        ctx.save_for_backward(logits, col, labels, lse, scale)
        return loss

    @staticmethod
    def backward(ctx, go):
        logits, col, labels, lse, scale = ctx.saved_tensors
        need_col = ctx.needs_input_grad[1]
        if logits.is_cuda:
            _rows_dynamic(logits, labels, lse)
            dlogits, dcol = _compiled_scaled()[1](logits, col, labels, lse, scale, go, need_col)
        else:
            dlogits, dcol = _ce_scaled_grad(logits, col, labels, lse, scale, go, need_col)
        return dlogits, dcol, None, None


def _bounds(n: int, chunk: int) -> list[tuple[int, int]]:
    """``ceil(n / chunk)`` chunks of n rows, as equal as can be (one empty chunk for n = 0: the loss stays in the
    graph): the largest chunk, the logits' peak memory, has at most ``chunk`` rows and mostly fewer."""
    k = max(1, -(-n // chunk))
    b = [n * i // k for i in range(k + 1)]
    return list(zip(b[:-1], b[1:]))


def _chunked(fn, chunk, labels, *tensors):
    n = (labels != -100).sum().clamp(min=1)
    total = None
    for s, e in _bounds(labels.shape[0], chunk):
        args = [t[s:e] for t in tensors] + [labels[s:e]]
        part = checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args)
        total = part if total is None else total + part
    return total / n


def chunked_ce(hidden, labels, logits_fn, chunk: int = 8192, parts_fn=None) -> torch.Tensor:
    """Mean cross-entropy of ``logits_fn(hidden)`` (any dtype; computed in fp32) over the rows not labelled -100, in
    chunks of rows. A row labelled -100 costs an LM-head row and adds nothing: pass labelled rows only
    (``LossContext.exit_rows``). Under autograd each chunk's logits gradient comes from its forward (``_RowsCE``);
    ``parts_fn`` (a model's ``compute_logits_parts``: ``logits_fn(h) == p.float() * col`` for ``p, col = parts_fn(h)``)
    lets ``_ScaledRowsCE`` apply the column scale itself."""
    if not torch.is_grad_enabled() or hidden.shape[0] == 0:
        return _chunked(lambda h, lab: _ce_sum(h, lab, logits_fn), chunk, labels, hidden)
    scale = 1.0 / (labels != -100).sum().clamp(min=1)
    total = None
    for s, e in _bounds(hidden.shape[0], chunk):
        if parts_fn is not None:
            logits, col = parts_fn(hidden[s:e])
            if logits.requires_grad or col.requires_grad:
                part = _ScaledRowsCE.apply(logits, col, labels[s:e], scale)
            else:
                part = F.cross_entropy(logits.float() * col, labels[s:e], ignore_index=-100, reduction="sum") * scale
        else:
            logits = logits_fn(hidden[s:e])
            if logits.requires_grad:
                part = _RowsCE.apply(logits, labels[s:e], scale)
            else:
                part = F.cross_entropy(logits.float(), labels[s:e], ignore_index=-100, reduction="sum") * scale
        total = part if total is None else total + part
    return total


def chunked_kl(hidden, t_hidden, labels, logits_fn, t_logits_fn, chunk: int = 8192) -> torch.Tensor:
    return _chunked(lambda h, th, lab: _kl_sum(h, th, lab, logits_fn, t_logits_fn), chunk, labels, hidden, t_hidden)


# ---------------------------------------------------------------------------- losses
def _weight(name: str, value) -> float:
    """A loss weight: a finite number >= 0 (a negative weight maximises its term; nan / inf poison the loss)."""
    try:
        w = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"loss weight {name}={value!r} is not a number") from None
    if not math.isfinite(w) or w < 0:
        raise ValueError(f"loss weight {name}={value!r}: a finite number >= 0 is needed")
    return w


class FinalCE:
    """Cross-entropy at the final exit."""

    needs_teacher = False

    def __call__(self, ctx):
        loss = ctx.ce(ctx.num_loops)
        return loss, {"ce_final": loss.detach()}

    def describe(self):
        return {"loss": "final"}


class PerLoopCE:
    """``sum_r w_r * CE(exit r)`` over the loops this micro-batch runs; ``weights[r-1]`` for exit r
    (missing entries: 0; the final exit always gets at least ``final``). Nanbeige's config names such
    weights ``loop_loss_weights``."""

    needs_teacher = False

    def __init__(self, weights: list[float], final: float = 1.0):
        self.weights = [_weight(f"w{r + 1}", w) for r, w in enumerate(weights)]
        self.final = _weight("final", final)

    def __call__(self, ctx):
        R = ctx.num_loops
        total, metrics = None, {}
        for r in range(1, R + 1):
            w = self.weights[r - 1] if r - 1 < len(self.weights) else 0.0
            if r == R:
                w = max(w, self.final)
            if w == 0:
                continue
            ce = ctx.ce(r)
            metrics[f"ce_exit{r}"] = ce.detach()
            total = w * ce if total is None else total + w * ce
        metrics["ce_final"] = metrics[f"ce_exit{R}"]
        return total, metrics

    def describe(self):
        return {"loss": "per_loop", "weights": self.weights, "final": self.final}


class RetrofitLoss:
    """``final * CE(final exit) + sum_{r < R} exits[r] * CE(exit r) + kd * KL(teacher || exit kd_exit)``.

    The gated retrofit recipe (docs/user_guide/training.md): CE at the final exit, 0.3 x CE at the
    pass-1 exit when the micro-batch loops (at depth 1 the pass-1 exit is the final exit and is not
    counted twice), and a small forward KL to the frozen base model at the pass-1 exit. With
    ``kd=0`` or no teacher the KL term is left out."""

    def __init__(self, final: float = 1.0, exits: dict[int, float] | None = None, kd: float = 0.1, kd_exit: int = 1):
        exits = dict(exits if exits is not None else {1: 0.3})
        if any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in exits):
            raise ValueError(f"retrofit loss exits {sorted(exits, key=str)}: exit numbers are integers >= 1")
        if isinstance(kd_exit, bool) or not isinstance(kd_exit, int) or kd_exit < 1:
            raise ValueError(f"retrofit loss kd_exit={kd_exit!r}: an integer >= 1 is needed")
        self.final, self.kd, self.kd_exit = _weight("final", final), _weight("kd", kd), kd_exit
        self.exits = {r: _weight(f"exit{r}", w) for r, w in exits.items()}

    @property
    def needs_teacher(self) -> bool:
        return self.kd > 0

    def __call__(self, ctx):
        R = ctx.num_loops
        kd_r = min(self.kd_exit, R) if self.kd and ctx.teacher is not None else None
        ces, kl = {}, None
        for r in sorted({R} | {r for r, w in self.exits.items() if r < R and w}):
            if r == kd_r:  # CE and KL from one evaluation of the exit's logits
                ces[r], kl = ctx.ce_and_kl(r)
            else:
                ces[r] = ctx.ce(r)
        if kd_r is not None and kl is None:
            kl = ctx.kl_to_teacher(kd_r)
        total = self.final * ces[R]
        metrics = {"ce_final": ces[R].detach()}
        for r, c in ces.items():
            if r != R:
                metrics[f"ce_exit{r}"] = c.detach()
                total = total + self.exits[r] * c
        if kl is not None:
            metrics[f"kl_exit{kd_r}"] = kl.detach()
            total = total + self.kd * kl
        return total, metrics

    def describe(self):
        return {"loss": "retrofit", "final": self.final, "exits": self.exits, "kd": self.kd, "kd_exit": self.kd_exit}


def router_load_balancing_loss(logits: list[torch.Tensor], num_experts: int, top_k: int) -> torch.Tensor:
    """Switch-Transformer load balancing over every router visit of a forward, as HF transformers'
    ``load_balancing_loss_func`` computes it over a model's layers (Qwen3-MoE): with p = softmax(logits) per token
    and visit, ``num_experts * sum_e f_e * P_e``, f_e the top-k assignments to expert e per token-visit (summing to
    top_k over the experts), P_e the mean probability of e, both over all token-visits. Gradients reach the routers
    through P only."""
    counts = torch.zeros(num_experts, dtype=torch.float32, device=logits[0].device)
    probs = torch.zeros(num_experts, dtype=torch.float32, device=logits[0].device)
    rows = 0
    for lg in logits:
        p = torch.softmax(lg.float(), dim=-1)
        with torch.no_grad():
            ids = torch.topk(p, top_k, dim=-1).indices.reshape(-1)
            counts += torch.bincount(ids, minlength=num_experts).float()
        probs = probs + p.sum(0)
        rows += p.shape[0]
    return num_experts * torch.sum((counts / rows) * (probs / rows))


def loss_from_spec(spec: str):
    """CLI names: ``final``, ``per_loop:w1,w2,...``, ``retrofit[:exit1=0.3,kd=0.1]`` (retrofit fields: ``final``,
    ``exit<N>``, ``kd``, ``kd_exit``). A misspelt, repeated or unusable field is refused: it would otherwise change
    the objective without a word (``retrofit:kd=0,finla=0`` trained with final = 1)."""
    kind, _, arg = spec.partition(":")
    if kind == "final":
        if arg:
            raise ValueError(f"loss {spec!r}: final takes no parameters")
        return FinalCE()
    if kind == "per_loop":
        return PerLoopCE([_weight(f"w{r + 1}", x) for r, x in enumerate(arg.split(","))] if arg else [1.0])
    if kind == "retrofit":
        kw: dict[str, str] = {}
        for item in arg.split(",") if arg else []:
            key, eq, value = (x.strip() for x in item.partition("="))
            if not eq or not key:
                raise ValueError(f"loss {spec!r}: {item!r} is not key=value")
            if key in kw:
                raise ValueError(f"loss {spec!r}: {key} is given twice")
            kw[key] = value
        exits = {int(k[4:]): _weight(k, kw.pop(k)) for k in list(kw) if re.fullmatch(r"exit[1-9][0-9]*", k)}
        kd_exit = kw.pop("kd_exit", "1")
        if not re.fullmatch(r"[1-9][0-9]*", kd_exit):
            raise ValueError(f"loss {spec!r}: kd_exit={kd_exit!r} must be an integer >= 1")
        final, kd = _weight("final", kw.pop("final", 1.0)), _weight("kd", kw.pop("kd", 0.1))
        if kw:
            raise ValueError(f"loss {spec!r}: unknown fields {sorted(kw)} (final, exit<N>, kd, kd_exit)")
        return RetrofitLoss(final=final, exits=exits or None, kd=kd, kd_exit=int(kd_exit))
    raise ValueError(f"unknown loss {spec!r} (final, per_loop:w1,w2,..., retrofit[:exit1=0.3,kd=0.1])")
