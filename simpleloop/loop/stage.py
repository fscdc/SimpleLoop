"""Mixed-stage decode steps (``depth_schedule``): rows of different depths that do not wait for one another.

A sync decode step (``depth_schedule="sync"``, the default) runs every row to the batch's deepest depth: a depth graph
(``model_executor/depth_graph.py``) masks the rows whose request has stopped, so a depth-1 request gets one token per
deepest-depth step. A stage step runs loop passes in which each row runs a pass of its own. A pass of the step
(``StageRunner.step``) is one mixed-stage forward:

* embed + prelude on the rows that start a token there (their input: the token the row sampled last, on the device);
* one loop pass on every row with a token in progress, each at its own pass index: ``loop_step`` with ``first``
  (KV and conv-state rows of the row's pass in the stacked pool, ``ForwardBatch.pass_offsets``; messages for the
  rows past their first pass; ``loop_kind``), GEMMs at the full row count once;
* coda + LM head + sampling on the rows whose token ends there.

Each part runs ``run_part``, eagerly or as a stage graph of its padded row count (``model_executor/stage_graph.py``).

A step's passes come in segments (``plan_step``): a token ends only where a segment does and starts where one starts,
so the codas and preludes (a token boundary, about the cost of a loop pass, which every row of the step waits for)
run only there. The schedule (``carry``): a row's pass counter carries over to the next step (``Req.stage_phase``;
its loop state stays in the runner's per-request store); the segments repeat a cycle of the batch's deepest depth D
passes with ``stage_boundaries`` boundaries (``cycle_segments``), or with one where more do not pay for the batch's
depths (``choose_cycle``; ``"auto"``: with as many as pay for its requests), and a step is one segment, or beside the side stream the rest of the cycle
(``Scheduler._stage_plan``), which a prompt waiting for a slot ends at its next segment end (``StagePlan.cut``,
``Scheduler._cut_stage``). Rows join and leave at token boundaries.

A row ends at most ``budgets[r]`` tokens in a step (what its max_new_tokens and the context leave); then it idles.
Stop tokens and EOS are found when the step is committed (``Scheduler``): the tokens after one are dropped.

Sampling (temperature > 0) draws once per boundary, over the rows that end a token there, in batch order:
deterministic for given settings, but not the draws of a sync step.

``stage_side_stream`` (``plan_step``'s lag): the codas, samplings and preludes run on a second stream beside the loop
passes, and a row idles one pass after a boundary inside a step; batches whose depths lose more by that pass than the
second stream saves run on one (``choose_cycle``).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import torch

from simpleloop.kernels import use_triton
from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode
from simpleloop.utils.device import h2d


@dataclass
class StagePlan:
    """The host's schedule of one stage step over B rows."""

    n_passes: int  # the step's passes
    run: list[list[int]]  # [n_passes][B]: the loop pass row b runs at step pass s (-1: none, it idles)
    # [n_passes][B]: row b's token at pass s, among those it starts in the step (-1: the one carried in), also while
    # it idles with that token's passes done (until its segment ends)
    token: list[list[int]]
    started: list[int]  # [B] tokens each row starts in the step (each takes a KV row per family)
    emitted: list[int]  # [B] tokens each row ends (samples) in the step
    phase_end: list[int]  # [B] passes done of the row's token in progress at the end (0: at a token boundary)
    first: list[list[int]]  # [n_passes]: rows that start a token at pass s (their prelude runs before it)
    last: list[list[int]]  # [n_passes]: rows whose token ends after pass s (their coda runs after it)
    lag: bool = False  # ``plan_step``'s lag: a row's coda and next prelude in the pass after its token ends
    # passes after which the step may end early (``cut``): the segment ends inside it, in a batch of several depths
    cuts: tuple[int, ...] = ()

    def cut(self, e: int) -> "StagePlan":
        """The plan of the step ended after pass ``e`` (one of ``cuts``): its passes up to ``e`` as planned, none after.
        It is ``plan_step``'s plan of the segments up to there: a batch of several depths starts a token at a pass
        whatever passes follow it, so the passes before ``e`` are those of the whole step's plan."""
        assert e in self.cuts, (e, self.cuts)
        n, nb = e + 1, len(self.started)
        started, emitted = [0] * nb, [0] * nb
        for rows, out in ((self.first[:n], started), (self.last[:n], emitted)):
            for at in rows:
                for b in at:
                    out[b] += 1
        ends = set(self.last[e])
        # (a row idle at e (run -1) is at a token boundary: done with its passes it would end at e, a segment end)
        phase_end = [0 if b in ends else self.run[e][b] + 1 for b in range(nb)]
        return StagePlan(n, self.run[:n], self.token[:n], started, emitted, phase_end, self.first[:n], self.last[:n],
                         self.lag, tuple(c for c in self.cuts if c < e))

    def starts(self, s: int) -> list[int]:
        """Rows that start a token at pass ``s`` (their prelude runs before it; with ``lag`` in pass s - 1)."""
        return self.first[s] if 0 <= s < self.n_passes else []

    def ends(self, s: int) -> list[int]:
        """Rows whose token ends after pass ``s`` (their coda runs after it; with ``lag`` in pass s + 1)."""
        return self.last[s] if 0 <= s < self.n_passes else []


def plan_step(depths: list[int], phases: list[int], budgets: list[int], segments: list[int],
              lag: bool = False) -> StagePlan:
    """``depths[b]``: the row's depth; ``phases[b]``: passes done of its token in progress at the step's start (0: at
    a token boundary); ``budgets[b]``: tokens it may end in the step (at least 1); ``segments``: the step's passes, in
    segments that each end with a token boundary (``cycle_segments``).

    A token ends only where a segment does (its coda after the segment's last pass: a row whose passes are done
    before that idles until then) and starts only where one starts. A step of rows of one depth starts only tokens
    that end in it, so the rows come back to token boundaries, and once all are there the steps after are sync steps:
    a step of the whole cycle brings them there at once, steps of one segment may take several (depth 3, phases
    [1, 0], segments [1]: phases [2, 0] after the step, [0, 0] after the next).

    ``lag`` (a side stream, ``StageRunner``): a row whose token ends after pass s idles at pass s + 1, where its coda,
    sampling and next prelude run beside the others' loop pass, and starts its next token at pass s + 2: a row idles
    one pass after each boundary inside the step. The coda of a token that ends at the last pass, and the prelude of a
    token that starts at the first, run after and before the step's passes (no idle pass there). So the passes per
    token depend on the cycle and the steps' bounds, not on the depth alone: depths 1-5 in whole-cycle steps take 2.5 /
    2.5 / 5 / 5 / 5 passes per token with two boundaries per cycle (segments [2, 3]), 1.67 / 2.5 / 3.75 / 5 / 5 with a
    boundary after every pass.

    A batch of several depths may end the step at a segment end inside it (``StagePlan.cuts``, ``StagePlan.cut``)."""
    assert all(k >= 1 for k in segments)
    nb, n_passes = len(depths), sum(segments)
    whole = len(set(depths)) == 1  # (one depth: only tokens that end in the step start)
    ends_at = {e - 1 for e in itertools.accumulate(segments)}  # passes after which a segment ends
    run = [[-1] * nb for _ in range(n_passes)]
    token = [[-1] * nb for _ in range(n_passes)]
    first, last = [[] for _ in range(n_passes)], [[] for _ in range(n_passes)]
    started, emitted, phase_end = [0] * nb, [0] * nb, [0] * nb
    for b, (d, c, left) in enumerate(zip(depths, phases, budgets)):
        assert 1 <= d and 0 <= c < d and left >= 1
        cur, ready = -1, 0  # (ready: the first pass at which the row may start its next token)
        for s in range(n_passes):
            if c == 0:  # a token boundary: start the next token here, if the row may and can end it
                if s < ready:
                    continue
                if emitted[b] >= left or (whole and s + d > n_passes):
                    break
                cur = started[b]
                started[b] += 1
                first[s].append(b)
            if c < d:
                run[s][b] = c
                c += 1
            token[s][b] = cur
            if c == d and s in ends_at:
                last[s].append(b)
                emitted[b] += 1
                c, ready = 0, s + 1 + lag
        assert c < d, "a step ends with a segment"
        phase_end[b] = c
    cuts = () if whole else tuple(sorted(ends_at - {n_passes - 1}))
    return StagePlan(n_passes, run, token, started, emitted, phase_end, first, last, lag, cuts)


def cycle_segments(deepest: int, boundaries: int | None) -> list[int]:
    """The token boundaries of a cycle of ``deepest`` loop passes (the batch's deepest depth): its segments, each
    ending with a boundary, ``boundaries`` of them as even as can be (None or more than the passes: a boundary after
    every pass). Repeated, the cycle gives a request of the deepest depth exactly its depth's passes per token whatever
    segment it starts at, and that many boundaries in each. The shorter segments come first: the same tokens per
    cycle without ``lag``, and with it (a pass lost after a boundary inside the step) a shallow request still fits a
    token into the longer segments after it (depths 1-5, two boundaries: 7 tokens per cycle against 6 with 3 + 2)."""
    n = deepest if boundaries is None else max(1, min(boundaries, deepest))
    k, extra = divmod(deepest, n)
    return [k] * (n - extra) + [k + 1] * extra


def next_segments(cycle: list[int], pos: int, passes: int) -> list[int]:
    """The segments of a step that starts ``pos`` passes into the repeated ``cycle`` (at the end of a segment) and runs
    whole segments, at least ``passes`` passes."""
    ends = list(itertools.accumulate(cycle))
    assert pos == 0 or pos in ends, (pos, cycle)
    i = ends.index(pos) + 1 if pos else 0
    out = []
    while sum(out) < passes or not out:
        out.append(cycle[i % len(cycle)])
        i += 1
    return out


# what a token boundary costs, in loop passes: by itself, and on the side stream beside a pass (TML on B200, 16 and 64
# requests: 0.9-1.4 and 0.1-0.8; the prelude and coda are 12 layers, as a pass)
BOUNDARY, BOUNDARY_BESIDE = Fraction(1), Fraction(1, 2)
AUTO = "auto"  # (``stage_boundaries``: as many as pay for the batch's requests, ``_auto_cycle``)
# the most a request's time per token may grow over a sync step's under it, as counted here (depth 5 beside depth 1: 7/6 with
# three boundaries beside the side stream, 4/3 on one stream)
AUTO_SLOWEST = Fraction(5, 4)
# what a cycle of more than two boundaries has to save, as a factor: they cost more than counted here (TML on B200, four of
# five requests of depth 1 and one of 5, three boundaries against two: a mean time per token 16% shorter as counted, 9 /
# 4.5 / 2% as measured with 16 / 64 / 256 requests)
AUTO_MORE = Fraction(11, 10)


@functools.lru_cache(maxsize=None)
def times_per_token(depths: tuple[int, ...], cycle: tuple[int, ...], lag: bool) -> tuple[Fraction, ...]:
    """The time per token, in loop passes, of a request of each of ``depths`` in a batch of them whose steps repeat
    ``cycle`` (``plan_step``, tokens to generate without end), once their phases repeat: a pass counts 1, a boundary where
    a token ends ``BOUNDARY`` (``BOUNDARY_BESIDE`` with ``lag`` inside a step). Phases that take more than 128 cycles to
    repeat (untrained depths past 8 with a boundary after every pass): over those cycles."""
    phases, seen, tokens, cost = [0] * len(depths), {}, [0] * len(depths), Fraction(0)
    while tuple(phases) not in seen and len(seen) < 128:
        seen[tuple(phases)] = tokens, cost
        plan = plan_step(list(depths), phases, [max(depths) + 1] * len(depths), list(cycle), lag)
        phases, tokens = plan.phase_end, [a + b for a, b in zip(tokens, plan.emitted)]
        cost += plan.n_passes + sum(BOUNDARY_BESIDE if lag and s < plan.n_passes - 1 else BOUNDARY
                                    for s in range(plan.n_passes) if plan.ends(s))
    tokens0, cost0 = seen.get(tuple(phases), ([0] * len(depths), 0))
    return tuple((cost - cost0) / (a - b) for a, b in zip(tokens, tokens0))


@functools.lru_cache(maxsize=4096)
def choose_cycle(depths: tuple[int, ...], boundaries: int | str | None, side: bool, counts: tuple[int, ...] | None = None,
                 last: tuple[tuple[int, ...], bool] | None = None) -> tuple[tuple[int, ...], bool]:
    """The cycle of a batch of requests of ``depths`` (each once, ascending) and whether its steps use the side stream
    (``plan_step``'s lag): the one of the lowest mean time per token (``times_per_token``) among one boundary per cycle (a
    sync step's tokens), ``boundaries`` of them beside the loop passes (with ``side``) and ``boundaries`` of them on one
    stream; ``AUTO``: ``_auto_cycle``, for the batch's requests (``counts`` of each depth, ``last``: the cycle they ran).

    Neither more boundaries nor the side stream pay for every mix: depths 3-5 end one token each per cycle of two
    boundaries as of one, and so do depths 1 and 2 with the side stream, whose requests idle a pass after a boundary
    inside a step. On one stream depth 1 gains there what depth 2 loses. (The mean over the depths, not the batch's
    tokens per second: that grows by 7% for depths 1 and 2 on one stream, where the time per token of requests that come
    and go was 0.8x sync's at depth 1 and 1.5x at depth 2.) The boundaries' costs are constants, not times measured at run
    time: the choice is the same on every machine and in every run. With a number it changes only when a depth joins or
    leaves the batch, with ``AUTO`` with its requests, and until a batch that stays the same has settled."""
    if len(depths) == 1:  # (requests on their way back to token boundaries: sync steps from there)
        return tuple(cycle_segments(depths[-1], 1 if boundaries == AUTO else boundaries)), side
    if boundaries == AUTO:
        return _auto_cycle(depths, side, counts or (1,) * len(depths), last)
    return min(_cycles(depths[-1], [boundaries], side), key=lambda cycle: sum(times_per_token(depths, *cycle)))


def _cycles(deepest: int, numbers, side: bool) -> list[tuple[tuple[int, ...], bool]]:
    """The cycles a batch may run, with their lag: a sync step's, then those of each number of boundaries. (The first of
    equals is taken: the fewest boundaries.)"""
    many = [tuple(cycle_segments(deepest, n)) for n in numbers]
    return [((deepest,), False), *((cycle, lag) for cycle in many for lag in ((True, False) if side else (False,)))]


def _auto_cycle(depths, side: bool, counts, last) -> tuple[tuple[int, ...], bool]:
    """``AUTO``: the cycle, of any number of boundaries, that takes the batch's requests the least time for the tokens
    they get now: each depth's time per token counts by the tokens its requests got in the ``last`` cycle (None: a sync
    step, one each). By the requests alone the deep ones would count too much: they stay longer, so a batch that is
    refilled holds more of them than arrive.

    A batch that stays the same settles: a change from times T to T' needs sum(n T'/T) < sum(n), so sum(n log T) falls
    with each and no cycle comes back (``AUTO_MORE`` is a constant factor of a cycle's times). No depth's time per token
    grows by more than ``AUTO_SLOWEST`` over a sync step's, as counted here."""
    before = times_per_token(depths, *(last or ((depths[-1],), False)))
    slowest = AUTO_SLOWEST * (depths[-1] + BOUNDARY)
    options = [c for c in _cycles(depths[-1], range(2, depths[-1] + 1), side) if max(times_per_token(depths, *c)) <= slowest]

    def time(cycle):
        t = sum(n * t / t0 for n, t, t0 in zip(counts, times_per_token(depths, *cycle), before))
        return t * AUTO_MORE if len(cycle[0]) > 2 else t

    return min(options, key=time)


class CarryCycle:
    """Where ``carry``'s steps are in the token boundaries' cycle (``choose_cycle``) of the batch's depths: a step starts
    at the end of a segment and runs one segment, or beside the side stream the rest of the cycle
    (``Scheduler._stage_plan``). A batch whose depths ask for another cycle starts it afresh with its next step (with
    ``AUTO`` one whose requests of the same depths do, at the end of the cycle it runs); the
    requests in the middle of a token then go on from their pass (``plan_step`` takes any phase), and a request of the
    deepest depth gets its passes per token from that boundary on."""

    def __init__(self, boundaries: int | str | None, side: bool = False):
        self.boundaries, self.side = boundaries, side  # (``stage_boundaries``, ``stage_side_stream``)
        self.cycle: list[int] = []  # the cycle of the last step launched
        self.pos = 0  # passes of it that the steps launched so far have run
        self._last: tuple = (), False  # that step's depths, and whether it used the side stream

    def _at(self, depths) -> tuple[list[int], int, bool]:
        """The cycle of a batch of requests of ``depths``, the passes of it run so far (another cycle than the last
        step's: none), and whether its steps use the side stream."""
        each = Counter(depths)
        kinds = tuple(sorted(each))
        if self.boundaries == AUTO:
            same = kinds == self._last[0]
            if same and self.pos:  # (requests that come and go choose anew at the cycle's end only)
                return self.cycle, self.pos, self._last[1]
            cycle, lag = choose_cycle(kinds, AUTO, self.side, tuple(each[d] for d in kinds),
                                      (tuple(self.cycle), self._last[1]) if same else None)
        else:
            cycle, lag = choose_cycle(kinds, self.boundaries, self.side)
        return list(cycle), self.pos if list(cycle) == self.cycle else 0, lag

    def timing(self, depths) -> tuple[list[int], bool]:
        """The cycle that the steps ahead of a batch of requests of ``depths`` run and its lag, as the scheduler's admission
        lays them out (``Scheduler._timing``): the last step's where a step was launched, else the one the batch's first
        step takes."""
        if self.cycle:
            return self.cycle, self._last[1]
        cycle, _, lag = self._at(depths)
        return cycle, lag

    def step(self, depths) -> tuple[list[int], bool]:
        """The segments of the next step of a batch of requests of ``depths`` and its ``lag`` (``plan_step``): the rest of
        the cycle with the side stream (it overlaps only the boundaries inside a step), else one segment."""
        cycle, pos, lag = self._at(depths)
        return next_segments(cycle, pos, sum(cycle) - pos if lag else 1), lag

    def restart(self) -> None:
        """An idle engine's next batch starts as a fresh engine's: no cycle, no position, no last step to weigh by."""
        self.cycle, self.pos, self._last = [], 0, ((), False)

    def advance(self, depths, passes: int) -> None:
        """A step of ``passes`` passes (whole segments from ``step``) of a batch of requests of ``depths`` was
        launched."""
        self.cycle, pos, lag = self._at(depths)
        self._last = tuple(sorted(set(depths))), lag
        self.pos = (pos + passes) % sum(self.cycle)


class StageRunner:
    """Runs stage steps on a ``ModelRunner``'s model and pools (``LoopKVPool(stacked=True)``).

    The loop state of every running request is kept in a store with one row per request-pool row (and the dummy
    row, which padded graph rows read and write): a token's prelude writes its ``stage_prelude_keys`` there, each
    loop pass the rest (``stage_state_shapes``), and a later pass (of this step or of the next) reads it back;
    ``ids`` holds each request's next input, the token it sampled last. A pass runs its three parts eagerly or, with
    CUDA graphs, as graphs of their padded row counts (``graphs``: ``model_executor/stage_graph.py``); sampling runs
    between them, eagerly."""

    def __init__(self, runner):
        assert runner.kv_pool.stacked, "a mixed-stage pass addresses its rows' passes in a stacked pool"
        self.runner = runner
        self.model = runner.model
        self.prelude_keys = tuple(self.model.stage_prelude_keys)
        n, dev = runner.req_to_token_pool.size + 1, runner.device
        # (zeros: a first-pass row's messages read the state of its previous pass, and drop them)
        self.store = {k: torch.zeros((n, *shape), dtype=runner.dtype, device=dev)
                      for k, shape in self.model.stage_state_shapes().items()}
        # what a loop pass writes and the coda reads: the state the prelude does not set
        self.loop_keys = tuple(k for k in self.store if k not in self.prelude_keys)
        self.ids = torch.zeros(n, dtype=torch.int64, device=dev)
        self.graphs = None  # StageGraphs (set by CudaGraphRunner)
        self.steps = 0

    # ------------------------------------------------------------------ eager parts of a pass
    def _run(self, kind: str, req_rows: list[int], positions: list[int], passes: list[int] | None = None):
        """``run_part`` of ``kind`` over a decode batch of one token per row at ``positions`` (KV rows allocated);
        ``passes``: each row's loop pass (a loop pass: its rows' KV and state rows in that pass's block of the stacked
        slots)."""
        r = self.runner
        idx = h2d([req_rows, positions] + ([passes] if passes is not None else []), torch.int64, r.device)
        dev_passes = idx[2] if passes is not None else None
        fb = stage_batch(r, self.ids, idx[0], idx[1], dev_passes, list(req_rows), positions, passes)
        r.attn_backend.init_forward_metadata(fb)
        with r.eager_gemms():
            return run_part(self, kind, fb, dev_passes)

    def prelude(self, req_rows: list[int], positions: list[int]) -> None:
        """Embed + prelude of the rows' next tokens (their inputs: ``ids``), into the store."""
        self._run(PRE, req_rows, positions)

    def core(self, req_rows: list[int], positions: list[int], passes: list[int]) -> None:
        """One loop pass of each row, at ``passes[i]``, from and into the store."""
        self._run(loop_kind(passes), req_rows, positions, passes)

    def coda(self, req_rows: list[int], positions: list[int]) -> torch.Tensor:
        """The LM head's logits [n, V] of the rows' tokens, from the store."""
        return self._run(CODA, req_rows, positions)

    def rows(self, keys, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """The store's rows ``rows`` of the loop state ``keys``."""
        return {k: take_rows(self.store[k], rows) for k in keys}

    # ---------------------------------------------------------------- streams (one, eagerly)
    def on_side_stream(self):
        """The context the parts of a step on the side stream run in: eagerly, the one stream."""
        return contextlib.nullcontext()

    def record(self, key) -> None:
        """Mark the work queued so far on the current stream (graphs: an event)."""

    def wait(self, key) -> None:
        """Let the current stream wait for the work marked ``key``."""

    # ------------------------------------------------------------------------------- a step
    @torch.no_grad()
    def step(self, plan: StagePlan, req_rows: list[int], base: list[int], inputs: torch.Tensor, params: list,
             info, cut=None) -> tuple[torch.Tensor, torch.Tensor, StagePlan]:
        """Run ``plan`` over the rows ``req_rows`` (request-pool rows). ``base[b]``: the position of the first token
        the row starts in the step (its token carried in, if any, is at ``base[b] - 1``), the KV rows of the
        ``plan.started[b]`` tokens from there allocated; ``inputs`` [B] (device): the input of each row's first
        token that starts in the step; ``params``: the rows' sampling parameters, ``info`` their
        ``SamplingBatchInfo``. Returns the sampled tokens and their log-probabilities, [B, n_passes] each on the
        device (row b's first ``emitted[b]`` columns), and the plan run: ``plan``, or the plan of the step ended early.

        With ``plan.lag`` the codas, samplings and preludes run on the side stream: the work of pass s there (the
        coda of the tokens that ended at pass s - 1, the prelude of those that start at s + 1) waits for the loop
        pass s - 1 and runs beside the loop pass s, which waits for the side stream's work of pass s - 1. The
        preludes before the first pass and the codas after the last, beside no pass, run on the main stream.

        ``cut(s)`` (a callable, or None): asked at each pass s after which the step may end (``plan.cuts``) once that
        pass's loop pass is launched, before the side stream's work of the pass (whose preludes start the next segment's
        tokens); True ends the step after it (``StagePlan.cut``): the codas of its last tokens run on the main stream,
        as at the end of any step."""
        r = self.runner
        nb, dev = len(req_rows), r.device
        # (a step past the graphs' rows or KV index capacity runs eagerly, as a decode step past them does)
        graphs = self.graphs is not None and self.graphs.fits(nb, [b + n for b, n in zip(base, plan.started)])
        exe = self.graphs if graphs else self
        self.ids.index_copy_(0, h2d(req_rows, torch.int64, dev), inputs)
        cols = plan.n_passes  # (the outputs' columns: a step ended early leaves its last ones unused)
        out_ids = torch.zeros(nb, cols, dtype=torch.int64, device=dev)
        out_lps = torch.zeros(nb, cols, dtype=torch.float32, device=dev)
        ended = [0] * nb

        def pos(rows, s):
            return [base[b] + plan.token[s][b] for b in rows]

        def prelude(s):
            rows = plan.starts(s)
            if rows:
                exe.prelude([req_rows[b] for b in rows], pos(rows, s))

        def coda(s):
            rows = plan.ends(s)
            if not rows:
                return
            logits = exe.coda([req_rows[b] for b in rows], pos(rows, s))
            # (the rows' request rows, their columns of the outputs, their indices in the batch)
            idx = h2d([[req_rows[b] for b in rows], [b * cols + ended[b] for b in rows], rows], torch.int64, dev)
            sampled, lps = r.sampler.sample(logits, info.select(idx[2], [params[b] for b in rows], r.vocab_size))
            self.ids.index_copy_(0, idx[0], sampled)
            out_ids.view(-1).index_copy_(0, idx[1], sampled)
            out_lps.view(-1).index_copy_(0, idx[1], lps.float())
            for b in rows:
                ended[b] += 1

        def core(s):
            rows = [b for b, p in enumerate(plan.run[s]) if p >= 0]
            if rows:
                exe.core([req_rows[b] for b in rows], pos(rows, s), [plan.run[s][b] for b in rows])

        if not plan.lag:
            for s in range(plan.n_passes):
                prelude(s)
                core(s)
                coda(s)
        else:
            def main(s):
                if s:
                    exe.wait(("side", s - 1))
                core(s)
                exe.record(("core", s))

            exe.record(("core", -1))
            prelude(0)
            s = 0
            while s < plan.n_passes:  # (a cut shortens the plan)
                at_cut = cut is not None and s in plan.cuts
                if at_cut:  # (the main stream's part first: the two streams' parts of a pass wait for neither)
                    main(s)
                    if cut(s):
                        plan = plan.cut(s)
                with exe.on_side_stream():
                    exe.wait(("core", s - 1))
                    coda(s - 1)
                    prelude(s + 1)
                    exe.record(("side", s))
                if not at_cut:
                    main(s)
                s += 1
            exe.wait(("side", plan.n_passes - 1))
            coda(plan.n_passes - 1)
        assert ended == plan.emitted
        self.steps += 1
        return out_ids, out_lps, plan


# the parts of a stage pass (``run_part``): the prelude of the tokens that start, a loop pass of one of three kinds
# (``loop_kind``), the coda + LM head of the tokens that end
PRE, PLAIN, LATER, MIXED, CODA = "pre", "plain", "later", "mixed", "coda"
LOOP_KINDS = (PLAIN, LATER, MIXED)


def loop_kind(passes: list[int]) -> str:
    """The kind of a loop pass whose requests are at loop passes ``passes``: every one at its first pass (``PLAIN``:
    the loop step without messages, as a sync step's first pass), none (``LATER``: messages for every row, as a sync
    step's later passes), or some (``MIXED``: messages, which the rows at their first pass drop). Decided by the
    requests' rows; a graph's padding rows run with them (their outputs unused)."""
    firsts = passes.count(0)
    return PLAIN if firsts == len(passes) else LATER if not firsts else MIXED


def run_part(stage: StageRunner, kind: str, fb: ForwardBatch, passes: torch.Tensor | None = None):
    """The part ``kind`` of a stage pass over the batch ``fb`` (``stage_batch``), from and into ``stage``'s loop-state
    store: what an eager part runs and a stage graph captures (``model_executor/stage_graph.py``). ``passes`` (device):
    the rows' loop passes, for a loop pass, whose kind ``loop_step``'s ``first`` states (the rows at their first pass:
    every one, None; none, False; else the mask of pass 0). Returns the logits of a ``CODA``."""
    model, rows = stage.model, fb.token_rows
    if kind == CODA:
        return model.compute_logits(model.coda(stage.rows(stage.loop_keys, rows), fb))
    if kind == PRE:
        state, keys = model.prelude(model.embed(fb.input_ids, fb), fb), stage.prelude_keys
    else:
        first = None if kind == PLAIN else False if kind == LATER else passes == 0
        state, keys = model.loop_step(stage.rows(stage.store, rows), 0, fb, first), stage.loop_keys
    for k in keys:
        put_rows(stage.store[k], rows, state[k])
    return None


def seq_lens(positions: list[int]) -> list[int]:
    """The KV lengths of one-token rows at ``positions`` (the attention backends' host lists: the token's own key
    included)."""
    return [p + 1 for p in positions]


def take_rows(t: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``t.index_select(0, rows)`` of a contiguous ``t`` (on CUDA one Triton copy: ``triton_ops.gather_rows``)."""
    if use_triton(t):
        from simpleloop.kernels.triton_ops import gather_rows

        return gather_rows(t, rows)
    return t.index_select(0, rows)


def put_rows(t: torch.Tensor, rows: torch.Tensor, v: torch.Tensor) -> None:
    """``t.index_copy_(0, rows, v)`` of a contiguous ``t`` (on CUDA one Triton copy: ``triton_ops.scatter_rows``)."""
    if use_triton(t):
        from simpleloop.kernels.triton_ops import scatter_rows

        scatter_rows(t, rows, v)
    else:
        t.index_copy_(0, rows, v)


def stage_batch(runner, ids: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, passes: torch.Tensor | None,
                req_pool_indices: list[int], host_positions: list[int], host_passes: list[int] | None) -> ForwardBatch:
    """The decode batch of a part of a stage pass: one token per row at ``positions`` of the request-pool rows
    ``rows`` (device tensors), its inputs ``ids[rows]``, its KV rows read from the request tables; ``passes`` (device)
    / ``host_passes``: a loop pass's rows, each at its pass in the stacked slots (``ForwardBatch.pass_offsets``). The
    host lists are the attention backend's (``seq_lens``)."""
    n = rows.shape[0]
    tables = runner.req_to_token_pool.tables
    offsets = None if passes is None else [runner.kv_pool.pass_offset(passes, g) for g in range(len(tables))]
    if use_triton(rows):  # (one launch per family)
        from simpleloop.kernels.triton_ops import row_slots

        locs = [row_slots(t, rows, positions, 1, None if offsets is None else off)[0][:, 0]
                for t, off in zip(tables, offsets or [None] * len(tables))]
    else:
        locs = [t[rows, positions] for t in tables]
        if offsets is not None:
            locs = [loc + off for loc, off in zip(locs, offsets)]
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE, input_ids=take_rows(ids, rows), positions=positions, out_cache_loc=locs[0],
        req_pool_indices=req_pool_indices, seq_lens=seq_lens(host_positions), extend_lens=[1] * n, num_loops=[1] * n,
        req_to_token_pool=runner.req_to_token_pool, kv_pool=runner.kv_pool, attn_backend=runner.attn_backend,
        cache_layout=runner.cache_layout, token_rows=rows,
        out_cache_locs=locs if runner.kv_map is not None else None, kv_map=runner.kv_map, passes=host_passes,
        pass_offsets=offsets,
    )
