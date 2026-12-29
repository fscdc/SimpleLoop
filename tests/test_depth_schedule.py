"""Stage steps (``depth_schedule="carry"``, ``loop/stage.py``): the steps' plans, and the engine on the tiny Inkling 2
checkpoint declared variable-depth (as TML-d24-varloop-research), whose tokens each request must get as from the
uncached full prefill at its own depth (``conftest.full_logits``), with and without the side stream."""

import contextlib
import dataclasses
import itertools
import os
import random
import sys

import pytest
import torch

from conftest import admission_bounds, asked_cycles, full_logits, interrupts, random_prompts
from simpleloop import Engine
from simpleloop.loop.stage import CarryCycle, cycle_segments, next_segments, plan_step
from simpleloop.managers.scheduler import Launch, PrefillKind

pytest.importorskip("transformers.models.inkling2_loop")
from test_inkling import (DENSE_DECODE_ATOL, _devices, _engine, _no_leak, tiny,  # noqa: E402,F401 (fixtures)
                         tiny_dense, tiny_routed, tiny_varloop)

@pytest.fixture
def as_chosen():
    """For a test of the cycles that batches choose by their depths (``choose_cycle``)."""


@pytest.fixture(autouse=True)
def _as_asked(request, monkeypatch):
    """The others test what may happen inside a stage step: every batch runs the boundaries and the stream its engine's
    arguments ask for, whatever depths it mixes (``test_depth_schedule_fuzz.py`` runs both)."""
    if "as_chosen" not in request.fixturenames:
        asked_cycles(monkeypatch)


# the schedule's two ways to run a step's token boundaries: on the main stream, or on the side stream beside the next
# loop pass (where the stage graphs run, the default); multi-token commits come with the latter (a step of the rest of
# the cycle)
SCHEDULES = {"carry": dict(depth_schedule="carry", stage_side_stream=False),
             "carry_side": dict(depth_schedule="carry", stage_side_stream=True)}


# ------------------------------------------------------------------------- plans
def test_carry_keeps_the_pass_counter_across_steps():
    p = plan_step([5, 3, 2], [0, 0, 0], [9] * 3, [1] * 5)
    assert p.run == [[0, 0, 0], [1, 1, 1], [2, 2, 0], [3, 0, 1], [4, 1, 0]]
    assert p.started == [1, 2, 3] and p.emitted == [1, 1, 2] and p.phase_end == [0, 2, 1]
    q = plan_step([5, 3, 2], p.phase_end, [9] * 3, [1] * 5)  # the next step resumes each row where it stopped
    assert [r[1] for r in q.run] == [2, 0, 1, 2, 0] and [r[2] for r in q.run] == [1, 0, 1, 0, 1]
    assert q.token[0] == [0, -1, -1]  # (rows 1 and 2 finish the token they carried in)
    assert q.started == [1, 2, 2] and q.emitted == [1, 2, 3] and q.phase_end == [0, 1, 0]


def test_lag_leaves_a_pass_between_two_tokens():
    p = plan_step([5, 3, 2, 1], [0] * 4, [9] * 4, [1] * 5, lag=True)
    assert p.run == [[0, 0, 0, 0], [1, 1, 1, -1], [2, 2, -1, 0], [3, -1, 0, -1], [4, 0, 1, 0]]
    assert p.emitted == [1, 1, 2, 3] and p.started == [1, 2, 2, 3] and p.phase_end == [0, 1, 0, 0]
    assert p.starts(2) == [3] and p.starts(4) == [1, 3] and p.ends(1) == [2] and p.ends(4) == [0, 2, 3]
    assert p.starts(5) == [] and p.ends(3) == []
    q = plan_step([3, 2], [2, 0], [9, 9], [1] * 4, lag=True)  # (carried in: ends at pass 0, next token from pass 2)
    assert [r[0] for r in q.run] == [2, -1, 0, 1] and [r[1] for r in q.run] == [0, 1, -1, 0]
    assert q.phase_end == [2, 1] and q.emitted == [1, 1] and q.started == [1, 2]


def test_carry_of_one_depth_returns_to_token_boundaries():
    p = plan_step([3, 3, 3], [0, 1, 2], [9] * 3, [3])
    assert p.run == [[0, 1, 2], [1, 2, -1], [2, -1, -1]] and p.phase_end == [0, 0, 0] and p.started == [1, 0, 0]


def test_budgets_stop_a_row_at_a_token_boundary():
    p = plan_step([3, 1], [0, 0], [1, 2], [1] * 3)
    assert [r[1] for r in p.run] == [0, 0, -1] and p.emitted == [1, 2] and p.phase_end == [0, 0]
    q = plan_step([2, 1], [1, 0], [1, 1], [1] * 3)
    assert [r[0] for r in q.run] == [1, -1, -1] and q.started == [0, 1] and q.emitted == [1, 1] and q.phase_end == [0, 0]


def test_tokens_end_and_start_only_at_segment_ends():
    # (segments of 3 and 2 passes: boundaries after passes 2 and 4)
    p = plan_step([5, 3, 2, 1], [0] * 4, [9] * 4, [3, 2])
    assert p.run == [[0, 0, 0, 0], [1, 1, 1, -1], [2, 2, -1, -1], [3, 0, 0, 0], [4, 1, 1, -1]]
    assert p.ends(2) == [1, 2, 3] and p.ends(4) == [0, 2, 3] and p.starts(3) == [1, 2, 3]
    assert p.token[2] == [0, 0, 0, 0] and p.token[4] == [0, 1, 1, 1]  # (an idle row keeps its token until it ends)
    assert p.started == [1, 2, 2, 2] and p.emitted == [1, 1, 2, 2] and p.phase_end == [0, 2, 0, 0]
    q = plan_step([5, 3, 2, 1], p.phase_end, [9] * 4, [3])  # the next cycle's first segment
    assert [r[1] for r in q.run] == [2, -1, -1] and q.ends(2) == [1, 2, 3] and q.phase_end == [3, 0, 0, 0]


def test_lag_with_segments_starts_two_passes_after_a_boundary():
    p = plan_step([5, 1], [0, 0], [9, 9], [3, 2], lag=True)
    assert [r[1] for r in p.run] == [0, -1, -1, -1, 0] and p.ends(2) == [1] and p.starts(4) == [1]


class _TwoStreams:
    """In the place of the stage graphs: runs nothing, and holds for every launch what it reads and writes and what the launches
    before it on the other stream have been waited for. ``unordered``: pairs that touch one thing, one of them writing, with no
    wait in between."""

    def __init__(self):
        self.now, self.seen, self.events = "main", {"main": {"main": 0, "side": 0}, "side": {"main": 0, "side": 0}}, {}
        self.touched, self.unordered, self.preludes = {}, [], []  # (preludes: the rows of each, in launch order)

    def fits(self, *args):
        return True

    @contextlib.contextmanager
    def on_side_stream(self):
        self.now = "side"
        yield
        self.now = "main"

    def record(self, key):
        self.events[key] = dict(self.seen[self.now])

    def wait(self, key):
        mine = self.seen[self.now]
        mine.update({s: max(n, mine[s]) for s, n in self.events[key].items()})

    def launch(self, what, reads=(), writes=()):
        mine = self.seen[self.now]
        mine[self.now] += 1
        for thing in (*reads, *writes):
            for stream, n, wrote, other in self.touched.setdefault(thing, []):
                if (wrote or thing in writes) and mine[stream] < n:
                    self.unordered.append((thing, other, what))
            self.touched[thing].append((self.now, mine[self.now], thing in writes, what))

    def prelude(self, rows, pos):
        self.preludes.append(list(rows))
        self.launch("prelude", [("token", r) for r in rows], [("prelude", r) for r in rows])

    def core(self, rows, pos, passes):
        self.launch("core", [("prelude", r) for r in rows], [("loop", r) for r in rows])

    def coda(self, rows, pos):
        self.launch("coda", [("loop", r) for r in rows], ["logits"])
        self.launch("sampling", ["logits"], [(kind, r) for kind in ("token", "output") for r in rows])
        return torch.zeros(len(rows), 4)


def test_the_sampling_parameters_of_some_rows_are_those_requests():
    """``SamplingBatchInfo.select`` (a stage step samples some of its rows per pass) gives what ``from_params`` gives for them."""
    from types import SimpleNamespace

    from simpleloop.layers.sampler import SamplingBatchInfo

    rng, compared = random.Random(3), 0
    for _ in range(300):
        params = [SimpleNamespace(temperature=rng.choice([0.0, 0.7, 1.3]), top_p=rng.choice([1.0, 0.9, 0.5]), min_p=rng.choice([0.0, 0.2]),
                                  top_k=rng.choice([-1, 1, 50, 5000]), return_logprob=rng.random() < 0.3) for _ in range(rng.randint(1, 8))]
        rows = rng.sample(range(len(params)), rng.randint(1, len(params)))
        some = [params[i] for i in rows]
        got = SamplingBatchInfo.from_params(params, 1000, "cpu").select(torch.tensor(rows), some, 1000)
        want = SamplingBatchInfo.from_params(some, 1000, "cpu")
        assert all(getattr(got, k) == getattr(want, k) for k in ("is_all_greedy", "needs_filter", "need_logprobs"))
        if want.need_logprobs or not want.is_all_greedy:  # (else the sampler reads none of them)
            assert all(torch.equal(getattr(got, k), getattr(want, k)) for k in ("temperatures", "top_ps", "top_ks", "min_ps"))
            compared += 1
    assert compared > 200


def test_a_request_that_takes_anothers_place_in_the_stage_steps_is_sampled_with_its_own_parameters(tiny_dense):
    """As ``test_regressions.py``'s test of the decode steps, with requests of depths 1 and 3."""
    from test_regressions import as_others_leave, sampled_and_greedy

    engine = _engine(tiny_dense, max_loops=3, max_running_requests=3, depth_schedule="carry")
    reqs = as_others_leave(engine, sampled_and_greedy(40, depths=(1, 3, 3, 1)), seed=1)
    assert engine.runner.stage.steps > 0
    for q in reqs[1::2]:
        _oracle_error(engine, q.origin_input_ids, q.output_ids, None, q.num_loops, True, where=q.rid)


def test_a_steps_launches_on_two_streams_are_ordered():
    """``StageRunner.step``'s waits, on the plans of random batches: whatever two launches on the two streams share, one that
    writes it included, has a wait between them. (On a GPU a missing one shows as a race, seldom. The kernels' scratch is not
    held here: each stream has a lane of its own.)"""
    from types import SimpleNamespace

    from simpleloop.loop.stage import StageRunner

    sampler = SimpleNamespace(sample=lambda logits, info: (torch.zeros(len(logits), dtype=torch.int64), torch.zeros(len(logits))))
    info, rng, launches = SimpleNamespace(select=lambda *args: info), random.Random(1), 0
    for _ in range(400):
        n = rng.randint(1, 6)
        depths = [rng.randint(1, 5) for _ in range(n)]
        plan = plan_step(depths, [rng.randrange(d) for d in depths], [rng.randint(1, 6) for _ in depths],
                         cycle_segments(max(depths), rng.choice([2, 3, None])), lag=True)
        streams = _TwoStreams()
        stage = SimpleNamespace(runner=SimpleNamespace(device="cpu", sampler=sampler, vocab_size=4), graphs=streams,
                                ids=torch.zeros(n + 1, dtype=torch.int64), steps=0)
        StageRunner.step(stage, plan, list(range(n)), [0] * n, torch.zeros(n, dtype=torch.int64), [None] * n, info)
        kinds = ("token", "output", "loop", "prelude")
        streams.launch("the next step", [(kind, r) for kind in kinds for r in range(n)], ["logits"])
        assert not streams.unordered, (plan, streams.unordered)
        launches += streams.seen["side"]["side"]
    assert launches > 1000


def test_a_step_ended_at_a_boundary_inside_it_is_the_plan_of_its_segments():
    """``StagePlan.cut``: a step of several depths ended after a segment inside it (``cuts``) is ``plan_step``'s plan of the
    segments up to there, from any phases and budgets, with and without lag. A batch of one depth has no cut: its tokens
    start only where they end in the step, so its plan depends on the passes after."""
    rng, seen = random.Random(3), 0
    for _ in range(600):
        n = rng.randint(1, 6)
        depths = [rng.randint(1, 5) for _ in range(n)]
        phases, budgets = [rng.randrange(d) for d in depths], [rng.randint(1, 6) for _ in depths]
        segments = next_segments(cycle_segments(max(depths), rng.choice([2, 3, None])), 0, rng.randint(1, 10))
        lag = rng.random() < 0.5
        plan = plan_step(depths, phases, budgets, segments, lag)
        if len(set(depths)) == 1:
            assert plan.cuts == ()
            continue
        assert list(plan.cuts) == [e - 1 for e in itertools.accumulate(segments[:-1])]
        for k, e in enumerate(plan.cuts, 1):
            assert plan.cut(e) == plan_step(depths, phases, budgets, segments[:k], lag), (depths, phases, segments, e)
            seen += 1
    assert seen > 500


def test_a_step_ended_early_keeps_its_launches_on_two_streams_ordered():
    """``StageRunner.step`` asked to end at boundaries inside it (``cut``: the main stream's loop pass of the boundary's
    pass is launched before the side stream's work there): whatever two launches on the two streams share, one that writes
    it included, still has a wait between them, the step's tokens end as the plan it ran says (``StagePlan.cut``), and the
    next step's launches wait for it."""
    from types import SimpleNamespace

    from simpleloop.loop.stage import StageRunner

    sampler = SimpleNamespace(sample=lambda logits, info: (torch.zeros(len(logits), dtype=torch.int64), torch.zeros(len(logits))))
    info, rng, cut_short = SimpleNamespace(select=lambda *args: info), random.Random(2), 0
    for _ in range(400):
        n = rng.randint(2, 6)
        depths = [rng.randint(1, 5) for _ in range(n)]
        plan = plan_step(depths, [rng.randrange(d) for d in depths], [rng.randint(1, 6) for _ in depths],
                         next_segments(cycle_segments(max(depths), rng.choice([2, 3, None])), 0, 5), lag=True)
        streams, asked = _TwoStreams(), []
        stage = SimpleNamespace(runner=SimpleNamespace(device="cpu", sampler=sampler, vocab_size=4), graphs=streams,
                                ids=torch.zeros(n + 1, dtype=torch.int64), steps=0)
        _, _, ran = StageRunner.step(stage, plan, list(range(n)), [0] * n, torch.zeros(n, dtype=torch.int64), [None] * n,
                                     info, lambda at: asked.append(at) or rng.random() < 0.4)
        assert asked == list(plan.cuts[: len(asked)])
        assert len(asked) == (len(plan.cuts) if ran is plan else len(ran.cuts) + 1)  # (each boundary up to the cut)
        assert ran is plan or ran == plan.cut(ran.n_passes - 1)
        # (no prelude of a token the step ended early did not start: the cut is asked before the side stream's work of
        # the boundary's pass, which holds the next segment's preludes; their rows would be written, then given back)
        assert streams.preludes == [rows for rows in ran.first if rows], (plan, ran.n_passes, streams.preludes)
        cut_short += ran is not plan
        kinds = ("token", "output", "loop", "prelude")
        streams.launch("the next step", [(kind, r) for kind in kinds for r in range(n)], ["logits"])
        assert not streams.unordered, (plan, ran.n_passes, streams.unordered)
    assert cut_short > 50


def test_cycles_of_boundaries():
    assert cycle_segments(5, None) == [1] * 5 and cycle_segments(5, 9) == [1] * 5
    assert cycle_segments(5, 1) == [5] and cycle_segments(5, 2) == [2, 3] and cycle_segments(5, 3) == [1, 2, 2]
    assert next_segments([3, 2], 0, 1) == [3] and next_segments([3, 2], 3, 1) == [2]
    assert next_segments([3, 2], 3, 4) == [2, 3] and next_segments([1] * 5, 2, 5) == [1] * 5


def test_a_request_of_the_deepest_depth_gets_its_passes_from_any_boundary():
    """Repeated, a cycle of D passes gives a depth-D request one token per D passes, and each shallower request a token
    per segment it fits in."""
    for n in range(1, 6):
        cycle = cycle_segments(5, n)
        for start in range(len(cycle)):  # (the request joins at any boundary)
            pos, phases, ends = sum(cycle[:start]), [0, 0], [0, 0]
            for _ in range(4 * len(cycle)):
                seg = next_segments(cycle, pos, 1)
                p = plan_step([5, 1], phases, [9, 9], seg)
                phases, pos = p.phase_end, (pos + p.n_passes) % 5
                ends = [a + b for a, b in zip(ends, p.emitted)]
            assert ends == [4, 4 * n], (n, start)


def test_shorter_segments_first_keep_shallow_tokens_with_lag():
    """With ``lag`` (steps of a whole cycle, a pass lost after a boundary inside the step) a depth-2 request still ends
    two tokens per cycle of 2 + 3 passes, where 3 + 2 would leave it one."""
    def per_cycle(cycle):
        phases, got = [0] * 5, [0] * 5
        for _ in range(8):
            p = plan_step([1, 2, 3, 4, 5], phases, [99] * 5, cycle, lag=True)
            phases, got = p.phase_end, [a + b for a, b in zip(got, p.emitted)]
        return [g / 8 for g in got]

    assert cycle_segments(5, 2) == [2, 3]
    assert per_cycle([2, 3]) == [2, 2, 1, 1, 1] and per_cycle([3, 2]) == [2, 1, 1, 1, 1]


def test_carry_cycle_steps_and_resets(as_chosen):
    """``CarryCycle``: steps of one segment walk the cycle (shorter segments first), steps beside the side stream run
    the rest of it; depths that ask for another cycle start theirs afresh, and the requests in the middle of a token go
    on from their pass (``plan_step`` takes any phase)."""
    c, five, three = CarryCycle(2), [5, 1, 1, 2, 5], [3, 1, 2]
    got = []
    for _ in range(5):
        seg, lag = c.step(five)
        assert c.step(five) == (seg, lag) and not lag  # (a query changes nothing)
        got.append(seg)
        c.advance(five, sum(seg))
    assert got == [[2], [3], [2], [3], [2]] and c.pos == 2
    c.side = True
    assert c.step(five) == ([3], True)  # (the rest of the cycle from pass 2)
    c.advance(five, 3)
    assert c.pos == 0 and c.step(five) == ([2, 3], True)
    c.advance(five, 2)
    assert c.step([5, 4]) == ([5], False) and (c.cycle, c.pos) == ([2, 3], 2)  # (one boundary: afresh, once launched)
    assert c.step(three) == ([1, 2], True) and (c.cycle, c.pos) == ([2, 3], 2)  # (deepest 5 -> 3: too)
    c.advance([4, 2], 2)
    assert (c.cycle, c.pos) == ([2, 2], 2) and c.step([4, 2]) == ([2], False)  # (on one stream: a segment at a time)
    c.advance([4, 2], 2)
    assert c.pos == 0
    # a depth-3 request two passes into its token and a depth-2 one at one, from the old cycle: on they go
    p = plan_step([3, 2], [2, 1], [9, 9], [1])
    assert p.run == [[2, 1]] and p.emitted == [1, 1] and p.phase_end == [0, 0]
    assert CarryCycle(3).step([5, 1]) == ([1], False) and CarryCycle(1, side=True).step([4, 1]) == ([4], False)


# ms per token of each depth on B200 (TML, 16 requests in equal shares), by schedule: sync, ``stage_boundaries=2`` beside
# the side stream, and on one stream
MEASURED = {
    (1, 2): ([3.42, 3.42], [3.62, 3.62], [2.40, 4.81]),
    (2, 3): ([4.62, 4.62], [4.70, 4.70], [4.70, 4.70]),
    (2, 4): ([5.78, 5.78], [6.46, 6.46], [3.70, 7.40]),
    (1, 2, 3): ([4.58, 4.58, 4.58], [2.64, 5.27, 5.27], [2.90, 5.81, 5.81]),
    (1, 2, 3, 4): ([5.71, 5.71, 5.71, 5.71], [3.29, 6.58, 6.58, 6.58], [3.59, 3.59, 7.19, 7.19]),
}


def test_an_idle_engine_starts_the_cycle_afresh(tiny_dense):
    """A batch that ends in the middle of the cycle left its position to the next one, whose steps were cut elsewhere than a fresh engine's."""
    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES["carry"])
    cycle, prompts = engine.scheduler._cycle, random_prompts(4, 4, 12, seed=3)

    def segments():
        plans, step = [], engine.scheduler.stage.step
        engine.scheduler.stage.step = lambda plan, *a, **k: (plans.append((plan.n_passes, tuple(plan.emitted))), step(plan, *a, **k))[1]
        engine.generate(input_ids=prompts, sampling_params=[dict(max_new_tokens=6, temperature=0.0, ignore_eos=True, num_loops=d) for d in (1, 3, 1, 3)])
        engine.scheduler.stage.step = step
        return plans

    fresh = segments()
    assert fresh and len(cycle.cycle) > 1
    cycle.pos = cycle.cycle[0]  # (as a batch leaves it that ends there)
    assert segments() == fresh


def _tokens_per_cycle(cycle, depths, steps=60):
    """Tokens that each request of ``depths`` ends per D passes (D: the deepest depth) in the steps of ``cycle``."""
    phases, tokens, passes = [0] * len(depths), [0] * len(depths), 0
    for _ in range(steps):
        plan = plan_step(list(depths), phases, [99] * len(depths), *cycle.step(depths))
        cycle.advance(depths, plan.n_passes)
        phases, passes = plan.phase_end, passes + plan.n_passes
        tokens = [a + b for a, b in zip(tokens, plan.emitted)]
    return [t * max(depths) / passes for t in tokens]


def test_a_batch_runs_the_schedule_that_was_fastest_for_its_depths(as_chosen):
    """``choose_cycle``: the schedule with the lowest mean time per token as measured, for
    each mix of ``MEASURED``. With the side stream alone depths {1, 2} and {2, 4} were slower than with sync for every request."""
    from simpleloop.loop.stage import choose_cycle

    for depths, (sync, side, one) in MEASURED.items():
        cycle, lag = choose_cycle(depths, 2, True)
        got = sync if len(cycle) == 1 else side if lag else one
        assert min((sync, side, one), key=sum) == got, depths
        assert not choose_cycle(depths, 2, False)[1]  # (``stage_side_stream=False``: never)
    assert choose_cycle((1, 2, 3, 4, 5), 2, True) == ((2, 3), True)
    # (phases that take several cycles to repeat: over all of them)
    assert choose_cycle((1, 2, 3, 4, 5), 3, True) == ((1, 2, 2), True)
    assert choose_cycle((2, 5), None, False) == ((1, 1, 1, 1, 1), False)


def test_auto_boundaries_follow_the_requests_of_each_depth(as_chosen):
    """``stage_boundaries="auto"``: three boundaries where most tokens are shallow requests', two where the depths are even, one
    where nothing gains or a deep request would lose more than a quarter. A batch that stays the same settles on a cycle."""
    from simpleloop.loop.stage import AUTO, AUTO_SLOWEST, choose_cycle, times_per_token

    assert choose_cycle((1, 5), AUTO, True, (4, 1)) == ((1, 2, 2), True)
    assert choose_cycle((1, 2, 3, 4, 5), AUTO, True, (1,) * 5) == choose_cycle((1, 5), AUTO, True, (1, 4)) == ((2, 3), True)
    assert choose_cycle((1, 2), AUTO, True, (9, 1)) == ((2,), False)  # (depth 2 at 4/3 of a sync step's time)
    # three requests of depth 1 beside two of depth 5: in the cycle that gives them two tokens for each of theirs, three of
    # four that arrive are shallow
    assert choose_cycle((1, 5), AUTO, True, (3, 2)) == ((2, 3), True)
    assert choose_cycle((1, 5), AUTO, True, (3, 2), ((2, 3), True)) == ((1, 2, 2), True)
    assert choose_cycle((1, 5), AUTO, True, (1, 63)) == ((5,), False)  # (not one of 64 at the others' cost)
    for depths in itertools.chain.from_iterable(itertools.combinations(range(1, 6), n) for n in (2, 3, 5)):
        for counts in itertools.product((1, 3, 40), repeat=len(depths)):
            last, seen = None, []
            while last not in seen:
                seen.append(last)
                last = choose_cycle(depths, AUTO, True, counts, last)
                assert max(times_per_token(depths, *last)) <= AUTO_SLOWEST * (depths[-1] + 1)
            assert last == seen[-1], (depths, counts, seen)


def test_auto_boundaries_change_at_the_end_of_a_cycle_only(as_chosen):
    """Requests of the same depths come and go in the middle of a cycle on one stream: it is run to its end (a request of
    the deepest depth gets its passes per token), then chosen anew; other depths start theirs at once."""
    c, shallow, deep = CarryCycle("auto"), [1] * 8 + [5], [1] + [5] * 30
    first = c.step(shallow)[0]
    c.advance(shallow, sum(first))
    cycle, pos = list(c.cycle), c.pos
    assert len(cycle) > 1 and pos and c.step(deep)[0] == [cycle[1]]
    while c.pos:
        c.advance(deep, sum(c.step(deep)[0]))
    assert c.cycle == cycle and c.step(deep)[0] != first
    c.advance(shallow, sum(c.step(shallow)[0]))
    assert c.pos and c.step([1] * 8 + [4])[0] == next_segments(list(CarryCycle("auto")._at([1] * 8 + [4])[0]), 0, 1)


def test_auto_boundaries_weigh_by_the_cycle_that_ran(as_chosen):
    """``CarryCycle`` hands the cycle of the last step, with its lag, to the next choice, and keeps both to the cycle's end."""
    from simpleloop.loop.stage import AUTO, choose_cycle

    c, batch, seen = CarryCycle(AUTO, side=True), [1] * 3 + [5] * 2, []
    for _ in range(3):
        segments, lag = c.step(batch)
        seen.append((segments, lag))
        c.advance(batch, sum(segments))
    assert seen == [([2, 3], True), ([1, 2, 2], True), ([1, 2, 2], True)]
    assert c.step([1, 4, 4]) == (list(choose_cycle((1, 4), AUTO, True, (1, 2))[0]), True)  # (other depths: from a sync step's)
    c = CarryCycle(AUTO, side=True)
    assert choose_cycle((2, 4), AUTO, True, (2, 1)) == ((2, 2), False) and c.step([2, 2, 4]) == ([2], False)
    c.advance([2, 2, 4], 2)
    assert c.pos == 2 and c.step([2, 2, 4]) == ([2], False)


def test_the_choice_of_a_cycle_is_bounded(as_chosen, monkeypatch):
    """Depths 1 to 17 with a boundary after every pass repeat their phases after 12 million passes: planned for so many of them
    only, inside the step that meets the mix."""
    from simpleloop.loop import stage

    plan, calls = stage.plan_step, []
    monkeypatch.setattr(stage, "plan_step", lambda *args: calls.append(None) or plan(*args))
    stage.choose_cycle(tuple(range(1, 18)), None, True)
    assert len(calls) <= 3 * 128


@pytest.mark.parametrize("side", [True, False])
@pytest.mark.parametrize("boundaries", [2, 3, None])
def test_no_request_waits_longer_than_with_sync_and_more_boundaries_buy_tokens(as_chosen, boundaries, side):
    """Every mix of depths 1-6: each request ends at least a token per D passes, as with sync, and a cycle of several
    boundaries ends more than that in all (else it has one)."""
    for n in range(2, 7):
        for depths in itertools.combinations(range(1, 7), n):
            cycle = CarryCycle(boundaries, side)
            got = _tokens_per_cycle(cycle, depths)
            assert min(got) > 0.98, (depths, got)  # (a token in progress at the end is not counted)
            assert (sum(got) > n + 0.15) == (len(cycle.cycle) > 1), (depths, cycle.cycle, got)


# ------------------------------------------------------------------------ engine
def _oracle_error(oracle, prompt, gen, lps, depth: int, greedy: bool, tol: float | None = None, where=None) -> float:
    """The tokens ``gen`` generated behind ``prompt`` against an uncached full prefill at ``depth`` (``tiny_dense``,
    depths 1-3), within ``tol`` (default: ``DENSE_DECODE_ATOL`` of the depth). A greedy token is the argmax up to a
    near-tie (the argmax's log-probability within ``tol`` of the token's: the dense checkpoint has no top-k choice to
    flip, but two logits can still tie within the fp32 floor); each log-probability of ``lps`` (None: not returned) is
    within ``tol`` of the oracle's (a wrong KV row moves it by ~0.3, or to NaN, which fails too). Returns the largest
    log-probability error."""
    if not gen:
        return 0.0
    tol = DENSE_DECODE_ATOL[depth] if tol is None else tol
    logp = torch.log_softmax(full_logits(oracle, list(prompt) + list(gen), depth).float(), -1)[len(prompt) - 1 : -1]
    got = logp.gather(1, torch.tensor(gen)[:, None])[:, 0]
    if greedy:
        gap = logp.max(-1).values - got
        assert bool((gap < tol).all()), (where, depth, gap.tolist(), gen)
    if lps is None:
        return 0.0
    err = (got - torch.tensor(lps)).abs()
    assert bool((err < tol).all()), (where, depth, err.tolist(), gen)
    return float(err.max())


def _check_oracle(engine, prompts, outs, depths, greedy: bool = True) -> None:
    """Every generated token against an uncached full prefill at the request's depth (``_oracle_error``)."""
    for i, (prompt, out, depth) in enumerate(zip(prompts, outs, depths)):
        _oracle_error(engine, prompt, out["output_ids"], out["meta_info"]["output_token_logprobs"], depth, greedy,
                      where=i)


DEPTHS = (3, 1, 2, 1, 2, 3)


def _params(lengths=(7, 5, 6, 4, 3, 8), **kw):
    return [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, "num_loops": d, **kw}
            for d, n in zip(DEPTHS, lengths)]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", _devices())
def test_mixed_depths_match_full_recompute(device, tiny_dense, schedule, overlap):
    """A batch of depths 1-3 with limits that end requests in the middle of a step: each request's tokens are the
    oracle's at its depth; every KV row comes back. In the decode pipeline (overlap scheduling: a step launched
    before the one in flight is committed) and on the serial path; with the side stream (on CUDA graphs a second
    stream; eagerly the same plans on one), a pass between two tokens of a request and steps of several tokens."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    engine = _engine(tiny_dense, device=device, max_loops=3, disable_overlap_schedule=not overlap,
                     **SCHEDULES[schedule])
    outs = engine.generate(input_ids=prompts, sampling_params=_params())
    assert engine.runner.stage.steps > 0
    assert [len(o["output_ids"]) for o in outs] == [7, 5, 6, 4, 3, 8]
    _check_oracle(engine, prompts, outs, DEPTHS)
    _no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_a_boundary_after_every_pass_matches_full_recompute(device, tiny_dense, overlap):
    """``carry`` with a token boundary after every pass (``stage_boundaries=None``; the default two per cycle, with
    and without the side stream: test_mixed_depths_match_full_recompute): each request's tokens are the oracle's at
    its depth; every KV row comes back."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    engine = _engine(tiny_dense, device=device, max_loops=3, depth_schedule="carry", stage_boundaries=None,
                     stage_side_stream=False, disable_overlap_schedule=not overlap)
    outs = engine.generate(input_ids=prompts, sampling_params=_params())
    assert engine.runner.stage.steps > 0
    assert [len(o["output_ids"]) for o in outs] == [7, 5, 6, 4, 3, 8]
    _check_oracle(engine, prompts, outs, DEPTHS)
    _no_leak(engine)


@pytest.mark.parametrize("device", _devices())
def test_one_boundary_per_cycle_is_the_sync_schedule(device, tiny_varloop):
    """``stage_boundaries=1``: ``carry`` becomes ``sync`` at start-up (no stacked pool, stage runner or stage graphs,
    the side stream off) and a mixed-depth batch runs sync steps, bit for bit."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    ref = _engine(tiny_varloop, device=device, max_loops=3).generate(input_ids=prompts, sampling_params=_params())
    engine = _engine(tiny_varloop, device=device, max_loops=3, depth_schedule="carry", stage_boundaries=1,
                     stage_side_stream=True)
    r = engine.runner
    assert r.args.depth_schedule == "sync" and r.stage is None and not r.kv_pool.stacked
    assert r.args.stage_side_stream is False and engine.settings.get("stage_side_stream") is None
    outs = engine.generate(input_ids=prompts, sampling_params=_params())
    for a, b in zip(outs, ref):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


def test_admission_follows_each_depth_s_time_per_token(tiny_varloop):
    """Admission lays out the KV rows of the steps ahead (``Scheduler._future``) with each request's tokens per step: one
    in sync steps; under stage steps its depth's time per token in the stage cycle (``_rate``), and the rows of the tokens
    a step starts beyond it, held until they end. A shallow request of a carry batch ends its tokens sooner than a deep
    one, and gives its rows back sooner: with one rate for every depth (or none for those rows), admission filled TML's
    pools by a timetable shallow requests did not keep (7 and 21 retractions at running bounds of 256 and 512, B200)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    def req(r, depth):
        return Req(f"d{depth}", [1, 2, 3], SamplingParams(max_new_tokens=30, temperature=0.0, ignore_eos=True), depth,
                   r.runtime.kv_policy)

    sync = _engine(tiny_varloop, max_loops=3)
    s, r = sync.scheduler, sync.runner
    assert s._timing([req(r, 1), req(r, 3)]) is None and s._rate(req(r, 1), None) == (1.0, 0)
    for side in (False, True):  # (steps of one segment, or beside the side stream the rest of the cycle)
        carry = _engine(tiny_varloop, max_loops=3, depth_schedule="carry", stage_boundaries=3, stage_side_stream=side)
        sch, r = carry.scheduler, carry.runner
        assert sch._timing([req(r, 3), req(r, 3)]) is None  # (one depth: sync steps)
        timing = sch._timing([req(r, 1), req(r, 3)])
        (fast, ahead), (slow, none) = sch._rate(req(r, 1), timing), sch._rate(req(r, 3), timing)
        assert fast > slow and none == 0 and (ahead >= 1 if side else ahead == 0)
    for e, apart in ((sync, False), (carry, True)):  # (the same tokens to go: at one rate they end at the same step)
        s, r = e.scheduler, e.runner
        both, alone = s._future([req(r, 1), req(r, 3)]).exact()[0], [s._future([req(r, d)]).exact()[0] for d in (1, 3)]
        assert (both < sum(alone)) if apart else (both == sum(alone)), (both, alone)


@pytest.mark.parametrize("schedule", ["sync", "carry", "carry_side"])
def test_a_round_s_requests_of_every_depth_are_read_at_once_as_one_by_one(tiny_varloop, schedule, monkeypatch):
    """Under stage steps too (each depth's rate and tokens ahead in the batch's mix), with the windowed and
    convolution-state families of Inkling 2 Mini: a round's requests read in one pass (``Scheduler._columns``) give the
    values read request by request, bit for bit, at every admission."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from test_engine import _assert_read_at_once_as_one_by_one

    kw = {} if schedule == "sync" else dict(SCHEDULES[schedule], stage_boundaries="auto")
    engine = _engine(tiny_varloop, max_loops=5, max_running_requests=16, max_total_tokens=900, chunked_prefill_size=64,
                     windowed_kv_ratio=0.2, **kw)
    sch, runner = engine.scheduler, engine.runner
    seen = {"checks": 0, "stage": 0}
    real = sch._make_room

    def make_room(needs, future, req, *a):
        _, timing = _assert_read_at_once_as_one_by_one(sch, [*sch.running, *sch._ahead(), req])
        seen["checks"] += 1
        seen["stage"] += timing is not None
        return real(needs, future, req, *a)

    monkeypatch.setattr(sch, "_make_room", make_room)
    for i, p in enumerate(random_prompts(40, 4, 60, seed=5)):
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=4 + 5 * (i % 7), temperature=0.0, ignore_eos=True,
                                                       stop_token_ids=[runner.vocab_size - 1] if i % 3 else None),
                            [1, 1, 2, 3, 5][i % 5], runner.runtime.kv_policy))
    while sch.has_work():
        sch.step()
    sch.flush()
    assert seen["checks"] > 10 and (seen["stage"] > 0) == (schedule != "sync")


def test_admission_rates_are_the_tokens_the_steps_give_each_depth_of_a_mix(as_chosen):
    """Under stage steps admission lays out each request at its depth's tokens per loop pass and the most tokens a step
    starts beyond one (``_stage_rates``), as the steps the scheduler runs give them (``CarryCycle``: one segment, or beside
    the side stream the rest of the cycle) to a batch of every depth of the mix, once its phases repeat (the tokens started:
    those of its first step, from token boundaries, which no later step exceeds): the token boundaries of every depth cost
    each request time. Counted for each depth alone, 287 of these depth / cycle cases were off
    by more than 2% (depths 3-5 beside 1 at the cycle [2, 3]: 6.0 passes per token against 6.5 and 7.0), and shallow
    requests' steps started more tokens than counted in 33."""
    from fractions import Fraction

    from simpleloop.loop.stage import BOUNDARY, BOUNDARY_BESIDE
    from simpleloop.managers.scheduler import _stage_rates

    cases = 0
    for deep in range(2, 6):
        for k in range(1, deep):
            for mix in itertools.combinations(range(1, deep), k):
                depths = [*mix, deep]
                for boundaries, side in itertools.product((None, 1, 2, 3, "auto"), (False, True)):
                    cycle = CarryCycle(boundaries, side)
                    phases, most, tokens, cost = [0] * len(depths), [0] * len(depths), [0] * len(depths), Fraction(0)
                    first = [0] * len(depths)
                    for i in range(200):
                        segments, lag = cycle.step(depths)
                        plan = plan_step(depths, phases, [999] * len(depths), segments, lag)
                        cycle.advance(depths, plan.n_passes)
                        phases = plan.phase_end
                        first = [max(m, n) for m, n in zip(first, plan.started)]
                        if i >= 40:  # (the phases repeat by then)
                            most = [max(m, n) for m, n in zip(most, plan.started)]
                            tokens = [t + n for t, n in zip(tokens, plan.emitted)]
                            cost += plan.n_passes + sum(BOUNDARY_BESIDE if lag and s < plan.n_passes - 1 else BOUNDARY
                                                        for s in range(plan.n_passes) if plan.ends(s))
                    rates = _stage_rates(tuple(depths), tuple(cycle.timing(depths)[0]), cycle.timing(depths)[1])
                    for d, m, f, t in zip(depths, most, first, tokens):
                        rate, ahead = rates[d]
                        assert m - 1 <= ahead <= f - 1 and rate == pytest.approx(float(t / cost), rel=0.02), (depths, boundaries, side, d)
                        cases += 1
                    # (the tokens ahead: those of a step of the cycle from token boundaries; from any phases no more)
                    steady, lag = cycle.timing(depths)
                    segments = next_segments(steady, 0, sum(steady) if lag else 1)
                    at0 = plan_step(depths, [0] * len(depths), [999] * len(depths), segments, lag).started
                    assert [rates[d][1] for d in depths] == [n - 1 for n in at0]
                    for phases in itertools.product(*(range(d) for d in depths)):
                        got = plan_step(depths, list(phases), [999] * len(depths), segments, lag).started
                        assert all(g <= n for g, n in zip(got, at0)), (depths, steady, lag, phases)
                    with pytest.raises(TypeError):  # (the cached mapping is every caller's)
                        rates[depths[0]] = (1.0, 0)
    # (a cycle shorter than the batch's depths leaves one depth, whose steps start only tokens that end in them: a step of
    # one segment shorter than the depth starts none, every step from token boundaries; none ahead, not one less)
    for cycle, lag in (((1, 2), False), ((1, 1, 1), False), ((1, 2), True), ((3,), False)):
        deep = sum(cycle)
        first = plan_step([deep], [0], [999], next_segments(list(cycle), 0, deep if lag else 1), lag)
        assert first.started[0] == (1 if lag or cycle == (deep,) else 0) and first.phase_end == [0]
        assert _stage_rates((deep,), cycle, lag)[deep][1] == 0
    assert cases > 500


def test_resolved_arguments_build_another_engine(tiny_varloop):
    """The schedule's options are resolved in place at start-up: an engine's ``ServerArgs`` builds a second engine, and the
    caller's own object keeps what it asked for (one that ran one loop runs carry with more)."""
    args = _engine(tiny_varloop, max_loops=3, depth_schedule="carry", stage_boundaries=1, stage_side_sms=8).args
    again = Engine(args)
    assert again.args.depth_schedule == "sync" and again.args.stage_side_sms is None
    mine = dataclasses.replace(again.args, depth_schedule="carry", stage_boundaries=2, num_loops=1, max_loops=None,
                               stage_side_stream=None)
    assert Engine(mine).args.depth_schedule == "sync"
    assert (mine.depth_schedule, mine.stage_side_stream) == ("carry", None)
    mine.num_loops = 3
    assert Engine(mine).args.depth_schedule == "carry"


@pytest.mark.parametrize("boundaries", [None, 2])
def test_steps_of_one_segment_hand_over_one_token_per_request(tiny_varloop, boundaries):
    """A step runs one segment: each scheduler step hands over at most one token per request, and a depth-1 request
    gets a token at every boundary (depth 3 one per cycle)."""
    engine = _engine(tiny_varloop, max_loops=3, depth_schedule="carry", stage_boundaries=boundaries,
                     stage_side_stream=False)
    sch, r = engine.scheduler, engine.runner
    depths = [3, 1, 2, 1, 3]
    reqs = [_req(i, p, d, r, max_new_tokens=40) for i, (p, d) in enumerate(zip(random_prompts(len(depths), 4, 9, seed=5),
                                                                               depths))]
    for q in reqs:
        sch.add_request(q)
    while any(not q.output_ids for q in reqs):
        sch.step()
    counts = [[len(q.output_ids) for q in reqs]]
    for _ in range(12):
        sch.step()
        counts.append([len(q.output_ids) for q in reqs])
    # (the first step after the prefill is the one that fills the decode pipeline)
    gains = [[b - a for a, b in zip(x, y)] for x, y in zip(counts[1:], counts[2:])]
    assert all(g <= 1 for row in gains for g in row)
    assert all(row[1] == row[3] == 1 for row in gains)
    segments = 3 if boundaries is None else 2  # (per cycle of 3 passes)
    assert sum(row[0] for row in gains) in (len(gains) // segments, -(-len(gains) // segments))
    sch.abort(reqs)
    while sch.has_work():
        sch.step()


@pytest.mark.parametrize("overlap", [True, False])
def test_requests_of_one_depth_in_different_phases_realign(tiny_dense, overlap):
    """Requests of one depth that joined at different boundaries (in different phases) once the shallower ones have
    ended: a request at a token boundary idles through steps in which the others end their tokens, then all run sync
    steps; each keeps its last token as its next input and gets the oracle's tokens. (The late request arrives after
    0-3 decode steps, one engine each: some of them join in the middle of the first request's token.)"""
    depths, lengths = [3, 1, 3], [16, 8, 10]
    prompts = random_prompts(3, 4, 9, seed=12)
    idle = []
    for wait in range(4):
        engine = _engine(tiny_dense, max_loops=3, depth_schedule="carry", disable_radix_cache=True,
                         disable_overlap_schedule=not overlap)
        sch, r = engine.scheduler, engine.runner
        reqs = [_req(i, p, d, r, max_new_tokens=n) for i, (p, d, n) in enumerate(zip(prompts, depths, lengths))]
        step = r.stage.step

        def on_step(plan, *args):  # (a request at a token boundary neither starts nor ends one in the step)
            idle.append(any(not (a or b) for a, b in zip(plan.started, plan.emitted)))
            return step(plan, *args)

        r.stage.step = on_step
        sch.add_request(reqs[0]), sch.add_request(reqs[1])
        while not reqs[0].output_ids or not reqs[1].output_ids:
            sch.step()
        for _ in range(wait):
            sch.step()
        sch.add_request(reqs[2])
        while sch.has_work():
            sch.step()
        sch.flush()
        outs = [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]
        assert [len(o["output_ids"]) for o in outs] == lengths
        _check_oracle(engine, prompts, outs, depths)
        _no_leak(engine)
    assert any(idle)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", _devices())
def test_a_stop_token_ends_the_commit_in_the_middle_of_a_step(device, tiny_varloop, schedule, overlap):
    """A stop token sampled in the middle of a step ends its request there: the tokens after it are dropped and
    their KV rows given back; the other requests go on as without it."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    ref = _engine(tiny_varloop, device=device, max_loops=3).generate(input_ids=prompts, sampling_params=_params())
    stop = ref[1]["output_ids"][2]  # a depth-1 request: its 3rd token, in its first stage step
    params = _params()
    params[1]["stop_token_ids"] = [stop]
    engine = _engine(tiny_varloop, device=device, max_loops=3, disable_overlap_schedule=not overlap,
                     **SCHEDULES[schedule])
    outs = engine.generate(input_ids=prompts, sampling_params=params)
    want = ref[1]["output_ids"]
    assert outs[1]["output_ids"] == want[: want.index(stop) + 1]
    assert outs[1]["meta_info"]["finish_reason"] == "stop"
    for i in (0, 2, 3, 4, 5):
        assert outs[i]["output_ids"] == ref[i]["output_ids"]
    _no_leak(engine)


@pytest.mark.parametrize("device", _devices())
def test_a_uniform_batch_runs_sync_steps(device, tiny_varloop):
    """Requests of one depth at a token boundary: the sync step's tokens and log-probabilities, bit for bit (with the
    side stream's default: on where the stage graphs run, so on CUDA with cuBLASLt's workspace plans off)."""
    prompts = random_prompts(4, 4, 15, seed=3)
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True, "num_loops": 2}
    ref = _engine(tiny_varloop, device=device, max_loops=3).generate(input_ids=prompts, sampling_params=sp)
    engine = _engine(tiny_varloop, device=device, max_loops=3, depth_schedule="carry")
    outs = engine.generate(input_ids=prompts, sampling_params=sp)
    assert engine.runner.stage.steps == 0
    for a, b in zip(outs, ref):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_a_uniform_batch_caches_what_sync_caches(device, tiny_varloop, overlap):
    """Requests of one depth, one ended by a stop token while the step launched behind the one that ended it holds it
    (overlap scheduling): it is cached as with sync steps, the row of its last token included where that step computed
    it, so a follow-up prompt (its prompt, output and more: a chat's next turn) gets the same prefix hit and the same
    tokens and log-probabilities, bit for bit (``Scheduler._release``; it was cached one token shorter)."""
    pa, pb = random_prompts(2, 6, 10, seed=5)
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True, "num_loops": 3}

    def run(stop=None, **kw):
        engine = _engine(tiny_varloop, device=device, max_loops=5, disable_overlap_schedule=not overlap, **kw)
        a = engine.generate(input_ids=[pa, pb], sampling_params=[dict(sp, stop_token_ids=[stop] if stop else []), sp])
        a = a[0]["output_ids"]
        o = engine.generate(input_ids=[pa + a + [7, 8, 9]], sampling_params=[dict(sp, max_new_tokens=6)])[0]
        _no_leak(engine)
        return a, o["meta_info"]["cached_tokens"], o["output_ids"], o["meta_info"]["output_token_logprobs"]

    stop = run()[0][4]
    want = run(stop)
    assert want[0][-1] == stop and len(want[0]) == 5
    for side in (False, True):
        assert run(stop, depth_schedule="carry", stage_side_stream=side) == want, side


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", _devices())
def test_sampling_is_deterministic_and_draws_from_each_depth(device, tiny_dense, schedule):
    """temperature > 0: two engines with one seed sample the same tokens (one draw per pass that ends tokens; with
    the side stream, on it), each token's log-probability that of the oracle at its request's depth."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=5)
    params = [dict(p, temperature=0.9) for p in _params()]
    runs = [_engine(tiny_dense, device=device, max_loops=3, seed=7, **SCHEDULES[schedule]).generate(
        input_ids=prompts, sampling_params=params) for _ in range(2)]
    assert [o["output_ids"] for o in runs[0]] == [o["output_ids"] for o in runs[1]]
    _check_oracle(_engine(tiny_dense, device=device, max_loops=3), prompts, runs[0], DEPTHS, greedy=False)


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", _devices())
def test_prefix_cache_hits_beside_stage_steps(device, tiny_dense, schedule):
    """Prompts behind a cached prefix (per depth) decode in stage steps with the oracle's tokens."""
    base = random_prompts(1, 12, 12, seed=2)[0]
    engine = _engine(tiny_dense, device=device, max_loops=3, **SCHEDULES[schedule])
    engine.generate(input_ids=[base] * 3, sampling_params=[{"max_new_tokens": 2, "temperature": 0.0, "num_loops": d}
                                                         for d in (1, 2, 3)])
    prompts = [base + [7, 8, 9 + i] for i in range(len(DEPTHS))]
    outs = engine.generate(input_ids=prompts, sampling_params=_params())
    assert all(o["meta_info"]["cached_tokens"] > 0 for o in outs)
    assert engine.runner.stage.steps > 0
    _check_oracle(engine, prompts, outs, DEPTHS)
    _no_leak(engine)


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("device", _devices())
def test_retraction_in_the_middle_of_a_token(device, tiny_dense, schedule, monkeypatch):
    """A KV pool too small for every request: stage steps retract requests (some in the middle of a token, whose
    rows go back: a boundary after every pass keeps the most tokens in progress), which are prefilled again later and
    still get the oracle's tokens."""
    from simpleloop.managers.scheduler import Scheduler

    dropped, retract = [], Scheduler._retract  # (the pass counters of the requests retracted)
    monkeypatch.setattr(Scheduler, "_retract", lambda self, r: (dropped.append(r.stage_phase), retract(self, r)))
    prompts = random_prompts(len(DEPTHS), 6, 12, seed=4)
    engine = _engine(tiny_dense, device=device, max_loops=3, max_total_tokens=72, chunked_prefill_size=16,
                     schedule_conservativeness=0.0, stage_boundaries=None, **SCHEDULES[schedule])
    lengths = (12, 14, 12, 16, 13, 12)
    outs = engine.generate(input_ids=prompts, sampling_params=_params(lengths))
    assert engine.scheduler.num_retractions > 0
    if schedule == "carry":  # (with the side stream the requests retracted here were all at token boundaries)
        assert any(dropped)
    assert [len(o["output_ids"]) for o in outs] == list(lengths)
    _no_leak(engine)
    _check_oracle(_engine(tiny_dense, device=device, max_loops=3), prompts, outs, DEPTHS)  # (an oracle with room)


@pytest.mark.parametrize("short", [False, True])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_riding_prompt_whose_decoding_requests_end_gets_room_for_its_rest(tiny_varloop, schedule, short):
    """test_inkling.py's ride of a prompt whose decoding requests all end mid-ride (the rest of it gets room before its
    prefill forward, or goes on in chunks) with carry: every request gets all its tokens, every row comes back."""
    from test_inkling import ride_whose_decoding_requests_end

    reqs, engine = ride_whose_decoding_requests_end(tiny_varloop, short, **SCHEDULES[schedule])
    assert [len(q.output_ids) for q in reqs] == [8, 8, 8, 4]
    _no_leak(engine)


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_prompts_ride_beside_sync_steps_only(tiny_dense, schedule):
    """Prompts arriving while requests decode (mixed steps on): one rides in a decode step only beside requests of
    its depth at a token boundary (a sync step), else it takes a prefill slot between stage steps. Every request gets
    the oracle's tokens at its depth."""
    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES[schedule], prefill_mixed_step=True,
                     disable_radix_cache=True)
    sch, r = engine.scheduler, engine.runner
    prompts = random_prompts(2, 4, 9, seed=5) + random_prompts(4, 7, 20, seed=6)
    depths = [2, 2, 2, 1, 3, 2]
    reqs = [_req(i, p, d, r, max_new_tokens=12) for i, (p, d) in enumerate(zip(prompts, depths))]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    for q in reqs[2:]:
        sch.step()
        sch.add_request(q)
        while sch.waiting or sch._inflight_prefill is not None or sch._ride is not None:
            sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    assert sch.num_mixed_steps > 0 and r.stage.steps > 0
    outs = [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]
    _check_oracle(engine, prompts, outs, depths)


def _req(i, prompt, depth, runner, **sp):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sp = {"temperature": 0.0, "return_logprob": True, **sp}
    return Req(rid=str(i), origin_input_ids=list(prompt), sampling_params=SamplingParams.from_dict(sp), num_loops=depth,
               kv_policy=runner.runtime.kv_policy)


def _greedy(oracle, prompt, depth, n):
    """The oracle's greedy continuation of ``prompt`` at ``depth``: ``n`` tokens."""
    toks = list(prompt)
    for _ in range(n):
        toks.append(int(full_logits(oracle, toks, depth)[-1].argmax()))
    return toks[len(prompt):]


def _check_oracle_reqs(oracle, reqs) -> None:
    """Every token of ``reqs`` against an uncached full prefill at its depth (``_oracle_error``)."""
    for q in reqs:
        _oracle_error(oracle, q.origin_input_ids, q.output_ids,
                      q.output_logprobs if q.sampling_params.return_logprob else None, q.num_loops,
                      q.sampling_params.temperature == 0.0, where=q.rid)


# ------------------------------------------------- requests stopped, retracted or riding in the middle of a token
def _reqs(engine, prompts, depths, params):
    return [_req(i, p, d, engine.runner, **sp) for i, (p, d, sp) in enumerate(zip(prompts, depths, params))]


def _drain(sch, reqs):
    while sch.has_work():
        sch.step()
    sch.flush()
    return [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]


@pytest.mark.parametrize("device,events", [("cpu", False), ("cpu", True),
                                          *((("cuda", True),) if torch.cuda.is_available() else ())])
def test_a_prompt_arriving_during_a_stage_step_waits_for_one_segment(tiny_dense, monkeypatch, device, events):
    """Beside the side stream a step runs the rest of the cycle; a prompt that arrives while one is launched ends it at
    the next token boundary inside it (``Scheduler._cut_stage``, ``StagePlan.cut``), and the slot that takes the prompt
    follows it. The tokens stay the oracle's and every KV row comes back (those of the tokens a step ended early did not
    start too). ``events``: launched steps report their end (CUDA events; on the CPU stand-ins that report it at once), so
    with an ``arrival_hook`` (late commit) the launch resolves the step in flight at its first boundary, handing over the
    requests that arrive until it ends. An offline call ends no step early."""
    engine = _engine(tiny_dense, device=device, max_loops=3, **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    if device == "cpu" and events:
        class Ended:
            def query(self):
                return True

            def synchronize(self):
                pass

        to_host = sch._to_host
        monkeypatch.setattr(sch, "_to_host", lambda ids, lps: (*to_host(ids, lps)[:2], Ended()))
    depths = [3, 1, 2, 3, 1, 2, 3, 1]
    prompts = random_prompts(len(depths), 4, 15, seed=21)
    reqs = [_req(i, p, d, r, max_new_tokens=9 + i % 3) for i, (p, d) in enumerate(zip(prompts, depths))]
    late, asked, seq, awaited = reqs[3:], [], [], []
    slot_waits, wait_for, stage_step, prefill_batch = sch._slot_waits, sch._await, r.stage.step, sch._prefill_batch

    def arrive_and_ask():  # (a prompt arrives during every second launch that reaches a boundary)
        asked.append(1)
        if late and sch.running and len(asked) % 2 == 0:
            sch.add_request(late.pop(0))
        return slot_waits()

    def step(plan, *a, **kw):
        out = stage_step(plan, *a, **kw)
        seq.append("cut" if out[2] is not plan else "stage")
        return out

    def batch(*a, **kw):
        seq.append("prefill")
        return prefill_batch(*a, **kw)

    monkeypatch.setattr(sch, "_slot_waits", arrive_and_ask)
    monkeypatch.setattr(sch, "_await", lambda step: awaited.append(1) or wait_for(step))
    monkeypatch.setattr(r.stage, "step", step)
    monkeypatch.setattr(sch, "_prefill_batch", batch)
    for q in reqs[:3]:
        sch.add_request(q)
    sch.arrival_hook = lambda: 0
    while sch.has_work() or late:
        if not sch.has_work():
            sch.add_request(late.pop(0))
        sch.step()
    sch.flush()
    sch.arrival_hook = None
    assert sch.num_stage_cuts == seq.count("cut") >= 2, seq
    assert all(b == "prefill" for a, b in zip(seq, seq[1:]) if a == "cut"), seq  # (the slot right behind the cut)
    # (the step owed behind a slot goes on to the cycle's end: ``_chain_decode`` asks no boundary; a load that would cut
    # one: test_the_steps_between_a_refill_slots_pieces_go_on_to_the_cycles_end)
    assert ("prefill", "cut") not in set(zip(seq, seq[1:])), seq
    assert bool(awaited) == events
    outs = [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]
    assert [len(o["output_ids"]) for o in outs] == [9 + i % 3 for i in range(len(reqs))]
    _check_oracle(engine, prompts, outs, depths)
    _no_leak(engine)
    cuts = sch.num_stage_cuts
    _check_oracle(engine, prompts, engine.generate(input_ids=prompts, sampling_params=[
        dict(max_new_tokens=6, temperature=0.0, return_logprob=True, num_loops=d) for d in depths]), depths)
    assert sch.num_stage_cuts == cuts  # (a backlog: no slot, prefill first)
    _no_leak(engine)


def test_a_request_the_last_admission_refused_ends_no_stage_step(tiny_dense, monkeypatch):
    """``Scheduler._cut_stage``: a waiting request ends a stage step early only where the next step takes it into a slot
    (``_slot_waits``): not the one the last admission refused (no room in the KV pool: it would end every step until there
    is), not a backlog's (prefill first, its refills held by the gate), not while a decode step is owed; and only once the
    decoding requests have run their deepest depth's passes since the last prefill forward."""
    from types import SimpleNamespace

    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES["carry_side"])
    sch = engine.scheduler
    q = _req(0, [5, 6, 7, 8], 2, engine.runner)
    sch.add_request(q)
    monkeypatch.setattr(sch, "_interleave_budget", lambda: 0)
    monkeypatch.setattr(sch, "_free_slots", lambda: 3)
    assert sch._slot_waits()
    step = SimpleNamespace(reqs=[SimpleNamespace(num_loops=d) for d in (3, 1, 2)])
    sch._stage_passes = 1
    assert not sch._cut_stage(step, 0) and sch._cut_stage(step, 1)
    sch._stage_passes = 2
    assert sch._cut_stage(step, 0)
    sch._refused = q.order
    assert not sch._slot_waits()
    sch._refused = 0
    monkeypatch.setattr(sch, "_decode_due", lambda: True)
    assert not sch._slot_waits()
    monkeypatch.setattr(sch, "_decode_due", lambda: False)
    monkeypatch.setattr(sch, "_interleave_budget", lambda: None)
    assert not sch._slot_waits()
    sch.waiting.clear()


def test_a_prompt_for_the_side_stream_ends_a_stage_step_too(tiny_dense, monkeypatch):
    """``Scheduler._slot_waits`` with the side stream that the next step feeds (``_feed_side``): a waiting prompt ends the
    stage step at its next boundary as one for a slot does, whether the side stream takes it or (a cache hit, a long
    prompt) a slot does; the step queued ahead of a side prefill would otherwise run beside all of it (TML, B200, carry:
    first tokens 10-45% later than with slots). Not with ``SIDE_PREFILLS_AHEAD`` prefills in flight (the prompt waits for
    them anyway), with no running slot free, nor where the next step drains no queue (``_interleave_budget`` None). Past
    ``prefill_side_max_running`` the slots' rule holds (the refill gate for a deeper queue)."""
    from simpleloop.managers.scheduler import SIDE_PREFILLS_AHEAD

    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES["carry_side"])
    sch = engine.scheduler
    q = _req(0, [5, 6, 7, 8], 2, engine.runner)
    sch.add_request(q)
    monkeypatch.setattr(sch, "_side", object())  # (the side stream: on CUDA only)
    monkeypatch.setattr(sch, "_free_slots", lambda: 3)
    monkeypatch.setattr(sch, "_interleave_budget", lambda: 512)  # (a deeper queue: the gate holds a slot's refill ...)
    monkeypatch.setattr(sch._gate, "goes_on", lambda *a: False)
    assert sch._slot_waits()  # (... not the side stream's)
    monkeypatch.setattr(sch, "_side_prefills", [object()] * SIDE_PREFILLS_AHEAD)
    assert not sch._slot_waits()
    monkeypatch.setattr(sch, "_side_prefills", [object()] * (SIDE_PREFILLS_AHEAD - 1))
    assert sch._slot_waits()
    monkeypatch.setattr(sch, "_free_slots", lambda: 0)
    assert not sch._slot_waits()
    monkeypatch.setattr(sch, "_free_slots", lambda: 3)
    monkeypatch.setattr(sch, "_interleave_budget", lambda: None)
    assert not sch._slot_waits()
    monkeypatch.setattr(sch, "_interleave_budget", lambda: 512)
    monkeypatch.setattr(sch, "running", [object()] * (sch.args.prefill_side_max_running + 1))
    assert not sch._slot_waits()  # (the slots' rule: the gate holds it)
    sch._refused = q.order
    monkeypatch.setattr(sch, "running", [])
    assert not sch._slot_waits()
    sch._refused = 0
    sch.waiting.clear()


class _Passes:
    """Follows a carry scheduler's forwards from outside, by wrapping what launches them (its prefill batches, sync decode
    steps and stage steps): the decoding requests' loop passes since the last prefill forward, checked against the
    scheduler's own count (``_stage_passes``) at every forward; and for each stage step whether it could end early (a
    boundary inside it by which they have had a cycle's passes: ``_cut_stage``), whether it did, what waited, and whether
    the arrival hook handed a request over during its launch (``arrive``: called with the scheduler there)."""

    def __init__(self, sch, monkeypatch, arrive=None):
        # (from the count where it starts: what follows is checked)
        self.sch, self.passes, self.log, self.inside, self.arrived = sch, sch._stage_passes, [], None, 0
        prefill_batch, launch_split, launch_decode = sch._prefill_batch, sch._launch_split, sch._launch_decode
        launch_stage, stage_step = sch._launch_stage, getattr(sch.runner.stage, "step", None)  # (no stage: sync)

        def prefill(launch):
            def run(*a, **kw):
                self.check()
                self.passes = 0
                self.log.append(("prefill", [q.rid for q in a[0]]))
                return launch(*a, **kw)
            return run

        def decode(reqs, *a, **kw):
            self.check()
            out = launch_decode(reqs, *a, **kw)
            if reqs:
                self.passes += max(q.num_loops for q in reqs) if sch.stage is not None else 0  # (counted beside stages)
                self.log.append(("sync",))
            return out

        def stage(reqs, *a, **kw):
            self.inside = reqs
            try:
                return launch_stage(reqs, *a, **kw)
            finally:
                self.inside = None

        def step(plan, *a, **kw):
            self.check()
            depth, before, arrived = max(q.num_loops for q in self.inside), len(self.sch.waiting), self.arrived
            out = stage_step(plan, *a, **kw)
            ran = out[2]
            if ran is not plan:  # (ended at its last pass's boundary: by then a cycle's passes since the last prefill)
                assert self.passes + ran.n_passes >= depth, (self.passes, ran.n_passes, depth)
            self.log.append(("stage", any(self.passes + e + 1 >= depth for e in plan.cuts), ran is not plan, before,
                             self.arrived > arrived, self.sch._inflight_prefill is not None))
            self.passes += ran.n_passes
            return out

        monkeypatch.setattr(sch, "_prefill_batch", prefill(prefill_batch))
        monkeypatch.setattr(sch, "_launch_split", prefill(launch_split))
        monkeypatch.setattr(sch, "_launch_decode", decode)
        monkeypatch.setattr(sch, "_launch_stage", stage)
        if stage_step is not None:
            monkeypatch.setattr(sch.runner.stage, "step", step)
        if arrive is not None:
            def hook():
                n = arrive(self) if self.inside is not None else 0
                self.arrived += n
                return n
            sch.arrival_hook = hook

    def check(self):
        assert self.sch._stage_passes == self.passes, (self.sch._stage_passes, self.passes, self.log[-6:])

    def stages(self, **want):
        keys = ("could", "cut", "waiting", "arrived", "pieces")
        return [dict(zip(keys, e[1:])) for e in self.log if e[0] == "stage"
                and all(dict(zip(keys, e[1:]))[k] == v for k, v in want.items())]


def test_the_passes_since_the_last_prefill_follow_the_forwards_and_arrivals_end_steps(tiny_dense, monkeypatch):
    """A load whose prompts arrive through the arrival hook while stage steps are launched (beside the side stream: steps
    of the rest of the cycle), and some sync steps (a batch of one depth): the scheduler's count of the decoding
    requests' passes since the last prefill forward is the forwards' own at every forward (a prefill starts it anew; a
    sync step adds the batch's deepest depth, a stage step the passes it ran, an early end's too); a step ends early only
    by a boundary where that count has reached a cycle, and does for a prompt that the arrival hook handed over during
    its launch (``_slot_waits``); the slot that takes it follows. Tokens are the oracle's and every row comes back."""
    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    depths = [2, 2, 3, 1, 2, 3, 1, 3, 2, 1]
    prompts = random_prompts(len(depths), 4, 15, seed=23)
    reqs = [_req(i, p, d, r, max_new_tokens=12 + i % 4) for i, (p, d) in enumerate(zip(prompts, depths))]
    late, calls = reqs[2:], [0]

    def arrive(passes):  # (a prompt arrives during every third launch that asks)
        calls[0] += 1
        if late and sch.running and calls[0] % 3 == 0:
            sch.add_request(late.pop(0))
            return 1
        return 0

    passes = _Passes(sch, monkeypatch, arrive)
    for q in reqs[:2]:  # (depth 2 alone: sync steps first, then two other depths: stage steps)
        sch.add_request(q)
    while len(reqs[0].output_ids) < 3:
        sch.step()
    for q in [late.pop(0), late.pop(0)]:
        sch.add_request(q)
    while sch.has_work() or late:
        if not sch.has_work():
            sch.add_request(late.pop(0))
        sch.step()
    sch.flush()
    passes.check()
    sch.arrival_hook = None
    kinds = [e[0] for e in passes.log]
    cut = passes.stages(cut=True)
    assert kinds.count("sync") >= 3 and len(cut) >= 2, passes.log
    assert any(e["arrived"] for e in cut), passes.log  # (handed over by ``_slot_waits`` during the launch it ended)
    assert passes.stages(could=True, cut=False, waiting=0), passes.log  # (could have ended, nothing waited)
    after = [b for a, b in zip(passes.log, passes.log[1:]) if a[0] == "stage" and a[2]]
    assert after and all(b[0] == "prefill" for b in after), passes.log
    outs = [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]
    assert [len(o["output_ids"]) for o in outs] == [12 + i % 4 for i in range(len(reqs))]
    _check_oracle(engine, prompts, outs, depths)
    _no_leak(engine)


def test_the_steps_between_a_refill_slots_pieces_go_on_to_the_cycles_end(tiny_dense, monkeypatch):
    """A refill beside stage steps runs its eager forward a loop at a time, the decoding requests' step between its pieces
    (``_advance_pieces``). Those steps, and the one owed behind the last piece, never end early (``_chain_decode``), also
    with a prompt waiting that a slot would take: the next scheduler steps launch the refill's pieces, not its slot, which
    comes after them; it was cut for nothing. The prompt gets its tokens, every row comes back."""
    engine = _engine(tiny_dense, max_loops=3, **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    prompts = random_prompts(8, 6, 14, seed=5)
    dec = [_req(i, p, d, r, max_new_tokens=80, ignore_eos=True) for i, (p, d) in enumerate(zip(prompts[:3], [1, 3, 2]))]
    for q in dec:
        sch.add_request(q)
    while not all(len(q.output_ids) >= 6 for q in dec):
        sch.step()
    passes, fresh = _Passes(sch, monkeypatch), []
    launch_pieces = sch._launch_pieces

    def pieces(*a, **kw):
        out = launch_pieces(*a, **kw)
        if not fresh:  # a prompt arrives (not a backlog's) right after the refill's first piece is launched
            q = _req(99, prompts[7], 2, r, max_new_tokens=4)
            fresh.append(q)
            sch.add_request(q)
            q.backlog = False
        return out

    monkeypatch.setattr(sch, "_launch_pieces", pieces)
    refill = [_req(10 + i, p, d, r, max_new_tokens=6) for i, (p, d) in enumerate(zip(prompts[3:7], [3, 1, 3, 2]))]
    for q in refill:
        sch.add_request(q)
        q.backlog = True  # (a backlog: prefill first, a refill slot beside stage steps)
    for _ in range(60):
        if not sch.has_work() or fresh and fresh[0].output_ids:
            break
        sch.step()
    assert fresh and fresh[0].output_ids
    assert passes.stages(pieces=True, could=True, waiting=1), passes.log  # (a step between pieces could have been cut)
    assert not passes.stages(pieces=True, cut=True), passes.log
    sch.abort([*dec, *refill, *fresh])
    sch.flush()
    _no_leak(engine)


@pytest.mark.parametrize("schedule", ["sync", "carry", "carry_side"])
def test_an_offline_call_with_requests_of_one_token_keeps_its_first_fill_back_to_back(tiny_dense, monkeypatch, schedule):
    """One offline call of 24 requests of one token (prompts of 300 tokens: scoring) and 24 generating ones: its first fill
    runs its prefill forwards back to back, with no decode or stage step before the last of them. A decode step was due
    once the requests of one token had cost a drain slot's worth of prompt tokens (``_decode_due``), in the middle of the
    fill, which then went on as refills: under carry slots in pieces with stage steps between them (TML, B200, 128 + 128
    requests: +4.1% of the call's time). The requests of a first fill's own batch count against the running bound."""
    engine = _engine(tiny_dense, max_loops=3, max_total_tokens=20000, chunked_prefill_size=1024, max_running_requests=64,
                     disable_radix_cache=True, max_context_len=2048, **SCHEDULES.get(schedule, {}))
    passes = _Passes(engine.scheduler, monkeypatch)
    prompts = [p if i % 2 == 0 else p[:20 + i] for i, p in enumerate(random_prompts(48, 300, 300, seed=17))]
    params = [dict(max_new_tokens=1 if i % 2 == 0 else 12, ignore_eos=True, temperature=0.0, num_loops=1 + i % 3)
              for i in range(48)]
    outs = engine.generate(input_ids=prompts, sampling_params=params)
    kinds = [e[0] for e in passes.log]
    last = max(i for i, k in enumerate(kinds) if k == "prefill")
    assert "sync" not in kinds[:last] and "stage" not in kinds[:last] and last >= 4, kinds
    assert [len(o["output_ids"]) for o in outs] == [p["max_new_tokens"] for p in params]


def test_a_loop_split_slot_starts_the_passes_since_the_last_prefill_anew(tiny_dense, monkeypatch):
    """A loop-split slot (on the CPU test_engine.py's fake split graphs) is a prefill forward as well: the decoding
    requests' passes since the last prefill start anew at its first half (``_prefill_launched``), as the scheduler's own
    count shows at every forward after it; tokens are the oracle's."""
    from test_engine import _SplitGraphs

    engine = _engine(tiny_dense, max_loops=3, prefill_mixed_step=False, **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    r.graph_runner = _SplitGraphs(r)
    depths = [2, 3, 3]
    prompts = random_prompts(3, 5, 9, seed=21)
    reqs = [_req(i, p, d, r, max_new_tokens=n) for i, (p, d, n) in enumerate(zip(prompts, depths, [30, 30, 6]))]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    while not (reqs[0].output_ids and reqs[1].output_ids):
        sch.step()
    passes = _Passes(sch, monkeypatch)
    sch.add_request(reqs[2])  # (a prompt alone while requests decode: a split slot)
    while sch.has_work():
        sch.step()
    sch.flush()
    passes.check()
    assert sch.num_split_prefills == 1 and ("prefill", ["2"]) in passes.log and passes.stages(), passes.log
    outs = [{"output_ids": q.output_ids, "meta_info": {"output_token_logprobs": q.output_logprobs}} for q in reqs]
    _check_oracle(engine, prompts, outs, depths)
    _no_leak(engine)


@pytest.mark.parametrize("schedule", [None, "carry"])
def test_a_request_that_may_stop_early_gives_its_rows_back_at_its_budget_s_end_only_under_sync(tiny_dense, schedule):
    """Admission lays out a request that may stop early as giving its rows back the step after the last token it may
    make in sync steps (it ends there at the latest), as one that cannot stop early does; in carry's stage steps (a batch
    of several depths) as holding them (``Scheduler._growth``: more running requests made offline loads with a heavy
    tail of requests that do not stop slower there, TML on B200). A carry batch of one depth runs sync steps, laid out
    as such (``test_uniform_depth_carry_is_sync``)."""
    import math

    engine = _engine(tiny_dense, max_loops=3, **(SCHEDULES[schedule] if schedule else {}))
    sch, r = engine.scheduler, engine.runner
    p = random_prompts(1, 8, 8, seed=4)[0]
    may, certain = _req(0, p, 3, r, max_new_tokens=20), _req(1, p, 3, r, max_new_tokens=20, ignore_eos=True)
    timing = sch._timing([may, _req(2, p, 1, r, max_new_tokens=20)])
    assert (timing is None) == (schedule is None)
    assert math.isfinite(sch._growth(certain, sch._expected(certain), timing)[2])
    assert math.isfinite(sch._growth(may, sch._expected(may), timing)[2]) == (schedule is None)
    assert sch._timing([may, certain]) is None and math.isfinite(sch._growth(may, sch._expected(may), None)[2])


def test_a_request_the_kv_pool_has_no_room_for_ends_no_stage_step(tiny_dense, monkeypatch):
    """A prompt that arrives while stage steps decode and finds no room in a small KV pool is refused by the admission
    (``_get_prefill_batch`` records it): it ends no stage step early until it is admitted, else it would end every step
    for the many steps the decoding requests take to free the room. Then it is admitted and answered."""
    engine = _engine(tiny_dense, max_loops=3, max_total_tokens=400, **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    prompts = random_prompts(4, 8, 12, seed=9)
    dec = [_req(i, p, d, r, max_new_tokens=n, ignore_eos=True) for i, (p, d, n) in
           enumerate(zip(prompts, [1, 3, 2], [30, 90, 90]))]
    for q in dec:
        sch.add_request(q)
    while not all(len(q.output_ids) >= 4 for q in dec):
        sch.step()
    passes = _Passes(sch, monkeypatch)
    big = _req(9, random_prompts(1, 230, 230, seed=10)[0], 2, r, max_new_tokens=3)
    sch.add_request(big)
    big.backlog = False
    refused = []
    while not big.output_ids:
        n = len(passes.stages())
        sch.step()
        if any(q is big for q in sch.waiting):  # (its admission in this step refused it)
            refused += passes.stages()[n:]
    assert refused and any(e["could"] for e in refused), passes.log  # (the steps it waited for could have ended early)
    assert not any(e["cut"] for e in refused), passes.log
    sch.abort([*dec, big])
    sch.flush()
    _no_leak(engine)


def test_every_admission_that_takes_no_request_records_the_one_it_did_not_take(tiny_dense, monkeypatch):
    """Whichever path admits (a step's admission; the next prompt of a slot that drains a queue, ``_advance_prefill``; a
    backlog's forward launched early; the side stream's), an admission that takes no request records the request it did not
    take (``_get_prefill_batch``: ``_refused``), so that no stage step ends early for it (``_slot_waits``) until one takes it.
    Recorded by a step's admission only, the record was stale after the slot's next prompt found no room: a step owed then
    could end early for it. Here a small prompt and one the KV pool has no room for arrive together beside stage steps: the
    slot's next admission refuses the large one, then every step's until the decoding requests have freed the room."""
    engine = _engine(tiny_dense, max_loops=3, max_total_tokens=400, prefill_interleave_waiting=1, prefill_refill_min=1,
                     **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    prompts = random_prompts(3, 8, 12, seed=9)
    dec = [_req(i, p, d, r, max_new_tokens=n, ignore_eos=True) for i, (p, d, n) in enumerate(zip(prompts, [1, 3, 2], [30, 90, 90]))]
    for q in dec:
        sch.add_request(q)
    while not all(len(q.output_ids) >= 4 for q in dec):
        sch.step()
    refusals, admit = [], sch._get_prefill_batch

    def admission(*a, **kw):
        out = admit(*a, **kw)
        if not out:
            assert sch._refused == (sch.waiting[0].order if sch.waiting else 0)
            if sch.waiting:
                refusals.append(sys._getframe(1).f_code.co_name)
        return out

    monkeypatch.setattr(sch, "_get_prefill_batch", admission)
    passes = _Passes(sch, monkeypatch)
    small = _req(8, random_prompts(1, 8, 8, seed=11)[0], 2, r, max_new_tokens=3)
    big = _req(9, random_prompts(1, 230, 230, seed=10)[0], 2, r, max_new_tokens=3)
    for q in (small, big):
        sch.add_request(q)
        q.backlog = False
    waited = []
    while not big.output_ids:
        n, refused = len(passes.stages()), bool(refusals)
        sch.step()
        if refused and any(q is big for q in sch.waiting):
            waited += passes.stages()[n:]
    assert refusals[0] == "_advance_prefill" and "step" in refusals[1:], refusals
    assert any(e["could"] for e in waited) and not any(e["cut"] for e in waited), passes.log
    sch.abort([*dec, small, big])
    sch.flush()
    _no_leak(engine)


@pytest.mark.parametrize("schedule", ["sync", "carry", "carry_side"])
def test_the_admission_bounds_hold_the_layout_of_mixed_depths(tiny_varloop, schedule, monkeypatch):
    """Where the bound of the steps ahead holds an admission, the steps are not laid out (``_FutureRows.upper``,
    ``Scheduler._bound``): at every admission of loads of mixed depths (each its own time per token under stage steps), with
    the tiny varloop model's state families and without the prefix cache, it is at least their peak (``exact``)."""
    seen = admission_bounds(monkeypatch)
    engine = _engine(tiny_varloop, max_loops=3, disable_radix_cache=True, max_total_tokens=900, **SCHEDULES.get(schedule, {}))
    rng = random.Random(0)
    prompts = random_prompts(30, 4, 50, seed=0)
    sp = [{"max_new_tokens": rng.randint(4, 50), "temperature": 0.0, "num_loops": rng.randint(1, 3),
           **({"ignore_eos": True} if rng.random() < 0.5 else {})} for _ in prompts]
    engine.generate(input_ids=prompts, sampling_params=sp)
    _no_leak(engine)
    assert seen["weighed"] and seen["kept"], seen


def test_a_deeper_queue_the_refill_gate_holds_ends_no_stage_step(tiny_dense, monkeypatch):
    """Prompts that wait as a deeper queue (more than ``prefill_interleave_waiting``) beside stage steps, the running bound
    full when they came, are drained in a slot once the refill gate lets them in (``prefill_refill_min`` free slots, or
    after slots stood empty for a while): while it holds them, with slots free, they end no stage step early
    (``_slot_waits`` asks the gate); then they are admitted."""
    engine = _engine(tiny_dense, max_loops=3, max_running_requests=6, prefill_refill_min=4, prefill_interleave_waiting=1,
                     **SCHEDULES["carry_side"])
    sch, r = engine.scheduler, engine.runner
    prompts = random_prompts(9, 6, 12, seed=13)
    dec = [_req(i, p, d, r, max_new_tokens=n, ignore_eos=True) for i, (p, d, n) in
           enumerate(zip(prompts[:6], [1, 1, 3, 2, 3, 2], [6, 6, 60, 60, 60, 60]))]
    for q in dec:
        sch.add_request(q)
    while not all(q.output_ids for q in dec):
        sch.step()
    passes = _Passes(sch, monkeypatch)
    queue = [_req(10 + i, p, d, r, max_new_tokens=3) for i, (p, d) in enumerate(zip(prompts[6:], [2, 1, 3]))]
    for q in queue:  # (no slot is free: the gate opens for none of them)
        sch.add_request(q)
        q.backlog = False
    held = []
    while not any(q.output_ids for q in queue):
        n = len(passes.stages())
        free = sch._free_slots()
        gate_holds = free > 0 and not sch._gate.goes_on(free, len(sch.waiting), sch.refill_min)
        sch.step()
        if gate_holds and not any(e[0] == "prefill" for e in passes.log):
            held += passes.stages()[n:]
    assert held and any(e["could"] and e["waiting"] == 3 for e in held), passes.log
    assert not any(e["cut"] for e in held), passes.log
    while not all(q.finished for q in queue):
        sch.step()
    sch.abort(dec)
    sch.flush()
    _no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("side", [False, True])
def test_the_deepest_request_ending_mid_token_for_others_restarts_the_cycle(tiny_dense, side, overlap):
    """The deepest request (depth 5) ends while the others are in the middle of tokens (a boundary after every pass):
    the next step starts the cycle of the new deepest depth afresh, the others going on from their passes; their
    tokens are the oracle's (depths 1-3) and every row comes back."""
    depths, lengths = [5, 3, 2, 3, 1], [3, 14, 12, 11, 10]
    prompts = random_prompts(len(depths), 4, 12, seed=31)
    engine = _engine(tiny_dense, max_loops=5, depth_schedule="carry", stage_side_stream=side, stage_boundaries=None,
                     disable_overlap_schedule=not overlap)
    sch = engine.scheduler
    reqs = _reqs(engine, prompts, depths, [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True}
                                           for n in lengths])
    resets, stage_forward = [], sch._stage_forward

    def launched(batch, *args):
        before, phases = list(sch._cycle.cycle), [r.stage_phase for r in batch]
        out = stage_forward(batch, *args)
        if before and sch._cycle.cycle != before:
            resets.append((before, list(sch._cycle.cycle), phases))
        return out

    sch._stage_forward = launched
    for q in reqs:
        sch.add_request(q)
    outs = _drain(sch, reqs)
    assert any(old == cycle_segments(5, None) and any(phases) for old, _, phases in resets), resets
    assert [len(o["output_ids"]) for o in outs] == lengths
    _no_leak(engine)
    _check_oracle(engine, prompts[1:], outs[1:], depths[1:])


def test_a_retraction_that_leaves_one_depth_at_a_boundary_runs_a_sync_step(tiny_varloop):
    """The serial path, KV short for a stage step of requests of depths 5, 3, 3 (the depth-3 ones at a token
    boundary): the deepest is retracted (the most tokens left), and the two left are a sync step's, which runs (the
    re-plan of one token each was a stage step in which no row ran a pass: an empty step). Their tokens
    are those of the run without the retraction; every row comes back."""
    prompts = random_prompts(3, 5, 9, seed=3)
    params = [{"max_new_tokens": 40, "temperature": 0.0, "ignore_eos": True},
              {"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True},
              {"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True}]

    def run(short):
        engine = _engine(tiny_varloop, max_loops=5, depth_schedule="carry", stage_side_stream=False,
                         disable_overlap_schedule=True)
        sch = engine.scheduler
        a, b, c = reqs = _reqs(engine, prompts, [5, 3, 3], params)
        for q in reqs:
            sch.add_request(q)
        for _ in range(60):
            sch.step()
            if all(q in sch.running and q.output_ids for q in reqs) and not b.stage_phase and not c.stage_phase:
                break
        else:
            raise AssertionError("no moment with b and c at a boundary")
        plans, launch = [], sch._launch_stage
        sch._launch_stage = lambda reqs_, *args: (plans.append(args[-1]), launch(reqs_, *args))[1]
        if short:  # (the stage plan's room and the first check of one token each fail: a is retracted)
            ensure, calls = sch._ensure, [0]

            def once_short(needs):
                calls[0] += 1
                return calls[0] > 2 and ensure(needs)

            sch._ensure = once_short
            sch.step()
            sch._ensure = ensure
            assert sch.num_retractions == 1 and a in sch.waiting and not plans, plans
        _drain(sch, reqs)
        _no_leak(engine)
        assert all(any(x >= 0 for row in p.run for x in row) for p in plans)  # (no empty stage step)
        return [q.output_ids for q in reqs]

    assert run(True)[1:] == run(False)[1:]


@pytest.mark.parametrize("how", ["abort", "retract"])
@pytest.mark.parametrize("side", [False, True])
def test_a_request_stopped_in_the_middle_of_a_token_gives_its_rows_back(tiny_dense, side, how):
    """A request aborted or retracted in the middle of a token (``Req.stage_phase``; with the side stream the plans
    run eagerly here, with its lag, and a depth-5 request makes the steps long enough to leave tokens in progress)
    gives back the KV row of that token as well as its committed ones: every row of every family comes back. The
    others, and a retracted request prefilled again, get the oracle's tokens (checked at depths 1-3: on the tiny
    random checkpoint the untrained depths amplify fp32 noise into routing ties)."""
    depths, lengths = [5, 3, 2, 1, 3], [14, 12, 10, 9, 13]
    prompts = random_prompts(len(depths), 4, 12, seed=21)
    engine = _engine(tiny_dense, max_loops=5, depth_schedule="carry", stage_side_stream=side, stage_boundaries=None)
    sch = engine.scheduler
    params = [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True} for n in lengths]
    reqs = _reqs(engine, prompts, depths, params)
    for q in reqs:
        sch.add_request(q)
    victim = None
    for _ in range(40):
        sch.step()
        sch.flush()  # (every launched step committed: a request's phase is where its last step left it)
        victim = next((q for q in sch.running if q.stage_phase and q.output_ids), None)
        if victim is not None:
            break
    assert victim is not None, "no request was left in the middle of a token"
    if how == "abort":
        sch.abort([victim])
        assert victim.finished_reason == "abort"
    else:  # (as ``_retract_until_fits`` does for a victim)
        sch.running.remove(victim)
        sch._retract(victim)
    assert victim.stage_phase == 0
    outs = _drain(sch, reqs)
    _no_leak(engine)
    keep = [i for i, q in enumerate(reqs) if (how == "retract" or q is not victim) and depths[i] <= 3]
    if how == "retract":
        assert [len(o["output_ids"]) for o in outs] == lengths
    _check_oracle(engine, [prompts[i] for i in keep], [outs[i] for i in keep], [depths[i] for i in keep])


def _carry_seed(run, seeds=range(20)):
    """A seed whose reference run (no stop token) gives the stopped request a second token unlike its first, so that
    a stop token on the second ends it in its first decode step."""
    for seed in seeds:
        ref = run(seed, None)
        if ref[1] != ref[0]:
            return seed, ref
    raise AssertionError("no seed")


@pytest.mark.parametrize("shape", [(5, 3, None), (3, 1, 2)])
@pytest.mark.parametrize("radix", [False, True])
def test_a_request_riding_a_stage_step_gives_its_rows_back(tiny_varloop, radix, shape):
    """A loop-split slot's decode step is read back before the step behind it is launched (riding,
    ``Scheduler._advance_split``): a request that a stop token ends there stays running and rides in the next decode
    step, a stage step that takes KV rows for it after its tokens were settled. Those rows come back when that step
    is resolved: nothing leaks, and the request's tokens are those of the run without the stop token up to it. (The
    tokens compared are decode steps' of the same batches.)"""
    da, dr, nb = shape

    def run(seed, stop):
        pa, pr = random_prompts(2, 6, 10, seed=seed)
        engine = _engine(tiny_varloop, max_loops=5, depth_schedule="carry", stage_side_stream=True,
                         stage_boundaries=nb, disable_radix_cache=not radix)
        sch = engine.scheduler
        a, r = _reqs(engine, [pa, pr], [da, dr], [{"max_new_tokens": 20, "temperature": 0.0},
                                                   {"max_new_tokens": 20, "temperature": 0.0,
                                                    "stop_token_ids": [] if stop is None else [stop]}])
        sch.add_request(a), sch.add_request(r)
        sch._run_prefill(*sch._get_prefill_batch())
        sch._chain_decode()  # (``_advance_split``: the decode step owed behind a slot's first half, read back early)
        step, sch._inflight = sch._inflight, None
        fin = sch._resolve(step, None, riding=True)
        if stop is not None:
            assert fin == [r] and r.finished_reason == "stop"
        sch._run_decode_overlap()  # (the next step, ``_advance_prefill`` after the second half: it rides there)
        assert any(q is r for q in sch._inflight.reqs)
        _drain(sch, [a, r])
        if stop is not None:
            _no_leak(engine)
        return r.output_ids

    seed, ref = _carry_seed(run)
    assert run(seed, ref[1]) == ref[:2]


@pytest.mark.parametrize("side", [False, True])
def test_split_slots_beside_stage_steps_leak_nothing(tiny_varloop, side):
    """Loop-split prefill slots (``prefill_split_loops``; the tests' stand-in split graphs, test_engine
    ``_SplitGraphs``) beside carry's stage steps, with stop tokens that end requests in the decode steps between a
    slot's halves (they ride the next step): every row comes back."""
    from test_engine import _SplitGraphs

    depths = [1, 2, 5, 1, 3, 3, 3, 3]  # (the last 4: late prompts at the default depth, each a split slot)
    prompts = random_prompts(4, 6, 12, seed=7) + random_prompts(4, 10, 20, seed=8)

    def run(params, split=True):
        engine = _engine(tiny_varloop, max_loops=5, depth_schedule="carry", stage_side_stream=side,
                         prefill_mixed_step=False)
        sch, r = engine.scheduler, engine.runner
        r.graph_runner = _SplitGraphs(r, split)
        rode, end = [0], sch._end_riding

        def end_riding(nxt):
            ids = {id(q) for q in nxt.reqs} if nxt is not None else set()
            rode[0] += sum(1 for q in sch._riding.values() if id(q) in ids)
            return end(nxt)

        sch._end_riding = end_riding
        reqs = _reqs(engine, prompts, depths, params)
        for q in reqs[:4]:
            sch.add_request(q)
        late, steps = reqs[4:], 0
        for _ in range(3000):
            if not (late or sch.has_work()):
                break
            if late and (not sch.has_work() or (steps >= 3 and sch._inflight_prefill is None and not sch.waiting
                                                and sch.running)):
                sch.add_request(late.pop(0))
                steps = 0
            sch.step()
            steps += 1
        sch.flush()
        _no_leak(engine)
        return reqs, rode[0], sch.num_split_prefills

    base = [{"max_new_tokens": 24, "temperature": 0.0}] * len(depths)
    ref = run(base, split=False)[0]
    rode = 0
    for k in range(1, 7):
        params = [dict(sp, stop_token_ids=[q.output_ids[k]]) if i < 4 else sp for i, (sp, q) in enumerate(zip(base, ref))]
        _, n, splits = run(params)
        assert splits > 0
        rode += n
    assert rode > 0


def test_a_stop_token_far_back_in_a_step_frees_windowed_rows_once(tiny_varloop, monkeypatch):
    """A depth-1 request beside a depth-11 one (untrained depths, a boundary after every pass, the side stream: many
    tokens per step) whose stop token ends it early in a step, while the step launched behind that one has given
    back its windowed rows that left the window (``alloc_stage_rows``): its rows past the stop token are freed once,
    the windowed ones from where it still owns them (``win_start``, past the stop token here)."""
    from simpleloop.managers import scheduler

    free, past = scheduler.free_rows_past, []

    def recorded(runner, req, keep):
        past.append(max(req.win_start[1:]) - keep)
        free(runner, req, keep)

    monkeypatch.setattr(scheduler, "free_rows_past", recorded)

    def run(seed, stop):
        pa, pr = random_prompts(2, 6, 10, seed=seed)
        engine = _engine(tiny_varloop, max_loops=11, allow_untrained_loop_config=True, depth_schedule="carry",
                         stage_side_stream=True, stage_boundaries=None, disable_radix_cache=True)
        outs = engine.generate(input_ids=[pa, pr], sampling_params=[
            {"max_new_tokens": 30, "temperature": 0.0, "num_loops": 11},
            {"max_new_tokens": 30, "temperature": 0.0, "num_loops": 1, "stop_token_ids": [] if stop is None else [stop]}])
        if stop is not None:
            _no_leak(engine)
        return outs[1]["output_ids"]

    seed, ref = _carry_seed(run, range(30))
    past.clear()
    assert run(seed, ref[1]) == ref[:2]
    assert max(past) > 0, past


# ------------------------------------------------------------------ loop-split slots (prefill_split_loops)
def _split_rider(path, schedule: dict, radix: bool, stop_at: int = 1, seed: int = 21, d0: int = 2, device="cpu"):
    """Requests 0 (depth ``d0``, a stop token on its token ``stop_at``) and 1 (depth 3) decode; request 2 (depth 3,
    the default) arrives alone after their first tokens and takes a loop-split slot: on the CPU test_engine.py's fake
    split graphs (the scheduler's split path without a GPU), on CUDA the real split prefill graphs (a prompt of 460
    tokens: a 512-token bucket, ``SPLIT_MIN_TOKENS``; ``prefill_split_loops=True``, ``prefill_side_stream=False``).
    Request 0's stop token is sampled in the decode step between the two halves. Returns the engine, the requests and
    the riders seen (rid, tokens it ended in the step it rode in, its pass counter after that step's launch), or None
    where the stop token comes earlier in the output."""
    from simpleloop.managers.scheduler import Scheduler
    from test_engine import _SplitGraphs

    cuda = device == "cuda"
    kw = dict(device="cuda", prefill_chunk_graph=False) if cuda else {}
    oracle = _engine(path, max_loops=3, **kw)
    prompts = random_prompts(3, 5, 9, seed=seed)
    if cuda:
        prompts[2] = random_prompts(1, 460, 460, seed=seed + 50)[0]
    cont = _greedy(oracle, prompts[0], d0, stop_at + 1)
    if cont[stop_at] in cont[:stop_at]:
        return None
    engine = _engine(path, max_loops=3, disable_radix_cache=not radix, prefill_mixed_step=False, **kw,
                     **(dict(prefill_split_loops=True, prefill_side_stream=False) if cuda else {}), **schedule)
    sch, r = engine.scheduler, engine.runner
    if cuda:
        assert r.graph_runner.split_graphs, "no split prefill graphs"
    else:
        r.graph_runner = _SplitGraphs(r)
    riders, end = [], Scheduler._end_riding

    def end_riding(self, nxt):  # (who rides in the step launched after the second half)
        for q in (self._riding or {}).values():
            for i, x in enumerate(nxt.reqs if nxt is not None else []):
                if x is q:
                    riders.append((q.rid, None if nxt.emitted is None else nxt.emitted[i], q.stage_phase))
        return end(self, nxt)

    reqs = [_req(0, prompts[0], d0, r, max_new_tokens=30, stop_token_ids=[cont[stop_at]]),
            _req(1, prompts[1], 3, r, max_new_tokens=30), _req(2, prompts[2], 3, r, max_new_tokens=6)]
    Scheduler._end_riding = end_riding
    try:
        sch.add_request(reqs[0]), sch.add_request(reqs[1])
        while not (reqs[0].output_ids and reqs[1].output_ids):
            sch.step()
        sch.add_request(reqs[2])  # (a prompt alone while requests decode: a split slot)
        while sch.has_work():
            sch.step()
        sch.flush()
    finally:
        Scheduler._end_riding = end
    assert sch.num_split_prefills == 1 and r.graph_runner.split_replays == 1
    if not cuda:  # (bf16 decode may leave the oracle's greedy path before the stop token)
        assert reqs[0].output_ids == cont[: stop_at + 1] and reqs[0].finished_reason == "stop"
        assert [len(q.output_ids) for q in reqs[1:]] == [30, 6]
    return engine, reqs, riders


@pytest.mark.parametrize("boundaries", [None, 3, 2])
@pytest.mark.parametrize("device", _devices())
def test_loop_split_slot_rider_stays_inside_the_context(tiny_dense, device, boundaries):
    """A depth-1 request beside a depth-5 one, a few tokens before the context's end, ends several tokens in the decode
    step between a prompt's two halves, the first of them a stop token, and rides in the step after the second half:
    its rows go on behind all of them, its kept output does not say so (``Scheduler._stage_plan``: one token for it).
    Counted from the output, the step took positions past the context (on CUDA a device-side assert). The rows past its
    output go back before the prefix cache takes the rest, a row per token."""
    from test_engine import _SplitGraphs

    cuda = device == "cuda"
    prompt, ctx = (460, 520) if cuda else (6, 46)  # (the split graphs' bucket of 512 tokens, inside the context)
    kw = dict(device="cuda", prefill_chunk_graph=False, prefill_side_stream=False, prefill_split_loops=True) if cuda else {}
    rode = 0  # (tokens of the depth-1 request before the prompt arrives: up to the context's end)
    for seed, start in itertools.product((12, 3, 21, 30), range(5, 12)):
        if rode >= 3:
            break
        engine = _engine(tiny_dense, max_loops=5, max_context_len=ctx, prefill_mixed_step=False,
                         depth_schedule="carry", stage_boundaries=boundaries, stage_side_stream=True, **kw)
        sch, r = engine.scheduler, engine.runner
        if not cuda:
            r.graph_runner = _SplitGraphs(r)
        ctx = r.max_context_len
        lens = (4, ctx - 14, prompt)
        deep, shallow, late = [_req(i, random_prompts(1, n, n, seed=seed + i)[0], d, r, max_new_tokens=m)
                               for i, (n, d, m) in enumerate(zip(lens, (5, 1, 3), (60, 60, 3)))]
        chain, end = sch._chain_decode, sch._end_riding

        def on_chain():  # (the step between the halves: its first token for ``shallow`` becomes a stop token)
            chain()
            p, step = sch._inflight_prefill, sch._inflight
            if p is not None and p.kind is Launch.SPLIT and step is not None and shallow in step.reqs:
                if step.done is not None:
                    step.done.synchronize()
                i = step.reqs.index(shallow)
                tok = int(step.ids_host.reshape(len(step.reqs), -1)[i, 0])
                if step.pending(i) and tok not in shallow.output_ids:
                    shallow.sampling_params.stop_token_ids = [tok]

        def on_end(nxt):
            nonlocal rode
            rode += nxt is not None and any(q is shallow for q in nxt.reqs) and id(shallow) in sch._riding
            return end(nxt)

        sch._chain_decode, sch._end_riding = on_chain, on_end
        sch.add_request(deep), sch.add_request(shallow)
        while len(shallow.output_ids) < start:
            sch.step()
        if not shallow.finished:
            sch.add_request(late)
        while sch.has_work():
            sch.step()
        sch.flush()
        assert shallow.finished_reason == "length" or sch.num_split_prefills == 1
        _no_leak(engine)
        assert all(len(n.key) == len(n.value) for n in sch.tree_cache._iter_nodes())
    assert rode, "no finished request rode"


@pytest.mark.parametrize("radix", [False, True])
def test_loop_split_slot_rider_left_in_the_middle_of_a_token_keeps_no_kv_row(tiny_varloop, radix):
    """``prefill_split_loops`` with carry: nothing refuses the pair (on a GPU it needs CUDA graphs, a text model and
    ``prefill_side_stream=False``). A request that a stop token ends in the decode step between a prompt's two halves
    rides in the step launched after the second half (``Scheduler._riding``), as with sync steps. With stage steps
    that step plans one token for the finished request: its KV row is allocated, and here, a
    depth-2 request in a one-pass segment, the step ends in the middle of that token (pass counter 1). When the step
    is resolved, ``_resolve``'s "finished before this step ran" path gives back the rows past its whole tokens
    (``Scheduler._release``) as it caches the request: every row comes back (it leaked that token's row before)."""
    engine, reqs, riders = _split_rider(tiny_varloop, dict(depth_schedule="carry", stage_boundaries=None,
                                                           stage_side_stream=False), radix)
    assert riders == [("0", 0, 1)]  # (the finished request rode in a stage step, left in the middle of a token)
    _no_leak(engine)


def test_loop_split_slot_rider_with_the_side_stream_keeps_no_kv_row_from_the_prefix_cache(tiny_varloop):
    """The same events with the side stream (its default where the stage graphs run) and the prefix cache (on by
    default): the step after the second half spans the rest of the cycle, in which the finished depth-1 request ends
    one token more (``Scheduler._stage_plan``), dropped: its rows are free or in the prefix cache, one per token."""
    engine, reqs, riders = _split_rider(tiny_varloop, dict(depth_schedule="carry", stage_boundaries=None,
                                                           stage_side_stream=True), True, stop_at=3, seed=23, d0=1)
    assert [x[:2] for x in riders] == [("0", 1)]
    _no_leak(engine)


@pytest.mark.parametrize("radix", [False, True])
def test_loop_split_slot_rider_with_sync_steps_is_clean(tiny_varloop, radix):
    """The same events with sync steps (control): wherever the stop token lands, the rider's step writes one KV row,
    which the finished request's cache entry covers; nothing leaks."""
    rode = 0
    for seed in (21, 22):
        for stop_at in range(1, 6):
            got = _split_rider(tiny_varloop, dict(depth_schedule="sync"), radix, stop_at, seed)
            if got is None:
                continue
            engine, _, riders = got
            rode += len(riders)
            _no_leak(engine)
    assert rode > 0


# ------------------------------------------------------------------ retraction and aborts in the middle of a token
@pytest.mark.parametrize("side", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_retraction_in_the_middle_of_a_token_with_the_side_stream(device, tiny_dense, side, monkeypatch):
    """Beside test_retraction_in_the_middle_of_a_token, whose requests the side stream retracts at token boundaries
    only (a cycle of 3 passes keeps depths 1-3 aligned under the lag): a deepest depth of 4 leaves a
    depth-2 request in the middle of a token at the end of a whole-cycle step (2 passes, an idle one, the next
    token's first pass), so a KV pool too small for every request retracts requests in the middle of a token with
    the side stream too (on CUDA: the stage graphs and the second stream). Every request still gets exactly its
    tokens (the oracle's at depths 1-3: on the tiny random checkpoint the untrained depths amplify fp32 noise into
    routing ties), and every KV row and request slot comes back."""
    from simpleloop.managers.scheduler import Scheduler

    dropped, retract = [], Scheduler._retract  # (the pass counters of the requests retracted)
    monkeypatch.setattr(Scheduler, "_retract", lambda self, r: (dropped.append(r.stage_phase), retract(self, r)))
    depths = (4, 2, 1, 3, 2, 4, 1, 2)
    prompts = random_prompts(len(depths), 6, 12, seed=4)
    lengths = (12, 14, 12, 16, 13, 12, 15, 14)
    engine = _engine(tiny_dense, device=device, max_loops=4, max_total_tokens=90, chunked_prefill_size=16,
                     schedule_conservativeness=0.0, depth_schedule="carry", stage_boundaries=None,
                     stage_side_stream=side, prefill_chunk_graph=False)
    sp = [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, "num_loops": d}
          for d, n in zip(depths, lengths)]
    outs = engine.generate(input_ids=prompts, sampling_params=sp)
    assert engine.scheduler.num_retractions > 0 and any(dropped), (engine.scheduler.num_retractions, dropped)
    assert [len(o["output_ids"]) for o in outs] == list(lengths)
    _no_leak(engine)
    oracle = _engine(tiny_dense, device=device, max_loops=4)
    _check_oracle(oracle, *zip(*[c for c in zip(prompts, outs, depths) if c[2] <= 3]))


@pytest.mark.parametrize("how", ["scheduler", "engine_loop"])
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("side", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_aborts_at_every_step(device, tiny_dense, side, overlap, how):
    """A request aborted after k scheduler steps (depths 3 and 2, k from the first steps to where it would end): in
    the middle of a token, at a boundary, while the step in flight holds several of its tokens (side stream).
    ``scheduler``: ``Scheduler.abort`` (flush, then its in-progress row given back): the aborted request keeps at
    most one token more than it had and has ended by the next scheduler step. ``engine_loop``: ``EngineLoop._abort``,
    which with overlap cuts the budget to end at its next token (``Scheduler.cut``: the one in flight, or in the middle
    of a token the one in progress): it gets exactly one token more and ends within its depth's passes (steps of one
    pass here). The others get exactly their tokens, the oracle's; nothing leaks."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    depths, lengths = (3, 1, 2, 3, 1), (9, 12, 10, 8, 11)
    prompts = random_prompts(len(depths), 4, 10, seed=31)
    oracle = _engine(tiny_dense, device=device, max_loops=3)
    for victim, ks in ((0, (1, 2, 3, 5, 8)), (2, (2, 4, 6, 9))):
        for k in ks:
            engine = _engine(tiny_dense, device=device, max_loops=3, depth_schedule="carry", stage_boundaries=None,
                             stage_side_stream=side, disable_overlap_schedule=not overlap, prefill_chunk_graph=False)
            sch, r = engine.scheduler, engine.runner
            loop = EngineLoop(engine)
            reqs = [_req(i, p, d, r, max_new_tokens=n) for i, (p, d, n) in enumerate(zip(prompts, depths, lengths))]
            for q in reqs:
                sch.add_request(q)
            steps, had, ended_at = 0, None, None
            while sch.has_work():
                if steps == k and not reqs[victim].finished:
                    had = len(reqs[victim].output_ids)
                    if how == "scheduler":
                        sch.abort([reqs[victim]])
                    else:
                        loop._abort(sch, [reqs[victim]])
                if sch.has_work():
                    sch.step()
                steps += 1
                if had is not None and ended_at is None and reqs[victim].finished:
                    ended_at = steps
            sch.flush()
            v = reqs[victim]
            if had is not None:
                cut = how == "engine_loop" and overlap
                assert len(v.output_ids) == had + 1 if cut else len(v.output_ids) <= had + 1, (victim, k, had,
                                                                                               len(v.output_ids))
                assert v.finished and ended_at is not None, (victim, k)
                assert ended_at <= k + 1 + (depths[victim] if cut else 0), (victim, k, ended_at)
            for i, q in enumerate(reqs):
                if i != victim:
                    assert len(q.output_ids) == lengths[i] and q.finished_reason == "length", (i, k)
            _check_oracle_reqs(oracle, reqs)
            _no_leak(engine)


def _soft_abort_run(path, sched, depth, seed, when):
    """Staggered arrivals of one depth (interleaved slots), the engine loop's soft abort of a running request at the
    points ``when`` picks (after a step returned). Returns the outputs and what each abort found."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    rng = random.Random(seed)
    engine = _engine(path, max_loops=3, **sched)
    sch = engine.scheduler
    loop = EngineLoop(engine)
    prompts = random_prompts(12, 4, 12, seed=seed)
    params = [{"max_new_tokens": rng.randint(6, 14), "temperature": 0.0 if i % 3 else 0.9, "return_logprob": True}
              for i in range(12)]
    reqs = _reqs(engine, prompts, [depth] * 12, params)
    seen, t, i = [], 0, 0
    aborted = set()
    while i < len(reqs) or sch.has_work():
        if i < len(reqs) and t % 2 == 0:
            sch.add_request(reqs[i])
            i += 1
        if sch.has_work():
            sch.step()
        t += 1
        live = [q for q in sch.running if not q.finished and q.rid not in aborted]
        if live and when(sch, t):
            q = live[0]
            aborted.add(q.rid)
            seen.append((t, q.rid, sch._inflight is not None, sch._inflight_prefill is not None))
            loop._abort(sch, [q])
    sch.flush()
    _no_leak(engine)
    return [(q.output_ids, q.output_logprobs) for q in reqs], seen, engine


@pytest.mark.parametrize("side", [False, True])
@pytest.mark.parametrize("point", ["slot", "any"])
def test_uniform_depth_soft_aborts_are_sync_bit_for_bit(tiny_dense, side, point):
    """Requests of one depth under carry run sync steps and must give sync's tokens bit for bit, also when the engine
    loop soft-aborts a running request (a client gone, a stop string matched on the front): ``Scheduler.cut``, which
    under carry once refused a request no step in flight held, so that the abort flushed. ``slot``: right after a step
    launched an interleaved prefill slot and resolved the decode step (nothing in flight holds the running requests);
    ``any``: every few steps."""
    when = ((lambda sch, t: sch._inflight is None and sch._inflight_prefill is not None) if point == "slot"
            else (lambda sch, t: t % 5 == 3))
    sync, seen_s, _ = _soft_abort_run(tiny_dense, {}, 2, 5, when)
    carry, seen_c, engine = _soft_abort_run(tiny_dense, dict(depth_schedule="carry", stage_side_stream=side), 2, 5,
                                            when)
    assert engine.runner.stage.steps == 0  # (one depth: sync steps only)
    assert seen_s, "no soft abort happened"
    diff = [(i, len(a[0]), len(b[0])) for i, (a, b) in enumerate(zip(sync, carry)) if a != b]
    assert not diff, (diff, seen_s, seen_c)


@pytest.mark.parametrize("how", ["scheduler", "engine_loop"])
@pytest.mark.parametrize("schedule", ["sync", "carry"])
def test_aborting_a_riding_prompt_releases_it(tiny_dense, schedule, how):
    """A prompt that rides in the decode steps in chunks (``prefill_mixed_step``, a few tokens per step) aborted while
    it rides: it ends ("abort", or its first token where the soft abort cut its budget), and every row comes back."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    sched = {} if schedule == "sync" else dict(depth_schedule="carry", stage_side_stream=False)
    engine = _engine(tiny_dense, max_loops=3, prefill_mixed_step=True, prefill_mixed_tokens=3, **sched)
    sch = engine.scheduler
    prompts = random_prompts(3, 18, 24, seed=4)
    reqs = _reqs(engine, prompts, [2, 2, 2], [{"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True}] * 3)
    sch.add_request(reqs[0])
    for _ in range(4):
        sch.step()
    sch.add_request(reqs[1])
    for _ in range(40):
        sch.step()
        if sch._ride is reqs[1] and reqs[1].kv_committed_len > 0:
            break
    assert sch._ride is reqs[1], "the prompt did not ride"
    if how == "scheduler":
        sch.abort([reqs[1]])
    else:
        EngineLoop(engine)._abort(sch, [reqs[1]])
    sch.add_request(reqs[2])
    for _ in range(400):
        if not sch.has_work():
            break
        sch.step()
    sch.flush()
    assert reqs[1].finished and (reqs[1].finished_reason == "abort" or len(reqs[1].output_ids) <= 1)
    assert all(q.finished for q in reqs)
    _no_leak(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("side", [False, True])
def test_cuda_uniform_depth_soft_aborts_are_sync_bit_for_bit(tiny_dense, side):
    """``test_uniform_depth_soft_aborts_are_sync_bit_for_bit`` (point "any") on CUDA with the decode graphs."""
    when = lambda sch, t: t % 5 == 3  # noqa: E731
    cuda = dict(device="cuda", dtype="bfloat16", prefill_chunk_graph=False)
    sync, seen_s, _ = _soft_abort_run(tiny_dense, cuda, 2, 5, when)
    carry, seen_c, _ = _soft_abort_run(tiny_dense, dict(depth_schedule="carry", stage_side_stream=side, **cuda), 2, 5,
                                       when)
    diff = [(i, len(a[0]), len(b[0])) for i, (a, b) in enumerate(zip(sync, carry)) if a != b]
    assert not diff, (diff, seen_s, seen_c)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_cuda_stage_graphs_match_eager_stage_steps(tiny_dense, schedule):
    """Stage passes replayed as CUDA graphs (model_executor/stage_graph.py: padded row counts, the loop state read and
    written by row, the attention tables built inside each part's graph; with the side stream, its own graphs on a second
    stream) give the eager stage steps' tokens (the same plans)."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    runs = []
    for disable in (True, False):
        engine = _engine(tiny_dense, device="cuda", max_loops=3, disable_cuda_graph=disable, prefill_chunk_graph=False,
                         **SCHEDULES[schedule])
        runs.append((engine, engine.generate(input_ids=prompts, sampling_params=_params())))
    graphs = runs[1][0].runner.stage.graphs
    assert graphs is not None and graphs.replays > 0 and runs[0][0].runner.stage.steps > 0
    for eager, graph in zip(runs[0][1], runs[1][1]):
        assert eager["output_ids"] == graph["output_ids"]
        # (not bit for bit: a graph runs a part at its padded row count, the eager part at its own, so their GEMMs
        # (other kernels by row count) round differently, and the sync steps between them are decode graphs against
        # eager decode steps; a part at a graph's own row count is the eager part bit for bit,
        # test_cuda_stage_graph_parts_are_the_eager_parts. Rounding of the tiny model's logits moves log-probabilities
        # by up to a few 1e-4, as between the eager and graph decode steps of test_inkling.py)
        lp = zip(eager["meta_info"]["output_token_logprobs"], graph["meta_info"]["output_token_logprobs"])
        assert max(abs(a - b) for a, b in lp) < 1e-3
    _no_leak(runs[1][0])


def _decoding_snapshot(tiny_varloop, **kw):
    """A bf16 CUDA carry engine whose four depth-3 requests have decoded a few tokens; their request rows, last
    committed positions, and run(fn): fn() from one snapshot of the loop state and the KV pool, restored after,
    returning the state (and fn's output) after it."""
    engine = _engine(tiny_varloop, device="cuda", dtype="bfloat16", max_loops=3, depth_schedule="carry",
                     stage_side_stream=False, prefill_chunk_graph=False, **kw)
    sch, r, st = engine.scheduler, engine.runner, engine.runner.stage
    reqs = [_req(i, p, 3, r, max_new_tokens=30) for i, p in enumerate(random_prompts(4, 6, 12, seed=3))]
    for q in reqs:
        sch.add_request(q)
    while any(len(q.output_ids) < 4 for q in reqs):
        sch.step()
    sch.flush()
    pool = r.kv_pool
    state = [*st.store.values(), st.ids, *pool.k_buffers, *pool.v_buffers, *pool.state_buffers]

    def run(fn):
        saved = [t.clone() for t in state]
        with torch.no_grad():  # (as StageRunner.step: the fused kernels run outside autograd only)
            out = fn()
        torch.cuda.synchronize()
        got = [t.clone() for t in state] + ([out.clone()] if out is not None else [])
        for t, v in zip(state, saved):
            t.copy_(v)
        return got

    return engine, [q.req_pool_idx for q in reqs], [q.kv_committed_len - 1 for q in reqs], run


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_stage_graph_parts_are_the_eager_parts(tiny_varloop):
    """Each part of a stage pass (prelude, a loop pass of each kind: ``plain``, ``later``, ``mixed``, coda) replayed as
    a stage graph of its own row count (no padding) writes the loop state, KV and logits of the eager part bit for bit:
    both run ``loop/stage.py``'s ``run_part``, with one rule for a loop pass's ``first`` (``loop_kind``). (A graph's
    ``mixed`` pass ran wherever any row was past its first pass, its padding rows read as at their first, while the eager
    part ran without the first-pass select where no row was at its first pass.) From one snapshot of the loop state and
    the KV pool per part, on four decoding requests at their last committed positions. The graphs build their attention
    tables inside themselves (``device_decode_tables``): nothing is built on the host before a replay."""
    engine, rows, pos, run = _decoding_snapshot(tiny_varloop)
    st = engine.runner.stage
    graphs = st.graphs
    assert 4 in graphs.sizes and graphs.device_tables
    kinds, replay = [], graphs._replay
    graphs._replay = lambda kind, *a, **k: (kinds.append(kind), replay(kind, *a, **k))[1]
    host_builds, backend = [], graphs.gr.backend
    build = backend.init_forward_metadata_replay_cuda_graph
    backend.init_forward_metadata_replay_cuda_graph = lambda *a, **k: (host_builds.append(1), build(*a, **k))[1]
    differ = {}
    for kind, passes in (("pre", None), ("plain", [0, 0, 0, 0]), ("later", [1, 2, 1, 2]), ("mixed", [0, 1, 2, 0]),
                         ("coda", None)):
        a, b = (run(lambda exe=exe: exe.coda(rows, pos) if kind == "coda" else exe.prelude(rows, pos) if kind == "pre"
                    else exe.core(rows, pos, passes)) for exe in (st, graphs))
        assert kinds[-1] == kind
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if not torch.equal(x, y)]
        if bad:
            differ[kind] = bad
    assert not differ, differ
    assert not host_builds


def test_unstacked_visits_of_a_layout():
    """A mixed-stage pass reaches every pass of a looped layer through its pass-0 slot of a stack: every looped layer's
    KV and state slots must stack (``CacheLayout.unstacked``, ``stage_blocker``), not only some layer's."""
    from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec, StateSlotSpec

    lay = CacheLayout("hand-made")
    kv, st = KVSlotSpec(1, 8), StateSlotSpec(8, 4)
    shared = lay.add_slot(kv, "L2.shared")
    for loop in range(3):
        lay.bind(1, loop, lay.add_slot(kv, f"L1.r{loop}"))
        lay.bind(2, loop, shared)  # (layer 2's passes share one KV slot)
        for layer in (1, 2):
            lay.bind_state(layer, loop, "conv", lay.add_state_slot(st, f"L{layer}.r{loop}"))
    lay.bind_state(3, 0, "conv", lay.add_state_slot(st, "L3"))  # (visited once: no stack)
    assert lay.unstacked([1]) == []
    assert lay.unstacked([1, 2, 3]) == ["layer 2 KV", "layer 3 KV", "layer 3 state conv"]


def test_side_sms_default_is_65_percent_of_the_sms_in_groups_of_eight():
    from simpleloop.model_executor.stage_graph import side_sms

    assert side_sms(None, 148) == 96 and side_sms(None, 132) == 80
    assert side_sms(0, 148) == 0 and side_sms(40, 148) == 40 and side_sms(148, 148) == 0


def test_stage_graph_used_rows_are_the_bytes_of_one_input_row():
    """A stage graph's used rows (``ForwardBatch.active_rows``: its requests, not its padding) are written with its
    other static inputs, in one copy: the bytes of the lanes' fourth int64 row (``used_words``)."""
    from simpleloop.model_executor.stage_graph import used_words

    for bs in (1, 8, 16, 24, 256):
        for n in sorted({1, 7, 8, 9, bs - 1, bs} & set(range(1, bs + 1))):
            got = torch.tensor(used_words(n, bs), dtype=torch.int64).view(torch.bool)[:bs]
            assert got.tolist() == [True] * n + [False] * (bs - n), (n, bs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_side_graphs_on_a_green_context_give_the_same_outputs(tiny_varloop):
    """``stage_side_sms``: the side stream's graphs captured on a green context of a few SMs run the same kernels:
    the same tokens and log-probabilities, bit for bit, as on every SM."""
    from torch.cuda import green_contexts

    try:
        green_contexts.GreenContext(num_sms=8).Stream()
    except Exception as e:  # noqa: BLE001 - no green contexts here (driver, cuda-bindings)
        pytest.skip(f"no green contexts: {e}")
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    runs = []
    for sms in (0, 8):
        engine = _engine(tiny_varloop, device="cuda", max_loops=3, depth_schedule="carry", stage_side_stream=True,
                         stage_side_sms=sms, prefill_chunk_graph=False)
        runs.append(engine.generate(input_ids=prompts, sampling_params=_params()))
        graphs = engine.runner.stage.graphs
        assert graphs.replays > 0 and (graphs.green is not None) == bool(sms)
        _no_leak(engine)
    for a, b in zip(*runs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


_TML_SIDE_SMS = r"""
import sys
from simpleloop import Engine
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req
model, sms, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
engine = Engine(model_path=model, skip_tokenizer_init=True, max_loops=5, max_running_requests=64, cuda_graph_max_bs=64,
                disable_vision=True, disable_radix_cache=True, depth_schedule="carry",
                **({} if sms == "None" else {"stage_side_sms": int(sms)}))
sch, r = engine.scheduler, engine.runner
# (depth 1 but one depth-5 request: n - 1 codas at every boundary inside a step, on the side stream)
reqs = [Req(rid=str(i), origin_input_ids=[200006 + i % 7, 1000 + i, 2000 + i, 3000], num_loops=5 if i == 0 else 1,
            kv_policy=r.runtime.kv_policy,
            sampling_params=SamplingParams.from_dict(dict(max_new_tokens=16, temperature=0.0, ignore_eos=True)))
        for i in range(n)]
with r.device_scope():
    for q in reqs:
        sch.add_request(q)
    while sch.has_work():
        sch.step()
    sch.flush()
print("finished", r.stage.graphs.side.sms, r.stage.steps, sum(len(q.output_ids) for q in reqs))
"""


@pytest.mark.skipif(not (torch.cuda.is_available() and os.environ.get("SIMPLELOOP_TML_MODEL")),
                    reason="needs CUDA and SIMPLELOOP_TML_MODEL (TML-d24-varloop-research's directory)")
@pytest.mark.parametrize("sms", [8, 16, None])
def test_cuda_tml_carry_on_a_small_side_context_finishes(sms):
    """TML-d24-varloop-research, carry with the side stream's graphs on a green context of ``sms`` SMs (None: the
    default share), 64 requests of depth 1 but one of depth 5: the side stream's codas route 63 rows (a graph of 64)
    through the TRT-LLM-gen MoE, whose fused routing is a cooperative launch of a program per token, 3 per SM with the
    graphs' used-row mask (kernels/trtllm_moe.py ``_route_place_kernel``). On 8 or 16 SMs they cannot all be resident:
    the step never ended (it hung on 8 SMs at 32 codas and on 16 SMs at 63). The side lane knows its SMs and takes the
    three launches there (``triton_ops.cooperative_fits``). In a subprocess, under a timeout (a hang fails)."""
    import subprocess
    import sys

    try:
        out = subprocess.run([sys.executable, "-c", _TML_SIDE_SMS, os.environ["SIMPLELOOP_TML_MODEL"], str(sms), "64"],
                             capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        pytest.fail(f"stage_side_sms={sms}: no result in 900 s (hung)")
    line = next((x.split() for x in out.stdout.splitlines() if x.startswith("finished")), None)
    assert line is not None, out.stderr[-3000:]
    assert int(line[2]) > 0 and int(line[3]) == 64 * 16, line  # (stage steps ran; every token)
    if sms is not None:
        assert line[1] == str(sms), line


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_side_sms_that_green_contexts_round_are_refused(tiny_varloop):
    """Green contexts come in groups of SMs (8 on B200): ``stage_side_sms=13`` would run the side graphs on 16 SMs, so
    it is refused, naming the count it would get."""
    from torch.cuda import green_contexts

    try:
        got = green_contexts.GreenContext(num_sms=13).sm_count
    except Exception as e:  # noqa: BLE001 - no green contexts here (driver, cuda-bindings)
        pytest.skip(f"no green contexts: {e}")
    if got == 13:
        pytest.skip("this GPU's green contexts take 13 SMs")
    with pytest.raises(ValueError, match=f"would have {got}"):
        _engine(tiny_varloop, device="cuda", max_loops=3, depth_schedule="carry", stage_side_sms=13,
                prefill_chunk_graph=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_steps_past_the_graphs_run_eagerly(tiny_dense):
    """A stage step of more requests than the largest graph holds runs its passes eagerly (and the smaller ones
    replay graphs; the side stream on, by default, so the eager steps run its plans on one stream): the oracle's
    tokens either way."""
    prompts = random_prompts(len(DEPTHS), 4, 15, seed=9)
    engine = _engine(tiny_dense, device="cuda", max_loops=3, depth_schedule="carry", cuda_graph_max_bs=4,
                     prefill_chunk_graph=False)
    graphs = engine.runner.stage.graphs
    assert graphs.sizes[-1] < len(DEPTHS)
    outs = engine.generate(input_ids=prompts, sampling_params=_params())
    assert graphs.replays > 0 and engine.runner.stage.steps > 0
    _check_oracle(engine, prompts, outs, DEPTHS)
    _no_leak(engine)


@pytest.mark.parametrize("short", range(6))
def test_tokens_in_flight_count_against_the_context(tiny_dense, short):
    """Depths 1 and 5 with a boundary after every pass, both prompts close to the context's end: a stage step launched
    behind another counts the tokens in flight against what a request may still start (it ran past the KV table's end),
    and both requests fill the context exactly."""
    engine = _engine(tiny_dense, max_loops=5, allow_untrained_loop_config=True, depth_schedule="carry",
                     stage_side_stream=True, stage_boundaries=None)
    sch, r = engine.scheduler, engine.runner
    end, reached, step = r.max_context_len, [], r.stage.step

    def recorded(plan, rows, base, *args):
        reached.append(max(b + n for b, n in zip(base, plan.started)))
        return step(plan, rows, base, *args)

    r.stage.step = recorded
    prompts = [random_prompts(1, n, n, seed=n)[0] for n in (end - 20 - short, end - 15)]
    reqs = [_req(i, p, d, r, max_new_tokens=400) for i, (p, d) in enumerate(zip(prompts, (1, 5)))]
    for q in reqs:
        sch.add_request(q)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert reached and max(reached) <= end
    assert all(q.finished_reason == "length" and len(q.origin_input_ids) + len(q.output_ids) == end for q in reqs)
    _no_leak(engine)


def test_unsupported_engines_refuse_the_schedule(tiny_varloop):
    from conftest import make_engine, ouro_config
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    with pytest.raises(ValueError, match="no mixed-stage loop pass"):
        make_engine(ouro_config(), depth_schedule="carry")
    with pytest.raises(ValueError, match="a slot per pass for every looped layer's KV"):  # (passes share one slot)
        _engine(tiny_varloop, max_loops=3, depth_schedule="carry", kv_policy="last_loop",
                allow_untrained_loop_config=True)
    with pytest.raises(ValueError, match="speculative decoding"):
        _engine(tiny_varloop, max_loops=3, depth_schedule="carry", speculative_algorithm="ngram")
    with pytest.raises(ValueError, match="depth_schedule must be"):
        _engine(tiny_varloop, depth_schedule="later")
    with pytest.raises(ValueError, match="stage_side_stream needs"):
        _engine(tiny_varloop, stage_side_stream=True)
    # one pass per request: nothing to schedule (it blamed the KV policy)
    one = _engine(tiny_varloop, num_loops=1, depth_schedule="carry")
    assert one.args.depth_schedule == "sync" and one.runner.max_loops == 1 and one.runner.stage is None
    with pytest.raises(ValueError, match="enable_mixed_chunk"):
        _engine(tiny_varloop, max_loops=3, depth_schedule="carry", enable_mixed_chunk=True)
    for kw in (dict(stage_side_stream=False), dict(depth_schedule="sync"), {}):  # ({}: the default, off on the CPU)
        with pytest.raises(ValueError, match="stage_side_sms needs"):
            _engine(tiny_varloop, max_loops=3, **{"depth_schedule": "carry", **kw}, stage_side_sms=16)
    # a request's automatic depth, as the engine's (num_loops="auto"): the depth head decides after the prefill
    engine = _engine(tiny_varloop, max_loops=3, depth_schedule="carry")
    req = Req(rid="a", origin_input_ids=[1, 2, 3], sampling_params=SamplingParams.from_dict({}), num_loops=3,
              auto_depth=True, kv_policy=engine.runner.runtime.kv_policy)
    with pytest.raises(ValueError, match="num_loops='auto' is not supported with depth_schedule='carry'"):
        engine.scheduler.check_request(req)
    if torch.cuda.is_available():
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        with pytest.raises(ValueError, match=f"the device has {sms} SMs"):
            _engine(tiny_varloop, device="cuda", max_loops=3, depth_schedule="carry", stage_side_sms=sms + 8,
                    prefill_chunk_graph=False)


def test_launcher_stage_boundaries_none_runs_a_boundary_after_every_pass(tiny_dense):
    """``--stage-boundaries None`` through the launcher's parser: ServerArgs gets None (a boundary after every pass),
    and an engine built from the parsed args runs carry with it, every request the oracle's at depths 1-3."""
    from simpleloop import Engine
    from simpleloop.launch_server import parse_args

    argv = ["--model-path", str(tiny_dense), "--device", "cpu", "--dtype", "float32", "--skip-tokenizer-init",
            "--max-total-tokens", "4096", "--max-running-requests", "16", "--expert-precision", "dequantized",
            "--swiglu-math", "exact", "--max-loops", "3", "--depth-schedule", "carry", "--stage-boundaries", "None",
            "--no-stage-side-stream"]
    server, _ = parse_args(argv)
    assert server.stage_boundaries is None and "stage_boundaries" in server._explicit
    engine = Engine(server_args=server)
    assert engine.scheduler._cycle is not None and engine.runner.args.stage_boundaries is None
    prompts = random_prompts(6, 4, 10, seed=12)
    reqs = _reqs(engine, prompts, [1, 2, 3, 3, 2, 1], [{"max_new_tokens": 6, "temperature": 0.0,
                                                         "return_logprob": True}] * 6)
    for q in reqs:
        engine.scheduler.add_request(q)
    _drain(engine.scheduler, reqs)
    assert engine.runner.stage.steps > 0
    _check_oracle_reqs(engine, reqs)
    _no_leak(engine)
    with pytest.raises(ValueError, match="stage_boundaries"):  # (the word only)
        parse_args([*argv[:-3], "--stage-boundaries", "none"])


def test_side_stream_default_follows_the_schedule_and_the_graphs(tiny_varloop, caplog):
    """``stage_side_stream=None`` is resolved once, in place (every later reader sees a bool) and reported: on with
    carry where the stage graphs run, off without CUDA graphs or with sync steps (one boundary per cycle included:
    ``sync`` then); True / False as given, True without the stage graphs with a warning (its plans run eagerly)."""
    def side(**kw):
        engine = _engine(tiny_varloop, max_loops=3, **kw)
        d = engine.settings.get("stage_side_stream")
        return engine.runner.args.stage_side_stream, d and (d.source, d.reason), engine

    assert side()[:2] == (False, None)  # (sync: nothing to report)
    assert side(depth_schedule="carry")[:2] == (False, ("rule", "no CUDA graphs"))
    caplog.clear()
    assert side(depth_schedule="carry", stage_side_stream=True)[:2] == (True, ("argument", ""))
    assert "stage_side_stream=True without CUDA graphs" in caplog.text
    caplog.clear()  # (one boundary per cycle: sync steps only, the side-stream options do nothing, with a warning)
    assert side(depth_schedule="carry", stage_boundaries=1, stage_side_sms=16)[:2] == (False, None)
    assert "do nothing with stage_boundaries=1" in caplog.text
    caplog.clear()
    alone = _engine(tiny_varloop, num_loops=1, depth_schedule="carry", stage_side_sms=16)  # (max_loops: 1 too)
    assert alone.runner.args.depth_schedule == "sync" and "do nothing with max_loops=1" in caplog.text
    if torch.cuda.is_available():
        on, d, engine = side(device="cuda", depth_schedule="carry", prefill_chunk_graph=False)
        assert on is True and d[0] == "rule" and engine.runner.stage.graphs.side is not None
        assert side(device="cuda", depth_schedule="carry", stage_boundaries=1, prefill_chunk_graph=False)[:2] == (
            False, None)
        assert side(device="cuda", depth_schedule="carry", disable_cuda_graph=True)[:2] == (
            False, ("rule", "no CUDA graphs"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("variant", ["mid_token", "side_radix"])
def test_cuda_loop_split_slot_rider_keeps_no_kv_row(tiny_varloop, variant):
    """The two loop-split rider tests above with the real split prefill graphs (``_split_rider`` on CUDA), the stage
    graphs replayed (``mid_token``: side stream off, no prefix cache, a depth-2 rider; ``side_radix``: the side stream
    and the prefix cache on, their defaults here, a depth-1 rider): wherever request 0's stop token lands, every KV row
    comes back."""
    side, d0 = variant == "side_radix", 1 if variant == "side_radix" else 2
    found, leaks = [], []
    for seed in (21, 22, 23, 24):
        for stop_at in range(1, 6):
            got = _split_rider(tiny_varloop, dict(depth_schedule="carry", stage_boundaries=None, stage_side_stream=side),
                               side, stop_at, seed, d0, device="cuda")
            if got is None:
                continue
            engine, _, riders = got
            found.append((seed, stop_at, riders))
            try:
                _no_leak(engine)
            except AssertionError as e:
                leaks.append((seed, stop_at, riders, str(e).splitlines()[0]))
    assert found and any(f[2] for f in found), found  # (split slots ran, requests rode in them)
    assert not leaks, (leaks, found)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_sampling_is_deterministic_with_staggered_arrivals(tiny_varloop):
    """temperature > 0, the side stream on (its default with the stage graphs), requests joining two at a time a
    scheduler step apart (in different phases of the cycle): two engines with one seed sample the same tokens."""
    depths = (3, 1, 2, 3, 1, 2, 2, 3)
    prompts = random_prompts(len(depths), 4, 15, seed=12)
    runs = []
    for _ in range(2):
        engine = _engine(tiny_varloop, device="cuda", max_loops=3, depth_schedule="carry", seed=7,
                         prefill_chunk_graph=False, disable_radix_cache=True)
        assert engine.runner.args.stage_side_stream is True
        sch, r = engine.scheduler, engine.runner
        reqs = [_req(i, p, d, r, max_new_tokens=14, temperature=0.9, top_k=20)
                for i, (p, d) in enumerate(zip(prompts, depths))]
        for i in range(0, len(reqs), 2):
            sch.add_request(reqs[i]), sch.add_request(reqs[i + 1])
            sch.step()
        while sch.has_work():
            sch.step()
        sch.flush()
        assert r.stage.steps > 0
        runs.append([(q.output_ids, q.output_logprobs) for q in reqs])
        _no_leak(engine)
    assert runs[0] == runs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("pressure", [False, True])
def test_cuda_uniform_depth_with_staggered_arrivals_is_sync_bit_for_bit(tiny_varloop, pressure):
    """Requests of one depth joining a step apart, with and without KV pressure (retractions), the side stream on by
    default: the tokens and log-probabilities of sync steps, bit for bit, and no stage step."""
    prompts = random_prompts(10, 4, 15, seed=13)
    kw = dict(max_total_tokens=110, chunked_prefill_size=16, schedule_conservativeness=0.0) if pressure else {}
    outs = []
    for sched in ({}, dict(depth_schedule="carry")):
        engine = _engine(tiny_varloop, device="cuda", max_loops=3, prefill_chunk_graph=False, **kw, **sched)
        sch, r = engine.scheduler, engine.runner
        reqs = [_req(i, p, 2, r, max_new_tokens=12 + i % 4) for i, p in enumerate(prompts)]
        for q in reqs:
            sch.add_request(q)
            sch.step()
        while sch.has_work():
            sch.step()
        sch.flush()
        if sched:
            assert r.stage.steps == 0
        outs.append(([(q.output_ids, q.output_logprobs) for q in reqs], sch.num_retractions))
        _no_leak(engine)
    assert outs[0] == outs[1]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("schedule", ["sync", *SCHEDULES])
def test_a_call_interrupted_anywhere_leaves_an_engine_that_serves(tiny_dense, schedule, overlap):
    """A KeyboardInterrupt at any line of a call of mixed depths with refills (between the KV rows a stage step takes
    and its passes, behind the last piece of a refill's prefill): nothing of the call is left, every row is free, and
    the next call's tokens are the oracle's, for prompts that share the interrupted ones' prefixes too."""
    engine = _engine(tiny_dense, max_loops=3, max_running_requests=6, prefill_refill_min=1, prefill_pack_tokens=16,
                     disable_overlap_schedule=not overlap, **({} if schedule == "sync" else SCHEDULES[schedule]))
    prompts, depths = random_prompts(10, 3, 12, seed=1), [1, 2, 3, 3, 1, 2, 3, 1, 2, 1]
    params = [dict(max_new_tokens=4 + i % 5, temperature=0.0, return_logprob=True, num_loops=d)
              for i, d in enumerate(depths)]
    oracle, places = _engine(tiny_dense, max_loops=3), set()
    for k in range(10):
        with interrupts(400 + 3637 * k) as hit:
            try:
                engine.generate(input_ids=prompts, sampling_params=params)
            except KeyboardInterrupt:
                pass
        places.update(hit)
        assert not hit or not engine.scheduler.has_work(), hit
        _no_leak(engine)
        longer = [p + [k + 1, 7] for p in prompts]
        _check_oracle(oracle, longer, engine.generate(input_ids=longer, sampling_params=params), depths)
        _no_leak(engine)
    assert len(places) >= 6, places


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("schedule", ["sync", *SCHEDULES])
def test_cuda_a_batch_past_the_graphs_times_no_gemm_while_serving(tiny_routed, schedule, monkeypatch):
    """Mixed depths past ``cuda_graph_max_bs`` decode eagerly: every row count of a loop's prefix (sync) or of a stage
    part (carry) is a GEMM shape of its own. They run untimed (timed beside a full KV pool, they stalled every request
    and ended in an out-of-memory error)."""
    from simpleloop.kernels import gemm

    monkeypatch.setattr(gemm, "_CHOICE", {})  # (what earlier tests chose would hide a timing)
    engine = _engine(tiny_routed, device="cuda", dtype="bfloat16", expert_precision="checkpoint", max_loops=3,
                     max_running_requests=12, cuda_graph_max_bs=2, **({} if schedule == "sync" else SCHEDULES[schedule]))
    prompts = random_prompts(12, 3, 12, seed=1)
    params = [dict(max_new_tokens=4 + i % 7, temperature=0.0, num_loops=1 + i % 3, ignore_eos=True) for i in range(12)]
    before = gemm.STATS["timed"] + gemm.STATS["cached"]
    outs = engine.generate(input_ids=prompts, sampling_params=params)
    assert [len(o["output_ids"]) for o in outs] == [q["max_new_tokens"] for q in params]
    assert gemm.STATS["timed"] + gemm.STATS["cached"] == before
    _no_leak(engine)


def _mixed_call(engine):
    prompts, depths = random_prompts(8, 4, 15, seed=3), [3, 1, 2, 3, 1, 2, 1, 3]
    params = [dict(max_new_tokens=6 + i % 4, temperature=0.0, return_logprob=True, num_loops=d)
              for i, d in enumerate(depths)]
    return [(o["output_ids"], o["meta_info"]["output_token_logprobs"])
            for o in engine.generate(input_ids=prompts, sampling_params=params)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_an_interrupt_in_the_stream_switch_leaves_the_thread_on_the_main_stream(tiny_varloop):
    """An interrupt at each line of ``StageGraphs.on_side_stream``, and one right behind PyTorch's switch to the side
    stream (before its context would switch back): after the recovery the parts run on their own streams again, the
    thread is on the default one, and the next call's outputs are the same bit for bit."""
    engine = _engine(tiny_varloop, device="cuda", max_loops=3, depth_schedule="carry", disable_radix_cache=True,
                     prefill_chunk_graph=False)
    want, places = _mixed_call(engine), set()

    def serves(hit):
        assert torch.cuda.current_stream() == torch.cuda.default_stream() and not engine.runner.stage.graphs.on_side, hit
        assert _mixed_call(engine) == want, hit
        _no_leak(engine)

    for n in range(1, 20):
        with interrupts(n, within="on_side_stream") as hit, contextlib.suppress(KeyboardInterrupt):
            _mixed_call(engine)
        places.update(hit)
        serves(hit)
    assert len(places) >= 5, places
    enter = torch.cuda.StreamContext.__enter__

    def interrupted(self):
        enter(self)
        torch.cuda.StreamContext.__enter__ = enter
        raise KeyboardInterrupt

    torch.cuda.StreamContext.__enter__ = interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            _mixed_call(engine)
    finally:
        torch.cuda.StreamContext.__enter__ = enter
    serves("behind the switch")


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_a_recovery_leaves_another_engines_device_alone(tiny_varloop):
    """Two engines of one process on two GPUs, each served by a thread: the recovery of one waits for its own GPU only,
    so the kernels' scratch of the other's (which a launch in flight there may have counted in) stays as it is."""
    from simpleloop import kernels

    engine = _engine(tiny_varloop, device="cuda:1", max_loops=3, depth_schedule="carry", disable_cuda_graph=True)
    want = _mixed_call(engine)
    counted = [kernels.lane_scratch("test_recovery", d, (4,), torch.int32) for d in ("cuda:0", "cuda:1")]
    try:
        for t in counted:
            t.fill_(3)
        with interrupts(2000) as hit, pytest.raises(KeyboardInterrupt):
            _mixed_call(engine)
        assert hit and counted[0].tolist() == [3] * 4 and counted[1].tolist() == [0] * 4
        assert _mixed_call(engine) == want
    finally:
        for d in ("cuda:0", "cuda:1"):
            kernels._LANE_SCRATCH.pop(kernels.lane_scratch_key("test_recovery", d, (4,), torch.int32))


@pytest.mark.parametrize("option", [dict(stage_boundaries=2.0), dict(stage_boundaries=2.5), dict(stage_boundaries=True),
                                    dict(stage_boundaries=0), dict(stage_boundaries="many"),
                                    dict(stage_side_stream="False"), dict(stage_side_sms=8.0),
                                    dict(stage_side_sms=-1)])
def test_stage_options_of_another_type_are_refused_at_once(option):
    """Not by the first batch that mixes depths, in the middle of a step."""
    from simpleloop import ServerArgs

    with pytest.raises(ValueError, match=next(iter(option))):
        ServerArgs(model_path="m", depth_schedule="carry", **option)


# ------------------------------------------------------------ refills beside stage steps (PrefillKind.REFILL_SLOT)
def _forwards(engine) -> list:
    """Record the engine's forwards in launch order: (kind, running, refill), kind 'p' for a prefill forward or a piece
    of one (``EagerForward.launch``), 'd' for a sync decode step, 's' for a stage step; ``running``: the requests running when
    it was launched; ``refill``: a prefill launched in a refill slot (``PrefillKind.REFILL_SLOT``)."""
    from simpleloop.model_executor.forward_batch import ForwardMode

    sch, r, log = engine.scheduler, engine.runner, []
    forward, pieces, step = r.forward, r.prefill_pieces, r.stage.step if r.stage is not None else None

    def note(kind):
        log.append((kind, len(sch.running), kind == "p" and sch._last_kind is PrefillKind.REFILL_SLOT))

    def on_forward(fb, *a, **kw):
        note("p" if fb.forward_mode == ForwardMode.EXTEND else "d")
        return forward(fb, *a, **kw)

    def on_pieces(fb):
        split = pieces(fb)
        if split is not None:
            launch = split.launch

            def on_launch():
                note("p")
                return launch()

            split.launch = on_launch
        return split

    r.forward, r.prefill_pieces = on_forward, on_pieces
    if step is not None:
        def on_step(*a, **kw):
            note("s")
            return step(*a, **kw)

        r.stage.step = on_step
    return log


def _back_to_back(log) -> tuple[int, int, int]:
    """(prefill launches while requests decode, the refill slots' among them, those right behind another prefill
    launch). A fill from an empty engine (nothing running) is not a refill: its forwards may follow one another."""
    decoding, prev, during, refills, adjacent = False, None, 0, 0, 0
    for kind, running, refill in log:
        if kind in "ds":
            decoding = True
        elif not running:
            decoding = False
        elif decoding:
            during += 1
            refills += refill
            adjacent += refill and prev == "p"
        prev = kind
    return during, refills, adjacent


# a batch bound whose waves refill a few slots at a time: forwards of one or two prompts (pack), a refill gate of 2
REFILL = dict(max_loops=3, max_running_requests=8, prefill_pack_tokens=8, prefill_refill_min=2)
REFILL_DEPTHS = [3, 1, 2, 1] * 4


@pytest.mark.parametrize("depths", [REFILL_DEPTHS, [3, 1] * 8])
@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("schedule", ["sync", *SCHEDULES])
def test_refills_beside_stage_steps_take_a_slot_each(tiny_dense, schedule, overlap, depths):
    """An offline batch of equal output lengths over a bound of 8: with sync steps every request of a wave ends in
    the same step, and the next wave's prefills run with nothing decoding. With stage steps the depth-1 requests end
    first, and their slots are refilled while the deeper ones decode: each refill forward then takes a slot of its own,
    the decoding requests a step behind it (``PrefillKind.REFILL_SLOT``), and in the decode pipeline it runs a loop at
    a time, a step between its pieces (``Scheduler._advance_pieces``): never two prefill launches in a row. The first
    fill keeps its forwards back to back. With depths 3 and 1 only, the depth-3 requests decode alone in sync steps
    once the depth-1 ones are gone, and their refills (of both depths) take slots too. Every token is the dense
    oracle's; every row comes back."""
    prompts = random_prompts(len(depths), 6, 10, seed=3)
    engine = _engine(tiny_dense, disable_overlap_schedule=not overlap, **REFILL,
                     **({} if schedule == "sync" else SCHEDULES[schedule]))
    sch = engine.scheduler
    log = _forwards(engine)
    reqs = _reqs(engine, prompts, depths, [{"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True}]
                 * len(prompts))
    for q in reqs:
        sch.add_request(q)
    _drain(sch, reqs)
    during, refills, adjacent = _back_to_back(log)
    if schedule == "sync":
        assert during == 0
    else:  # (in the decode pipeline a refill forward of depths 1-3 runs in up to three pieces, one loop each)
        assert refills >= (6 if overlap else 3) and refills == during and adjacent == 0, "".join(k for k, *_ in log)
    assert [k for k, *_ in log[:3]] == ["p"] * 3  # (the first fill)
    assert all(len(q.output_ids) == 10 for q in reqs)
    _check_oracle_reqs(engine, reqs)
    _no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_refill_larger_than_one_forward_goes_on_to_the_last_free_slot(tiny_dense, schedule, overlap, monkeypatch):
    """Four slots freed at once behind a refill gate of 4 (``prefill_refill_min``), refilled by forwards of one prompt:
    once started the refill goes on to the last free slot, a step of the decoding requests between its forwards, and
    does not wait for four free slots again (``Scheduler._defer_refill``). The refills need the bound of 8 full before
    any of them ends. (Without the gate's time limit, which would let the rest of the refill in as well at so small a bound.)"""
    monkeypatch.setattr("simpleloop.managers.scheduler.REFILL_IDLE_STEPS", 1000)
    engine = _engine(tiny_dense, max_loops=3, max_running_requests=8, prefill_pack_tokens=8, prefill_refill_min=4,
                     disable_overlap_schedule=not overlap, **SCHEDULES[schedule])
    sch = engine.scheduler
    log = _forwards(engine)
    prompts = random_prompts(16, 10, 10, seed=5)
    reqs = _reqs(engine, prompts, [3] * 4 + [1] * 4 + [2] * 8,
                 [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True} for n in (60,) * 4 + (4,) * 4 + (24,) * 8])
    for q in reqs:
        sch.add_request(q)
    while not any(refill for *_, refill in log):
        sch.step()
    while not any(q.finished for q in reqs[8:]) and len(sch.running) < 8:
        sch.step()
    assert len(sch.running) == 8 and not any(q.finished for q in reqs[8:]), "".join(k for k, *_ in log)
    _drain(sch, reqs)
    assert _back_to_back(log)[2] == 0, "".join(k for k, *_ in log)
    _check_oracle_reqs(engine, reqs)
    _no_leak(engine)


@pytest.mark.parametrize("side", [False, True])
def test_a_refill_forward_that_brings_other_depths_takes_a_slot_on_the_backlog_pipeline(tiny_dense, side):
    """A refill whose first forward keeps the running requests' one depth (sync's refill: launched behind the decode
    step in flight, the next forward admitted on the backlog pipeline) and whose next forward brings another depth:
    that forward takes a slot of its own (``PrefillKind.REFILL_SLOT``) where the backlog pipeline admitted it, not
    launched right behind the first: the decoding requests get a step before it and after it, never two prefill
    launches in a row while requests decode. Every token is the dense oracle's; every row comes back. (Forwards of one
    prompt, and room in the pool for the pipeline's early admission: one KV family of the whole pool.)"""
    engine = _engine(tiny_dense, max_loops=3, max_running_requests=8, prefill_pack_tokens=8, prefill_refill_min=2,
                     chunked_prefill_size=16, disable_windowed_kv=True, depth_schedule="carry", stage_side_stream=side)
    sch = engine.scheduler
    log = _forwards(engine)
    inside, slots = [False], []
    advance, launch_slot = sch._advance_backlog_prefill, sch._launch_slot

    def on_advance():
        inside[0] = True
        try:
            return advance()
        finally:
            inside[0] = False

    def on_slot(*a):
        slots.append(inside[0])
        return launch_slot(*a)

    sch._advance_backlog_prefill, sch._launch_slot = on_advance, on_slot
    prompts = random_prompts(12, 10, 10, seed=5)
    reqs = _reqs(engine, prompts, [3] * 9 + [1] * 3, [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True}
                                                      for n in (3,) * 4 + (12,) * 4 + (10,) * 4])
    for q in reqs:
        sch.add_request(q)
    _drain(sch, reqs)
    kinds = "".join(k for k, *_ in log)
    assert any(slots), ("no refill slot decided on the backlog pipeline", kinds)
    decoding, prev = False, None
    for kind, running, _ in log:
        if kind in "ds":
            decoding = True
        elif not running:
            decoding = False
        else:
            assert not (decoding and prev == "p"), kinds
        prev = kind
    _check_oracle_reqs(engine, reqs)
    _no_leak(engine)


@pytest.mark.parametrize("how", ["stop", "radix", "retract", "abort", "sample"])
@pytest.mark.parametrize("side", [False, True])
def test_refill_slots_with_stops_hits_retraction_and_aborts(tiny_dense, side, how):
    """Refill slots beside stage steps (``PrefillKind.REFILL_SLOT``, the workload of the test above) with requests that a
    stop token ends early (their tokens up to it those of the run without it), prompts behind a prefix cached at their
    depth, retraction under KV pressure, aborts (a request whose refill forward is in the middle of its pieces, a
    decoding one, a waiting one) and sampling (temperature 0.9: two engines with one seed draw the same tokens). No
    prefill launch right behind another in a refill (but where an abort or a retraction commits what is in flight);
    every token is the dense oracle's (log-probabilities only, when sampled); every row comes back."""
    prompts = random_prompts(len(REFILL_DEPTHS), 6, 10, seed=3)
    kw = dict(depth_schedule="carry", stage_side_stream=side, **REFILL)
    sp = {"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True}
    params = [dict(sp) for _ in prompts]
    if how == "radix":
        base = random_prompts(1, 12, 12, seed=2)[0]
        prompts = [base + p[:3] for p in prompts]
    elif how == "retract":
        kw.update(max_total_tokens=72, chunked_prefill_size=16, schedule_conservativeness=0.0)
    elif how == "sample":
        params = [dict(p, temperature=0.9, top_k=20) for p in params]
        kw["seed"] = 7

    def run(params):
        engine = _engine(tiny_dense, disable_radix_cache=how != "radix", **kw)
        sch = engine.scheduler
        if how == "radix":  # (the base cached at each depth)
            engine.generate(input_ids=[base] * 3, sampling_params=[dict(sp, max_new_tokens=2, num_loops=d)
                                                                   for d in (1, 2, 3)])
        log = _forwards(engine)
        reqs = _reqs(engine, prompts, REFILL_DEPTHS, params)
        for q in reqs:
            sch.add_request(q)
        aborted = []
        if how == "abort":  # (in the middle of a refill forward's pieces)
            for _ in range(400):
                sch.step()
                p = sch._inflight_prefill
                if p is not None and p.kind is Launch.PIECES:
                    break
            assert p is not None and p.kind is Launch.PIECES, "no refill forward in pieces"
            mid = next((q for q in sch.running if q.stage_phase), sch.running[0])
            aborted = [p.reqs[0], mid, sch.waiting[-1]]
            sch.abort(aborted)
        _drain(sch, reqs)
        _, refills, adjacent = _back_to_back(log)
        # (an abort or a retraction first commits what is in flight: a refill's pieces left run back to back)
        assert refills >= 1 and (adjacent == 0 or how in ("abort", "retract")), "".join(k for k, *_ in log)
        _no_leak(engine)
        return engine, reqs, aborted

    engine, reqs, aborted = run(params)
    if how == "stop":
        stops = {1: 2, 6: 4}  # (request: the index of its token that becomes its stop token)
        ref = [q.output_ids for q in reqs]
        engine, reqs, _ = run([dict(p, stop_token_ids=[ref[i][stops[i]]]) if i in stops else p
                               for i, p in enumerate(params)])
        for i, k in stops.items():
            want = ref[i][: ref[i].index(ref[i][k]) + 1]
            assert reqs[i].output_ids == want and reqs[i].finished_reason == "stop"
    elif how == "radix":
        assert all(q.cached_prefix_len > 0 for q in reqs)
    elif how == "retract":
        assert engine.scheduler.num_retractions > 0
    elif how == "abort":
        assert all(q.finished_reason == "abort" for q in aborted)
    elif how == "sample":
        assert [(q.output_ids, q.output_logprobs) for q in reqs] == [
            (q.output_ids, q.output_logprobs) for q in run(params)[1]]
    keep = [q for q in reqs if q not in aborted]
    assert all(len(q.output_ids) == 10 or q.finished_reason == "stop" for q in keep)
    _check_oracle_reqs(engine, reqs)


@pytest.mark.parametrize("device", _devices())
def test_prefill_pieces_give_the_forward_bit_for_bit(device, tiny_varloop):
    """``ModelRunner.prefill_pieces``: an eager prefill forward of depths 3, 2 and 1 launched a loop at a time, with
    an eager forward over another request between its pieces, gives the logits of ``ModelRunner.forward`` bit for
    bit; a forward of one loop has no pieces."""
    from simpleloop.managers.schedule_batch import build_forward_batch
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = _engine(tiny_varloop, device=device, max_loops=3, **({"dtype": "bfloat16"} if device == "cuda" else {}))
    r = engine.runner
    prompts = random_prompts(3, 6, 12, seed=17)
    reqs = [_req(i, p, d, r) for i, (p, d) in enumerate(zip(prompts, (3, 2, 1)))]
    for q in reqs:
        q.req_pool_idx = r.req_to_token_pool.alloc()
    fb = build_forward_batch(r, ForwardMode.EXTEND, reqs, [list(p) for p in prompts], sparse=True)
    want = r.forward(fb)
    split = r.prefill_pieces(fb)
    assert split is not None and split.loops == 3
    got = None
    for _ in range(3):
        assert got is None
        got = split.launch()
        # (between pieces: another eager forward over other requests, as a decode step's would be)
        other = _req(9, prompts[0][:4], 1, r)
        other.req_pool_idx = r.req_to_token_pool.alloc()
        r.forward(build_forward_batch(r, ForwardMode.EXTEND, [other], [prompts[0][:4]]))
    assert torch.equal(got, want)
    one = build_forward_batch(r, ForwardMode.EXTEND, reqs[2:], [list(prompts[2])], sparse=True)
    assert r.prefill_pieces(one) is None


@pytest.mark.parametrize("side", [False, True])
def test_refills_of_a_batch_of_one_depth_are_sync_bit_for_bit(tiny_dense, side):
    """Requests of one depth that end at different times over a bound of 4 (their slots refilled while the others
    decode): with ``carry`` the batch runs sync steps and refills as with ``sync`` (no refill slot: the decoding
    requests are at token boundaries), so every token and log-probability is sync's, bit for bit."""
    prompts = random_prompts(10, 6, 10, seed=8)
    params = [{"max_new_tokens": 5 + 3 * (i % 3), "temperature": 0.0, "return_logprob": True} for i in range(10)]
    outs = []
    for sched in ({}, dict(depth_schedule="carry", stage_side_stream=side)):
        engine = _engine(tiny_dense, max_loops=3, max_running_requests=4, prefill_pack_tokens=8, **sched)
        reqs = _reqs(engine, prompts, [2] * len(prompts), params)
        for q in reqs:
            engine.scheduler.add_request(q)
        _drain(engine.scheduler, reqs)
        if sched:
            assert engine.runner.stage.steps == 0
        outs.append([(q.output_ids, q.output_logprobs) for q in reqs])
        _no_leak(engine)
    assert outs[0] == outs[1]


def test_a_stopped_request_is_cached_with_a_row_per_token(tiny_varloop):
    """Requests of mixed depths that end at a stop token, whatever the step computed past it: a prompt that goes on from one of
    them finds its prompt and output in the prefix cache, as with sync. (The row of the stop token itself is there where a step
    behind had computed it: not for a request whose next token was in progress, as at depth 3 with a step per segment.)"""
    prompts, depths = random_prompts(6, 9, 14, seed=5), [1, 3, 2, 1, 3, 2]
    params = [{"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True, "num_loops": d} for d in depths]
    found = {}
    for name, kw in {"sync": {}, **SCHEDULES, "every": dict(SCHEDULES["carry_side"], stage_boundaries=None)}.items():
        def engine():
            return _engine(tiny_varloop, max_loops=3, max_running_requests=8, max_total_tokens=2048, max_context_len=256, **kw)
        ref = engine().generate(input_ids=prompts, sampling_params=params)
        e = engine()
        outs = e.generate(input_ids=prompts, sampling_params=[dict(p, stop_token_ids=[o["output_ids"][4 + i % 3]])
                                                              for i, (p, o) in enumerate(zip(params, ref))])
        found[name] = []
        for prompt, out, d in zip(prompts, outs, depths):
            whole = prompt + out["output_ids"]
            again = e.generate(input_ids=whole + [7, 3], sampling_params={"max_new_tokens": 1, "temperature": 0.0, "num_loops": d})
            found[name].append(again["meta_info"]["cached_tokens"] - len(whole))
    assert found["sync"] == found["carry_side"] == found["every"] == [0] * 6, found
    assert all(n == 0 or n == -1 and d == 3 for n, d in zip(found["carry"], depths)), found
