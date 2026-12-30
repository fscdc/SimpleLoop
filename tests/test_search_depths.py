"""The settings search on loads that mix depths (``python -m simpleloop.profile MODEL --depths ...``), on the CPU.

What is checked: the workloads give each request a depth in the asked proportions without moving the lengths or
arrivals, score an online load per depth (time per output token for ITL p50, each depth weighted by its share) and
queue the offline backlog as ``Engine.generate`` queues a call; the search offers ``batch_order`` only where the
requests' work differs, measures ``depth_schedule="carry"`` only for a load of several depths on a model with stage
steps, takes it only past the across-engine margin with the boundaries of the run that justified it, then builds the
later stages (not the confirmation) on it, and refuses depths beyond a fixed ``max_loops`` before starting anything;
trials switch ``stage_boundaries`` and ``batch_order`` between runs and refuse what they cannot run; records keep the
three settings, ``stage_boundaries`` only with ``depth_schedule``, nothing for a caller who chose the schedule or
an option stage steps depend on; the command line passes ``--depths`` on. Review 20: a resumed search measures again
a stage whose engine changed (a confirmation of other choices, a stage on the carry engine); carry is taken only
from a carry stage that ran in full with every workload and metric; a depth that got no token leaves its per-depth
metrics missing (not averaged away); an idle engine restarts the stage cycle as a fresh engine has it.
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace

import pytest

from conftest import CONFIGS, make_engine
from simpleloop.config import settings as machine_settings
from simpleloop.config.server_args import ServerArgs
from simpleloop.tuning import search, tuned
from simpleloop.tuning import workload as W
from simpleloop.utils.hf_config import HFConfig, load_hf_config
from test_autotune_search import RECORD, FakeTrials, _off, _on, _search, cache_dir  # noqa: F401 (fixture)


# ---------------------------------------------------------------- workloads
def test_depths_come_in_their_proportions_in_an_order_of_their_own():
    wl = W.Workload(kind="online", num_prompts=10, input_len=64, output_len=16, range_ratio=0.5, rate=10.0,
                    depths=[1, 1, 1, 1, 5])
    d = W.request_depths(wl, 10, seed=3)
    assert sorted(d) == [1] * 8 + [5] * 2 and d == W.request_depths(wl, 10, seed=3)
    assert len({tuple(W.request_depths(wl, 10, seed=s)) for s in range(6)}) > 1  # (shuffled by the seed)
    assert sorted(W.request_depths(W.Workload(kind="offline", num_prompts=7, depths=[1, 2]), 7, 0)) == [1] * 4 + [2] * 3
    assert W.request_depths(W.Workload(kind="offline", num_prompts=7), 7, 0) is None
    # the lengths and arrivals are those of the load without depths
    plain = W.Workload(**{**wl.as_dict(), "depths": None})
    assert W.make_requests(wl, 32000, seed=3) == W.make_requests(plain, 32000, seed=3)
    assert W.Workload.from_dict(wl.as_dict()).depths == [1, 1, 1, 1, 5] and "depths 1,1,1,1,5" in wl.describe()


def test_each_depth_is_measured_and_weighted_by_its_share():
    arrivals = [0.0, 0.0, 0.0, 0.0]
    times = [[1.0, 1.5, 2.0], [1.0, 2.0, 3.0], [2.0, 4.0], []]  # (the last request got no token)
    out = W._by_depth(arrivals, times, [1, 1, 5, 5])
    assert out["depths"] == {"1": 0.5, "5": 0.5}
    assert (out["d1.ttft_p50_ms"], out["d1.e2e_p50_ms"], out["d1.tpot_p50_ms"], out["d1.itl_p99_ms"]) == (1000, 2000, 500, 1000)
    assert (out["d5.ttft_p50_ms"], out["d5.e2e_p50_ms"], out["d5.tpot_p50_ms"]) == (2000, 4000, 2000)
    assert out["mix_e2e_p50_ms"] == pytest.approx(math.sqrt(2000 * 4000))
    # a depth none of whose requests got a token has no value, and neither has the mix (not a mean of the others)
    out = W._by_depth(arrivals, times, [1, 1, 5, 9])
    assert math.isnan(out["d9.e2e_p50_ms"]) and out["depths"]["9"] == 0.25 and math.isnan(out["mix_e2e_p50_ms"])
    assert out["mix_depths"] == 3
    assert set(W.MIX_METRICS) == {m[4:] for m in search.MIX_LAT_METRICS}


def test_the_offline_backlog_is_queued_as_a_generate_call_and_requests_carry_their_depth(monkeypatch):
    e = make_engine(CONFIGS["ouro"]())
    assert e.runner.max_loops >= 2
    seen, add = [], e.scheduler.add_request
    monkeypatch.setattr(e.scheduler, "add_request",
                        lambda q: (seen.append((q.sampling_params.max_new_tokens, q.num_loops)), add(q))[1])
    wl = W.Workload(kind="offline", num_prompts=8, input_len=8, output_len=8, range_ratio=0.25, depths=[1, 2])
    W.run(e, wl, seed=0)
    given = list(seen)
    assert [d for _, d in given] == W.request_depths(wl, 8, 0)
    longest = sorted(given, key=lambda x: -x[0] * (x[1] + 1))
    assert longest != given
    seen.clear()
    e.args.batch_order = "longest"
    W.run(e, wl, seed=0)
    assert seen == longest
    e.args.batch_order = "given"
    # online: each depth's latencies and their mix, time per token; a load of one depth has none of the mix
    on = W.run(e, W.Workload(kind="online", num_prompts=8, input_len=8, output_len=4, rate=1000.0, depths=[1, 2]), seed=0)
    assert on["depths"] == {"1": 0.5, "2": 0.5} and all(on[m] > 0 for m in search.MIX_LAT_METRICS)
    assert on["d1.e2e_p50_ms"] > 0 and on["d2.e2e_p50_ms"] > 0 and on["tpot_p50_ms"] > 0
    one = W.run(e, W.Workload(kind="online", num_prompts=4, input_len=8, output_len=4, rate=1000.0), seed=0)
    assert not any(m in one for m in search.MIX_LAT_METRICS) and "depths" not in one


def test_online_arrivals_that_find_a_deep_queue_join_a_backlog_as_the_server_has_them():
    """An arrival that finds more than ``burst_queue`` requests waiting (a quarter of the running bound) is part of a
    backlog, prefilled first in full batches, in the server (``EngineLoop``) and in the search's online driver alike:
    without it, a run near or past capacity measured interleaved prefills the server never runs (TML on
    B200: 3.8k tok/s against 14k)."""
    from simpleloop.entrypoints import engine_loop

    e = make_engine(CONFIGS["ouro"]())
    sch, burst = e.scheduler, engine_loop.burst_queue_of(e.args)
    assert burst == e.args.max_running_requests // 4 == 4
    (first,) = W._reqs(e, [[5, 6, 7]], [64], None)
    sch.add_request(first)
    sch.step()
    assert sch.running and not first.finished  # (requests decode when the load's arrivals come)
    seen, add = [], sch.add_request
    sch.add_request = lambda q: (add(q), seen.append(q))[0]
    try:
        W._online(e, [[9, 10, 11]] * 10, [4] * 10, None, [0.0] * 10)
    finally:
        del sch.add_request
    # the first ``burst`` find at most that many waiting: arrivals, interleaved; the rest found a deep queue
    assert [q.backlog for q in seen] == [False] * burst + [True] * (10 - burst)
    assert all(q.finished for q in seen)


# ---------------------------------------------------------------- scores
def test_every_run_starts_with_an_empty_prefix_cache(monkeypatch):
    """Runs of random prompts never hit each other's prompts, but left in the cache they slow later runs: every run (the
    warm-up's and the rate probe's too) starts with the cache emptied."""
    e = make_engine(CONFIGS["ouro"]())
    seen, offline = [], W._offline
    monkeypatch.setattr(W, "_offline", lambda engine, *a: (seen.append(engine.scheduler.tree_cache.evictable_size()),
                                                           offline(engine, *a))[1])
    W.run(e, W.Workload(kind="online", num_prompts=4, input_len=8, output_len=3, rate=1000.0), seed=0)
    assert e.scheduler.tree_cache.evictable_size() > 0  # (the online run's prompts were kept)
    W.run(e, W.Workload(kind="offline", num_prompts=4, input_len=8, output_len=3), seed=1)
    W.run(e, W.Workload(kind="offline", num_prompts=4, input_len=8, output_len=3), seed=2)
    assert seen == [0, 0]


def test_a_depth_that_got_no_token_is_missing_not_averaged_away():
    """A depth whose requests got no token (or one token each: no time per token) has no per-depth value: the
    share-weighted mean is NaN, not the mean of the other depths, so a run that starved its deep requests neither scores
    better than one that served them nor passes a confirmation."""
    served = W._by_depth([0.0] * 4, [[1.0, 2.0], [1.0, 2.0], [5.0, 9.0], [5.0, 9.0]], [1, 1, 5, 5])
    starved = W._by_depth([0.0] * 4, [[1.0, 2.0], [1.0, 2.0], [], []], [1, 1, 5, 5])
    assert all(math.isnan(starved[f"mix_{m}"]) for m in W.MIX_METRICS) and starved["mix_depths"] == 2
    one = W._by_depth([0.0] * 4, [[1.0], [1.0], [5.0, 9.0], [5.0, 9.0]], [1, 1, 5, 5])
    assert math.isnan(one["mix_tpot_p50_ms"]) and one["mix_e2e_p50_ms"] > 0
    # (without its deep requests the starved run's latencies over all requests look better)
    base, cand = {"online": {**_on(20, 5, 1000), **served}}, {"online": {**_on(10, 5, 500), **starved}}
    assert search.lat_metrics(served, starved) is search.MIX_LAT_METRICS
    assert search.score(cand, base, "latency") == 0.0
    # pooled runs drop the missing values: still scored per depth (``mix_depths``), not over all requests
    assert search.score(search.pooled([cand]), search.pooled([base]), "latency") == 0.0
    assert "chosen: online latencies" in search.missing_metrics([cand], [base], "latency")


def _mix(ttft, tpot, e2e, itl50):
    return {**_on(ttft, 5.0, e2e), "itl_p50_ms": itl50, "mix_ttft_p50_ms": ttft, "mix_ttft_p90_ms": 2 * ttft,
            "mix_tpot_p50_ms": tpot, "mix_itl_p99_ms": 3 * tpot, "mix_e2e_p50_ms": e2e}


def test_a_mixed_load_scores_per_depth_and_a_single_depth_as_before():
    # (stage steps commit a shallow request's tokens together: its ITL p50 is 0 and must not count)
    base, cand = {"online": _mix(20, 5.0, 1000, itl50=5.0)}, {"online": _mix(20, 2.5, 500, itl50=0.0)}
    assert search.lat_metrics(cand["online"], base["online"]) is search.MIX_LAT_METRICS
    assert search.score(cand, base, "latency") == pytest.approx(3 / 5 * math.log(2))
    text = search.describe_change(cand, base, "latency")
    assert "TPOT P50 2.5 vs 5.0 ms" in text and "by share" in text and "ITL P50" not in text
    assert search.missing_metrics([cand], [base], "latency") == []
    assert search.missing_metrics([{"online": {"mix_ttft_p50_ms": 0.0}}], [base], "latency") == ["chosen: online latencies"]
    one_b, one_c = {"online": _on(20, 5, 1000)}, {"online": _on(10, 2.5, 500)}
    assert search.lat_metrics(one_c["online"], base["online"]) is search.LAT_METRICS
    assert search.lat_metrics() is search.LAT_METRICS
    assert search.score(one_c, one_b, "latency") == pytest.approx(math.log(2))
    assert "ITL P50" in search.describe_change(one_c, one_b, "latency")


# ---------------------------------------------------------------- the search
class Recording(FakeTrials):
    """``FakeTrials`` that keeps each stage's engine arguments, and can skip some labels' runs in one stage."""

    def __init__(self, *a, skip=None, **k):
        super().__init__(*a, **k)
        self.engines, self.skip = {}, skip or {}

    def __call__(self, s, spec_path, out, name, env):
        with open(spec_path) as f:
            self.engines[name] = json.load(f)["engine"]
        lines = super().__call__(s, spec_path, out, name, env)
        drop = self.skip.get(name, ())
        return [{"type": "skipped", "id": ln["id"], "label": ln["label"], "variant": ln["variant"], "why": "fake"}
                if ln["type"] == "run" and ln["label"] in drop else ln for ln in lines]


def _sched(carry=0.8, auto=1.0, side64=1.0):
    """Metrics where carry engines take ``carry`` of the time (``auto`` more at stage_boundaries=auto) and sync engines
    ``side64`` with prefill_side_max_running=64."""
    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f = carry * (auto if eng.get("stage_boundaries") == "auto" else 1.0)
        elif eng.get("prefill_side_max_running") == 64:
            f = side64
        if wl == "offline":
            return _off(1000.0 / f, peak=eng.get("max_running_requests", 256))
        return _on(20 * f, 5 * f, 1000 * f)
    return m


MIXED = [1, 1, 1, 1, 5]


def test_batch_order_is_offered_only_where_the_work_differs(tmp_path, monkeypatch):
    def labels(name, **kw):
        s = _search(tmp_path / name, monkeypatch, FakeTrials(_sched()), goal="throughput", validated="B200", **kw)
        return [v[0] for v in s._default_variants()["side"]]

    prompts = tmp_path / "p.json"
    prompts.write_text(json.dumps({"prompts": [[1, 2, 3]]}))
    assert "batch_order=longest" not in labels("plain")
    assert "batch_order=longest" not in labels("one", depths=[3, 3])
    assert "batch_order=longest" in labels("ratio", range_ratio=0.5)
    assert "batch_order=longest" in labels("mixed", depths=[1, 5])
    assert "batch_order=longest" in labels("file", prompts_file=str(prompts))


def test_carry_is_taken_and_the_confirmation_compares_it_with_sync(tmp_path, monkeypatch):
    fake = Recording(_sched(carry=0.8, auto=0.8, side64=0.85), skip={"schedule-carry": {"prefill_side_max_running=64"}})
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    assert fake.calls == ["default", "schedule-carry", "confirm-default-0", "confirm-chosen-0"]
    assert fake.engines["schedule-carry"]["depth_schedule"] == "carry"
    assert r["confirmation"]["accepted"] and r["settings"]["depth_schedule"] == "carry"
    assert r["settings"]["stage_boundaries"] == "auto" and {"depth_schedule", "stage_boundaries"} <= set(r["changed"])
    # the default stage's choice was measured with sync steps: it gives way, and the carry stage did not measure it
    assert "prefill_side_max_running" not in r["changed"]
    assert fake.engines["confirm-chosen-0"]["depth_schedule"] == "carry"
    assert fake.engines["confirm-chosen-0"]["stage_boundaries"] == "auto"
    assert "depth_schedule" not in fake.engines["confirm-default-0"]


@pytest.mark.parametrize("auto,want", [(0.99, "auto"), (1.05, 2)])
def test_the_boundaries_are_those_of_the_run_that_justified_carry(tmp_path, monkeypatch, auto, want):
    """Auto 1% ahead of two boundaries inside the carry engine (below the margin there) but the best carry run against
    sync: the confirmed engine runs auto. Where two boundaries were the best, the carry engine's own verdict stands."""
    fake = Recording(_sched(carry=0.8, auto=auto))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    assert r["settings"]["depth_schedule"] == "carry" and r["settings"].get("stage_boundaries", 2) == want
    assert fake.engines["confirm-chosen-0"].get("stage_boundaries", 2) == want  # (the fake's args leave 2 unnamed)
    if want == "auto":
        assert "across engines" in r["evidence"]["stage_boundaries"] and "stage_boundaries" in r["changed"]
    else:
        assert "stage_boundaries" not in r["changed"]


@pytest.mark.parametrize("gain", [1 / 0.99, 1.025])
def test_carry_needs_the_margin_across_engines(tmp_path, monkeypatch, gain):
    """Latency's margin is 2%; across engines 1.5 times that."""
    fake = Recording(_sched(carry=1 / gain))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    assert fake.calls == ["default", "schedule-carry"] and r["changed"] == []
    assert r["settings"]["depth_schedule"] == "sync" and "kept sync" in r["evidence"]["depth_schedule"]


@pytest.mark.parametrize("why", ["one depth", "no depths", "fixed", "fixed boundaries", "no stage steps", "carry already"])
def test_the_schedule_is_measured_only_where_it_can_matter(tmp_path, monkeypatch, why):
    kw = {"one depth": dict(depths=[3, 3]), "no depths": {}, "fixed": dict(depths=MIXED, engine_args={"depth_schedule": "sync"}),
          "fixed boundaries": dict(depths=MIXED, engine_args={"stage_boundaries": 3}),
          "no stage steps": dict(depths=MIXED), "carry already": dict(depths=MIXED)}[why]
    facts = {"no stage steps": {"stage_blocker": "Ouro has no mixed-stage loop pass"},
             "carry already": {"depth_schedule": "carry"}}.get(why)
    fake = Recording(_sched(carry=0.5), facts=facts)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", **kw).run()
    assert "schedule-carry" not in fake.calls and "depth_schedule" not in r["changed"]


def test_the_later_stages_build_on_the_carry_engine(tmp_path, monkeypatch):
    fake = Recording(_sched(carry=0.8))
    r = _search(tmp_path, monkeypatch, fake, goal="balanced", mode="thorough", depths=MIXED, input_len=256).run()
    later = [n for n in fake.calls if n not in ("default", "schedule-carry") and not n.startswith("confirm")]
    assert {"bound", "backend", "chunk-graphs"} <= set(later) and any(n.startswith("layout-") for n in later)
    assert all(fake.engines[n]["depth_schedule"] == "carry" for n in later)
    assert "depth_schedule" not in fake.engines["confirm-default-0"] and r["settings"]["depth_schedule"] == "carry"
    assert all(fake.engines[n]["depth_schedule"] == "carry" for n in fake.calls if n.startswith("confirm-chosen"))


def test_a_default_engine_that_runs_nothing_stops_the_search_with_its_error(tmp_path, monkeypatch):
    plain = FakeTrials(_sched())

    def broken(s, spec_path, out, name, env):
        lines = [ln for ln in plain(s, spec_path, out, name, env) if ln["type"] in ("engine", "resolved")]
        return lines + [{"type": "error", "stage": "run", "error": "ValueError: the workload's depths reach 5"}]

    s = _search(tmp_path, monkeypatch, broken, goal="latency", validated="B200", depths=MIXED)
    with pytest.raises(RuntimeError, match="ran nothing: ValueError: the workload's depths reach 5"):
        s.run()


def test_depths_beyond_a_fixed_max_loops_are_refused_before_any_engine(tmp_path, monkeypatch):
    fake = Recording(_sched())
    with pytest.raises(ValueError, match=re.escape("--set max_loops=5")):
        _search(tmp_path, monkeypatch, fake, goal="latency", depths=MIXED, engine_args={"max_loops": 3})
    assert fake.calls == []
    _search(tmp_path / "ok", monkeypatch, fake, goal="latency", depths=MIXED, engine_args={"max_loops": 5})


def test_the_journal_belongs_to_its_depths(tmp_path, monkeypatch):
    msgs = []
    a = _search(tmp_path, monkeypatch, FakeTrials(_sched()), goal="latency", depths=[1, 5])
    assert a._ident()["depths"] == [1, 5] and a.workloads()["online"]["depths"] == [1, 5]
    assert "depths" not in _search(tmp_path / "b", monkeypatch, FakeTrials(_sched()), goal="latency")._ident()
    a.j["stages"]["default"] = {"complete": True}
    a._save()
    c = _search(tmp_path, monkeypatch, FakeTrials(_sched()), goal="latency", depths=[1, 1, 5], log=msgs.append)
    assert c.j["stages"] == {} and any("depths" in m and "another search" in m for m in msgs)
    for bad in ([], [0, 1], [1.5]):
        with pytest.raises(ValueError, match="depths"):
            _search(tmp_path / "x", monkeypatch, FakeTrials(_sched()), goal="latency", depths=bad)


class Cut(Recording):
    """``Recording`` whose named stages are cut short once (a trial that timed out): those labels' runs and the
    ``end`` line dropped."""

    def __init__(self, *a, cut=None, **k):
        super().__init__(*a, **k)
        self.cut = dict(cut or {})

    def __call__(self, s, spec_path, out, name, env):
        lines = super().__call__(s, spec_path, out, name, env)
        drop = self.cut.pop(name, None)
        if drop is None:
            return lines
        return [ln for ln in lines if ln["type"] != "end" and not (ln["type"] == "run" and ln["label"] in drop)]


def test_a_resumed_search_measures_again_a_stage_of_another_engine(tmp_path, monkeypatch):
    """Run 1: the carry stage is cut short (its auto runs lost): sync kept, side64 confirmed. Run 2, the same search: the
    carry stage ends and carry + auto wins; the confirmation of run 1 ran other choices, so its chosen engine is measured
    again (the default engine's, unchanged, is kept)."""
    m = _sched(carry=0.99, auto=0.8, side64=0.9)
    r1 = _search(tmp_path, monkeypatch, Cut(m, cut={"schedule-carry": {"stage_boundaries=auto"}}), goal="latency",
                 validated="B200", depths=MIXED).run()
    assert r1["changed"] == ["prefill_side_max_running"]
    f2 = Recording(m)
    s2 = _search(tmp_path, monkeypatch, f2, goal="latency", validated="B200", depths=MIXED)
    r2 = s2.run()
    assert f2.calls == ["schedule-carry", "confirm-chosen-0"]
    assert s2.j["stages"]["confirm-chosen-0"]["engine"] == {"depth_schedule": "carry", "stage_boundaries": "auto"}
    assert r2["confirmation"]["accepted"] and r2["settings"]["depth_schedule"] == "carry"


def test_a_resumed_stage_on_the_carry_engine_does_not_continue_runs_of_sync(tmp_path, monkeypatch):
    """Balanced: run 1 keeps sync (carry stage cut short) and its bound stage is cut short too, with a sync engine. Run 2
    takes carry: the bound stage is measured afresh on the carry engine, not continued from the sync engine's runs."""
    m = _sched(carry=0.99, auto=0.8)
    f1 = Cut(m, cut={"schedule-carry": {"stage_boundaries=auto"}, "bound": {"max_running_requests=256"}})
    _search(tmp_path, monkeypatch, f1, goal="balanced", validated="B200", depths=MIXED, input_len=256).run()
    assert "depth_schedule" not in f1.engines["bound"]
    f2 = Recording(m)
    s2 = _search(tmp_path, monkeypatch, f2, goal="balanced", validated="B200", depths=MIXED, input_len=256)
    s2.run()
    st = s2.j["stages"]["bound"]
    assert s2.j["result"]["settings"]["depth_schedule"] == "carry" and f2.engines["bound"]["depth_schedule"] == "carry"
    assert st["engine"]["depth_schedule"] == "carry" and st["complete"]
    with open(tmp_path / "w" / "bound.spec.json") as f:
        assert json.load(f)["done"] == []  # (nothing of the sync engine's runs kept)


def test_carry_is_taken_only_from_a_carry_stage_that_ran_in_full(tmp_path, monkeypatch):
    """A carry engine that fails in its online runs: screened on its offline runs alone carry would win, drop the
    default stage's choices and fail its confirmation, losing them. It is not taken; the default stage's choice stands."""
    m = _sched(carry=0.8, auto=1.0, side64=0.85)
    fake = Recording(m)

    def broken(s, spec_path, out, name, env):
        lines = fake(s, spec_path, out, name, env)
        if fake.engines[name].get("depth_schedule") != "carry":
            return lines
        keep = []
        for ln in lines:
            if ln["type"] == "run" and ln["id"].split(":")[-2] == "online" or ln["type"] == "end":
                keep.append({"type": "error", "stage": "run", "error": "RuntimeError: fake carry crash"})
                break
            keep.append(ln)
        return keep

    r = _search(tmp_path, monkeypatch, broken, goal="balanced", validated="B200", depths=MIXED).run()
    assert r["settings"].get("depth_schedule", "sync") == "sync" and "depth_schedule" not in r["changed"]
    assert "prefill_side_max_running" in r["changed"] and r["confirmation"]["accepted"]
    assert "ended early" in r["evidence"]["depth_schedule"] and "fake carry crash" in r["evidence"]["depth_schedule"]


def test_a_carry_configuration_missing_a_workload_does_not_justify_carry(tmp_path, monkeypatch):
    """Balanced: the auto variant's online runs did not run, its offline runs are far ahead. Carry may still be taken
    (on its two-boundary runs, measured in full), but not on the evidence of a configuration that lacks a workload."""
    m = _sched(carry=0.85, auto=0.7)
    fake = Recording(m)

    def no_online_auto(s, spec_path, out, name, env):
        return [{"type": "skipped", "id": ln["id"], "label": ln["label"], "variant": ln["variant"], "why": "fake"}
                if ln["type"] == "run" and ln["label"] == "stage_boundaries=auto" and ln["id"].split(":")[-2] == "online"
                else ln for ln in fake(s, spec_path, out, name, env)]

    msgs = []
    r = _search(tmp_path, monkeypatch, no_online_auto, goal="balanced", validated="B200", depths=MIXED,
                log=msgs.append).run()
    assert r["settings"]["depth_schedule"] == "carry"
    ev = r["evidence"]["depth_schedule"]
    assert "carry (default sync): carry +" in ev and "stage_boundaries=auto +" not in ev
    assert any("stage_boundaries=auto: not measured in full" in x for x in msgs)


def test_a_noisy_carry_engine_needs_more(tmp_path, monkeypatch):
    """The across-engine need counts the noise of both engines' repeated runs: a carry engine whose baseline runs swing
    by 30% is not taken on a 10% mean gain the steady default engine alone would let through."""
    swing = iter([0.75, 1.05] * 50)

    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f = 0.9 if "stage_boundaries" in eng else next(swing)
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    r = _search(tmp_path, monkeypatch, Recording(m), goal="latency", validated="B200", depths=MIXED).run()
    assert r["settings"].get("depth_schedule", "sync") == "sync" and "kept sync" in r["evidence"]["depth_schedule"]


def test_the_schedule_is_left_to_the_parallel_layout(tmp_path, monkeypatch):
    """With several GPUs the search compares tensor parallelism and the layer split (neither runs stage steps)."""
    fake = Recording(_sched(carry=0.5))
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", gpus=2, depths=MIXED)
    s.hw["peers"] = {"pairs": [{"from": 0, "to": 1, "peer_access": True}, {"from": 1, "to": 0, "peer_access": True}]}
    r = s.run()
    assert "schedule-carry" not in fake.calls and "depth_schedule" not in r["changed"]


def test_a_carry_engine_that_does_not_start_leaves_sync_with_its_reason(tmp_path, monkeypatch):
    fake = Recording(_sched(carry=0.5))
    fake.fail = {"schedule-carry"}
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    assert "did not start" in r["evidence"]["depth_schedule"] and "depth_schedule" not in r["changed"]


def test_the_boundaries_are_decided_once(tmp_path, monkeypatch):
    msgs = []
    r = _search(tmp_path, monkeypatch, Recording(_sched(carry=0.8, auto=0.99)), goal="latency", validated="B200",
                depths=MIXED, log=msgs.append).run()
    said = [x for x in msgs if x.lstrip().startswith("stage_boundaries:")]
    assert len(said) == 1 and r["settings"]["stage_boundaries"] == "auto" and "across engines" in said[0]


def test_a_layout_change_drops_the_carry_engine_s_queue_choices(tmp_path, monkeypatch):
    """The other prefill layout's engine decides its own queue rules: a layout change drops the queue choices of the base
    engine, the carry engine's as the default engine's."""
    def m(stage, eng, wl):
        f = (0.8 if eng.get("depth_schedule") == "carry" else 1.0) * (0.9 if eng.get("prefill_side_max_running") == 64
                                                                      else 1.0) * (0.8 if eng.get("prefill_mixed_step") else 1.0)
        return _off(1000.0 / f, peak=eng.get("max_running_requests", 256)) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    r0 = _search(tmp_path / "a", monkeypatch, Recording(m), goal="latency").run()
    r1 = _search(tmp_path / "b", monkeypatch, Recording(m), goal="latency", depths=MIXED).run()
    assert "prefill_mixed_step" in r0["changed"] and "prefill_side_max_running" not in r0["changed"]
    assert {"prefill_mixed_step", "depth_schedule"} <= set(r1["changed"]) and "prefill_side_max_running" not in r1["changed"]


@pytest.mark.parametrize("gain,want", [(1.0, 0.95), (0.05, 0.85)])
def test_the_memory_stage_builds_on_the_carry_engine(tmp_path, monkeypatch, gain, want):
    """Once carry is chosen the memory stage reads the carry engine's headroom (only the carry engine has room for a
    larger pool here), runs carry engines, and measures the larger pool against the carry engine: a gain of 0.5% over
    it is not taken, whatever it is over the sync engine."""
    def m(stage, eng, wl):
        carry = eng.get("depth_schedule") == "carry"
        frac = eng.get("mem_fraction_static", 0.85)
        out = _off(1000.0 * (1 + gain * (frac - 0.85)) / (0.8 if carry else 1.0), peak=200 if frac < 0.9 else 230)
        out["free_gib_after"] = 20.0 if carry else 5.0
        return out if wl == "offline" else _on(20, 5)

    fake = Recording(m, facts={"kv_tokens": 256_000, "kv_bytes_per_token": 2 ** 20 // 2})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert fake.engines["memory"]["depth_schedule"] == "carry" and r["settings"]["mem_fraction_static"] == want
    assert r["settings"]["depth_schedule"] == "carry" and r["confirmation"]["accepted"]


def test_narrow_choices_are_tested_on_their_own_weakest_first(tmp_path, monkeypatch):
    """Round 24 (TML, B200, throughput): carry +43% confirmed a running bound of 384 taken at +5.9% against +5.8% needed
    in an engine built for 512; on its own it was -2.5..+2.9%. Here the bound helps only inside the bound stage's engine
    (it costs 0.5% in an engine of its own) and batch_order=longest helps by 1.5% everywhere (both narrow, carry clear):
    the bound, the weakest, is measured first against the set without it and dropped; batch_order is then measured
    against the set left (with the bound it would add only 1.0%) and stays; the record is that set, with its own engines'
    gain."""
    def m(stage, eng, wl):
        f = 0.7 if eng.get("depth_schedule") == "carry" else 1.0
        if eng.get("batch_order") == "longest":
            f /= 1.015
        if stage == "bound":  # (the stage's engine is built for 512)
            f /= {384: 1.012, 512: 1.004}.get(eng.get("max_running_requests"), 1.0)
        elif eng.get("max_running_requests") == 384:  # (in an engine of its own it costs 0.5%)
            f *= 1.005
        return _off(1000.0 / f, peak=eng.get("max_running_requests", 256)) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert fake.calls == ["default", "schedule-carry", "bound", "confirm-default-0", "confirm-chosen-0",
                          "confirm-without-bound-0", "confirm-without-batch_order-0"]
    assert fake.engines["confirm-chosen-0"]["max_running_requests"] == 384
    assert "max_running_requests" not in fake.engines["confirm-without-bound-0"]
    assert fake.engines["confirm-without-bound-0"]["batch_order"] == "longest"
    assert "batch_order" not in fake.engines["confirm-without-batch_order-0"]
    assert fake.engines["confirm-without-batch_order-0"]["depth_schedule"] == "carry"
    assert r["confirmation"]["accepted"] and r["changed"] == ["batch_order", "depth_schedule"]
    assert r["settings"]["max_running_requests"] == 256 and r["settings"]["cuda_graph_max_bs"] == 256
    bound, order = r["confirmation"]["on_their_own"]
    assert (bound["group"], bound["kept"], order["group"], order["kept"]) == ("bound", False, "batch_order", True)
    assert "engine built for a bound of 512" in bound["why"] and order["gain"] == pytest.approx(math.log(1.015))
    assert r["confirmation"]["gain"] == pytest.approx(math.log(1.015 / 0.7))
    # (measured against the set without the bound, batch_order adds its 1.5%; against the set with it, 1.0%: not enough)
    assert r["confirmation"]["gain_together"] == pytest.approx(math.log(1.015 / 0.7 / 1.005), abs=1e-4)  # (4 places)
    assert "kept 256" in r["evidence"]["max_running_requests"] and "not confirmed on its own" in r["summary"]
    assert "max_running_requests" not in search.stored_settings(SimpleNamespace(engine_args={}), r)


def test_narrow_carry_gives_way_and_what_was_measured_on_it_must_hold_without_it(tmp_path, monkeypatch):
    """Carry (with auto boundaries) taken narrowly (+3.2% across engines against +3.0% needed: latency's margin times 1.5)
    adds less than the margin in fresh engines (+1.7%): it is dropped with the boundaries that follow it; a queue knob the
    carry engine chose was measured beside carry, so it is tested on its own against the set left (nothing: the
    confirmation's default engines, no engine more) and stays on that measurement."""
    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f = (0.98 if stage == "schedule-carry" else 0.995) * (0.988 if eng.get("stage_boundaries") == "auto" else 1.0)
        if eng.get("prefill_side_max_running") == 64:
            f *= 0.9
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    assert fake.calls[:4] == ["default", "schedule-carry", "confirm-default-0", "confirm-chosen-0"]
    assert fake.engines["confirm-chosen-0"]["stage_boundaries"] == "auto"
    without = fake.engines[fake.calls[4]]
    assert fake.calls[4:] == ["confirm-without-depth_schedule-0"]
    assert {k: v for k, v in without.items() if k != "skip_tokenizer_init"} == {"prefill_side_max_running": 64}
    assert r["changed"] == ["prefill_side_max_running"] and r["confirmation"]["accepted"]
    assert r["settings"].get("depth_schedule", "sync") == "sync" and r["settings"].get("stage_boundaries", 2) == 2
    f, g = r["confirmation"]["on_their_own"]
    assert f["settings"] == ["depth_schedule", "stage_boundaries"] and not f["kept"]
    assert g["settings"] == ["prefill_side_max_running"] and g["kept"] and g["lost"] == ["depth_schedule"]
    assert g["beside"] == [] and g["gain"] == pytest.approx(-math.log(0.9))
    assert "on its own +10.5% against the set without it (the defaults)" in r["evidence"]["prefill_side_max_running"]


def test_a_dropped_choice_takes_the_settings_that_run_only_beside_it():
    cur = {"depth_schedule": "carry", "stage_boundaries": "auto", "batch_order": "longest", "max_running_requests": 384,
           "cuda_graph_max_bs": 384, "prefill_refill_min": 48}
    assert search.dropped_with(["depth_schedule"], cur) == ["depth_schedule", "stage_boundaries"]
    # (a refill gate chosen in the default engine was measured at the default bound: it does not go with a larger one)
    assert search.dropped_with(["max_running_requests", "cuda_graph_max_bs"], cur) == ["max_running_requests",
                                                                                     "cuda_graph_max_bs"]
    assert search.dropped_with(["batch_order"], cur) == ["batch_order"]


def test_boundaries_chosen_inside_the_carry_engine_go_with_carry(tmp_path, monkeypatch):
    """Balanced: carry at two boundaries is taken narrowly (+2.4% against +2.25% across engines); auto, whose online runs
    did not run, is then chosen inside the carry engine on its offline runs (its own group); batch_order=longest is a clear
    gain everywhere. In fresh engines carry adds 0.5%: it is dropped, and auto with it (an engine without carry does not
    run stage boundaries); the set left is batch_order alone, measured by its own engine."""
    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f = math.exp(-0.024) if stage == "schedule-carry" else 0.995
            if eng.get("stage_boundaries") == "auto" and stage == "schedule-carry":
                f *= 0.8
        if eng.get("batch_order") == "longest" and wl == "offline":
            f /= 1.05
        return _off(1000.0 / f, peak=eng.get("max_running_requests", 256)) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)

    def no_online_auto(s, spec_path, out, name, env):
        return [{"type": "skipped", "id": ln["id"], "label": ln["label"], "variant": ln["variant"], "why": "fake"}
                if ln["type"] == "run" and ln["label"] == "stage_boundaries=auto" and ln["id"].split(":")[-2] == "online"
                else ln for ln in fake(s, spec_path, out, name, env)]

    msgs = []
    r = _search(tmp_path, monkeypatch, no_online_auto, goal="balanced", validated="B200", depths=MIXED,
                log=msgs.append).run()
    assert fake.engines["confirm-chosen-0"]["stage_boundaries"] == "auto"
    assert any(x.lstrip().startswith("stage_boundaries: auto") and "in one engine" in x for x in msgs)  # (its own group)
    # (batch_order, half the balanced score, is narrow too: tested next against the set left, nothing, and kept)
    f, g = r["confirmation"]["on_their_own"]
    assert f["group"] == "depth_schedule" and f["settings"] == ["depth_schedule", "stage_boundaries"] and not f["kept"]
    assert g["group"] == "batch_order" and g["kept"]
    without = {k: v for k, v in fake.engines["confirm-without-depth_schedule-0"].items() if k != "skip_tokenizer_init"}
    assert without == {"batch_order": "longest"}
    assert r["changed"] == ["batch_order"] and r["confirmation"]["accepted"]
    assert r["settings"].get("stage_boundaries", 2) == 2 and r["settings"].get("depth_schedule", "sync") == "sync"


KVB = 85 * 2**30 // 800_000 + 1  # (85 GiB of KV at the fake's 800,000 tokens: a pool of 100 GiB at a fraction of 0.85)


def _mem_beside_the_bound(bound_screen, mem_screen=1.016):
    """Throughput, mixed depths: carry clear; a running bound of 384 (measured in an engine built for 512, at
    ``bound_screen``) costs 1% in an engine of its own; a memory fraction of 0.91, taken at the bound of 384 (``mem_screen``
    at its stage: narrowly, +1.6% against +1.5% needed, by default), adds 1.5% beside that bound in fresh engines and
    nothing without it."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        b, mem = eng.get("max_running_requests", 256), eng.get("mem_fraction_static", 0.85) > 0.85
        tok = 1000.0 * (1.43 if eng.get("depth_schedule") == "carry" else 1.0)
        if stage == "bound":
            tok *= {384: bound_screen, 512: 1.004}.get(b, 1.0)
        elif stage == "memory":
            tok *= bound_screen * mem_screen
        elif stage.startswith("confirm"):
            tok *= (0.99 if b == 384 else 1.0) * (1.015 if mem and b == 384 else 1.0)
        return {"output_tok_s": tok, "peak_running": b, "retractions": 3 if b == 384 and not mem else 0,
                "free_gib_after": 10.0}
    return m


@pytest.mark.parametrize("bound_screen,mem_screen", [(1.019, 1.016), (1.0105, 1.016), (1.0105, 1.05)])
def test_what_was_measured_beside_a_dropped_bound_is_tested_again_whatever_the_order(tmp_path, monkeypatch, bound_screen,
                                                                                    mem_screen):
    """Review 24: the memory fraction, tested first (the weaker at its stage), held beside the bound of 384 and was kept;
    the bound was then dropped, and the record kept a memory fraction that adds nothing without it. Once a group is dropped,
    what was confirmed beside it is tested again, and so is what its stage measured beside it (the memory stage ran at the
    bound): the memory fraction is dropped too, in either order (the bound weaker, 1.0105: tested first), and also where
    its stage score was clear (1.05: tested only because the bound under it was dropped)."""
    fake = Recording(_mem_beside_the_bound(bound_screen, mem_screen), facts={"kv_bytes_per_token": KVB})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert r["changed"] == ["depth_schedule"] and r["confirmation"]["accepted"]
    assert search.stored_settings(SimpleNamespace(engine_args={}), r) == {"depth_schedule": "carry"}
    tests = [(f["group"], f["kept"]) for f in r["confirmation"]["on_their_own"]]
    if bound_screen > 1.011:  # (the bound's stage score 1.9x what it needed, the memory fraction's 1.06x: that one first)
        assert tests == [("mem_fraction_static", True), ("bound", False), ("mem_fraction_static", False)]
        assert fake.calls[-3:] == ["confirm-without-mem_fraction_static-0", "confirm-without-bound-0",
                                   "confirm-without-mem_fraction_static-1-0"]
    else:
        assert tests == [("bound", False), ("mem_fraction_static", False)]
    last = r["confirmation"]["on_their_own"][-1]
    assert last["beside"] == ["depth_schedule=carry"] and last["lost"] == ["bound"]
    assert "measured beside bound, since dropped" in r["evidence"]["mem_fraction_static"]
    assert r["evidence"]["mem_fraction_static"].count("on its own") == 1  # (the drop's test, not the one it passed before)
    assert last["narrow"] is (mem_screen < 1.02)
    assert "against the set without it (depth_schedule=carry)" in r["evidence"]["mem_fraction_static"]


def test_a_clear_choice_measured_only_on_a_dropped_carry_engine_is_tested_against_the_set_left(tmp_path, monkeypatch):
    """Review 24: carry narrow (+2.0% against +1.5%), +0.5% in fresh engines: dropped. batch_order=longest was a clear +5%
    inside the carry engine but costs 0.3% on sync engines; a bound of 512 is +8% on either schedule. batch_order rode on
    the bound's gain in the set left; measured beside carry only, it is now tested against the set left and dropped."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        carry, tok = eng.get("depth_schedule") == "carry", 1000.0
        if carry:
            tok *= 1.020 if stage == "schedule-carry" else 1.005
        if eng.get("batch_order") == "longest":
            tok *= (1.05 if stage == "schedule-carry" else 1.0) if carry else 0.997
        b = eng.get("max_running_requests", 256)
        return _off(tok * {512: 1.08, 384: 1.03}.get(b, 1.0), peak=b)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert r["changed"] == ["cuda_graph_max_bs", "max_running_requests"] and r["settings"]["max_running_requests"] == 512
    assert [(f["group"], f["kept"]) for f in r["confirmation"]["on_their_own"]] == [
        ("depth_schedule", False), ("batch_order", False), ("bound", True)]
    without = {k: v for k, v in fake.engines["confirm-without-batch_order-0"].items() if k != "skip_tokenizer_init"}
    assert without == {"max_running_requests": 512, "cuda_graph_max_bs": 512}
    assert "measured beside depth_schedule, since dropped" in r["evidence"]["batch_order"]
    assert r["confirmation"]["gain"] == pytest.approx(math.log(1.08)) and "rounds_together" in r["confirmation"]


class _NoBoundaryDefault(Recording):
    """``Recording`` whose engines report no stage boundaries of their own (their default None)."""

    def __call__(self, s, spec_path, out, name, env):
        lines = super().__call__(s, spec_path, out, name, env)
        if lines and lines[0]["type"] == "engine":
            lines[0]["args"] = {**lines[0]["args"], "stage_boundaries": self.engines[name].get("stage_boundaries")}
        return lines


@pytest.mark.parametrize("fresh,restored,fail", [(0.9, True, ()), (0.99, False, ()),
                                                (0.9, False, ("confirm-with-prefill_side_max_running-0",))])
def test_dropping_carry_tries_again_the_choices_it_displaced(tmp_path, monkeypatch, fresh, restored, fail):
    """Review 24: prefill_side_max_running=64 was +10.5% in the (sync) default engine (5x what it needed); carry with auto
    boundaries passed narrowly (+3.3% against +3.0%), which set the default stage's choices aside, and gave +1.5% in fresh
    engines: dropped. The search returned the defaults, worse than both. What carry displaced is now tried beside the set
    left (an engine of the set with it) and kept where it adds the margin there (``fresh``: its factor in fresh engines),
    not where that engine does not start (no evidence for it). The boundaries' default is None: dropped with carry, they
    leave the settings."""
    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f = (0.968 if eng.get("stage_boundaries") == "auto" else 0.99) if stage == "schedule-carry" else 0.985
        elif eng.get("prefill_side_max_running") == 64:
            f = 0.9 if stage == "default" else fresh
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = _NoBoundaryDefault(m, fail=fail)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", depths=MIXED).run()
    # (the set without carry is empty: the confirmation's default engines measured it, no engine more)
    assert fake.calls[-3:] == ["confirm-default-0", "confirm-chosen-0", "confirm-with-prefill_side_max_running-0"]
    assert fake.engines["confirm-with-prefill_side_max_running-0"].get("depth_schedule") is None
    assert "stage_boundaries" not in r["settings"] and r["settings"].get("depth_schedule", "sync") == "sync"
    f = r["confirmation"]["on_their_own"][-1]
    assert (f["test"], f["restored_after"], f["kept"]) == ("with", "depth_schedule", restored)
    if restored:
        assert r["changed"] == ["prefill_side_max_running"] and r["settings"]["prefill_side_max_running"] == 64
        assert r["confirmation"]["accepted"] and r["confirmation"]["gain"] == pytest.approx(-math.log(0.9))
        assert "restored once depth_schedule was dropped" in r["evidence"]["prefill_side_max_running"]
        assert "prefill_side_max_running=64: restored" in r["summary"]
    else:
        assert r["changed"] == [] and r["settings"]["prefill_side_max_running"] == 32
        assert "tried again once it was dropped" in r["evidence"]["prefill_side_max_running"]
        assert ("not measured" if fail else "+1.0% beside the set left") in r["evidence"]["prefill_side_max_running"]


def test_a_choice_measured_on_a_dropped_base_is_not_tried_again_beside_a_set_without_it(tmp_path, monkeypatch):
    """Latency, thorough (two alternatives a knob), mixed depths, a machine not counted as a reference one: the sync default engine measured
    prefill_side_max_running=64 at +10.5%; carry passed narrowly and its engine measured 16 at +22% (set aside next by
    mixed steps, taken narrowly on the carry engine); together carry and mixed steps add 1.5% in fresh engines, each 0.75%:
    both dropped. What they had set aside is tried again beside the set left, but only what was measured on the base that
    set still has: 64 (sync's), not 16 (carry's, +3% on sync engines: it would have taken the setting, being tried first)."""
    def m(stage, eng, wl):
        carry, mixed, side = eng.get("depth_schedule") == "carry", eng.get("prefill_mixed_step") is True, \
            eng.get("prefill_side_max_running")
        f = 1.0
        if not stage.startswith("confirm"):
            f *= (0.968 if carry else 1.0) * (0.968 if mixed and stage.startswith("layout") else 1.0)
            f *= 0.8 if carry and side == 16 and stage == "schedule-carry" else 0.9 if not carry and side == 64 else 1.0
        else:
            f *= (0.9925 if carry else 1.0) * (0.9925 if mixed else 1.0)
            f *= (0.9 if side == 64 else 0.97 if side == 16 else 1.0) if not carry else 1.0
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", depths=MIXED, mode="thorough").run()
    assert "layout-mixed" in fake.calls
    assert [(f["group"], f["test"], f["kept"]) for f in r["confirmation"]["on_their_own"]] == [
        ("layout", "without", False), ("depth_schedule", "without", False), ("prefill_side_max_running", "with", True)]
    assert fake.calls.count("confirm-with-prefill_side_max_running-0") == 1
    assert r["changed"] == ["prefill_side_max_running"] and r["settings"]["prefill_side_max_running"] == 64
    assert r["settings"]["prefill_mixed_step"] is False and r["confirmation"]["accepted"]


def _two_displaced(stage, eng, wl):
    """Throughput, mixed depths, B200: the sync default engine measures batch_order=longest +5% and a chunk of 8192 +4%
    (clear, and so on every engine of sync steps); neither helps on carry engines. Carry narrow at its stage (+2.0%
    against +1.5%), +0.5% in fresh engines. A bound of 512: +8% on either schedule."""
    if wl != "offline":
        return _on(20, 5)
    carry, tok = eng.get("depth_schedule") == "carry", 1000.0
    if carry:
        tok *= 1.020 if stage == "schedule-carry" else 1.005
    else:
        tok *= 1.05 if eng.get("batch_order") == "longest" else 1.0
        tok *= 1.04 if eng.get("chunked_prefill_size") == 8192 else 1.0
    b = eng.get("max_running_requests", 256)
    return _off(tok * {512: 1.08, 384: 1.03}.get(b, 1.0), peak=b)


def _tests(r):
    return [(f["group"], f["test"], f["kept"]) for f in r["confirmation"]["on_their_own"]]


def test_what_carry_displaced_is_restored_strongest_first_and_each_restore_is_tested_again_beside_the_set_kept(
        tmp_path, monkeypatch, cache_dir):  # noqa: F811
    """Review 25: carry, narrow, is dropped; it had set aside the default stage's batch_order (+5%) and chunk (+4%). Both
    are tried again beside the set left, the stronger first, and both are restored; the set changed after batch_order's
    restore, so batch_order is tested again beside the set kept (and the bound after every change). Restored settings are
    the result's like any other (its defaults, what was searched); each set measured once, one journal stage per engine;
    the record keeps neither list of rounds."""
    fake = Recording(_two_displaced)
    s = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED, mode="thorough")
    r = s.run()
    assert _tests(r) == [("depth_schedule", "without", False), ("bound", "without", True),
                         ("batch_order", "with", True), ("bound", "without", True),
                         ("chunked_prefill_size", "with", True), ("batch_order", "without", True),
                         ("bound", "without", True)]
    again = r["confirmation"]["on_their_own"][5]
    assert again["restored_after"] == "depth_schedule" and again["values"] == {"batch_order": "longest"}
    assert again["beside"] == ["chunked_prefill_size=8192", "cuda_graph_max_bs=512", "max_running_requests=512"]
    assert r["settings"]["batch_order"] == "longest" and r["settings"]["chunked_prefill_size"] == 8192
    assert r["changed"] == ["batch_order", "chunked_prefill_size", "cuda_graph_max_bs", "max_running_requests"]
    assert r["defaults"]["batch_order"] == "given" and r["defaults"]["chunked_prefill_size"] == 16384
    assert {"batch_order", "chunked_prefill_size"} <= set(r["searched"])
    ev = r["evidence"]["batch_order"]
    assert ev.startswith("longest (default given): restored once depth_schedule was dropped (its stage: longest")
    assert "; on its own +4.9% against the set without it (chunked_prefill_size=8192, " in ev
    assert "(rounds +4.9%, +4.9%)" in ev
    ev = r["evidence"]["max_running_requests"]
    assert ev.count("on its own") == 1 and "against the set without it (batch_order=longest, chunked_prefill_size=8192)" in ev
    assert r["engines"] == len(fake.calls) == len(set(fake.calls))
    seen = []
    monkeypatch.setattr("simpleloop.utils.hf_config.load_hf_config", lambda path: HFConfig(CONFIGS["ouro"]()))
    monkeypatch.setattr(tuned, "store", lambda args, hf, record: seen.append(record) or "stored")
    assert search.store(s, r) == "stored"
    assert "rounds" not in seen[0]["confirmation"] and "rounds_together" not in seen[0]["confirmation"]
    assert seen[0]["confirmation"]["on_their_own"] == r["confirmation"]["on_their_own"]
    assert all("choices" not in f for f in seen[0]["confirmation"]["on_their_own"])


@pytest.mark.parametrize("mode,validated,fail", [
    ("thorough", "B200", {"confirm-without-batch_order-0", "confirm-without-batch_order-1"}),
    ("quick", None, {"confirm-without-batch_order-0"})])  # (quick: the chunk measured on a machine not a reference one)
def test_a_restored_choice_whose_test_beside_the_set_kept_cannot_count_stays_and_the_search_ends(tmp_path, monkeypatch,
                                                                                                 mode, validated, fail):
    """Review 25: batch_order is restored, the set changes (the chunk restored too), and the engine of the set without
    batch_order does not start in any round. A round that cannot count is no evidence against a group, restored or not:
    batch_order stays on its restore's measurement, and the record says it was not measured on its own (the search ended
    in a TypeError formatting that missing gain, and again whenever started anew: the journal keeps the failed stage)."""
    for attempt in range(2):
        fake = Recording(_two_displaced, fail=fail)
        r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated=validated, depths=MIXED, mode=mode).run()
        f = next(f for f in r["confirmation"]["on_their_own"] if f["group"] == "batch_order" and f["test"] == "without")
        assert f["kept"] and f["gain"] is None and f["restored_after"] == "depth_schedule"
        assert len(f["failed"]) == len(fail)
        assert r["settings"]["batch_order"] == "longest" and "batch_order" in r["changed"]
        ev = r["evidence"]["batch_order"]
        assert "restored once depth_schedule was dropped" in ev
        assert "not measured on its own (round 1: the without-batch_order engine did not start" in ev
        assert fake.calls == ([] if attempt else fake.calls)  # (started again: everything from the journal)


def test_restoring_needs_every_round_above_half_the_margin_against_it(tmp_path, monkeypatch):
    """A restore is kept on the rule of a group confirmed on its own: the rounds' mean above the margin and no round
    below half of it against it. batch_order beside the set left: +11.3% and -1.0% (mean +5.2%): not restored; the
    chunk is."""
    def m(stage, eng, wl):
        out = _two_displaced(stage, eng, wl)
        if wl == "offline" and stage.startswith("confirm-with-batch_order-"):
            out["output_tok_s"] *= {"0": 1.12, "1": 0.99}[stage[-1]] / 1.05
        return out

    r = _search(tmp_path, monkeypatch, Recording(m), goal="throughput", validated="B200", depths=MIXED,
                mode="thorough").run()
    assert _tests(r) == [("depth_schedule", "without", False), ("bound", "without", True),
                         ("batch_order", "with", False), ("chunked_prefill_size", "with", True),
                         ("bound", "without", True)]
    assert "batch_order" not in r["changed"] and r["settings"]["chunked_prefill_size"] == 8192
    assert "longest displaced by depth_schedule, tried again once it was dropped: +5.2% beside the set left, needed " \
           "+1.0% (rounds +11.3%, -1.0%)" in r["evidence"]["batch_order"]


def test_a_choice_dropped_and_the_same_value_tried_again_says_both(tmp_path, monkeypatch):
    """Review 25: batch_order=longest taken by the default stage and again by the carry stage (each inside its engine,
    nothing in fresh ones). Carry is dropped, then carry's batch_order beside the set left; the default stage's, the same
    value, is tried again (the same set: from the cache, no engine). The record says it was dropped, then tried again (it
    read as the stage's take, kept)."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        tok = 1000.0
        if eng.get("depth_schedule") == "carry":
            tok *= 1.020 if stage == "schedule-carry" else 1.005
        if eng.get("batch_order") == "longest" and not stage.startswith("confirm"):
            tok *= 1.05
        b = eng.get("max_running_requests", 256)
        return _off(tok * {512: 1.08, 384: 1.03}.get(b, 1.0), peak=b)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert _tests(r) == [("depth_schedule", "without", False), ("batch_order", "without", False),
                         ("bound", "without", True), ("batch_order", "with", False)]
    assert "confirm-with-batch_order-0" not in fake.calls and r["settings"].get("batch_order", "given") == "given"
    ev = r["evidence"]["batch_order"]
    assert ev.startswith("kept given: longest was measured beside depth_schedule, since dropped (+4.9% at its stage"), ev
    assert ev.endswith("; longest displaced by depth_schedule, tried again once it was dropped: +0.0% beside the set "
                       "left, needed +1.0%"), ev


def _carry_mixed_side(side16=1.0):
    """Latency, mixed depths, a machine not counted as a reference one: the sync default engine takes
    prefill_side_max_running=64 (+10%); carry passes narrowly and sets it aside; the carry engine takes 16 (+25%); mixed
    steps pass narrowly on carry's engine and set 16 aside. Fresh engines: carry +3%, mixed steps nothing, 16 beside
    carry ``side16`` of the time."""
    def m(stage, eng, wl):
        carry, mixed, side = eng.get("depth_schedule") == "carry", eng.get("prefill_mixed_step") is True, \
            eng.get("prefill_side_max_running")
        f = 1.0
        if not stage.startswith("confirm"):
            f *= (0.968 if carry else 1.0) * (0.968 if mixed and stage.startswith("layout") else 1.0)
            f *= 0.8 if carry and side == 16 and stage == "schedule-carry" else 0.9 if not carry and side == 64 else 1.0
        else:
            f *= (0.97 * (side16 if side == 16 else 1.0)) if carry else 1.0
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)
    return m


@pytest.mark.parametrize("side16", [1.0, 0.95])
def test_a_layout_dropped_tries_again_the_queue_choice_it_set_aside_and_the_record_names_that_one(tmp_path, monkeypatch,
                                                                                                  side16):
    """Review 25: prefill_side_max_running was set aside twice: 64 (the default stage's) by carry, 16 (the carry
    stage's) by mixed steps. Mixed steps are dropped, carry kept: 16 is tried again beside carry (not 64: carry still
    holds); the record names 16 (it named the first value set aside, 64). Where 16 adds the margin beside carry it is
    restored, and the result lists it like any setting searched (the layout stage never measured it), with its
    default; carry is then tested again beside it."""
    fake = Recording(_carry_mixed_side(side16))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", depths=MIXED, mode="thorough").run()
    eng = dict(fake.engines["confirm-with-prefill_side_max_running-0"])
    eng.pop("skip_tokenizer_init", None)
    assert eng == {"depth_schedule": "carry", "prefill_side_max_running": 16}
    assert r["confirmation"]["on_their_own"][2]["values"] == {"prefill_side_max_running": 16}
    ev = r["evidence"]["prefill_side_max_running"]
    if side16 == 1.0:
        assert _tests(r) == [("layout", "without", False), ("depth_schedule", "without", True),
                             ("prefill_side_max_running", "with", False)]
        assert ev.startswith("kept 32: 16 displaced by layout; tried again once it was dropped: +0.0% beside the set left")
        assert "prefill_side_max_running" not in r["searched"] and "prefill_side_max_running" not in r["defaults"]
    else:
        assert _tests(r) == [("layout", "without", False), ("depth_schedule", "without", True),
                             ("prefill_side_max_running", "with", True), ("depth_schedule", "without", True)]
        assert r["settings"]["prefill_side_max_running"] == 16 and r["changed"] == ["depth_schedule", "prefill_side_max_running"]
        assert r["defaults"]["prefill_side_max_running"] == 32 and "prefill_side_max_running" in r["searched"]
        assert ev.startswith("16 (default 32): restored once layout was dropped (its stage: 16")


def test_a_queue_choice_of_the_default_layout_is_not_tried_again_beside_another_layout(tmp_path, monkeypatch):
    """Review 25: prefill_side_max_running=64, a side-stream knob, was +10% in the default (side-stream) engine; carry
    set it aside and is dropped, mixed steps are kept. A layout sets aside the base engine's queue choices
    (``sets_aside``), so 64 is not tried again beside mixed steps, where nothing reads it."""
    def m(stage, eng, wl):
        f = 1.0
        if eng.get("depth_schedule") == "carry":
            f *= 0.968 if stage == "schedule-carry" else 0.985
        if eng.get("prefill_mixed_step") is True:
            f *= 0.92
        if eng.get("prefill_side_max_running") == 64 and eng.get("prefill_side_stream") is not False:
            f *= 0.9
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", depths=MIXED).run()
    assert _tests(r) == [("depth_schedule", "without", False), ("layout", "without", True)]
    assert not any(c.startswith("confirm-with-") for c in fake.calls)
    assert r["settings"]["prefill_mixed_step"] is True and "prefill_side_max_running" not in r["changed"]
    assert search.sets_aside("layout", "prefill_side_max_running", {"stage": "default"})
    assert search.sets_aside("layout", "prefill_side_max_running", {"stage": "schedule"})
    assert not search.sets_aside("layout", "prefill_refill_min", {"stage": "default"})
    assert not search.sets_aside("layout", "batch_order", {"stage": "default"})
    assert search.sets_aside("depth_schedule", "batch_order", {"stage": "default"})
    assert not search.sets_aside("depth_schedule", "prefill_side_max_running", {"stage": "schedule"})


def test_a_choice_at_exactly_twice_its_need_is_not_narrow(tmp_path, monkeypatch):
    """``MARGINAL``: a stage score below twice what the stage needed is narrow; at twice, it is not."""
    s = _search(tmp_path, monkeypatch, Recording(_two_displaced))
    pool = {"batch_order": {"value": "longest", "default": "given", "stage": "default", "screen": 0.5, "need": 0.25}}
    assert search.MARGINAL == 2.0 and s._to_test(pool, {"batch_order": "longest"}, set(), {}, {}) == []
    pool["batch_order"]["screen"] = 0.4999
    (g, keys, info), = s._to_test(pool, {"batch_order": "longest"}, set(), {}, {})
    assert (g, keys, info["narrow"]) == ("batch_order", ["batch_order"], True)


def test_a_set_whose_engine_failed_is_measured_again_when_asked_for_again(tmp_path, monkeypatch):
    """``Search._beside`` keeps each set's stages for later tests of the same set (``sets``), but not a set whose engine
    did not start: asked for again, it is measured again (an engine of its own), not read as missing."""
    fake = Recording(_two_displaced, fail={"confirm-without-x-0"})
    s = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200")
    known = [s.stage("known", {}, [], rounds=1)]
    sets, new = {}, {"max_running_requests": 512}
    _, scores, failed = s._beside("confirm-without-x", new, known, False, [None], {}, sets)
    assert failed and not scores and frozenset(new.items()) not in sets
    _, scores, failed = s._beside("confirm-without-x-1", new, known, False, [None], {}, sets)
    assert not failed and scores == [pytest.approx(-math.log(1.08))] and fake.calls[-1] == "confirm-without-x-1-0"
    assert frozenset(new.items()) in sets


def _bound_alone(stage, eng, wl):
    """Carry clear; a bound of 384 +1.2% in the bound stage's engine, -0.5% in an engine of its own."""
    f = 0.7 if eng.get("depth_schedule") == "carry" else 1.0
    if stage == "bound":
        f /= {384: 1.012, 512: 1.004}.get(eng.get("max_running_requests"), 1.0)
    elif eng.get("max_running_requests") == 384:
        f *= 1.005
    return _off(1000.0 / f, peak=eng.get("max_running_requests", 256)) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)


def test_a_group_whose_engine_without_it_fails_or_ends_early_is_kept_until_measured(tmp_path, monkeypatch):
    """No evidence against a group, no drop: the engine without the bound does not start, or ends before its plan (its runs
    in, its end line lost: a trial that timed out); the bound stays, not measured on its own. The same search started again
    ends that stage and drops the bound, measuring nothing else again."""
    fake = Recording(_bound_alone, fail={"confirm-without-bound-0"})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert "max_running_requests" in r["changed"] and r["confirmation"]["on_their_own"][0]["kept"]
    assert "not measured on its own (round 1: the without-bound engine did not start" in r["evidence"]["max_running_requests"]
    fake = Cut(_bound_alone, cut={"confirm-without-bound-0": set()})
    r = _search(tmp_path / "cut", monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert "max_running_requests" in r["changed"]
    assert "the without-bound engine's runs ended early" in r["evidence"]["max_running_requests"]
    fake.calls.clear()
    r = _search(tmp_path / "cut", monkeypatch, fake, goal="throughput", validated="B200", depths=MIXED).run()
    assert fake.calls == ["confirm-without-bound-0"] and r["changed"] == ["depth_schedule"]
    assert "kept 256: 384 passed its stage narrowly and was measured in an engine built" in r["evidence"]["max_running_requests"]


def test_a_group_whose_engine_without_it_lacks_a_metric_is_kept_unmeasured(tmp_path, monkeypatch):
    """The engine without the bound ran in full but reported no output rate: nothing to score it by, no drop."""
    def m(stage, eng, wl):
        out = _bound_alone(stage, eng, wl)
        return {k: v for k, v in out.items() if k != "output_tok_s"} if stage == "confirm-without-bound-0" else out

    r = _search(tmp_path, monkeypatch, Recording(m), goal="throughput", validated="B200", depths=MIXED).run()
    assert "max_running_requests" in r["changed"] and r["confirmation"]["on_their_own"][0]["kept"]
    assert "not measured on its own (round 1: not measured: " in r["evidence"]["max_running_requests"]


def test_a_layout_dropped_takes_its_queue_rules_with_it(tmp_path, monkeypatch):
    """Latency, mixed depths, a machine not counted as a reference one: carry clear; mixed steps with the H200 queue rules
    narrow inside their stage's engine (built on carry's), nothing in fresh engines. The layout is tested as one group (its
    two switches and its queue rules) and dropped whole: no queue rule of another layout stays beside the side stream."""
    def m(stage, eng, wl):
        f = 0.8 if eng.get("depth_schedule") == "carry" else 1.0
        if eng.get("prefill_mixed_step") is True and stage.startswith("layout"):
            f *= 0.975 * (0.99 if eng.get("prefill_interleave_waiting") == 2 else 1.0)
        return _off(1000.0 / f) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)

    fake = Recording(m)
    r = _search(tmp_path, monkeypatch, fake, goal="latency", depths=MIXED).run()
    assert "layout-mixed" in fake.calls and fake.calls[-1] == "confirm-without-layout-0"
    (f,) = r["confirmation"]["on_their_own"]
    assert f["group"] == "layout" and not f["kept"]
    assert f["settings"] == ["prefill_interleave_waiting", "prefill_mixed_burst", "prefill_mixed_step",
                             "prefill_mixed_tokens", "prefill_side_stream"]
    assert r["changed"] == ["depth_schedule"] and r["settings"]["prefill_side_stream"] is True
    assert r["settings"]["prefill_mixed_step"] is False and r["settings"]["prefill_interleave_waiting"] == 4
    assert r["settings"]["prefill_mixed_burst"] == 0 and r["settings"]["prefill_mixed_tokens"] == 0


# ---------------------------------------------------------------- records
REC = {**RECORD, "settings": {"depth_schedule": "carry", "stage_boundaries": "auto", "batch_order": "longest",
                              "prefill_side_max_running": 64}, "evidence": {"depth_schedule": "carry: +20%"}}


@pytest.mark.parametrize("bad", [{"depth_schedule": "wrap"}, {"stage_boundaries": 1}, {"stage_boundaries": True},
                                 {"stage_boundaries": "three"}, {"stage_boundaries": None}, {"batch_order": "random"}])
def test_records_of_the_schedule_are_checked(bad):
    assert tuned.valid(REC)
    assert not tuned.valid({**REC, "settings": {**REC["settings"], **bad}})
    assert tuned.valid({**REC, "settings": {**REC["settings"], "stage_boundaries": 3, "depth_schedule": "sync",
                                            "batch_order": "given"}})


def test_the_schedule_is_filled_whole_or_not_at_all(cache_dir):  # noqa: F811
    hf = HFConfig(CONFIGS["ouro"]())
    put = lambda rec: tuned.store(ServerArgs(model_path="dummy"), hf, dict(rec))  # noqa: E731
    assert put(REC)
    kw, rep = tuned.fill_kwargs({"model_path": "dummy"}, hf)
    assert (kw["depth_schedule"], kw["stage_boundaries"], kw["batch_order"], kw["prefill_side_max_running"]) == (
        "carry", "auto", "longest", 64)
    kw, rep = tuned.fill_kwargs({"model_path": "dummy", "depth_schedule": "sync"}, hf)  # (the caller's schedule)
    assert rep["applied"] == {} and "batch_order" not in kw
    for name, value in (("stage_boundaries", 3), ("stage_side_stream", False), ("stage_side_sms", 8),
                        ("page_size", 16), ("attention_backend", "torch_native")):  # (options the schedule depends on)
        kw, rep = tuned.fill_kwargs({"model_path": "dummy", name: value}, hf)
        assert rep["applied"] == {} and "depth_schedule" not in kw and kw[name] == value, name
    assert set(tuned.SCHEDULE_ARGS) == {"depth_schedule", "stage_boundaries", "stage_side_stream", "stage_side_sms",
                                        "page_size", "attention_backend"}
    # a record that did not choose the schedule is filled as before for a caller with a page size of their own
    assert put({**REC, "settings": {"prefill_side_max_running": 64}})
    kw, rep = tuned.fill_kwargs({"model_path": "dummy", "page_size": 16}, hf)
    assert rep["applied"] == {"prefill_side_max_running": 64}
    # stage boundaries only with the schedule they were measured with
    assert put({**REC, "settings": {"stage_boundaries": "auto", "batch_order": "longest"}})
    kw, rep = tuned.fill_kwargs({"model_path": "dummy"}, hf)
    assert rep["applied"] == {"batch_order": "longest"} and "stage_boundaries" not in kw


# ---------------------------------------------------------------- the command line, the blocker
def test_the_command_line_passes_depths_on(monkeypatch):
    import torch

    from simpleloop import profile
    from simpleloop.tuning import hardware

    p = profile.build_parser()
    assert p.parse_args(["/m", "--depths", "1,1,5"]).depths == [1, 1, 5]
    for bad in ("0,1", "a", ""):
        with pytest.raises(SystemExit):
            p.parse_args(["/m", "--depths", bad])
    got = {}

    class Fake:
        def __init__(self, model, **kw):
            got.update(kw)
            self.jpath = "/nonexistent"

        def run(self):
            return {"settings": {}, "changed": [], "defaults": {}, "evidence": {}, "summary": "", "seconds": 0.0}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(hardware, "get", lambda **kw: ({}, "cached"))
    monkeypatch.setattr(search, "Search", Fake)
    assert profile.main(["/m", "--depths", "1,5", "--json", "--no-store"]) == 0
    assert got["depths"] == [1, 5]


def _runner(model=None, split=None, tp=None, auto=False, page=1):
    return SimpleNamespace(model=SimpleNamespace(stage_blocker=lambda: model), split=split, tp=tp, default_auto=auto,
                           page_size=page, max_loops=3)


@pytest.mark.parametrize("case,why", [
    (dict(model="Ouro has no mixed-stage loop pass"), "Ouro has no mixed-stage loop pass"),
    (dict(spec="ngram"), "speculative decoding"), (dict(split=object()), "a layer split"),
    (dict(tp=object()), "tensor parallelism"), (dict(auto=True), "num_loops='auto'"),
    (dict(mixed=True), "enable_mixed_chunk"), (dict(page=64), "page_size 64"), ({}, None)])
def test_the_stage_blocker_is_what_the_start_up_refuses(case, why):
    case = dict(case)
    args = SimpleNamespace(speculative_algorithm=case.pop("spec", None), enable_mixed_chunk=case.pop("mixed", False),
                           depth_schedule="carry", stage_boundaries=2, stage_side_stream=None, stage_side_sms=None)
    r = _runner(**case)
    assert machine_settings.stage_steps_blocker(r, args) == why
    if why is not None:
        with pytest.raises(ValueError, match=re.escape(f"is not supported with {why}")):
            machine_settings.resolve_depth_schedule(r, args, graphs=False)


# ---------------------------------------------------------------- the tiny variable-depth Inkling 2 (carry on the CPU)
inkling = pytest.importorskip("transformers.models.inkling2_loop")
from test_inkling import _engine, tiny, tiny_varloop  # noqa: E402,F401 (fixtures)

ENGINE = dict(device="cpu", dtype="float32", skip_tokenizer_init=True, max_total_tokens=4096, max_running_requests=16,
              expert_precision="dequantized", swiglu_math="exact", prefill_interleave_waiting=4,
              prefill_drain_tokens=4096, prefill_mixed_burst=0, prefill_mixed_tokens=0, max_loops=3)


def test_a_trial_switches_stage_boundaries_and_batch_order_and_restores_them(tiny_varloop):  # noqa: F811
    from simpleloop.tuning.trial import Variants, engine_facts, resolve_workloads

    e = _engine(tiny_varloop, max_loops=3, depth_schedule="carry")
    v, sch = Variants(e), e.scheduler
    first = sch._cycle
    v.apply({"stage_boundaries": 2})  # (the engine's own value: the cycle stays)
    assert sch._cycle is first
    v.apply({"stage_boundaries": "auto", "batch_order": "longest"})
    assert (e.args.stage_boundaries, e.args.batch_order, sch._cycle.boundaries) == ("auto", "longest", "auto")
    assert sch._cycle is not first and sch._cycle.side == e.args.stage_side_stream
    v.reset()
    assert (e.args.stage_boundaries, e.args.batch_order, sch._cycle.boundaries) == (2, "given", 2)
    assert v.check({"stage_boundaries": 1}) and v.check({"batch_order": "random"})
    assert v.check({"stage_boundaries": "auto"}) is None
    f = engine_facts(e)
    assert (f["max_loops"], f["depth_schedule"], f["stage_blocker"], f["args"]["stage_boundaries"]) == (3, "carry", None, 2)
    with pytest.raises(ValueError, match=re.escape("--set max_loops=4")):
        resolve_workloads(e, {"offline": {"kind": "offline", "num_prompts": 4, "depths": [1, 4]}}, lambda x: None)
    sync = make_engine(CONFIGS["ouro"]())
    assert Variants(sync).check({"stage_boundaries": "auto"})  # (no stage steps)
    assert engine_facts(sync)["stage_blocker"] and engine_facts(sync)["depth_schedule"] == "sync"
    assert engine_facts(_engine(tiny_varloop, num_loops=1, max_loops=1))["stage_blocker"] == "max_loops 1"


def test_a_trial_of_a_carry_engine_on_a_mixed_load(tiny_varloop, tmp_path):  # noqa: F811
    from simpleloop.tuning import trial

    wl = dict(input_len=12, output_len=6, range_ratio=0.5, depths=[1, 3])
    spec = {"model": str(tiny_varloop), "engine": {**ENGINE, "depth_schedule": "carry"},
            "workloads": {"offline": {"kind": "offline", "num_prompts": 8, **wl},
                          "online": {"kind": "online", "num_prompts": 8, "rate": 200.0, **wl}},
            "variants": [("stage_boundaries=auto", "offline", {"stage_boundaries": "auto"}),
                         ("stage_boundaries=auto", "online", {"stage_boundaries": "auto"}),
                         ("batch_order=longest", "offline", {"batch_order": "longest"})],
            "rounds": 1, "warmup_prompts": 4, "out": str(tmp_path / "out.jsonl")}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    assert trial.main(str(path)) == 0
    lines = [json.loads(x) for x in open(spec["out"])]
    eng = next(x for x in lines if x["type"] == "engine")
    assert (eng["depth_schedule"], eng["stage_blocker"], eng["max_loops"]) == ("carry", None, 3)
    runs = [x for x in lines if x["type"] == "run"]
    assert not [x for x in lines if x["type"] in ("skipped", "error")] and lines[-1]["type"] == "end"
    assert {r["label"] for r in runs} == {"base", "stage_boundaries=auto", "batch_order=longest"}
    for r in runs:
        m = r["metrics"]
        assert m["output_tok_s"] > 0
        if r["id"].split(":")[1] == "online":
            assert m["depths"] == {"1": 0.5, "3": 0.5} and all(m[k] > 0 for k in search.MIX_LAT_METRICS)


def test_a_record_does_not_stop_an_engine_with_its_own_page_size_from_starting(cache_dir, tiny_varloop):  # noqa: F811
    """An engine that starts with sync steps and a page size of 16 still starts after a record chose carry (which refuses
    that page size): the caller's page size keeps the whole record out."""
    from simpleloop import Engine

    args = dict(model_path=str(tiny_varloop), **ENGINE, disable_windowed_kv=True)
    assert tuned.store(ServerArgs(**args), load_hf_config(str(tiny_varloop)), dict(REC))
    e = Engine(**args, page_size=16)
    assert (e.args.depth_schedule, e.args.page_size, e.args.batch_order) == ("sync", 16, "given")
    assert Engine(**args).args.depth_schedule == "carry"  # (without it the record applies)


def test_a_record_of_a_search_that_held_the_page_size_applies_to_engines_with_it(cache_dir, tiny_varloop):  # noqa: F811
    """A search run with ``--set page_size=1`` (or a backend) keeps a record for engines started with that value: the
    caller passes it to match the record, and that must not keep the record out as a caller's own page size would."""
    from simpleloop import Engine

    args = dict(model_path=str(tiny_varloop), **ENGINE, disable_windowed_kv=True)
    assert tuned.store(ServerArgs(**args), load_hf_config(str(tiny_varloop)), {**REC, "fixed": {"page_size": 1}})
    e = Engine(**args, page_size=1)
    assert (e.args.depth_schedule, e.args.batch_order) == ("carry", "longest")
    assert Engine(**args, page_size=16).args.depth_schedule == "sync"  # (another page size: the record does not match)


def test_an_idle_engine_restarts_the_stage_cycle_as_a_fresh_engine_has_it(tiny_varloop):  # noqa: F811
    """With ``stage_boundaries="auto"`` the cycle weighs by the last one it ran: an idle engine's next batch starts from
    nothing, as a fresh engine's does (and as the search's trials, which switch the boundaries between runs, assume)."""
    from simpleloop.loop.stage import CarryCycle

    e = _engine(tiny_varloop, max_loops=3, depth_schedule="carry", stage_boundaries="auto")
    sp = [dict(max_new_tokens=6, temperature=0.0, ignore_eos=True, num_loops=d) for d in (1, 1, 1, 3)]
    e.generate(input_ids=[[5, 6, 7, 8 + i] for i in range(4)], sampling_params=sp)
    c = e.scheduler._cycle
    assert c._last != ((), False) or c.cycle  # (the load left a cycle behind)
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    e.scheduler.add_request(Req(rid="x", origin_input_ids=[5, 6, 7], num_loops=3, kv_policy=e.runner.runtime.kv_policy,
                                sampling_params=SamplingParams(max_new_tokens=2, temperature=0.0, ignore_eos=True)))
    fresh = CarryCycle("auto", e.args.stage_side_stream)
    assert (c.cycle, c.pos, c._last) == (fresh.cycle, fresh.pos, fresh._last)
    while e.scheduler.has_work():
        e.scheduler.step()
    e.scheduler.flush()
    used = CarryCycle("auto", True)
    for _ in range(9):
        segments, lag = used.step([1] * 12 + [3] * 4)
        used.advance([1] * 12 + [3] * 4, sum(segments))
    used.restart()
    assert used.step([1] * 2 + [3] * 14) == CarryCycle("auto", True).step([1] * 2 + [3] * 14)


def test_an_engine_started_with_defaults_takes_the_schedule_a_search_chose(cache_dir, tiny_varloop):  # noqa: F811
    from simpleloop import Engine

    args = dict(model_path=str(tiny_varloop), **ENGINE)
    assert tuned.store(ServerArgs(**args), load_hf_config(str(tiny_varloop)), dict(REC))
    e = Engine(**args)
    assert (e.args.depth_schedule, e.args.stage_boundaries, e.args.batch_order) == ("carry", "auto", "longest")
    assert e.scheduler._cycle is not None and e.scheduler._cycle.boundaries == "auto"
    assert e.settings["depth_schedule"].source == "measured" and "+20%" in e.settings["depth_schedule"].reason
    outs = e.generate(input_ids=[[5, 6, 7, 8], [9, 10, 11]],
                      sampling_params=[dict(max_new_tokens=3, temperature=0.0, ignore_eos=True, num_loops=d) for d in (1, 3)])
    assert [len(o["output_ids"]) for o in outs] == [3, 3]
    mine = Engine(**args, depth_schedule="sync")
    assert (mine.args.depth_schedule, mine.args.batch_order) == ("sync", "given")
