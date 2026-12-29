"""The hardware profile and the settings search (python -m simpleloop.profile), on the CPU.

What is checked: the search's scores and decision rules from fixed numbers; its stages, choices, confirmation
and resumption with a fake trial process (the real one needs a GPU: tests/test_cuda.py); the record it keeps is
applied by later engines only for unset arguments (an explicit argument wins, also through the HTTP launcher),
only for the same machine, build, model and computation-shaping arguments, and never when malformed or when
SIMPLELOOP_MEASURED=0; engines report what it set as "measured" with its numbers; the hardware profile's
comparison with the reference machines and its report; the workloads' runs differ in tokens, not lengths.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from conftest import CONFIGS, make_engine
from simpleloop.config.server_args import ServerArgs
from simpleloop.tuning import cache, hardware, search, tuned
from simpleloop.tuning import workload as W
from simpleloop.utils.hf_config import HFConfig

IDENTITY = {"gpu": "NVIDIA B200", "capability": [10, 0], "sms": 148, "memory_gib": 179, "driver": "595.91.07"}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(d))
    monkeypatch.delenv(tuned.GOAL_ENV, raising=False)
    monkeypatch.delenv("SIMPLELOOP_MEASURED", raising=False)
    cache._warned.clear()
    # the measured-settings file of a fake machine (the real one reads the GPU's identity)
    monkeypatch.setattr(tuned, "_file", lambda args: cache.RecordFile("settings", {**IDENTITY, "engine": "e1"}))
    return d


def _off(tok_s, **kw):
    return {"output_tok_s": tok_s, "peak_running": kw.get("peak", 256), "retractions": kw.get("retr", 0)}


def _on(ttft, itl, e2e=1000.0):
    return {"ttft_p50_ms": ttft, "ttft_p90_ms": 2 * ttft, "itl_p50_ms": itl, "itl_p99_ms": 3 * itl, "e2e_p50_ms": e2e}


# ------------------------------------------------------------------ scores
def test_scores_follow_the_goal():
    base = {"offline": _off(1000), "online": _on(20, 5)}
    faster = {"offline": _off(1100), "online": _on(20, 5)}
    lower = {"offline": _off(1000), "online": _on(10, 2.5, 500)}
    assert search.score(faster, base, "throughput") == pytest.approx(math.log(1.1))
    assert search.score(faster, base, "latency") == 0
    assert search.score(lower, base, "latency") == pytest.approx(math.log(2))
    assert search.score(lower, base, "balanced") == pytest.approx(math.log(2) / 2)
    # a workload a candidate was not measured on counts as equal
    assert search.score({"offline": _off(1100)}, base, "balanced") == pytest.approx(math.log(1.1) / 2)


def test_pooled_and_spread():
    pts = [{"offline": _off(1000)}, {"offline": _off(1040)}, {"offline": _off(990)}]
    assert search.pooled(pts)["offline"]["output_tok_s"] == pytest.approx((1000 * 1040 * 990) ** (1 / 3))
    assert search.spread(pts, "throughput") == pytest.approx(math.log(1040 / 990))
    assert search.spread(pts[:1], "throughput") == 0


def test_plans_are_stable_and_interleave_the_baseline():
    v = [("a=1", "online", {"a": 1}), ("b=2", "online", {"b": 2}), ("c=3", "online", {"c": 3}), ("x=1", "offline", {})]
    plan = search.plan_runs(["online"], v, rounds=2)
    labels = [p[1] for p in plan]
    assert labels == ["base", "a=1", "b=2", "base", "c=3", "base", "a=1", "b=2", "base", "c=3", "base"]
    assert len({p[0] for p in plan}) == len(plan)  # ids unique ...
    assert plan == search.plan_runs(["online"], v, rounds=2)  # ... and the same every time
    assert all(p[2] == "online" for p in plan)  # (variants of a workload the goal does not run are left out)


# ------------------------------------------------------------- tuned records
RECORD = {"goal": "latency", "mode": "quick", "summary": "s", "measured_at": "2026-12-09 21:00:00", "seconds": 240.0,
          "settings": {"prefill_side_max_running": 64, "chunked_prefill_size": 16384, "max_running_requests": 384,
                       "cuda_graph_max_bs": 384},
          "evidence": {"prefill_side_max_running": "64 (default 32): +3.0% latency score", "max_running_requests": "384"},
          "confirmation": {"gain": 0.03, "accepted": True}}


def _store(model_args: dict, record=RECORD, hf=None):
    args = ServerArgs(model_path="dummy", **model_args)
    return tuned.store(args, hf or HFConfig(CONFIGS["ouro"]()), dict(record))


def test_a_record_fills_only_unset_arguments(cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    assert _store({}, hf=hf)
    kw, rep = tuned.fill_kwargs({"model_path": "dummy", "chunked_prefill_size": 8192}, hf)
    assert kw["prefill_side_max_running"] == 64 and kw["chunked_prefill_size"] == 8192  # the caller's own wins
    assert kw["max_running_requests"] == 384 and kw["cuda_graph_max_bs"] == 384
    assert rep["kept_explicit"] == ["chunked_prefill_size"]
    # graphs for the chosen bound only together with that bound
    kw, _ = tuned.fill_kwargs({"model_path": "dummy", "max_running_requests": 64}, hf)
    assert kw["max_running_requests"] == 64 and "cuda_graph_max_bs" not in kw


def test_a_record_applies_only_to_its_key_and_when_enabled(cache_dir, monkeypatch):
    hf = HFConfig(CONFIGS["ouro"]())
    _store({}, hf=hf)
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is not None
    assert tuned.fill_kwargs({"model_path": "dummy", "num_loops": 2}, hf)[1] is None  # another computation
    assert tuned.fill_kwargs({"model_path": "dummy"}, HFConfig(CONFIGS["dory"]()))[1] is None  # another model
    monkeypatch.setenv("SIMPLELOOP_MEASURED", "0")
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is None
    monkeypatch.delenv("SIMPLELOOP_MEASURED")
    monkeypatch.setattr(tuned, "_file", lambda args: cache.RecordFile("settings", {**IDENTITY, "engine": "e2"}))
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is None  # another build (or machine)


@pytest.mark.parametrize("bad", [{"max_running_requests": -1}, {"prefill_side_stream": "yes"}, {"unknown_arg": 1},
                                 {"mem_fraction_static": 1.5}, {"attention_backend": "nope"}])
def test_a_malformed_record_is_ignored(cache_dir, bad, caplog):
    hf = HFConfig(CONFIGS["ouro"]())
    args = ServerArgs(model_path="dummy")
    f = tuned._file(args)
    k = cache.digest(tuned.key_of(args, hf))
    f.put(f"tuned/{k}", {**RECORD, "settings": {**RECORD["settings"], **bad}}, replace=True)
    assert f.save()
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf) == ({"model_path": "dummy"}, None)
    assert "malformed" in caplog.text


def test_a_record_is_for_engines_of_the_same_schedule():
    """A search under ``depth_schedule="carry"`` says nothing about sync engines, and the other way round; the key of a
    sync engine is the one of the records made before the schedule existed."""
    hf = HFConfig(CONFIGS["ouro"]())
    key = lambda **kw: tuned.key_of(ServerArgs(model_path="dummy", **kw), hf)  # noqa: E731
    assert key() != key(depth_schedule="carry") != key(depth_schedule="carry", stage_boundaries=None)
    assert "depth_schedule" not in key()


def test_a_corrupt_cache_file_means_no_record(cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    _store({}, hf=hf)
    path = tuned._file(ServerArgs(model_path="dummy")).path
    with open(path, "w") as f:
        f.write("{not json")
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is None


def test_the_goal_is_the_latest_search_unless_named(cache_dir, monkeypatch):
    hf = HFConfig(CONFIGS["ouro"]())
    _store({}, {**RECORD, "goal": "throughput", "settings": {"max_running_requests": 512}}, hf)
    _store({}, RECORD, hf)
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[0]["max_running_requests"] == 384
    monkeypatch.setenv(tuned.GOAL_ENV, "throughput")
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[0]["max_running_requests"] == 512
    monkeypatch.setenv(tuned.GOAL_ENV, "balanced")  # never searched: nothing
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is None


def test_server_args_fill_fields_left_at_their_defaults(cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    _store({}, hf=hf)
    a = ServerArgs(model_path="dummy", max_running_requests=100)
    rep = tuned.fill_args(a, hf)
    assert a.max_running_requests == 100 and a.prefill_side_max_running == 64 and "max_running_requests" in rep["kept_explicit"]
    # the HTTP launcher says which flags were given: a default value given on purpose wins too
    from simpleloop.launch_server import parse_args

    sa, _ = parse_args(["--model-path", "dummy", "--prefill-side-max-running", "32"])
    assert sa._explicit == {"model_path", "prefill_side_max_running"}
    tuned.fill_args(sa, hf)
    assert sa.prefill_side_max_running == 32 and sa.max_running_requests == 384


def test_an_engine_reports_what_a_search_chose_as_measured(cache_dir):
    cfg = CONFIGS["ouro"]()
    _store({"load_format": "dummy", "dtype": "float32", "max_total_tokens": 4096}, {**RECORD, "settings": {"prefill_side_max_running": 64,
                                                                                  "chunked_prefill_size": 16384}},
           HFConfig(cfg))
    from simpleloop import Engine

    e = Engine(model_path="dummy", load_format="dummy", skip_tokenizer_init=True, device="cpu", dtype="float32",
               max_total_tokens=4096, hf_config=HFConfig(cfg))
    s = e.settings
    assert e.args.chunked_prefill_size == 16384 and e.args.prefill_side_max_running == 64
    assert s["chunked_prefill_size"].source == "measured" and s["prefill_side_max_running"].source == "measured"
    assert "+3.0%" in s["prefill_side_max_running"].reason
    assert s["settings_search"].value == "latency" and s["settings_search"].source == "measured"
    # the caller's argument wins, and the report says so
    e2 = make_engine(cfg, chunked_prefill_size=4096)
    assert e2.args.chunked_prefill_size == 4096 and e2.settings["chunked_prefill_size"].source == "argument"


# ------------------------------------------------------------------ the search
class FakeTrials:
    """Stands in for the trial processes: metrics from a function of (stage engine, variant, workload)."""

    def __init__(self, metrics, facts=None, fail=()):
        self.metrics, self.calls, self.fail = metrics, [], set(fail)
        self.facts = facts or {}

    def __call__(self, s: search.Search, spec_path: str, out: str, name: str, env: dict) -> list[dict]:
        with open(spec_path) as f:
            spec = json.load(f)
        self.calls.append(name)
        eng = spec["engine"]
        if name in self.fail:
            return [{"type": "error", "stage": "start", "error": "OutOfMemoryError: fake"}]
        bound = eng.get("max_running_requests", 256)
        facts = {"settings": {"prefill_side_stream": {"value": "mixed" not in name}, "prefill_mixed_step": {"value": False},
                              "prefill_refill_min": {"value": bound // 8}},
                 "kv_tokens": 800_000, "families": 1, "state_slots": False, "backend": "trtllm", "page_size": 64,
                 "graph_max_bs": min(eng.get("cuda_graph_max_bs") or bound, bound),
                 "side_stream": eng.get("prefill_side_stream", True), "mixed_steps": eng.get("prefill_mixed_step", False),
                 "startup_s": 10.0, "total_gib": 178.0,
                 "args": {"max_running_requests": bound, "chunked_prefill_size": 16384, "prefill_refill_min": None,
                          "prefill_interleave_waiting": 4, "prefill_drain_tokens": 4096, "prefill_mixed_burst": 0,
                          "prefill_mixed_tokens": 0, "prefill_mixed_max_running": 32, "prefill_side_max_running": 32,
                          "prefill_side_gate": 1.5, "mem_fraction_static": eng.get("mem_fraction_static", 0.85),
                          "cuda_graph_max_bs": None, "stage_boundaries": eng.get("stage_boundaries", 2),
                          "batch_order": eng.get("batch_order", "given")}, **self.facts}
        lines = [{"type": "engine", **facts}]
        wls = {k: dict(v) for k, v in spec["workloads"].items()}
        if "online" in wls and isinstance(wls["online"].get("rate"), str):
            wls["online"].update(rate=20.0, num_prompts=200)
        lines.append({"type": "resolved", "workloads": {**wls, "online.capacity_rps": 33.3}})
        layout = "side" if facts["side_stream"] else "mixed" if facts["mixed_steps"] else "slots"
        variants = spec.get("variants")
        if variants is None:
            variants = spec["layout_variants"][layout]
        for rid, label, wl, v in search.plan_runs(list(wls), variants, spec["rounds"]):
            if rid in spec["done"]:
                continue
            if v.get("max_running_requests") == "fit":
                lines.append({"type": "skipped", "id": rid, "label": label, "variant": v, "why": "above"})
                continue
            lines.append({"type": "run", "id": rid, "label": label, "variant": v,
                          "metrics": self.metrics(name, {**eng, **v}, wl)})
        lines.append({"type": "end"})
        return lines


def _search(tmp_path, monkeypatch, fake, **kw):
    monkeypatch.setattr(search.Search, "_run_trial", lambda self, *a: fake(self, *a))
    hw = {"gpu": {"capability": [10, 0], "name": "NVIDIA B200", "sms": 148}, "measured": {},
          "compare": {"validated_as": kw.pop("validated", None)}}
    kw.setdefault("log", lambda *a: None)
    return search.Search(kw.pop("model", "/models/m"), hw=hw, work_dir=str(tmp_path / "w"), **kw)


def _metrics(gain_bound=0.0, gain_side64=0.0, confirm=True):
    def m(stage, eng, wl):
        if wl == "offline":
            tok = 1000.0 * (1 + gain_bound * max(0, eng.get("max_running_requests", 256) - 256) / 256)
            if stage.startswith("confirm-chosen") and not confirm:
                tok = 990.0
            return _off(tok, peak=eng.get("max_running_requests", 256))
        f = 1 - gain_side64 * (eng.get("prefill_side_max_running") == 64)
        if stage.startswith("confirm-chosen") and not confirm:
            f = 1.02
        return _on(20 * f, 5 * f, 1000 * f)
    return m


def test_the_search_keeps_the_defaults_where_nothing_beats_them(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics())
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200")
    r = s.run()
    assert r["changed"] == [] and r["confirmation"] is None
    assert r["settings"]["prefill_side_max_running"] == 32
    assert "kept" in r["evidence"]["prefill_side_max_running"]
    assert fake.calls == ["default"]  # quick mode on a validated B200: no layout stage, nothing to confirm


def test_the_search_takes_a_confirmed_gain(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics(gain_side64=0.10))
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200")
    r = s.run()
    assert r["changed"] == ["prefill_side_max_running"] and r["settings"]["prefill_side_max_running"] == 64
    assert r["confirmation"]["accepted"] and fake.calls == ["default", "confirm-default-0", "confirm-chosen-0"]
    assert "confirmed" in r["evidence"]["prefill_side_max_running"]
    assert (r["engines"], r["startup_seconds"]) == (3, 30.0)  # (each fake engine started in 10 s)


def _narrow_side64(screen, fresh):
    """Latency metrics where prefill_side_max_running=64 is ``screen`` better inside the default engine and ``fresh``
    better in the confirmation's fresh engines."""
    def m(stage, eng, wl):
        g = screen if stage == "default" else fresh
        f = 1 - g * (eng.get("prefill_side_max_running") == 64)
        return _off(1000.0) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)
    return m


def test_a_narrow_choice_that_adds_nothing_on_its_own_gives_way(tmp_path, monkeypatch):
    """Round 24 (TML, B200, latency at one depth): a queue knob that passed its stage by 0.4 points (+3.0% against +2.6%)
    and the confirmation by its half margin (+1.5%) was kept, held-out -0.2..+0.6%. A choice that narrow must add the
    whole margin on its own; the only change of the set, its confirmation is that test (no engine more)."""
    fake = FakeTrials(_narrow_side64(screen=0.025, fresh=0.015))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200").run()
    assert fake.calls == ["default", "confirm-default-0", "confirm-chosen-0"]
    assert r["changed"] == [] and r["settings"]["prefill_side_max_running"] == 32
    assert not r["confirmation"]["accepted"] and "not on their own" in r["summary"]
    (f,) = r["confirmation"]["on_their_own"]
    assert f["settings"] == ["prefill_side_max_running"] and not f["kept"] and f["gain"] == pytest.approx(-math.log(0.985))
    assert "passed its stage narrowly" in r["evidence"]["prefill_side_max_running"]


def test_a_narrow_choice_that_holds_on_its_own_stays(tmp_path, monkeypatch):
    fake = FakeTrials(_narrow_side64(screen=0.025, fresh=0.03))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200").run()
    assert r["changed"] == ["prefill_side_max_running"] and r["confirmation"]["accepted"]
    assert r["confirmation"]["on_their_own"][0]["kept"] and "on its own +3.0%" in r["evidence"]["prefill_side_max_running"]


def test_a_clear_choice_is_not_tested_on_its_own(tmp_path, monkeypatch):
    fake = FakeTrials(_narrow_side64(screen=0.10, fresh=0.015))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200").run()
    assert r["changed"] == ["prefill_side_max_running"] and r["confirmation"]["accepted"]
    assert "on_their_own" not in r["confirmation"]


def test_the_set_a_narrow_choice_leaves_must_hold_on_its_own(tmp_path, monkeypatch):
    """Throughput, a machine not counted as a reference one: 8192-token chunks are a clear gain inside the default engine
    and none in fresh engines; batch_order=longest passes its stage narrowly and adds 0.8% in fresh engines. Together they
    pass the confirmation's half margin (+0.8%); batch_order does not add the margin on its own and is dropped, and the set
    left (the chunk) is then +0.0% against the defaults by its own engine: nothing is kept."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        fresh = stage.startswith("confirm")
        tok = 1000.0 * (1.008 if fresh else 1.012) ** (eng.get("batch_order") == "longest")
        tok *= (1.0 if fresh else 1.05) ** (eng.get("chunked_prefill_size") == 8192)
        return _off(tok, peak=eng.get("max_running_requests", 256))

    fake = FakeTrials(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", range_ratio=0.5).run()
    assert "confirm-without-batch_order-0" in fake.calls
    assert r["confirmation"]["gain_together"] == pytest.approx(math.log(1.008), abs=1e-4)
    assert r["changed"] == [] and not r["confirmation"]["accepted"] and r["settings"]["chunked_prefill_size"] == 16384
    assert "batch_order=longest: not confirmed on its own" in r["summary"]


def _two_knobs_two_rounds(chosen, without):
    """Latency, thorough: prefill_side_gate=3.0 narrow inside the default engine (+2.5% against +2.0% needed),
    prefill_side_max_running=64 a clear +10.5% there; in the confirmation's fresh engines, round by round, the set of both
    takes ``chosen[r]`` of the defaults' time and the set without the gate ``without[r]``."""
    def m(stage, eng, wl):
        if stage == "default":
            f = (0.975 if eng.get("prefill_side_gate") == 3.0 else 1.0) * (0.9 if eng.get("prefill_side_max_running") == 64 else 1.0)
        elif stage.startswith("confirm-chosen"):
            f = chosen[int(stage.rsplit("-", 1)[1])]
        elif stage.startswith("confirm-without"):
            f = without[int(stage.rsplit("-", 1)[1])]
        else:
            f = 1.0
        return _off(1000.0) if wl == "offline" else _on(20 * f, 5 * f, 1000 * f)
    return m


def test_a_round_below_half_the_margin_drops_a_narrow_choice_even_where_the_mean_is_enough(tmp_path, monkeypatch):
    """Thorough (two rounds): the gate adds +6.0% and -1.5% on its own (mean +2.25%, above latency's 2%), a round below
    half the margin against it: dropped; the set left (+6.6% and -0.9% against the defaults) holds."""
    fake = FakeTrials(_two_knobs_two_rounds(chosen=(0.95, 0.95), without=(0.95 * 1.0618, 0.95 / 1.015)))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", mode="thorough").run()
    (f,) = r["confirmation"]["on_their_own"]
    assert f["settings"] == ["prefill_side_gate"] and not f["kept"] and f["gain"] > search.MARGIN["latency"]
    assert r["changed"] == ["prefill_side_max_running"] and r["confirmation"]["accepted"]
    assert [x["score"] for x in r["confirmation"]["rounds"]] == pytest.approx([-math.log(0.95 * 1.0618), math.log(1.015 / 0.95)], abs=1e-4)


def test_the_set_left_needs_every_round_above_half_the_margin_against_the_defaults(tmp_path, monkeypatch):
    """Thorough: the gate adds 0 and +2.5% on its own: dropped; the set left is +5.1% and -1.5% against the defaults (mean
    +1.8%, above the confirmation's half margin of 1%, a round below -1%): not confirmed, the defaults stay."""
    fake = FakeTrials(_two_knobs_two_rounds(chosen=(0.95, 0.99), without=(0.95, 1.015)))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", mode="thorough").run()
    assert not r["confirmation"]["on_their_own"][0]["kept"]
    assert r["changed"] == [] and not r["confirmation"]["accepted"] and r["settings"]["prefill_side_max_running"] == 32
    assert r["confirmation"]["gain"] == pytest.approx((math.log(1 / 0.95) + math.log(1 / 1.015)) / 2)


KVB = 85 * 2**30 // 800_000 + 1  # (85 GiB of KV at the fake's 800,000 tokens: a pool of 100 GiB at a fraction of 0.85)


def test_a_narrow_memory_fraction_is_tested_on_its_own(tmp_path, monkeypatch):
    """The KV pool limits the default bound (retractions): the memory stage takes 0.91 narrowly (+1.6% against +1.5%
    across engines), which adds nothing in fresh engines; batch_order=longest is clear. The memory fraction is tested
    against the set without it and dropped."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        mem = eng.get("mem_fraction_static", 0.85) > 0.85
        tok = 1000.0 * (1.05 if eng.get("batch_order") == "longest" else 1.0) * (1.016 if stage == "memory" else 1.0)
        return {"output_tok_s": tok, "peak_running": 256, "retractions": 0 if mem else 3, "free_gib_after": 10.0}

    fake = FakeTrials(m, facts={"kv_bytes_per_token": KVB})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200", range_ratio=0.5).run()
    assert fake.calls == ["default", "memory", "confirm-default-0", "confirm-chosen-0",
                          "confirm-without-mem_fraction_static-0"]
    assert r["changed"] == ["batch_order"] and r["settings"]["mem_fraction_static"] == 0.85
    (f,) = r["confirmation"]["on_their_own"]
    assert f["group"] == "mem_fraction_static" and f["narrow"] and not f["kept"]


class _Pages(FakeTrials):
    """``FakeTrials`` whose FlashInfer engines report its pages of one token, and whose engines asked for chunk graphs
    have them."""

    def __call__(self, s, spec_path, out, name, env):
        with open(spec_path) as f:
            eng = json.load(f)["engine"]
        lines = super().__call__(s, spec_path, out, name, env)
        if lines and lines[0]["type"] == "engine":
            if eng.get("attention_backend") == "flashinfer":
                lines[0].update(backend="flashinfer", page_size=1)
            lines[0]["chunk_graphs"] = bool(eng.get("prefill_chunk_graph"))
        return lines


def test_a_narrow_backend_and_narrow_chunk_graphs_are_tested_on_their_own(tmp_path, monkeypatch):
    """Thorough, throughput, a machine not counted as a reference one, short prompts: FlashInfer and chunk graphs each
    pass their stage narrowly (+1.6% against +1.5% across engines) and add nothing in fresh engines; batch_order=longest
    is clear. Each is tested on its own and dropped, the backend with its pages (no FlashInfer pages beside TRT-LLM)."""
    def m(stage, eng, wl):
        if wl != "offline":
            return _on(20, 5)
        tok = 1000.0 * (1.05 if eng.get("batch_order") == "longest" else 1.0)
        if not stage.startswith("confirm"):
            tok *= (1.016 if eng.get("attention_backend") == "flashinfer" else 1.0)
            tok *= (1.016 if eng.get("prefill_chunk_graph") else 1.0)
        return _off(tok, peak=eng.get("max_running_requests", 256))

    fake = _Pages(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", range_ratio=0.5, mode="thorough").run()
    assert {"backend", "chunk-graphs"} <= set(fake.calls)
    assert [(f["group"], f["settings"], f["kept"]) for f in r["confirmation"]["on_their_own"]] == [
        ("backend", ["attention_backend", "page_size"], False), ("prefill_chunk_graph", ["prefill_chunk_graph"], False)]
    assert r["changed"] == ["batch_order"] and r["settings"]["attention_backend"] == "trtllm"
    assert r["settings"]["page_size"] == 64 and r["settings"]["prefill_chunk_graph"] is False


def test_an_unconfirmed_gain_keeps_the_defaults(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics(gain_side64=0.10, confirm=False))
    r = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200").run()
    assert r["changed"] == [] and not r["confirmation"]["accepted"]
    assert r["settings"]["prefill_side_max_running"] == 32 and "not confirmed" in r["summary"]


def test_a_larger_bound_is_tried_where_the_kv_pool_holds_it(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics(gain_bound=0.08))
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200").run()
    assert "bound" in fake.calls
    assert r["settings"]["max_running_requests"] == 512 and r["settings"]["cuda_graph_max_bs"] == 512
    assert r["confirmation"]["accepted"]
    # (measured in an engine built for the largest bound, a bound is always tested on its own; the only change, its
    # confirmation is that test)
    (f,) = r["confirmation"]["on_their_own"]
    assert f["kept"] and f["settings"] == ["cuda_graph_max_bs", "max_running_requests"] and "confirm-without-bound-0" not in fake.calls
    # not where it does not fit
    fake = FakeTrials(_metrics(gain_bound=0.08), facts={"kv_tokens": 300_000})
    r = _search(tmp_path / "b", monkeypatch, fake, goal="throughput", validated="B200").run()
    assert "bound" not in fake.calls and r["settings"]["max_running_requests"] == 256


def test_no_larger_bound_where_kv_already_limits_the_batch(tmp_path, monkeypatch):
    def m(stage, eng, wl):
        out = _metrics(gain_bound=0.08)(stage, eng, wl)
        if wl == "offline":
            out["retractions"] = 52
        return out

    fake = FakeTrials(m)
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200").run()
    assert "bound" not in fake.calls and r["settings"]["max_running_requests"] == 256
    assert "limits the batch" in r["evidence"]["max_running_requests"]


def test_an_unvalidated_machine_measures_the_other_layout(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics())
    _search(tmp_path, monkeypatch, fake, goal="latency").run()
    assert "layout-mixed" in fake.calls


def test_a_model_with_state_slots_measures_the_side_stream_too(tmp_path, monkeypatch):
    """Its default layout is mixed steps (the side stream only when asked for); the search measures the side stream
    (only that, in quick mode), and its record asks for it where it wins."""
    def m(stage, eng, wl):
        out = _metrics()(stage, eng, wl)
        if eng.get("prefill_side_stream") is True and wl != "offline":
            out = _on(18, 4.5, 900)
        return out

    fake = FakeTrials(m, facts={"state_slots": True, "side_stream": False, "mixed_steps": True})
    r = _search(tmp_path, monkeypatch, fake, goal="latency").run()
    assert "layout-side" in fake.calls and "layout-slots" not in fake.calls and "layout-mixed" not in fake.calls
    assert r["settings"]["prefill_side_stream"] is True and r["settings"]["prefill_mixed_step"] is False


def test_quick_mode_on_a_reference_machine_measures_the_side_stream_of_a_model_with_state_slots(tmp_path, monkeypatch):
    """Quick mode leaves the prefill layout to the rules' A/Bs on a reference machine; those never measured the side
    stream of a model with state slots (its rule keeps it off), so the search measures it there, and only that."""
    fake = FakeTrials(_metrics(), facts={"state_slots": True, "side_stream": False, "mixed_steps": True})
    _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200").run()
    assert fake.calls == ["default", "layout-side"]
    fake = FakeTrials(_metrics())
    _search(tmp_path / "b", monkeypatch, fake, goal="latency", validated="B200").run()
    assert fake.calls == ["default"]


def test_an_engine_that_does_not_start_drops_its_stage(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics(gain_bound=0.08), fail={"bound"})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200").run()
    assert r["settings"]["max_running_requests"] == 256


def test_a_search_resumes_from_its_journal(tmp_path, monkeypatch):
    fake = FakeTrials(_metrics(gain_side64=0.10))
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200")
    s.run()
    again = FakeTrials(_metrics(gain_side64=0.10))
    r = _search(tmp_path, monkeypatch, again, goal="latency", validated="B200").run()
    assert again.calls == [] and r["settings"]["prefill_side_max_running"] == 64
    # a stage cut short goes on from its first missing run
    j = json.loads((tmp_path / "w" / "journal.json").read_text())
    st = j["stages"]["default"]
    st.pop("complete")
    kept = sorted(st["runs"])[:2]
    st["runs"] = {k: st["runs"][k] for k in kept}
    del j["result"]
    (tmp_path / "w" / "journal.json").write_text(json.dumps(j))
    third = FakeTrials(_metrics(gain_side64=0.10))
    _search(tmp_path, monkeypatch, third, goal="latency", validated="B200").run()
    assert third.calls[0] == "default"


def test_a_resumed_search_checks_what_its_journal_measured(tmp_path, monkeypatch):
    """Under the same paths and work directory, another config, other weights, another prompts file or another machine
    make the journal another search's: the search starts afresh instead of keeping those numbers as its own."""
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(CONFIGS["ouro"]()))
    (model / "model.safetensors").write_bytes(b"x" * 100)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("[1, 2, 3]\n")
    machine = {"gpu": "NVIDIA B200", "driver": "595.91.07", "engine": "e1"}
    monkeypatch.setattr(search.Search, "_machine", lambda self: dict(machine))
    logged = []

    def run():
        fake = FakeTrials(_metrics())
        _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", model=str(model),
                prompts_file=str(prompts), log=logged.append).run()
        return fake.calls

    assert run() == ["default"]
    assert run() == []  # the same search: resumed, nothing measured again
    (model / "config.json").write_text(json.dumps(CONFIGS["ouro"](num_hidden_layers=3)))
    assert run() == ["default"] and any("model_files differ" in m for m in logged)
    assert run() == []
    (model / "model.safetensors").write_bytes(b"y" * 101)
    assert run() == ["default"]
    prompts.write_text("[4, 5, 6]\n")
    assert run() == ["default"] and any("prompts_digest differ" in m for m in logged)
    machine["gpu"] = "NVIDIA H200"
    assert run() == ["default"] and any("machine differ" in m for m in logged)
    assert run() == []


def test_the_journal_identity_reads_the_files():
    assert search.model_fingerprint("/models/m") is None and search.file_digest(None) is None
    assert search.model_fingerprint("org/not-downloaded-model-xyz") is None  # (no network: not in the cache)


class CutShort(FakeTrials):
    """The chosen engine's confirmation runs end early, twice (its stage then counts as complete for screening)."""

    def __call__(self, s, spec_path, out, name, env):
        lines = super().__call__(s, spec_path, out, name, env)
        if name.startswith("confirm-chosen"):
            runs = [ln for ln in lines if ln["type"] == "run"]
            lines = [ln for ln in lines if ln["type"] not in ("run", "end")] + runs[:1]
            lines.append({"type": "error", "stage": "run", "error": "RuntimeError: fake"})
        return lines


def test_a_confirmation_needs_every_round_and_metric(tmp_path, monkeypatch):
    """A round whose engine did not start, runs cut short, or a workload without its metrics: nothing is confirmed
    (the score counts what is not measured as no change, so the other round or workload would decide alone)."""
    # thorough: two rounds, the second one's chosen engine does not start
    fake = FakeTrials(_metrics(gain_side64=0.10), fail={"confirm-chosen-1"})
    r = _search(tmp_path / "a", monkeypatch, fake, goal="latency", mode="thorough", validated="B200").run()
    assert "confirm-chosen-1" in fake.calls and r["confirmation"]["rounds"][0]["score"] > 0.05
    assert not r["confirmation"]["accepted"] and r["changed"] == []
    assert "round 2: the chosen engine did not start (OutOfMemoryError: fake)" in r["summary"]
    assert r["settings"]["prefill_side_max_running"] == 32
    # balanced: the chosen engine's online load measured nothing, its offline backlog runs 5% faster
    base = _metrics(gain_side64=0.10)

    def m(stage, eng, wl):
        if stage.startswith("confirm-chosen"):
            return {} if wl == "online" else _off(1050.0)
        return base(stage, eng, wl)

    r = _search(tmp_path / "b", monkeypatch, FakeTrials(m), goal="balanced", validated="B200").run()
    assert not r["confirmation"]["accepted"] and "chosen: online latencies" in r["summary"]
    # the chosen engine's runs end early: in this attempt, and in two (resumed: the stage counts as complete then)
    for attempt in (1, 2):
        r = _search(tmp_path / "c", monkeypatch, CutShort(_metrics(gain_side64=0.10)), goal="latency",
                    validated="B200").run()
        st = json.loads((tmp_path / "c" / "w" / "journal.json").read_text())["stages"]["confirm-chosen-0"]
        assert st["runs"] and st.get("cut_short", False) == (attempt == 2)
        assert not r["confirmation"]["accepted"] and "the chosen engine's runs ended early (RuntimeError" in r["summary"]
    # complete: confirmed as before
    r = _search(tmp_path / "d", monkeypatch, FakeTrials(_metrics(gain_side64=0.10)), goal="latency",
                mode="thorough", validated="B200").run()
    assert r["confirmation"]["accepted"] and len(r["confirmation"]["rounds"]) == 2


def test_missing_metrics_compares_like_with_like():
    full = {"offline": _off(1000.0), "online": _on(20, 5)}
    assert search.missing_metrics([full], [full], "balanced") == []
    assert search.missing_metrics([{"online": _on(20, 5)}], [full], "balanced") == ["chosen: offline output_tok_s"]
    assert search.missing_metrics([{"online": _on(20, 5)}], [full], "latency") == []
    assert search.missing_metrics([], [full], "throughput") == ["chosen: no runs"]
    # a latency neither side has (one output token: no ITL) is no failure; one side without it is
    no_itl = {k: v for k, v in _on(20, 5).items() if not k.startswith("itl")}
    assert search.missing_metrics([{"online": no_itl}], [{"online": no_itl}], "latency") == []
    assert search.missing_metrics([{"online": no_itl}], [{"online": _on(20, 5)}], "latency") == [
        "online itl_p50_ms, itl_p99_ms on one side only"]


def test_the_search_result_is_stored_and_used(tmp_path, monkeypatch, cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    monkeypatch.setattr("simpleloop.utils.hf_config.load_hf_config", lambda path: hf)
    fake = FakeTrials(_metrics(gain_side64=0.10))
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200")
    r = s.run()
    assert search.store(s, r)
    kw, rep = tuned.fill_kwargs({"model_path": "/models/m"}, hf)
    assert kw["prefill_side_max_running"] == 64 and rep["record"]["goal"] == "latency"


def test_a_larger_memory_fraction_only_where_kv_limits_the_batch(tmp_path, monkeypatch):
    def m(stage, eng, wl):
        frac = eng.get("mem_fraction_static", 0.85)
        peak = 200 if frac < 0.9 else 230  # (the KV pool holds 200 of the 256 at 0.85)
        out = _off(1000.0 * (1 + (frac - 0.85)), peak=peak)
        out["free_gib_after"] = 20.0
        return out

    fake = FakeTrials(m, facts={"kv_tokens": 256_000, "kv_bytes_per_token": 2 ** 20 // 2})
    r = _search(tmp_path, monkeypatch, fake, goal="throughput", validated="B200").run()
    assert "memory" in fake.calls
    # 125 GiB of KV at 0.85: 147 GiB to take a fraction of; 20 - 4 GiB more -> 0.85 + 0.108, at most 0.95
    assert r["settings"]["mem_fraction_static"] == 0.95 and r["confirmation"]["accepted"]
    # little headroom: not tried
    def tight(stage, eng, wl):
        out = m(stage, eng, wl)
        out["free_gib_after"] = 5.0
        return out

    fake = FakeTrials(tight, facts={"kv_tokens": 256_000, "kv_bytes_per_token": 2 ** 20 // 2})
    r = _search(tmp_path / "t", monkeypatch, fake, goal="throughput", validated="B200").run()
    assert "memory" not in fake.calls and r["settings"]["mem_fraction_static"] == 0.85
    assert "free at the base engine's peak" in r["evidence"]["mem_fraction_static"]


def test_tensor_parallelism_against_the_layer_split(tmp_path, monkeypatch):
    def m(stage, eng, wl):
        f = 0.8 if eng.get("tp_size") == 2 else 1.0
        return _on(20 * f, 5 * f, 1000 * f) if wl == "online" else _off(1000 / f)

    fake = FakeTrials(m)
    s = _search(tmp_path, monkeypatch, fake, goal="latency", validated="B200", gpus=2)
    s.hw["peers"] = {"pairs": [{"from": 0, "to": 1, "peer_access": True}, {"from": 1, "to": 0, "peer_access": True}]}
    r = s.run()
    assert {"parallel-tp", "parallel-split"} <= set(fake.calls)
    assert r["parallel"]["choice"] == "tp" and r["parallel"]["engine"] == {"tp_size": 2}
    # without peer access tensor parallelism's all-reduce runs on the host: the quick mode does not try it
    fake = FakeTrials(m)
    s = _search(tmp_path / "np", monkeypatch, fake, goal="latency", validated="B200", gpus=2)
    s.hw["peers"] = {"pairs": [{"from": 0, "to": 1, "peer_access": False}, {"from": 1, "to": 0, "peer_access": False}]}
    r = s.run()
    assert "parallel-tp" not in fake.calls and r["parallel"]["choice"] == "split"


def test_the_queue_rules_report_says_measured(cache_dir):
    cfg = CONFIGS["ouro"]()
    _store({"load_format": "dummy", "dtype": "float32", "max_total_tokens": 4096},
           {**RECORD, "settings": {"prefill_interleave_waiting": 2},
            "evidence": {"prefill_interleave_waiting": "2 (default 4): +4.0%"}}, HFConfig(cfg))
    from simpleloop import Engine

    e = Engine(model_path="dummy", load_format="dummy", skip_tokenizer_init=True, device="cpu", dtype="float32",
               max_total_tokens=4096, hf_config=HFConfig(cfg))
    d = e.settings["prefill_queue_rules"]
    assert e.args.prefill_interleave_waiting == 2 and d.source == "measured" and "+4.0%" in d.reason
    assert d.value.startswith("2/")


# ------------------------------------------- review r8: what a record keeps and fills
def test_a_dependent_setting_is_filled_only_with_its_driver(cache_dir):
    """A page size goes with its backend (trtllm refuses 1-token pages), a refill gate and graph bound with their running
    bound: an explicit driver keeps the dependent out, and so does a driver the record does not fill."""
    hf = HFConfig(CONFIGS["ouro"]())
    _store({}, {**RECORD, "settings": {"attention_backend": "flashinfer", "page_size": 1, "max_running_requests": 512,
                                       "cuda_graph_max_bs": 512, "prefill_refill_min": 64}}, hf)
    kw, rep = tuned.fill_kwargs({"model_path": "dummy", "attention_backend": "trtllm"}, hf)
    assert "page_size" not in kw and kw["attention_backend"] == "trtllm"
    kw, _ = tuned.fill_kwargs({"model_path": "dummy", "page_size": 64}, hf)
    assert "attention_backend" not in kw
    kw, _ = tuned.fill_kwargs({"model_path": "dummy", "max_running_requests": 32}, hf)
    assert "prefill_refill_min" not in kw and "cuda_graph_max_bs" not in kw
    # a bound chosen for the search's KV pool is not filled for a caller's own memory fraction
    kw, _ = tuned.fill_kwargs({"model_path": "dummy", "mem_fraction_static": 0.5}, hf)
    assert "max_running_requests" not in kw and "prefill_refill_min" not in kw
    kw, _ = tuned.fill_kwargs({"model_path": "dummy"}, hf)
    assert (kw["attention_backend"], kw["page_size"], kw["max_running_requests"], kw["prefill_refill_min"]) == \
        ("flashinfer", 1, 512, 64)
    _store({}, {**RECORD, "settings": {"prefill_refill_min": 64}}, hf)  # (a dependent without its driver)
    assert "prefill_refill_min" not in tuned.fill_kwargs({"model_path": "dummy"}, hf)[0]


def test_only_confirmed_changes_are_kept(tmp_path, monkeypatch, cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    monkeypatch.setattr("simpleloop.utils.hf_config.load_hf_config", lambda path: hf)
    fake = FakeTrials(_metrics(gain_bound=0.08))
    s = _search(tmp_path, monkeypatch, fake, goal="throughput", mode="thorough", validated="B200")
    r = s.run()
    assert r["confirmation"]["accepted"] and "prefill_refill_min" in r["settings"]
    assert search.stored_settings(s, r) == {"max_running_requests": 512, "cuda_graph_max_bs": 512}
    assert search.store(s, r)
    kw, _ = tuned.fill_kwargs({"model_path": "/models/m"}, hf)
    assert "prefill_refill_min" not in kw  # (the rule at the new bound, as the confirmation ran it)
    # a search that keeps every default keeps nothing: the rules (and earlier measurements) stay in charge
    fake = FakeTrials(_metrics())
    s = _search(tmp_path / "k", monkeypatch, fake, goal="latency", validated="B200")
    r = s.run()
    assert r["changed"] == [] and search.stored_settings(s, r) == {}
    a = ServerArgs(model_path="/models/m")
    search.store(s, r)
    assert tuned.fill_args(a, hf)["applied"] == {}
    # a changed refill gate is kept with the bound it was measured at
    r2 = {**r, "changed": ["prefill_refill_min"], "settings": {"prefill_refill_min": 8},
          "base_values": {"max_running_requests": 256}}
    assert search.stored_settings(s, r2) == {"prefill_refill_min": 8, "max_running_requests": 256}


def test_set_arguments_are_held_fixed(tmp_path, monkeypatch, cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    monkeypatch.setattr("simpleloop.utils.hf_config.load_hf_config", lambda path: hf)
    engines = []
    real = search.Search._run_trial

    def watch(self, spec_path, out, name, env):
        with open(spec_path) as f:
            spec = json.load(f)
        engines.append((name, spec["engine"], spec.get("variants"), spec.get("layout_variants")))
        return fake(self, spec_path, out, name, env)

    fake = FakeTrials(_metrics(gain_side64=0.10))
    monkeypatch.setattr(search.Search, "_run_trial", watch)
    hw = {"gpu": {"capability": [10, 0], "name": "NVIDIA B200", "sms": 36}, "measured": {}, "compare": {"validated_as": None}}
    s = search.Search("/models/m", hw=hw, goal="latency", engine_args={"prefill_side_stream": True,
                      "prefill_side_max_running": 32}, work_dir=str(tmp_path / "w"), log=lambda *a: None)
    r = s.run()
    assert all(e[1].get("prefill_side_stream") is True and e[1].get("prefill_side_max_running") == 32 for e in engines)
    assert not any(n.startswith("layout") for n, *_ in engines)
    variants = [v for e in engines for vs in ([e[2]] if e[2] else list((e[3] or {}).values())) for v in (vs or [])]
    assert not any("prefill_side_max_running" in v[2] for v in variants)
    assert "prefill_side_stream" not in r["changed"] and "prefill_side_max_running" not in r["changed"]
    search.store(s, r)
    assert tuned.fill_kwargs({"model_path": "/models/m"}, hf)[1] is None  # (not for an engine without the fixed values)
    assert tuned.fill_kwargs({"model_path": "/models/m", "prefill_side_stream": True, "prefill_side_max_running": 32},
                             hf)[1] is not None


def test_the_key_includes_the_pool_size(cache_dir):
    hf = HFConfig(CONFIGS["ouro"]())
    _store({"max_total_tokens": 200000}, {**RECORD, "settings": {"max_running_requests": 152}}, hf)
    assert tuned.fill_kwargs({"model_path": "dummy"}, hf)[1] is None
    assert tuned.fill_kwargs({"model_path": "dummy", "max_total_tokens": 200000}, hf)[0]["max_running_requests"] == 152


def test_trials_keep_measured_settings_and_drop_tuned_ones(tmp_path, monkeypatch):
    import subprocess

    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda cmd, env=None, **kw: seen.update(env) or None)
    monkeypatch.setenv("SIMPLELOOP_TUNED_GOAL", "latency")
    s = search.Search("/models/m", work_dir=str(tmp_path / "w"), log=lambda *a: None)
    s._run_trial(str(tmp_path / "spec.json"), str(tmp_path / "out.jsonl"), "default", {})
    assert seen["SIMPLELOOP_TUNED"] == "0" and seen.get("SIMPLELOOP_MEASURED", "1") != "0"
    assert "SIMPLELOOP_TUNED_GOAL" not in seen
    monkeypatch.setenv("SIMPLELOOP_TUNED", "0")
    assert not tuned.enabled()


def test_without_a_cache_a_search_resumes_in_one_place(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, "off")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    a = search.Search("/models/m", goal="latency", log=lambda *x: None)
    b = search.Search("/models/m", goal="latency", log=lambda *x: None)
    assert a.work_dir == b.work_dir and a.work_dir.startswith(str(tmp_path))
    assert search.Search("/models/m", goal="throughput", log=lambda *x: None).work_dir != a.work_dir


def test_a_locked_cache_file_is_reported_as_locked(cache_dir, monkeypatch):
    import fcntl

    hf = HFConfig(CONFIGS["ouro"]())
    monkeypatch.setattr(cache, "LOCK_TIMEOUT", 0.1)
    path = tuned._file(ServerArgs(model_path="dummy")).path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path + ".lock", os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert _store({}, RECORD, hf) is None and tuned.LAST_STORE_FAILURE == "locked"
    finally:
        os.close(fd)
    assert _store({}, RECORD, hf) and tuned.LAST_STORE_FAILURE is None


def test_the_queue_rules_report_names_who_set_the_rest(cache_dir):
    cfg = CONFIGS["ouro"]()
    _store({"load_format": "dummy", "dtype": "float32", "max_total_tokens": 4096},
           {**RECORD, "settings": {"prefill_interleave_waiting": 2, "prefill_side_max_running": 64}}, HFConfig(cfg))
    from simpleloop import Engine

    e = Engine(model_path="dummy", load_format="dummy", skip_tokenizer_init=True, device="cpu", dtype="float32",
               max_total_tokens=4096, prefill_side_max_running=16, prefill_drain_tokens=4096, hf_config=HFConfig(cfg))
    d = e.settings["prefill_queue_rules"]
    assert "(drain_tokens: the caller)" in d.reason and "(mixed_burst, mixed_tokens: rule)" in d.reason, d.reason


# ---------------------------------------------------------------- hardware
def _prof(**m):
    g = {"name": "NVIDIA B200", "capability": [10, 0], "sms": 148, "memory_gib": 178.1, "free_gib": 177.0,
         "l2_mib": 126.0, "peak_hbm_gb_s": 8184}
    meas = {"bf16_tflops": 1530.0, "copy_gb_s": 6200.0, "read_gb_s": 7100.0, "host_launch_us": 5.1,
            "graph_kernel_us": 1.0, **m}
    return {"gpu": g, "cpu": {"model": "Xeon", "cores_available": 12, "cores_total": 224, "loadavg": [1.0, 1.0, 1.0]},
            "measured": meas, "measured_at": "now", "host": "n", "seconds": 40.0,
            "peers": {"count": 2, "multicast": True,
                      "pairs": [{"from": 0, "to": 1, "peer_access": True, "nvlink": True, "copy_gb_s": 720,
                                 "bidirectional_gb_s": 1400, "small_copy_us": 15.0},
                                {"from": 1, "to": 0, "peer_access": True, "copy_gb_s": 718, "small_copy_us": 15.0}]}}


def test_a_b200_counts_as_one_and_a_quarter_of_one_does_not():
    assert hardware.compare(_prof())["validated_as"] == "B200"
    small = _prof(bf16_tflops=520.0, copy_gb_s=2600.0)
    small["gpu"]["sms"] = 36
    c = hardware.compare(small)
    assert c["validated_as"] is None
    assert c["ratios"]["B200"]["bf16_tflops"] == round(520 / hardware.REFERENCES["B200"]["bf16_tflops"], 2)
    h20 = _prof()
    h20["gpu"]["capability"] = [9, 0]
    h20["gpu"]["sms"] = 78
    assert hardware.compare(h20)["validated_as"] is None


def test_the_report_reads(monkeypatch):
    text = hardware.report(_prof(fp8_tflops=3000.0, fp4_tflops=6000.0, bf16_sustained_tflops=1340.0), "measured")
    for want in ("NVIDIA B200 x2", "HBM bandwidth", "bf16 1530 TFLOPS", "fp4 6000 TFLOPS", "0 <-> 1  NVLink",
                 "multicast objects: yes", "counts as a B200"):
        assert want in text, want


def test_the_profile_is_cached_per_machine(cache_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(hardware, "identity", lambda: {"devices": [IDENTITY]})
    monkeypatch.setattr(hardware, "measure", lambda **kw: calls.append(kw) or _prof())
    p, src = hardware.get()
    assert src == "measured" and calls
    p2, src2 = hardware.get()
    assert src2 == "cache" and len(calls) == 1 and p2["measured"] == p["measured"]
    assert hardware.get(refresh=True)[1] == "measured" and len(calls) == 2
    monkeypatch.setattr(hardware, "identity", lambda: {"devices": [{**IDENTITY, "sms": 36}]})
    assert hardware.get()[1] == "measured"  # another machine (an MPS share reports fewer SMs)


# ---------------------------------------------------------------- workloads
def test_runs_differ_in_tokens_not_in_lengths_or_arrivals():
    wl = W.Workload(kind="online", num_prompts=20, input_len=64, output_len=16, range_ratio=0.5, rate=10.0)
    a, la, _ = W.make_requests(wl, 32000, seed=1, salt=0)
    b, lb, _ = W.make_requests(wl, 32000, seed=1, salt=1)
    assert la == lb and [len(p) for p in a] == [len(p) for p in b] and a != b
    assert W.poisson_arrivals(20, 10.0, 1) == W.poisson_arrivals(20, 10.0, 1)
    c, lc, _ = W.make_requests(wl, 32000, seed=2)
    assert [len(p) for p in c] != [len(p) for p in a] or lc != la


def test_the_trial_switches_scheduler_arguments_and_restores_them():
    from simpleloop.tuning.trial import Variants

    e = make_engine(CONFIGS["ouro"](), max_running_requests=16)
    v = Variants(e)
    assert v.check({"max_running_requests": 32}) is not None  # above the engine's bound
    assert v.check({"attention_backend": "x"}) is not None  # not switched at run time
    assert v.check({"max_running_requests": 8, "prefill_side_max_running": 4}) is None
    v.apply({"max_running_requests": 8, "prefill_side_max_running": 4})
    assert e.args.max_running_requests == 8 and e.args.prefill_side_max_running == 4
    v.reset()
    assert e.args.max_running_requests == 16 and e.args.prefill_side_max_running == 32
    out = W.run(e, W.Workload(kind="offline", num_prompts=4, input_len=8, output_len=3), seed=0)
    assert out["requests"] == 4 and out["output_tokens"] == 12 and out["output_tok_s"] > 0
    out = W.run(e, W.Workload(kind="online", num_prompts=4, input_len=8, output_len=3, rate=1000.0), seed=0)
    assert out["requests"] == 4 and out["ttft_p50_ms"] > 0 and out["itl_p50_ms"] > 0


# ---------------------------------------------------------------- on a GPU
cuda = pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a CUDA GPU")


@cuda
def test_the_hardware_profile_measures_this_gpu():
    p = hardware.measure(sustain=0.3, peers=False)
    m = p["measured"]
    assert m["bf16_tflops"] > 1 and m["read_gb_s"] > 10 and m["copy_gb_s"] > 10
    assert 0 < m["graph_kernel_us"] < 100 and 0 < m["host_launch_us"] < 1000 and m["bf16_sustained_tflops"] > 1
    assert p["gpu"]["sms"] > 0 and "Hardware profile" in hardware.report(p, "measured")


@cuda
def test_a_search_on_the_gpu_is_kept_and_used(tmp_path, monkeypatch):
    """A whole quick search through real trial processes (a tiny random-weight model, short workloads), its
    result kept, and an engine started afterwards takes it as measured."""
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv(tuned.GOAL_ENV, raising=False)
    model = tmp_path / "model"
    model.mkdir()
    # (the GPU kernels' shapes, as tests/test_cuda.py: head_dim 64)
    cfg = CONFIGS["ouro"](hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2)
    (model / "config.json").write_text(json.dumps(cfg))
    hw = {"gpu": {"capability": list(__import__("torch").cuda.get_device_capability())}, "measured": {}, "compare": {}}
    fixed = {"load_format": "dummy", "dtype": "bfloat16", "max_total_tokens": 65536, "disable_cuda_graph": False}
    s = search.Search(str(model), goal="latency", mode="quick", hw=hw, engine_args=fixed, input_len=64, output_len=8,
                      rate=40.0, work_dir=str(tmp_path / "w"), log=lambda *a: None, trial_timeout=900)
    try:
        r = s.run()
    except RuntimeError:
        logs = sorted((tmp_path / "w").glob("*.log"))
        pytest.fail("\n".join(f"== {p.name}\n{p.read_text()[-3000:]}" for p in logs))
    assert r["searched"] and r["seconds"] > 0
    assert "default" in s.j["stages"] and s.j["stages"]["default"].get("complete")
    assert search.store(s, r)
    from simpleloop import Engine

    e = Engine(model_path=str(model), skip_tokenizer_init=True, **fixed)
    assert e.settings["settings_search"].value == "latency"
    for name in r["changed"]:  # (only confirmed changes are kept; the rest stays with the rules)
        if name in e.settings and name not in ("cuda_graph_max_bs",):
            assert e.settings[name].source in ("measured", "fixed"), name
