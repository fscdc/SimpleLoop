"""The uniform-depth invariant of ``depth_schedule="carry"``: requests that all run at one depth are at a token boundary
after every step, so carry runs sync steps only (``Scheduler._needs_stage``) and must give ``depth_schedule="sync"``'s
outputs bit for bit, whatever path a request takes through the scheduler. A differential test over generated
workloads, so that a new path that bypasses the invariant shows: each workload runs in a fresh engine under sync,
carry and carry with the side stream off, and the three must agree on every request's tokens, log-probability bits,
finish reason, cached prefix and budget, on the prefix cache's contents and on the scheduler's counters; carry runs
no stage step.

The workloads (``workload``) cover refills (waves of a backlog over a small batch bound, the backlog pipeline),
interleaved prompts, prompts that ride in mixed steps (in chunks), loop-split slots (``test_engine._SplitGraphs``),
chunked prompts, KV pressure with retractions (rows taken away at runtime, nothing reserved for the tokens to come),
serial decoding, hard aborts (``Scheduler.abort``) and the engine loop's soft aborts (``EngineLoop._abort``:
``Scheduler.cut``), stop tokens and EOS, sampling with a seed, and follow-up prompts on earlier outputs (prefix-cache
hits). A small set runs by default; ``SIMPLELOOP_FUZZ_SEEDS`` > 1 or ``SIMPLELOOP_FUZZ_FULL=1`` runs more."""

import os
import random

import pytest
import torch

from conftest import poison, random_prompts

pytest.importorskip("transformers.models.inkling2_loop")
from test_inkling import _engine, _no_leak, tiny, tiny_dense, tiny_routed  # noqa: E402,F401 (fixtures)

SCHEDULES = {"sync": {}, "carry": dict(depth_schedule="carry", stage_side_stream=True),
             "carry_noside": dict(depth_schedule="carry", stage_side_stream=False)}
# what each workload stresses, on top of what every workload has (aborts of both kinds, stop tokens, sampling,
# follow-up prompts where the prefix cache is on)
PROFILES = ("refill", "backlog", "interleave", "mixed", "split", "pressure", "chunked", "serial")
FULL = int(os.environ.get("SIMPLELOOP_FUZZ_SEEDS", "1")) > 1 or os.environ.get("SIMPLELOOP_FUZZ_FULL") == "1"
CASES = [(p, s) for s in range(12 if FULL else 1) for p in PROFILES]


def workload(profile: str, seed: int) -> dict:
    """A workload drawn from ``profile`` and ``seed``: engine options, the depth, the requests (arrival step, budget,
    sampling, stop tokens, whether a follow-up prompt), and events by step (hard and soft aborts of the n-th live
    request, KV taken away and given back). Nothing in it depends on what the scheduler does."""
    rng = random.Random(f"{profile}/{seed}")
    kw = dict(max_running_requests=rng.choice([3, 4, 6, 16]), prefill_pack_tokens=rng.choice([None, 6, 10]),
              prefill_refill_min=rng.choice([1, 2, 3]), prefill_interleave_waiting=rng.choice([0, 4]),
              chunked_prefill_size=rng.choice([16, 32]), disable_radix_cache=rng.random() < 0.25,
              state_checkpoint_stride=0, seed=rng.randrange(1000))
    depth = rng.choice([1, 2, 3, 4])
    n = rng.randint(10, 16)
    arrivals = [rng.randint(0, 30) for _ in range(n)]
    if profile in ("refill", "backlog"):
        # waves queued while nothing decodes, budgets of different lengths: slots free one by one and are refilled
        kw.update(max_running_requests=rng.choice([3, 4]), prefill_refill_min=rng.choice([2, 3]),
                  prefill_pack_tokens=rng.choice([4, 6, 8]), chunked_prefill_size=rng.choice([8, 16]))
        arrivals = [0] * (n // 2) + [rng.choice([0, 40]) for _ in range(n - n // 2)]
        if profile == "backlog":  # (no interleaving: the pipeline admits a backlog's next forward early)
            kw.update(prefill_interleave_waiting=0, chunked_prefill_size=8, prefill_pack_tokens=8)
    elif profile == "interleave":
        kw.update(prefill_interleave_waiting=4, max_running_requests=16)
        arrivals = sorted(rng.randint(0, 40) for _ in range(n))
    elif profile == "mixed":
        kw.update(prefill_mixed_step=True, prefill_mixed_tokens=rng.choice([0, 3]), prefill_interleave_waiting=4)
    elif profile == "split":
        kw.update(prefill_mixed_step=False, prefill_interleave_waiting=4, max_running_requests=16)
        depth = 3  # (the default depth: the stand-in split graphs take its prompts)
        arrivals = [0, 0] + [6 + 5 * i for i in range(n - 2)]  # (one fresh prompt at a time while others decode)
    elif profile == "pressure":
        kw.update(max_total_tokens=rng.choice([70, 110]), schedule_conservativeness=0.0, chunked_prefill_size=16)
    elif profile == "chunked":
        kw.update(chunked_prefill_size=8, prefill_pack_tokens=None)
    elif profile == "serial":
        kw.update(disable_overlap_schedule=True)
    reqs = []
    for i in range(n):
        sp = dict(max_new_tokens=rng.choice([1, 2, rng.randint(1, 14), rng.randint(4, 14)]),
                  temperature=0.0 if rng.random() < 0.7 else 0.9, return_logprob=rng.random() < 0.9)
        if rng.random() < 0.3:
            sp["stop_token_ids"] = [rng.randrange(90) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.15:
            sp["ignore_eos"] = True
        plen = rng.randint(3, 36 if profile == "chunked" else 24)
        reqs.append(dict(arrival=arrivals[i], sp=sp, plen=plen, follow=rng.random() < 0.35,
                         tokens=[rng.randrange(90) for _ in range(plen)], extra=rng.randint(0, 3), pick=rng.random()))
    events = {}
    for _ in range(rng.randint(3, 6)):
        events.setdefault(rng.randint(1, 45), []).append((rng.choice(["abort", "soft", "soft", "soft"]), rng.randrange(8)))
    if profile == "pressure":
        for _ in range(rng.randint(1, 4)):
            t = rng.randint(2, 40)
            events.setdefault(t, []).append(("steal", rng.randint(0, 4)))
            events.setdefault(t + rng.randint(2, 10), []).append(("give", 0))
    return dict(kw=kw, depth=depth, reqs=reqs, events=events, split=profile == "split",
                eos=rng.randrange(90) if rng.random() < 0.25 else None, squeeze=profile == "pressure")


def run(path, w: dict, sched: dict, monkeypatch, **engine_kw) -> dict:
    """``w`` in a fresh engine with the schedule options ``sched`` (and ``engine_kw``): what the schedules must agree
    on."""
    from simpleloop.entrypoints.engine_loop import EngineLoop
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from test_engine import _SplitGraphs

    engine = _engine(path, max_loops=4, **w["kw"], **sched, **engine_kw)
    poison(engine, monkeypatch)
    sch, r = engine.scheduler, engine.runner
    sch._carry_cost = lambda *a: None  # (riding is decided from measured step times: a slow step would be a difference)
    if w["split"]:
        r.graph_runner = _SplitGraphs(r)
    if w["eos"] is not None:
        sch.eos_token_ids = {w["eos"]}
    if w["squeeze"]:
        sch._expected = lambda req: 0.0  # (admission reserves nothing for the tokens to come: growth retracts)
    loop = EngineLoop(engine)
    specs, reqs, held = w["reqs"], [None] * len(w["reqs"]), []

    def give_back():
        for g, rows in held:
            r.allocators[g].free(rows)
        held.clear()

    def prompt(s):
        done = [q for q in reqs if q is not None and q.finished and q.output_ids]
        if s["follow"] and done and not w["kw"]["disable_radix_cache"]:
            src = done[int(s["pick"] * len(done))]  # (a chat's next turn: its prompt, its output, a few more tokens)
            return (list(src.origin_input_ids) + src.output_ids + s["tokens"][: s["extra"]])[: r.max_context_len - 2]
        return s["tokens"][: r.max_context_len - 2]

    t, last = 0, max(s["arrival"] for s in specs)
    while True:
        for i, s in enumerate(specs):
            if s["arrival"] == t:
                reqs[i] = Req(rid=str(i), origin_input_ids=prompt(s), num_loops=w["depth"],
                              kv_policy=r.runtime.kv_policy, sampling_params=SamplingParams.from_dict(dict(s["sp"])))
                sch.add_request(reqs[i])
        for kind, k in w["events"].get(t, ()):
            live = [q for q in reqs if q is not None and not q.finished]
            if kind == "abort" and live:
                sch.abort([live[k % len(live)]])
            elif kind == "soft" and live:
                loop._abort(sch, [live[k % len(live)]])
            elif kind == "steal" and not held:
                tree = sch.tree_cache
                if hasattr(tree, "evict"):  # (else ``_ensure`` evicts cached rows and never retracts)
                    tree.evict(r.max_total_tokens)
                    for g in range(1, len(r.allocators)):
                        tree.evict_window(g, r.allocators[g].size)
                for g, alloc in enumerate(r.allocators):
                    if alloc.available_size() - k > 0:
                        held.append((g, alloc.alloc(alloc.available_size() - k)))
            elif kind == "give":
                give_back()
        if t > last and not sch.has_work():
            break
        if held and not sch.running and (sch.waiting or sch.chunked_req is not None):
            give_back()  # (nothing running to make room: a prompt that cannot be admitted would stop the engine)
        if sch.has_work():
            sch.step()
        t += 1
        assert t < 4000, "no progress"
    sch.flush()
    give_back()
    _no_leak(engine)
    tree = []
    tc = sch.tree_cache
    if hasattr(tc, "_iter_nodes"):
        for node in tc._iter_nodes():
            path_, nd = [], node
            while nd is not None and nd.key:
                path_.append(nd)
                nd = nd.parent
            ns = next(str(k) for k, root in tc.roots.items() if nd is root)
            tree.append((ns, [x for p in reversed(path_) for x in p.key]))
    tree.sort()
    for q in reqs:
        assert all(x == x for x in q.output_logprobs), ("NaN log-probability", q.rid)
    return dict(stage_steps=r.stage.steps if r.stage is not None else 0, tree=tree,
                outs=[(q.rid, q.output_ids, q.output_logprobs, q.finished_reason, q.cached_prefix_len,
                       q.sampling_params.max_new_tokens) for q in reqs],
                counters=dict(retractions=sch.num_retractions, truncations=sch.num_kv_truncations,
                              mixed=sch.num_mixed_steps, mixed_prompts=sch.num_mixed_prompts,
                              split=sch.num_split_prefills, backlog=sch.num_pipelined_prefills,
                              behind=sch.num_refills_behind_decode))


def _agree(path, w, monkeypatch, **engine_kw) -> None:
    """``w`` under the three schedules: carry, with the side stream and without, gives sync's outputs, cache contents
    and counters bit for bit, and runs no stage step."""
    want = run(path, w, SCHEDULES["sync"], monkeypatch, **engine_kw)
    for name in ("carry", "carry_noside"):
        got = run(path, w, SCHEDULES[name], monkeypatch, **engine_kw)
        assert got["stage_steps"] == 0, (name, got["stage_steps"])
        diff = [(a, b) for a, b in zip(want["outs"], got["outs"]) if a != b]
        assert not diff, (name, diff[:2])
        assert got["counters"] == want["counters"], (name, want["counters"], got["counters"])
        assert got["tree"] == want["tree"], name


@pytest.mark.parametrize("profile,seed", CASES)
def test_uniform_depth_carry_is_sync(tiny_dense, monkeypatch, profile, seed):
    """One depth per workload: the schedules agree (``_agree``)."""
    _agree(tiny_dense, workload(profile, seed), monkeypatch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("profile,seed", [(p, s) for p, s in CASES if p != "split"])
def test_cuda_uniform_depth_carry_is_sync(tiny_dense, monkeypatch, profile, seed):
    """The test above on CUDA: bf16, decode and mixed graphs (whose bits depend on the batch: a schedule that takes
    another batch shows), the side stream's own graphs. (Not the loop-split stand-in, a CPU fake of the split graphs.)"""
    _agree(tiny_dense, workload(profile, seed), monkeypatch, device="cuda", dtype="bfloat16", prefill_chunk_graph=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("schedule", list(SCHEDULES))
@pytest.mark.parametrize("default,options", [(1, {}), (2, {}), (3, {}), (3, dict(cuda_graph_max_bs=3))])
def test_cuda_no_graph_meets_a_gemm_shape_untimed(tiny_routed, monkeypatch, default, options, schedule):
    """Whatever the default depth, every GEMM shape of the graphs captured at start-up and on first use (decode, depth,
    prefill and stage graphs at depths 1 to 4) has run before the capture: one first met inside it runs cuBLAS for the
    graph's life, where another schedule's warm-ups may have chosen another kernel, with other bits (at a default depth
    of 1 no warm-up ran the shapes of the passes after the first)."""
    from simpleloop.kernels import gemm

    monkeypatch.setattr(gemm, "_CHOICE", {})
    monkeypatch.setattr(gemm, "UNTIMED_IN_CAPTURE", set())
    engine = _engine(tiny_routed, device="cuda", dtype="bfloat16", num_loops=default, max_loops=4, max_running_requests=16,
                     expert_precision="checkpoint", **SCHEDULES[schedule], **options)
    prompts = random_prompts(6, 5, 60, seed=2)
    for depths in ([d] * 6 for d in (2, 3, 4, 1)):
        engine.generate(input_ids=prompts, sampling_params=[dict(max_new_tokens=5, temperature=0.0, num_loops=d) for d in depths])
        engine.generate(input_ids=prompts[:1], sampling_params=dict(max_new_tokens=5, temperature=0.0, num_loops=depths[0]))
    engine.generate(input_ids=prompts, sampling_params=[dict(max_new_tokens=9, temperature=0.0, num_loops=1 + i % 4) for i in range(6)])
    assert gemm._CHOICE and not gemm.UNTIMED_IN_CAPTURE, sorted(gemm.UNTIMED_IN_CAPTURE)
