"""End-to-end engine tests on tiny models with strong random weights (CPU, float32).

Two oracles:
* model math: independent dense references (``reference_models.py``) for Ouro,
  Nanbeige and IQuest, and HF transformers' native Dory
* serving machinery: an uncached full prefill of prompt+output; incremental
  decoding with paged KV, continuous batching, chunked prefill, prefix caching,
  retraction and speculative decoding must reproduce its tokens and logprobs
"""

import contextlib

import pytest
import torch

from conftest import (
    CONFIGS,
    admission_bounds,
    checkpoint_for,
    dory_config,
    full_logits,
    hf_dory,
    hf_dory_to_checkpoint,
    interrupts,
    random_prompts,
    strong_engine,
)
from reference_models import REFERENCES, ouro_shared_kv_logits
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req
from simpleloop.managers.scheduler import Launch

ATOL = 2e-4
REF_ARCHS = sorted(REFERENCES)
# 1: token-granular KV; 4: the paged allocator + page-aligned prefix cache (tiny pages
# so that prompts span many pages and partial last pages)
PAGES = pytest.mark.parametrize("page_size", [1, 4])


def _greedy(n=8, **kw):
    return {"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, **kw}


def _check_against_oracle(engine, prompts, outs, num_loops=None):
    for prompt, out in zip(prompts, outs):
        gen = out["output_ids"]
        logits = full_logits(engine, prompt + gen, num_loops)
        logp = torch.log_softmax(logits, dim=-1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logits[row].argmax()) == tok, f"token {t} differs from recompute"
            assert abs(float(logp[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < ATOL


# ------------------------------------------------------------------ model math
@pytest.mark.parametrize("arch", REF_ARCHS)
def test_prefill_matches_reference(arch):
    cfg = CONFIGS[arch]()
    sd = checkpoint_for(arch, cfg)
    spec_max = {"ouro": 3}.get(arch)
    engine = strong_engine(arch, cfg, max_loops=spec_max)
    prompt = random_prompts(1, 12, 12, seed=11)[0]
    depths = range(1, 4) if arch == "ouro" else [engine.runner.default_loops]
    for d in depths:
        ref = REFERENCES[arch](sd, cfg, prompt, d)
        got = full_logits(engine, prompt, d)
        assert (got - ref).abs().max() < 1e-3, f"depth {d}"
    # depth must matter, otherwise the comparison above is vacuous
    if arch == "ouro":
        assert (REFERENCES[arch](sd, cfg, prompt, 1) - REFERENCES[arch](sd, cfg, prompt, 3)).abs().max() > 0.1


@pytest.mark.parametrize("arch", REF_ARCHS)
def test_generation_matches_reference(arch):
    cfg = CONFIGS[arch]()
    sd = checkpoint_for(arch, cfg)
    engine = strong_engine(arch, cfg, chunked_prefill_size=5)
    prompts = random_prompts(3, 4, 12, seed=12)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(8))
    for prompt, out in zip(prompts, outs):
        gen = out["output_ids"]
        ref = torch.log_softmax(REFERENCES[arch](sd, cfg, prompt + gen, engine.runner.default_loops), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(ref[row].argmax()) == tok
            assert abs(float(ref[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < 1e-3


@pytest.mark.parametrize("policy", ["per_loop", "last_loop"])
def test_dory_matches_hf(policy):
    pytest.importorskip("transformers.models.dory")
    cfg = dory_config()
    hf = hf_dory(cfg, policy)
    engine = strong_engine("dory", cfg, kv_policy=policy, chunked_prefill_size=4096)
    other = "last_loop" if policy == "per_loop" else "per_loop"
    hf_other = hf_dory(cfg, other)

    prompts = random_prompts(3, 8, 12, seed=6)  # longer than sliding_window=6
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(8))
    policies_differ = False
    for prompt, out in zip(prompts, outs):
        ids = torch.tensor([prompt])
        with torch.no_grad():
            ref = hf.generate(ids, max_new_tokens=8, do_sample=False, output_scores=True, return_dict_in_generate=True)
            alt = hf_other.generate(ids, max_new_tokens=8, do_sample=False)
        ref_ids = ref.sequences[0, len(prompt) :].tolist()
        assert out["output_ids"] == ref_ids
        ref_lp = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(ref.scores, ref_ids)]
        assert max(abs(a - b) for a, b in zip(ref_lp, out["meta_info"]["output_token_logprobs"])) < 1e-4
        policies_differ |= alt[0, len(prompt) :].tolist() != ref_ids
    assert policies_differ, "weights too weak to tell KV policies apart"


def test_ouro_last_loop_matches_shared_kv_reference():
    """Opt-in last_loop for Ouro: a one-chunk prefill equals per_loop exactly; decoded
    tokens see earlier tokens only through their last step's KV."""
    cfg = CONFIGS["ouro"]()
    sd = checkpoint_for("ouro", cfg)
    shared = strong_engine("ouro", cfg, kv_policy="last_loop", chunked_prefill_size=4096)
    full = strong_engine("ouro", cfg, chunked_prefill_size=4096)
    assert shared.runner.cache_layout.num_slots == cfg["num_hidden_layers"]
    prompts = random_prompts(3, 4, 12, seed=13)
    outs = shared.generate(input_ids=prompts, sampling_params=_greedy(8))
    full_outs = full.generate(input_ids=prompts, sampling_params=_greedy(8))
    loops = shared.runner.default_loops
    for prompt, out in zip(prompts, outs):
        assert (full_logits(shared, prompt) - full_logits(full, prompt)).abs().max() < 1e-4
        gen = out["output_ids"]
        ref = torch.log_softmax(ouro_shared_kv_logits(sd, cfg, prompt + gen[:-1], loops, [len(prompt)] + [1] * (len(gen) - 1)), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(ref[row].argmax()) == tok
            assert abs(float(ref[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < 1e-3
        assert out["meta_info"]["loop_schedule"]["kv_policy"] == "last_loop"
    assert any(a["output_ids"] != b["output_ids"] for a, b in zip(outs, full_outs)), "weights too weak to tell policies apart"


def test_dory_variable_depth_matches_hf():
    pytest.importorskip("transformers.models.dory")
    cfg = dory_config()
    engine = strong_engine("dory", cfg, max_loops=4)
    prompt = random_prompts(1, 9, 9, seed=7)[0]
    for loops in (1, 3, 4):
        hf = hf_dory({**cfg, "n_recurrent_loops": loops})  # same seed -> same weights
        with torch.no_grad():
            ref = hf(torch.tensor([prompt])).logits[0].float()
        got = full_logits(engine, prompt, loops)
        assert (got - ref).abs().max() < 1e-3, f"loops={loops}"


# ----------------------------------------------------------- serving machinery
@PAGES
@pytest.mark.parametrize("chunk", [4, 4096])
def test_matches_full_recompute(arch, chunk, page_size):
    if arch == "dory":
        pytest.skip("last_loop changes semantics under chunking; Dory is checked against HF")
    engine = strong_engine(arch, chunked_prefill_size=chunk, page_size=page_size)
    prompts = random_prompts(5, 3, 13, seed=1)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(10))
    assert all(len(o["output_ids"]) == 10 for o in outs)
    _check_against_oracle(engine, prompts, outs)


def _streamed(engine, prompts, params):
    """``prompts`` handed to the scheduler one request each, as the server's loop and the online benchmark drivers
    do (each request's tokens are handed out as they come: not ``Req.returns_together``); their outputs."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=f"s{i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(params),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    for q in reqs:
        sch.add_request(q)
    while not all(q.finished for q in reqs):
        sch.step()
    sch.flush()
    return [engine._output(q) for q in reqs]


def test_a_batch_queues_its_longest_requests_first_when_asked():
    """``batch_order="longest"``: a call's requests are queued by decode work (max_new_tokens x (passes + 1)), equal ones in the
    call's order, and returned in the call's order with the same tokens; a long request given last then no longer decodes
    on alone. "given" queues them as they come."""
    lens, depths = [4, 4, 6, 4, 4, 7, 4, 24], [2, 2, 1, 2, 3, 1, 2, 2]
    params = [{**_greedy(n), "num_loops": d} for n, d in zip(lens, depths)]
    prompts, seen = random_prompts(8, 6, 14, seed=11), {}
    for order in ("given", "longest"):
        engine = strong_engine("ouro", max_running_requests=2, batch_order=order)
        sch, queued, steps = engine.scheduler, [], []
        add, step = sch.add_request, sch.step
        sch.add_request = lambda r: (queued.append(prompts.index(r.origin_input_ids)), add(r))[1]
        sch.step = lambda: (steps.append(None), step())[1]
        outs = engine.generate(input_ids=prompts, sampling_params=params)
        for prompt, out, d in zip(prompts, outs, depths):
            _check_against_oracle(engine, [prompt], [out], num_loops=d)
        seen[order] = queued, len(steps), [o["output_ids"] for o in outs]
        assert [len(o["output_ids"]) for o in outs] == lens
    assert seen["given"][0] == list(range(8))
    assert seen["longest"][0] == [7, 4, 5, 0, 1, 2, 3, 6]  # (72, 16, 14, then 12 each; by the passes alone 5 were last)
    assert seen["longest"][2] == seen["given"][2] and seen["longest"][1] < seen["given"][1], seen
    with pytest.raises(ValueError, match="batch_order"):
        strong_engine("ouro", batch_order="shortest")


@pytest.mark.parametrize("pack", [None, 12])
@pytest.mark.parametrize("together", [False, True])
def test_prefill_pack_tokens_bounds_the_prompts_sharing_a_forward(pack, together):
    """``prefill_pack_tokens``: a prefill forward admits one more prompt only while the prompts it computes whole hold
    fewer tokens than that (the last one may fill it up to ``chunked_prefill_size``); a long prompt's last chunk does
    not count, so the forward after it still fills up. None: the forward's size. Prompts whose outputs return
    together (one ``Engine.generate`` call: ``Req.returns_together``) fill every forward up to
    ``chunked_prefill_size`` instead, but past the pack a prompt joins only whole, so no prompt is split where the
    pack rule computes it whole (a prompt's chunking changes its bits). Outputs match the oracle."""
    engine = strong_engine("ouro", chunked_prefill_size=40, prefill_pack_tokens=pack)
    sch = engine.scheduler
    assert sch.args.prefill_pack_tokens == (pack or 40)
    forwards, launch = [], sch._launch_prefill

    def recording(reqs, chunks):
        whole = [r.kv_committed_len == 0 and c == len(r.fill_ids) for r, c in zip(reqs, chunks)]
        assert all(r.returns_together == together for r in reqs)
        forwards.append((list(chunks), whole))
        return launch(reqs, chunks)

    sch._launch_prefill = recording
    prompts = (random_prompts(1, 8, 8, seed=3) + random_prompts(1, 30, 30, seed=4) + random_prompts(1, 70, 70, seed=6)
               + random_prompts(6, 8, 8, seed=5))
    if together:
        outs = engine.generate(input_ids=prompts, sampling_params=_greedy(4))
    else:
        outs = _streamed(engine, prompts, _greedy(4))
    bound = 40 if together else (pack or 40)
    for c, whole in forwards:
        assert sum(c) <= 40 and sum(x for x, w in zip(c[:-1], whole[:-1]) if w) < bound, forwards
    if pack and not together:
        assert forwards[0][0] == [8, 30], forwards
        # the 70-token prompt: 40, then its last 30 tokens with the next prompts behind them
        assert forwards[1][0] == [40] and forwards[2][0][0] == 30 and len(forwards[2][0]) > 1, forwards
    elif pack:
        # past the pack the 70-token prompt waits for the next forward rather than being split 2 + 38 + 30: it is
        # split 40 + 30 as without returns_together, and the short prompts fill the forwards behind its last chunk
        assert [c for c, _ in forwards] == [[8, 30], [40], [30, 8, 2], [6, 8, 8, 8, 8]], forwards
    else:
        # every forward but the last is full: 8 + 30 + the 70-token prompt's first 2 tokens, its next 38, its
        # last 30 with the short prompts behind them
        assert [sum(c) for c, _ in forwards[:-1]] == [40] * (len(forwards) - 1), forwards
        assert forwards[0][0] == [8, 30, 2] and max(len(c) for c, _ in forwards) >= 4, forwards
    _check_against_oracle(engine, prompts, outs)


@PAGES
def test_mixed_depth_batch_matches_solo_runs(page_size):
    engine = strong_engine("ouro", max_loops=3, num_loops=3, page_size=page_size)
    prompts = random_prompts(6, 4, 10, seed=2)
    depths = [1, 3, 2, 3, 1, 2]
    batched = engine.generate(input_ids=prompts, sampling_params=[_greedy(6, num_loops=d) for d in depths])
    for prompt, d, out in zip(prompts, depths, batched):
        solo = engine.generate(input_ids=prompt, sampling_params=_greedy(6, num_loops=d))
        assert solo["output_ids"] == out["output_ids"]
        assert out["meta_info"]["loop_schedule"]["num_loops"] == d
        _check_against_oracle(engine, [prompt], [out], num_loops=d)
    assert len({tuple(o["output_ids"]) for o in batched}) > 1


def test_forward_and_prefill_pieces_share_the_graph_route(monkeypatch):
    """``ModelRunner._graph_route`` is the one routing rule of ``forward`` and ``prefill_pieces``: a prefill that a
    graph serves replays it in ``forward`` and is not cut into pieces; one that none serves runs eagerly, whole or a
    loop at a time (``EagerForward``), with the same logits."""
    from conftest import build_forward_batch
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = strong_engine("ouro", max_loops=3, num_loops=3)
    r = engine.runner
    prompt = random_prompts(1, 8, 9, seed=7)[0]

    def batch():
        req = Req(rid="probe", origin_input_ids=list(prompt), sampling_params=SamplingParams(), num_loops=3,
                  kv_policy=r.runtime.kv_policy)
        req.req_pool_idx = r.req_to_token_pool.alloc()
        return build_forward_batch(r, ForwardMode.EXTEND, [req], [list(prompt)])

    assert r.graph_runner is None
    whole = r.forward(batch())
    pieces, got = r.prefill_pieces(batch()), None
    while got is None:
        got = pieces.launch()
    assert pieces.loops == 3 and torch.equal(got, whole)
    replayed = torch.zeros(1, whole.shape[1])
    monkeypatch.setattr(r, "_graph_route", lambda fb, *a, **k: lambda: replayed)
    assert r.prefill_pieces(batch()) is None and r.forward(batch()) is replayed


def test_depth_outside_trained_range_is_rejected():
    engine = strong_engine("ouro", max_loops=3)
    with pytest.raises(ValueError):
        engine.generate(input_ids=[1, 2, 3], sampling_params=_greedy(2, num_loops=4))


@PAGES
def test_prefix_cache_hits_only_same_depth(page_size):
    engine = strong_engine("ouro", max_loops=3, page_size=page_size)
    prompt = random_prompts(1, 24, 24, seed=3)[0]
    first = engine.generate(input_ids=prompt, sampling_params=_greedy(4))
    again = engine.generate(input_ids=prompt, sampling_params=_greedy(4))
    assert again["meta_info"]["cached_tokens"] >= len(prompt) - page_size  # whole pages only
    assert again["output_ids"] == first["output_ids"]
    other = engine.generate(input_ids=prompt, sampling_params=_greedy(4, num_loops=2))
    assert other["meta_info"]["cached_tokens"] == 0
    _check_against_oracle(engine, [prompt], [other], num_loops=2)


@PAGES
def test_small_kv_pool_retracts_and_still_matches(arch, page_size):
    if arch == "dory":
        pytest.skip("last_loop changes semantics under re-prefill; per_loop covered by other archs")
    prompts = random_prompts(8, 6, 12, seed=4)
    ref = strong_engine(arch, max_total_tokens=4096).generate(input_ids=prompts, sampling_params=_greedy(16))
    # no future-KV reservation at admission, so decode runs out of KV and retracts
    small = strong_engine(arch, max_total_tokens=160, chunked_prefill_size=16, page_size=page_size,
                          schedule_conservativeness=0.0)
    out = small.generate(input_ids=prompts, sampling_params=_greedy(16))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert small.scheduler.num_retractions > 0
    # reserving every remaining token at admission (ratio 1) never needs to retract
    reserving = strong_engine(arch, max_total_tokens=160, chunked_prefill_size=16, page_size=page_size,
                              schedule_conservativeness=1.5)
    out = reserving.generate(input_ids=prompts, sampling_params=_greedy(16))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert reserving.scheduler.num_retractions == 0


@PAGES
def test_requests_that_cannot_stop_early_reserve_all_they_generate(page_size):
    """Admission reserves new_token_ratio of a request's remaining tokens, all of them for a
    request that cannot stop early (ignore_eos, no stop tokens): such requests fill a small
    KV pool without a retraction, and produce the same tokens."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(8, 6, 12, seed=4)
    sp = {**_greedy(16), "ignore_eos": True}
    ref = strong_engine("nanbeige", max_total_tokens=4096).generate(input_ids=prompts, sampling_params=sp)
    small = strong_engine("nanbeige", max_total_tokens=160, chunked_prefill_size=16, page_size=page_size)
    out = small.generate(input_ids=prompts, sampling_params=sp)
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert small.scheduler.num_retractions == 0
    sch, r = small.scheduler, small.runner

    def req(**kw):
        return Req(rid="x", origin_input_ids=list(prompts[0]), sampling_params=SamplingParams(max_new_tokens=16, **kw),
                   num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)

    sch.new_token_ratio = 0.25
    assert sch._future([req(ignore_eos=True)]).exact() == [16]
    assert sch._future([req()]).exact() == sch._future([req(ignore_eos=True, stop_token_ids=[3])]).exact() == [4]


def test_a_request_that_may_stop_early_gives_its_rows_back_where_its_budget_ends():
    """What admission lays out for a request that may stop early under ``depth_schedule="sync"`` (``Scheduler._growth``):
    it grows by the ratio's share of what it may generate and, as a request that cannot stop early does, gives every row
    back the step after the last token it may make (it ends there at the latest). Laid out as holding them for good, its
    prompt's rows were kept apart for requests that had ended: a request whose rows grow after it ends waited for it."""
    eng = strong_engine("nanbeige", max_total_tokens=48, chunked_prefill_size=16)
    sch, r = eng.scheduler, eng.runner
    p1, p2 = random_prompts(2, 6, 6, seed=2)
    reqs = [Req(rid=str(i), origin_input_ids=list(p1), sampling_params=SamplingParams(max_new_tokens=8, **kw),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
            for i, kw in enumerate(({"ignore_eos": True}, {"stop_token_ids": [3]}))]
    sch.new_token_ratio = 0.5
    certain, may = (sch._growth(q, sch._expected(q), None) for q in reqs)
    assert certain[2] == may[2] == 9 and (certain[1], may[1]) == (8, 4)
    f = sch._future(reqs[1:])
    assert f.exact() == [4] and f.v[0, -1] == -6  # (after its last token: the 4 rows it took and its 6 prompt rows back)
    # a later request whose rise comes after it ends: the peak is the larger of the two, not their sum
    late = Req(rid="late", origin_input_ids=list(p2), sampling_params=SamplingParams(max_new_tokens=40, ignore_eos=True),
               num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
    assert sch._future(reqs[1:]).exact(late) == [40 - 6]


@PAGES
@pytest.mark.parametrize("whole", [True, False])
def test_a_chunked_prompt_is_admitted_with_room_for_all_of_it(page_size, whole, monkeypatch):
    """``ADMIT_WHOLE_PROMPT``: a prompt longer than a forward is admitted only where the pool holds all of it beside
    what the running requests are owed; it waits, and nothing is retracted (the default). False: admitted at its first
    chunk, its later chunks take the rows reserved for the decoding requests, and a decode step retracts one of them.
    Same tokens either way here."""
    from simpleloop.managers import scheduler
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    monkeypatch.setattr(scheduler, "ADMIT_WHOLE_PROMPT", whole)

    prompts = random_prompts(2, 10, 10, seed=31) + random_prompts(1, 64, 64, seed=32)
    lens = (40, 40, 30)
    ref = strong_engine("nanbeige", max_total_tokens=4096)
    refs = [ref.generate(input_ids=[q], sampling_params={**_greedy(n), "ignore_eos": True})[0]["output_ids"]
            for q, n in zip(prompts, lens)]
    eng = strong_engine("nanbeige", max_total_tokens=160, chunked_prefill_size=16, page_size=page_size)
    sch, r = eng.scheduler, eng.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(q),
                sampling_params=SamplingParams.from_dict({**_greedy(n), "ignore_eos": True}),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, (q, n) in enumerate(zip(prompts, lens))]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    for _ in range(6):
        sch.step()
    # the two hold ~30 rows and are owed ~70 more: 64 + 30 rows do not fit beside them until they end
    sch.add_request(reqs[2])
    started = []
    while sch.has_work():
        sch.step()
        if sch.chunked_req is reqs[2] or reqs[2].kv_committed_len:
            started.append(sum(q.finished for q in reqs[:2]))
    sch.flush()
    if whole:
        assert sch.num_retractions == 0 and started and started[0] >= 1, (sch.num_retractions, started[:3])
    else:
        assert sch.num_retractions == 1 and started[0] == 0, (sch.num_retractions, started[:3])
    assert [q.output_ids for q in reqs] == refs
    _assert_no_leak(eng)


@pytest.mark.parametrize("whole", [True, False])
def test_a_prompt_that_fits_only_without_its_whole_budget_is_served(whole, monkeypatch):
    """A pool smaller than the context and a chat request's budget (max_new_tokens = context - prompt, reserved at
    new_token_ratio): the whole prompt beside its reservation exceeds the pool, so ``ADMIT_WHOLE_PROMPT`` could never
    admit it, even on an idle engine (``step`` raised "cannot schedule pending requests"). It is admitted without its
    reservation, and served (it stops early) with the same tokens as without the rule."""
    from simpleloop.managers import scheduler
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    monkeypatch.setattr(scheduler, "ADMIT_WHOLE_PROMPT", whole)
    ctx, prompt = 256, random_prompts(1, 150, 150, seed=7)[0]
    outs = []
    for stop in (None, "found"):
        eng = strong_engine("nanbeige", max_total_tokens=200, max_context_len=ctx, chunked_prefill_size=16)
        sch, r = eng.scheduler, eng.runner
        sp = {"max_new_tokens": ctx - len(prompt), "temperature": 0.0}
        if stop is not None:
            sp["stop_token_ids"] = [outs[0][3]]  # a token it generates early: it ends well inside the pool
        req = Req(rid="0", origin_input_ids=list(prompt), sampling_params=SamplingParams.from_dict(sp),
                  num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
        sch.add_request(req)
        if stop is None:  # (only to find the token: it would outgrow the pool)
            for _ in range(20):
                sch.step()
            outs.append(list(req.output_ids))
            continue
        while sch.has_work():
            sch.step()
        sch.flush()
        assert req.finished_reason == "stop" and req.output_ids == outs[0][:4]
        _assert_no_leak(eng)


@pytest.mark.parametrize("kw", [{}, dict(disable_overlap_schedule=True), dict(chunked_prefill_size=8),
                                dict(page_size=4), dict(disable_radix_cache=True),
                                dict(max_total_tokens=160, schedule_conservativeness=0.0),
                                dict(speculative_algorithm="ngram", speculative_num_draft_tokens=3)],
                         ids=["overlap", "serial", "chunks", "pages", "no_cache", "pressure", "ngram"])
def test_a_call_interrupted_anywhere_leaves_an_engine_that_serves(kw):
    """A KeyboardInterrupt at any line of a call (while rows are taken, a forward runs, tokens are committed), also a
    second one in the cleanup of the first: the next call on the engine gives the oracle's tokens, for the interrupted
    call's prompts and for longer ones that share their prefixes (no row that no forward wrote is in the prefix
    cache), and every row comes back (``Scheduler.recover``)."""
    engine = strong_engine("ouro", max_running_requests=4, **kw)
    prompts = random_prompts(6, 6, 20, seed=11)
    longer = [p + [7, 3, 5] for p in prompts]
    params = [_greedy(4 + i) for i in range(6)]
    with interrupts(10**9):  # (traced, as the interrupted calls)
        want = engine.generate(input_ids=longer, sampling_params=params)
    _check_against_oracle(engine, longer, want)
    places, twice = set(), 0
    for k in range(30):
        with interrupts(150 + 397 * k, cleanup=1 + 7 * k if k % 3 == 2 else None) as hit:
            try:
                engine.generate(input_ids=prompts, sampling_params=params)
            except KeyboardInterrupt:
                pass
        places.update(hit)
        twice += len(hit) == 2
        if len(hit) < 2:
            assert not hit or not engine.scheduler.has_work(), hit
            _assert_no_leak(engine)
        outs = engine.generate(input_ids=longer, sampling_params=params)
        assert [o["output_ids"] for o in outs] == [o["output_ids"] for o in want], hit
        _assert_no_leak(engine)
    assert len(places) >= 15 and twice >= 3, (places, twice)


def test_a_recovery_interrupted_at_its_last_lines_is_done_again():
    """A second interrupt at each line of ``Scheduler._empty``, the end of ``recover``: the scheduler stays torn until
    the last of them, so the next call recovers it (one that looked whole there, with requests whose rows are gone,
    never returned)."""
    engine = strong_engine("ouro", max_running_requests=2)
    prompts, params = random_prompts(3, 6, 12, seed=9), _greedy(6)
    want = [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=params)]
    for n in range(1, 60):
        with interrupts(1500, cleanup=n, cleanup_within="_empty") as hit, pytest.raises(KeyboardInterrupt):
            engine.generate(input_ids=prompts, sampling_params=params)
        assert hit
        if len(hit) == 1:
            break
        assert engine.scheduler._torn, hit
        assert [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=params)] == want, hit
        _assert_no_leak(engine)
    assert n > 15


def test_a_call_whose_cleanup_never_ran_leaves_nothing_to_the_next(monkeypatch):
    """An interrupt between two steps and another before the cleanup's first line: the scheduler is whole and still holds
    the call's requests. The next call takes them out before it queues its own (``Engine.release_call``)."""
    engine = strong_engine("ouro", max_running_requests=2)
    sch, prompts, params = engine.scheduler, random_prompts(3, 6, 12, seed=9), _greedy(6)
    want = [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=params)]
    step, seen = sch.step, []

    def interrupted():
        step()
        if len(seen) < 3:
            seen.append(None)
            return
        raise KeyboardInterrupt

    def lost(reqs):
        if reqs:  # (not the look for an earlier call's requests, at the start)
            monkeypatch.undo()
            raise KeyboardInterrupt

    monkeypatch.setattr(sch, "step", interrupted)
    monkeypatch.setattr(sch, "abort", lost)
    with pytest.raises(KeyboardInterrupt):
        engine.generate(input_ids=prompts, sampling_params=params)
    left = list(engine._call)
    assert sch.has_work() and not sch._torn and len(left) == 3
    assert [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=params)] == want
    assert "abort" in {q.finished_reason for q in left} and all(q.finished for q in left) and not engine._call
    _assert_no_leak(engine)


def test_an_interrupt_behind_a_calls_last_step_leaves_no_step_in_flight():
    """Every request has ended (by stop tokens) and a discarded step is in flight: the cleanup commits it."""
    engine = strong_engine("ouro", max_running_requests=2)
    sch, prompts = engine.scheduler, random_prompts(2, 6, 12, seed=9)
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(12))
    stops = [{**_greedy(12), "stop_token_ids": [o["output_ids"][4]]} for o in outs]
    step = sch.step

    def last():
        out = step()
        if sch._inflight is not None and all(q.finished for q in engine._call):
            sch.step = step
            raise KeyboardInterrupt
        return out

    sch.step = last
    with pytest.raises(KeyboardInterrupt):
        engine.generate(input_ids=prompts, sampling_params=stops)
    assert not sch.has_work()
    _assert_no_leak(engine)


def test_a_hard_abort_ends_a_prompt_that_rides_in_mixed_steps():
    """``Scheduler.abort`` of a request whose prompt is part-way through mixed steps: it leaves with its rows (it stayed
    in the scheduler and went on to its prompt's end)."""
    engine = strong_engine("ouro", max_running_requests=4)
    sch = engine.scheduler
    reqs = _requests(engine, random_prompts(2, 10, 12, seed=2), n=30)
    sch.add_request(reqs[0])
    while len(reqs[0].output_ids) < 3:
        sch.step()
    sch.flush()
    ride = reqs[1]
    sch.add_request(ride)
    sch.waiting.remove(ride)
    assert sch._init_req_memory(ride)
    sch._ride = ride
    sch.abort([ride])
    assert ride.finished_reason == "abort" and sch._ride is None
    while sch.has_work():
        sch.step()
    sch.flush()
    assert reqs[0].finished_reason == "length" and not ride.output_ids
    _assert_no_leak(engine)


def _two_at_once(a, b, prompts=None, sp=None, rounds=3):
    """Two engines, each serving calls from a thread of its own at the same time: their outputs, and those of the calls
    alone before."""
    import threading

    prompts = prompts or random_prompts(6, 5, 40, seed=8)
    sp = sp or {"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True}

    def serve(engine, out):
        for _ in range(rounds):
            out.append([o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=sp)])

    want, got = ([], []), ([], [])
    serve(a, want[0]), serve(b, want[1])
    threads = [threading.Thread(target=serve, args=x) for x in ((a, got[0]), (b, got[1]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return got, want


def test_two_engines_of_one_gpu_take_turns():
    """Two engines that share a device (``device_turns``, by hand here: the CPU has none) and serve at the same time, each
    from its own thread: one runs at a time, a call as a whole, an ``EngineLoop`` as long as it has requests, and a loop
    that waits for requests keeps nothing."""
    import threading

    from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest

    a, b = strong_engine("ouro", disable_radix_cache=True), strong_engine("ouro", disable_radix_cache=True)
    class Turn:  # (an engine that waits for a turn it never gets fails, where the engine's own lock would wait for ever)
        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            assert self.lock.acquire(timeout=30), "the other engine keeps the GPU"

        def __exit__(self, *exc):
            self.lock.release()

    a._turns = b._turns = [Turn()]
    steps = []  # (the engines' steps in the order they ran)
    for name, engine in (("a", a), ("b", b)):
        engine.scheduler.step = lambda step=engine.scheduler.step, name=name: (steps.append(name), step())[1]
    got, want = _two_at_once(a, b)
    assert got == want
    mine = steps[len(steps) // 2:]
    assert mine.count("a") == mine.count("b") and sum(x != y for x, y in zip(mine, mine[1:])) <= 5  # (3 calls each)

    ended = threading.Event()
    loop = EngineLoop(a, lambda batch: any(o[3] is not None for o in batch) and ended.set()).start()
    assert loop.ready.wait(30)
    b.generate(input_ids=[5, 6, 7], sampling_params={"max_new_tokens": 2})  # (the loop is idle)
    with b.hold_devices():
        steps.clear()
        loop.submit([GenerateRequest("r", [5, 6, 7], {"max_new_tokens": 3, "ignore_eos": True})])
        assert not ended.wait(0.3) and not steps
    assert ended.wait(30) and set(steps) == {"a"}
    loop.shutdown()
    assert loop.error is None and a._turns[0].lock.acquire(blocking=False)
    a._turns[0].lock.release()


def _shared_turn(n=2):
    """A lock and ``n`` engines that take turns by it, as engines of one GPU do (the CPU has no turns)."""
    import threading

    turn, engines = threading.RLock(), [strong_engine("ouro", disable_radix_cache=True) for _ in range(n)]
    for engine in engines:
        engine._turns = [turn]
    return turn, engines


def test_an_interrupted_call_gives_its_turn_back():
    """A Ctrl-C wherever CPython runs signal handlers (at a call, behind the call of a C function) while a call takes the GPU
    or gives it back: the turn does not stay with the thread, or every other thread's engine there would wait for ever."""
    import sys
    import threading

    turn, (engine,) = _shared_turn(1)
    files, seen, kept = (contextlib.__file__, sys.modules[type(engine).__module__].__file__), set(), []

    def free():
        got = []
        thread = threading.Thread(target=lambda: got.append(turn.acquire(timeout=1)) or (got[0] and turn.release()))
        thread.start()
        thread.join()
        return got[0]

    while True:
        hit = []

        def profile(frame, event, arg):
            key = (frame.f_code.co_name, frame.f_lineno, event)
            if not hit and event in ("call", "c_return") and frame.f_code.co_filename in files and key not in seen:
                seen.add(key)
                hit.append(key)
                raise KeyboardInterrupt

        sys.setprofile(profile)
        try:
            engine.generate(input_ids=[5, 6, 7], sampling_params=_greedy(4))
        except KeyboardInterrupt:
            pass
        finally:
            sys.setprofile(None)
        if not hit:
            break
        if not free():
            kept.append(hit[0])
            with contextlib.suppress(RuntimeError):
                while True:
                    turn.release()
    assert len(seen) > 20 and not kept, kept


def test_a_loop_that_waits_for_its_turn_can_be_told_to_stop():
    """``EngineLoop.shutdown`` while another engine has the GPU: a loop without requests needs no turn to end."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    _, (a, b) = _shared_turn()
    loop = EngineLoop(a, lambda batch: None).start()
    assert loop.ready.wait(30)
    with b.hold_devices():
        loop.shutdown(timeout=10)
        assert not loop.alive and loop.error is None


def test_a_loops_sink_may_call_another_engine_of_its_gpu():
    """The sink of ``b``'s loop, whose thread has the turn, calls ``a.generate`` while another thread is in ``a.generate`` and
    waits for the turn: both take the call lock and the turn in one order, so both come back."""
    import threading

    from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest

    _, (a, b) = _shared_turn()
    in_sink, waits, back = threading.Event(), threading.Event(), []

    def call(name):
        a.generate(input_ids=[5, 6, 7], sampling_params=_greedy(4))
        back.append(name)

    def sink(batch):
        if any(o[3] is not None for o in batch):
            in_sink.set()
            waits.wait(10)
            call("sink")

    loop = EngineLoop(b, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest("r", [5, 6, 7], {"max_new_tokens": 2, "ignore_eos": True})])
    assert in_sink.wait(30)
    thread = threading.Thread(target=call, args=("call",), daemon=True)
    thread.start()
    thread.join(0.5)  # (it waits for the turn)
    waits.set()
    thread.join(15)
    assert sorted(back) == ["call", "sink"]
    loop.shutdown()


def test_an_engine_runs_on_clean_scratch_behind_one_that_stopped_half_way():
    """The kernels' scratch, zero between launches, after a start-up or a call that was interrupted (twice: its cleanup too):
    the next engine on the device zeroes it before its own launches."""
    from simpleloop import kernels

    a, b = (strong_engine("ouro", disable_radix_cache=True) for _ in range(2))
    device = a.runner.device
    scratch = kernels.lane_scratch("test_turns", device, (4,), torch.int32)
    try:
        for run in ("call", "loop"):  # (both ways an engine takes its devices)
            a.generate(input_ids=[5, 6, 7], sampling_params=_greedy(2))
            a.scheduler._torn = True
            scratch.fill_(3)
            if run == "call":
                b.generate(input_ids=[5, 6, 7], sampling_params=_greedy(2))
            else:
                b.hold_devices().close()
            assert not scratch.any(), run
            a.scheduler.recover()
        scratch.fill_(3)
        a._take_over()
        b._take_over()
        assert (scratch == 3).all()  # (behind an engine that is well: neither a wait for the device nor the fills)
        a._take_over()
        a._started = False  # (as an engine whose start-up did not end)
        scratch.fill_(3)
        strong_engine("ouro")
        assert not scratch.any()
    finally:
        kernels._LANE_SCRATCH.pop(kernels.lane_scratch_key("test_turns", device, (4,), torch.int32))


def test_a_samplers_draws_do_not_follow_the_default_dtype():
    """The process's default dtype is the checkpoint's while an engine is built, on whatever thread."""
    from simpleloop.layers.sampler import Sampler

    want = Sampler(3, torch.device("cpu")).uniform(64, "cpu")
    torch.set_default_dtype(torch.bfloat16)
    try:
        got = Sampler(3, torch.device("cpu")).uniform(64, "cpu")
    finally:
        torch.set_default_dtype(torch.float32)
    assert got.dtype == torch.float32 and torch.equal(got, want)


def test_what_a_thread_sets_for_its_kernels_is_its_own(monkeypatch):
    """An engine that captures its graphs on one GPU's thread leaves what the kernels of another's read alone: whether new GEMM
    shapes are timed, and the scratch lane."""
    import threading

    from simpleloop import kernels
    from simpleloop.kernels import gemm

    def read():
        return gemm._THREAD.pinning, kernels.lane_sms(), kernels.lane_scratch_key("t", "cpu", (1,), torch.int32)

    monkeypatch.setattr(gemm, "_BASE_ONLY", False)  # (set for good by a multi-device engine of an earlier test: ``no_tuning`` does nothing then)
    before, seen = read(), []
    with gemm.no_tuning(), kernels.scratch_lane(1, 96):
        assert read() != before
        thread = threading.Thread(target=lambda: seen.append(read()))
        thread.start()
        thread.join()
    assert seen == [before] == [read()]


def test_every_graph_capture_leaves_other_threads_alone():
    """``CAPTURE_MODE`` at every capture of the package: PyTorch's default makes CUDA calls of other threads fail meanwhile
    (another engine, on another GPU)."""
    import re
    from pathlib import Path

    import simpleloop

    calls = [(path.name, call) for path in Path(simpleloop.__file__).parent.rglob("*.py")
             for call in re.findall(r"(?:cuda\.graph|capture_begin)\((?:[^()]|\([^()]*\))*\)", path.read_text())]
    assert len(calls) >= 8 and all("capture_error_mode=CAPTURE_MODE" in call for _, call in calls), calls


def test_start_up_ends_with_the_models_products_in_the_eager_gemm_context_then_a_full_collection(monkeypatch):
    """The end of a start-up: the model's ``prefill_products`` for the chunk size, run by ``gemm.warm_up_rows`` in the
    GEMM context of eager forwards (``ModelRunner.eager_gemms``: the kernels cuBLAS picks there), then a full garbage
    collection (the oldest generation's first pause otherwise fell within the first large load)."""
    import gc

    from simpleloop.model_executor.model_runner import ModelRunner
    from simpleloop.models.ouro import OuroForCausalLM

    calls, inside = [], [0]
    eager_gemms = ModelRunner.eager_gemms

    @contextlib.contextmanager
    def recorded(self):
        inside[0] += 1
        with eager_gemms(self):
            yield
        inside[0] -= 1

    def products(self, max_tokens):
        calls.append(("products", max_tokens, inside[0]))
        return [(lambda m: calls.append(("run", m, inside[0])), range(300, 400))]

    collect = gc.collect
    monkeypatch.setattr(ModelRunner, "eager_gemms", recorded)
    monkeypatch.setattr(OuroForCausalLM, "prefill_products", products, raising=False)
    monkeypatch.setattr(gc, "collect", lambda *a: calls.append(("collect", a, inside[0])) or collect(*a))
    engine = strong_engine("ouro", chunked_prefill_size=512)
    first = calls.index(("products", 512, 1))
    assert calls[first:] == [("products", 512, 1), ("run", 300, 1), ("run", 364, 1), ("run", 399, 1),
                             ("collect", (), 0)]
    assert engine.runner.startup["prefill_products"] == 3 and engine.runner.startup["gc_collect_seconds"] >= 0


def test_an_engine_starts_on_clean_scratch_behind_a_start_up_interrupted_at_its_end(monkeypatch):
    """A Ctrl-C in the kernels' warm-up, the last part of a start-up (the scheduler exists by then), its exception and with it
    the engine alive, as in a notebook (``sys.last_value``): the next engine zeroes the scratch."""
    from simpleloop import kernels
    from simpleloop.kernels import jit_variants
    from simpleloop.models.ouro import OuroForCausalLM

    device = strong_engine("ouro").runner.device
    scratch = kernels.lane_scratch("test_start", device, (4,), torch.int32)

    @contextlib.contextmanager
    def recording():
        yield object()

    def warm_up(self, tokens):
        scratch.fill_(3)  # (the launch that counts ran, the one that zeroes the counters did not)
        raise KeyboardInterrupt

    try:
        with monkeypatch.context() as m:
            m.setattr(jit_variants, "recording", recording)
            m.setattr(OuroForCausalLM, "warm_up_prefill_kernels", warm_up, raising=False)
            try:
                strong_engine("ouro")
            except KeyboardInterrupt as e:
                last_value = e
        assert scratch.any()
        strong_engine("ouro")
        assert not scratch.any()
        del last_value
    finally:
        kernels._LANE_SCRATCH.pop(kernels.lane_scratch_key("test_start", device, (4,), torch.int32))


def test_a_build_that_waits_for_a_busy_gpu_keeps_no_other_from_theirs(monkeypatch):
    """A thread builds an engine for a GPU that another engine keeps: an engine for a free GPU is built meanwhile."""
    import threading
    import time

    from simpleloop.entrypoints import engine as module

    locks, here, built = [threading.RLock(), threading.RLock()], threading.local(), []
    monkeypatch.setattr(module, "device_turns", lambda devices: [locks[getattr(here, "gpu", 0)]])

    def build(gpu):
        here.gpu = gpu
        strong_engine("ouro")
        built.append(gpu)

    threads = [threading.Thread(target=build, args=(gpu,), daemon=True) for gpu in (0, 1)]
    with locks[0]:  # (a loop on GPU 0 that has requests)
        threads[0].start()
        time.sleep(0.3)
        threads[1].start()
        threads[1].join(60)
        seen = list(built)
    for thread in threads:
        thread.join(60)
    assert seen == [1] and sorted(built) == [0, 1]


def test_which_gpus_an_engine_holds(monkeypatch):
    """``device_turns``: a lock per CUDA device, the same for every engine, always in one order (two engines on two GPUs that
    took them in different orders would wait for each other). An engine holds those of every device it runs on
    (``engine_devices``), and holds them while it is built."""
    from simpleloop import Engine, ServerArgs
    from simpleloop.model_executor.model_runner import engine_devices
    from simpleloop.utils.device import device_turns

    first, second = device_turns(["cuda:0"]), device_turns(["cuda:1"])
    assert device_turns(["cuda:1", "cpu", "cuda:0", "cuda:1"]) == first + second and device_turns(["cpu"]) == []
    # (no index: the caller's current device at start-up, by its index from then on)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("cuda", "auto"):
        assert [str(d) for d in engine_devices(ServerArgs(model_path="m", device=name))] == ["cuda:1"]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    for kw in (dict(device_map="cuda:0,cuda:1"), dict(device="cuda:0", tp_size=2, tp_devices="cuda:0,cuda:1")):
        assert [str(d) for d in engine_devices(ServerArgs(model_path="m", **kw))] == ["cuda:0", "cuda:1"], kw

    held, built = [], []
    monkeypatch.setattr("simpleloop.entrypoints.engine.device_turns", lambda devices: [turn()])
    monkeypatch.setattr(Engine, "_start", lambda self, hf_config: built.append(list(held)))

    @contextlib.contextmanager
    def turn():
        held.append("turn")
        yield
        held.remove("turn")

    from conftest import CONFIGS

    Engine(ServerArgs(model_path="m", device="cpu"), hf_config=CONFIGS["ouro"]())
    assert built == [["turn"]] and not held


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_two_engines_of_one_gpu_serve_at_once():
    """On one GPU the launches of two engines driven at the same time by two threads interleaved, and their kernels shared
    their scratch: illegal memory accesses, the process lost (Inkling's MoE; ``test_inkling.py`` runs that)."""
    kw = dict(device="cuda", dtype="bfloat16", disable_radix_cache=True)
    a, b = strong_engine("ouro", **kw), strong_engine("ouro", **kw)
    assert a._turns and a._turns == b._turns
    got, want = _two_at_once(a, b)
    assert got == want


def test_calls_from_several_threads_take_turns():
    """``Engine.generate`` from three threads at once: each call gets its own tokens (interleaved calls stepped one
    scheduler from two threads: wrong tokens, rows lost)."""
    import threading

    engine = strong_engine("ouro", max_running_requests=4)
    calls = [random_prompts(4, 6, 14, seed=s) for s in range(3)]
    want = [[o["output_ids"] for o in engine.generate(input_ids=c, sampling_params=_greedy(12))] for c in calls]
    got = [[] for _ in calls]

    def serve(i):
        for _ in range(4):
            got[i].append([o["output_ids"] for o in engine.generate(input_ids=calls[i], sampling_params=_greedy(12))])

    threads = [threading.Thread(target=serve, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [[w] * 4 for w in want]
    _assert_no_leak(engine)


def test_a_generate_call_inside_a_generate_call_of_its_thread_is_refused():
    """As a signal handler may: an error, not a wait for its own lock; the outer call goes on."""
    class Lock:  # (one that fails where the engine's own would wait for ever)
        def __init__(self):
            self.locked = (lock := engine._serving).locked
            self.lock = lock

        def __enter__(self):
            assert self.lock.acquire(timeout=10), "the call waits for the call it is in"

        def __exit__(self, *exc):
            self.lock.release()

    engine = strong_engine("ouro", max_running_requests=2)
    engine._serving = Lock()
    prompts, step, refused = random_prompts(2, 6, 12, seed=9), engine.scheduler.step, []
    want = [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=_greedy(6))]

    def inside():
        if not refused:
            with pytest.raises(RuntimeError, match="inside a generate call") as e:
                engine.generate(input_ids=prompts, sampling_params=_greedy(2))
            refused.append(e)
        return step()

    engine.scheduler.step = inside
    assert [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=_greedy(6))] == want
    assert refused


def _requests(engine, prompts, n=8):
    r = engine.runner
    return [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams(max_new_tokens=n, temperature=0.0),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]


def test_an_interrupted_step_ends_every_request_and_zeroes_the_scratch():
    """``Scheduler.abort`` after an interrupted step: requests the caller does not name (another owner's, waiting ones)
    end too, and the kernels' scratch, which a call stopped half-way leaves dirty, is zero again."""
    from simpleloop import kernels

    engine = strong_engine("ouro", max_running_requests=2)
    sch = engine.scheduler
    device = str(engine.runner.device)
    scratch = kernels.lane_scratch("test_recover", device, (4,), torch.int32)
    try:
        reqs = _requests(engine, random_prompts(4, 6, 12, seed=3))
        for q in reqs:
            sch.add_request(q)
        for _ in range(3):
            sch.step()
        with interrupts(60) as hit, pytest.raises(KeyboardInterrupt):
            sch.step()
        assert hit
        scratch.fill_(3)
        sch.abort(reqs[:1])
        assert [q.finished_reason for q in reqs] == ["abort"] * 4 and not sch.has_work()
        # (stopped in the launch of a prefill: its requests have left the queue, and no list holds them yet)
        reqs, forward = _requests(engine, random_prompts(3, 6, 12, seed=4)), engine.runner.forward
        for q in reqs:
            sch.add_request(q)

        def stopped(*args, **kw):
            engine.runner.forward = forward
            raise RuntimeError("out of memory")

        engine.runner.forward = stopped
        with pytest.raises(RuntimeError, match="out of memory"):
            sch.step()
        assert len(sch.waiting) < 3 and not sch.running
        sch.recover()
        assert [q.finished_reason for q in reqs] == ["abort"] * 3 and not sch.has_work()
        # (a request the scheduler never had ends too where the caller names it; one that had finished keeps its reason)
        reqs = _requests(engine, random_prompts(3, 6, 12, seed=5))
        for q in reqs[:2]:
            sch.add_request(q)
        sch.step()
        reqs[1].finished_reason = "stop"
        scratch.fill_(3)
        sch._torn = True
        sch.abort(reqs)
        assert [q.finished_reason for q in reqs] == ["abort", "stop", "abort"]
        assert all(q.req_pool_idx is None and q.kv_committed_len == 0 for q in reqs)
        assert not scratch.any()
        _assert_no_leak(engine)
        scratch.fill_(3)
        kernels.zero_lane_scratch(["cuda:0" if device == "cpu" else "cpu"])  # (another engine's devices)
        assert scratch.tolist() == [3] * 4
    finally:
        kernels._LANE_SCRATCH.pop(kernels.lane_scratch_key("test_recover", device, (4,), torch.int32))


def test_a_request_that_cannot_be_scheduled_leaves_the_scheduler_whole():
    """``CannotSchedule`` changes nothing: once there is room the request is served, and an abort then ends only the
    request it names (an engine loop goes on after it)."""
    from simpleloop.managers.scheduler import CannotSchedule

    engine = strong_engine("ouro", max_running_requests=2, max_total_tokens=64)
    sch, alloc = engine.scheduler, engine.runner.token_allocator
    reqs = _requests(engine, random_prompts(2, 10, 10, seed=1))
    want = engine.generate(input_ids=[q.origin_input_ids for q in reqs], sampling_params=_greedy())
    sch.tree_cache.clear()
    alloc.clear()
    taken = alloc.alloc(60)
    sch.add_request(reqs[0])
    with pytest.raises(CannotSchedule):
        sch.step()
    alloc.free(taken)
    sch.add_request(reqs[1])
    while len(reqs[1].output_ids) < 2:
        sch.step()
    sch.abort(reqs[1:])
    while sch.has_work():
        sch.step()
    sch.flush()
    assert [q.finished_reason for q in reqs] == ["length", "abort"] and reqs[0].output_ids == want[0]["output_ids"]
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("dropped", [2, 3])
def test_rows_past_the_output_go_back_before_the_prefix_cache(page_size, dropped):
    """A request that ends while steps launched behind its last token hold rows for it: its KV rows run past its prompt
    and output (a request that joined a decode step from the side stream and stops at its first token is in two steps
    by then, sync steps too). Here: the last ``dropped`` tokens taken off its output. The prefix cache gets a row per
    token (a node of more rows than tokens broke the next prompt that went on from it), the others are free."""
    engine = strong_engine("ouro", page_size=page_size)
    sch, r = engine.scheduler, engine.runner
    prompt = random_prompts(1, 13, 13, seed=5)[0]
    req = Req(rid="0", origin_input_ids=prompt, sampling_params=SamplingParams(max_new_tokens=30, temperature=0.0),
              num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
    sch.add_request(req)
    while len(req.output_ids) < 8:
        sch.step()
    sch.flush()
    del req.output_ids[-dropped:]
    assert req.kv_committed_len == req.fill_len - 1 + dropped
    sch.running.remove(req)
    req.finished_reason = "stop"
    sch._release(req)
    assert all(len(n.key) == len(n.value) for n in sch.tree_cache._iter_nodes())
    _assert_no_leak(engine)
    longer = req.fill_ids + [5, 7, 9]
    out = engine.generate(input_ids=longer, sampling_params=_greedy())
    assert out["meta_info"]["cached_tokens"] >= req.fill_len - page_size
    _check_against_oracle(engine, [longer], [out])
    _assert_no_leak(engine)


def _assert_no_leak(engine):
    """Every KV token is either free or held by the prefix cache; every request row is free."""
    sch, runner = engine.scheduler, engine.runner
    assert sch._inflight is None and not sch.running
    assert runner.req_to_token_pool.available_size() == runner.req_to_token_pool.size
    cached = sch.tree_cache.total_size() if hasattr(sch.tree_cache, "total_size") else 0
    assert runner.token_allocator.available_size() + cached == runner.max_total_tokens
    for g in range(1, len(runner.allocators)):  # windowed families: free or held by the cache
        assert runner.allocators[g].available_size() + sch.tree_cache.window_size(g) == runner.family_capacity[g], g


def _small_pool(**kw):
    """A KV pool of 16 tokens and a context of 64 (``test_http_server.py``'s, where the pool ends a request early)."""
    from conftest import make_engine, ouro_config

    return make_engine(ouro_config(), max_total_tokens=16, max_context_len=64, chunked_prefill_size=8, page_size=1,
                       schedule_conservativeness=1.0, **kw)


@pytest.mark.parametrize("overlap", [False, True])
def test_a_request_that_never_fits_beside_its_future_tokens_runs_alone(overlap):
    """A KV pool smaller than the context. A prompt that ran before is cached: run again, its own cached prefix is
    locked beside it, and prompt + the tokens it is owed exceed the pool even on an idle engine (a fresh engine admits
    the prompt at its first chunk, which leaves the rest of the prompt out). A budget larger than the pool alike.
    Such a request was never admitted ("cannot schedule pending requests"); alone in the engine it is admitted now
    without its future tokens, and ends as "length" where the pool holds no more of it, with a fresh engine's
    tokens."""
    from conftest import make_engine, ouro_config

    sp = {"max_new_tokens": 4, "ignore_eos": True, "temperature": 0.0}
    long = list(range(1, 16))
    fresh = _small_pool(disable_overlap_schedule=not overlap).generate(input_ids=long, sampling_params=sp)
    engine = _small_pool(disable_overlap_schedule=not overlap)
    assert engine.generate(input_ids=long, sampling_params=sp)["output_ids"] == fresh["output_ids"]
    assert len(engine.generate(input_ids=[1, 2, 3], sampling_params=sp)["output_ids"]) == 4
    again = engine.generate(input_ids=long, sampling_params=sp)
    assert again["meta_info"]["cached_tokens"] > 0 and again["meta_info"]["finish_reason"] == "length"
    assert again["output_ids"] == fresh["output_ids"]
    big = {**sp, "max_new_tokens": 40}  # the tokens of a large pool, up to where the small one is full
    ref = make_engine(ouro_config(), max_context_len=64).generate(input_ids=[4, 5, 6], sampling_params=big)
    out = engine.generate(input_ids=[4, 5, 6], sampling_params=big)
    assert out["meta_info"]["finish_reason"] == "length" and 3 <= len(out["output_ids"]) < 40
    assert out["output_ids"] == ref["output_ids"][: len(out["output_ids"])]
    assert engine.scheduler.num_kv_truncations == 3
    _assert_no_leak(engine)


@pytest.mark.parametrize("overlap", [False, True])
def test_a_request_too_large_for_its_reservation_waits_until_it_is_alone(overlap):
    """The admission without future tokens is only for a request that would never be admitted otherwise: while
    another request runs, it waits (what it is owed does not fit beside that one), and starts once that one ended;
    the request that fits with its reservation is admitted as before."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = _small_pool(disable_overlap_schedule=not overlap)
    sch, r = engine.scheduler, engine.runner

    def req(rid, ids, n):
        return Req(rid=rid, origin_input_ids=ids, num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams(max_new_tokens=n, ignore_eos=True, temperature=0.0))

    a, b = req("a", [1, 2, 3], 6), req("b", [4, 5, 6], 40)
    sch.add_request(a)
    sch.add_request(b)
    started = []
    while sch.has_work():
        sch.step()
        if not started and b.req_pool_idx is not None:
            started.append(a.finished)
        assert a.req_pool_idx is not None or a.finished  # (admitted in the first step)
    sch.flush()
    assert started == [True] and a.finished_reason == "length" and len(a.output_ids) == 6
    assert b.finished_reason == "length" and sch.num_kv_truncations == 1
    _assert_no_leak(engine)


@PAGES
def test_n_samples_share_the_prompt(page_size):
    """n copies of a prompt: one computes it, the others reuse it in the next round."""
    engine = strong_engine("ouro", max_loops=3, page_size=page_size)
    prompt = random_prompts(1, 40, 40, seed=21)[0]
    outs = engine.generate(input_ids=prompt, sampling_params={**_greedy(6), "n": 4})
    assert len(outs) == 4 and len({tuple(o["output_ids"]) for o in outs}) == 1  # greedy: identical
    cached = sorted(o["meta_info"]["cached_tokens"] for o in outs)
    assert cached[0] == 0 and all(c >= len(prompt) - page_size for c in cached[1:])
    _check_against_oracle(engine, [prompt], outs[:1])
    sampled = engine.generate(input_ids=prompt, sampling_params={"max_new_tokens": 8, "temperature": 1.0, "n": 4})
    assert len({tuple(o["output_ids"]) for o in sampled}) > 1
    _assert_no_leak(engine)


@PAGES
def test_shared_prefix_in_one_batch_is_computed_once(page_size):
    """Requests with a common system prompt, submitted together, match the solo runs."""
    engine = strong_engine("nanbeige", page_size=page_size)
    system = random_prompts(1, 48, 48, seed=22)[0]
    prompts = [system + q for q in random_prompts(5, 3, 7, seed=23)]
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
    hits = [o["meta_info"]["cached_tokens"] for o in outs]
    assert sum(h >= len(system) - page_size for h in hits) == len(prompts) - 1, hits
    _check_against_oracle(engine, prompts, outs)
    _assert_no_leak(engine)


# ------------------------------------------------------------ windowed KV families
_WINDOWED = {"iquest": {}, "dory": {"kv_policy": "per_loop"}}


@PAGES
@pytest.mark.parametrize("arch", sorted(_WINDOWED))
def test_windowed_kv_matches_full_allocation(arch, page_size):
    """Sliding-window slots in their own pools (rows freed once out of the window) give
    the same tokens as allocating them for every token."""
    kw = _WINDOWED[arch]
    prompts = random_prompts(6, 3, 20, seed=31)
    ref = strong_engine(arch, disable_windowed_kv=True, **kw).generate(input_ids=prompts, sampling_params=_greedy(24))
    engine = strong_engine(arch, page_size=page_size, chunked_prefill_size=5, **kw)
    assert len(engine.runner.families) == 2
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(24))
    for a, b in zip(out, ref):
        assert a["output_ids"] == b["output_ids"]
        lp_a, lp_b = a["meta_info"]["output_token_logprobs"], b["meta_info"]["output_token_logprobs"]
        assert max(abs(x - y) for x, y in zip(lp_a, lp_b)) < 1e-4
    _assert_no_leak(engine)


def test_windowed_rows_stay_within_the_window():
    engine = strong_engine("iquest", disable_radix_cache=True)
    sch, runner = engine.scheduler, engine.runner
    w = runner.families[1].window
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    reqs = [Req(f"w{i}", ids, SamplingParams(max_new_tokens=30, temperature=0.0), runner.default_loops,
                runner.runtime.kv_policy) for i, ids in enumerate(random_prompts(4, 10, 16, seed=32))]
    for r in reqs:
        sch.add_request(r)
    peak = 0
    while not all(r.finished for r in reqs):
        sch.step()
        used = runner.family_capacity[1] - runner.allocators[1].available_size()
        assert used <= len(sch.running) * w + 1, (used, len(sch.running))
        peak = max(peak, runner.family_capacity[0] - runner.token_allocator.available_size())
    sch.flush()
    assert peak > 4 * w  # the full-attention pool did hold the whole sequences
    _assert_no_leak(engine)


@pytest.mark.parametrize("arch", sorted(_WINDOWED))
@pytest.mark.parametrize("cached, lens", [(True, (1, 3)), (True, (8, 12)), (False, (1, 3))])
def test_windows_that_will_grow_are_reserved_at_admission(arch, cached, lens):
    """Admission keeps free the rows a request's window still grows by (``Scheduler._growth``): its own rows up
    to the window, beside its prompt's window, which the prefix cache keeps locked for it until then (a prompt longer
    than the window too). Counted as nothing, a small windowed pool was filled at admission by prompts shorter than the
    window, or by prompts whose windows were locked in the cache, and the windows then grew into each other: 3-18 of
    these 16 requests were retracted (TML on B200: 39 retractions at a running bound of 256, 346 at 512)."""
    kw = _WINDOWED[arch]
    prompts = random_prompts(16, *lens, seed=3)
    sp = _greedy(24, ignore_eos=True)
    ref = strong_engine(arch, **kw).generate(input_ids=prompts, sampling_params=sp)
    engine = strong_engine(arch, windowed_kv_ratio=0.005, chunked_prefill_size=16, disable_radix_cache=not cached, **kw)
    out = engine.generate(input_ids=prompts, sampling_params=sp)
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert engine.scheduler.num_retractions == 0
    _assert_no_leak(engine)


@pytest.mark.parametrize("cached", [True, False])
def test_a_window_reserves_what_it_will_hold_step_by_step(cached):
    """What a request's windowed rows will grow by (``Scheduler._growth``, ``_FutureRows``): its own rows up to the
    window, beside its prompt's window where the prefix cache keeps that for it (from nothing then; from its prompt's
    window less the row of its first token otherwise: what its prompt's forward leaves it), and nothing more once its
    window is full; as many as it grows by in all (the peak of ``_FutureRows``), not more. Weighed before its prompt is
    computed it grows by what it grows by right after (the bound kept from its admission holds then too)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", disable_radix_cache=not cached)
    sch, runner = engine.scheduler, engine.runner
    w = runner.families[1].window
    req = Req("w", random_prompts(1, 3 * w, 3 * w, seed=5)[0], SamplingParams(max_new_tokens=4 * w, temperature=0.0, ignore_eos=True),
              runner.default_loops, runner.runtime.kv_policy)
    before = sch._future([req]).exact()
    assert before[1] == (w if cached else 1)  # (a prompt of three windows, not computed yet)
    sch.add_request(req)
    grew = []
    while not req.finished:
        sch.step()
        if req.kv_committed_len >= len(req.origin_input_ids) and not req.finished:
            grew.append((sch._future([req]).exact(), sch._remaining(req)))
    sch.flush()
    assert all(g[0] == left for g, left in grew)  # (family 0: a row per token it may still generate)
    assert grew[0][0][1] == before[1]  # (its prompt computed, no token yet)
    assert max(g[1] for g, _ in grew[2 * w:]) <= 1 and max(g[1] for g, _ in grew) <= w
    _assert_no_leak(engine)


@pytest.mark.parametrize("ran, new, peak", [(12, 100, 10), (2, 2, 4)])
def test_a_prompt_window_given_back_lets_another_request_in(ran, new, peak, monkeypatch):
    """With the prefix cache a request holds its prompt's window (locked in the cache for it) beside its own rows until those
    hold a window, and gives it back then, or where it ends (``Scheduler._growth``: ``locked``). Admission counts both: a
    request that decodes with 5 rows of its window left to grow and one that arrives to grow a window of its own peak at 10
    rows, not 21 (the first's prompt window goes back before the second's window is full); a request of two tokens beside
    one that has 15 rows left to grow, at 4, not 15 (its own prompt window goes back where it ends). With exactly that room in
    the windowed pool the second is admitted at once, and nothing is retracted."""
    from simpleloop.managers import scheduler as sm

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16), disable_overlap_schedule=True)
    sch, runner = engine.scheduler, engine.runner
    w = runner.families[1].window
    prompts = random_prompts(2, 3 * w, 3 * w, seed=21)
    first = Req("A", prompts[0], SamplingParams(max_new_tokens=200, temperature=0.0, ignore_eos=True), runner.default_loops,
                runner.runtime.kv_policy)
    sch.add_request(first)
    while len(first.output_ids) < ran:
        sch.step()
    second = Req("B", prompts[1], SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True), runner.default_loops,
                 runner.runtime.kv_policy)
    alloc, admitted, make_room = runner.allocators[1], [], sm.Scheduler._make_room

    def with_room_for_the_peak(self, needs, future, req, *rest):
        if req is not second or admitted:
            return make_room(self, needs, future, req, *rest)
        assert future.exact(req)[1] == peak
        held = alloc.alloc(alloc.available_size() - needs[1] - peak)
        try:
            admitted.append(make_room(self, needs, future, req, *rest))
        finally:
            alloc.free(held)
        return admitted[0]

    monkeypatch.setattr(sm.Scheduler, "_make_room", with_room_for_the_peak)
    sch.add_request(second)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert admitted == [True] and sch.num_retractions == 0 and len(second.output_ids) == new
    _assert_no_leak(engine)


def test_one_request_s_steps_ahead_are_laid_out_as_any_set_s():
    """``_FutureRows._curve`` (one request weighed at admission, at once) gives what the general layout gives
    (``_lay``): rises at any rate clipped at their top, windows with and without a locked prompt window, requests that
    end and requests that may not, events past the last step."""
    import math
    import random

    import numpy as np

    from simpleloop.managers.scheduler import _FutureRows

    rng = random.Random(0)
    for _ in range(600):
        n, h = rng.choice([1, 2, 3]), rng.choice([50, 300, 1200])
        f = _FutureRows.__new__(_FutureRows)
        f.v, f.tail, f.top = np.zeros((n, h)), np.zeros(n), [0] * n
        rate, left = rng.choice([1.0, 0.4, 1 / 3, 0.25]), rng.randint(0, 600)
        wins = [(w, min(w, rng.randint(0, 2 * w)), rng.choice([0, rng.randint(1, w)]))
                for w in (rng.choice([4, 6, 64, 128]) for _ in range(n - 1))]
        x = (rate, left * rng.choice([1.0, 0.7, 0.1]), left / rate + 1 if rng.random() < 0.6 else math.inf,
             rng.randint(0, 900), wins, rng.choice([0, 1, 3]))
        v, tail = f._lay([x])
        assert np.allclose(f._curve(x), v + tail[:, None] * (np.arange(h) == h - 1), atol=1e-6), x


def _assert_read_at_once_as_one_by_one(sch, reqs):
    """``Scheduler._columns`` / ``_rises_of`` / ``_growths`` (requests read in one pass, as arrays) against
    ``_expected``, ``_rises`` and ``_growth`` request by request: the same values, bit for bit (the admission's
    decisions compare them)."""
    import numpy as np

    from simpleloop.managers.scheduler import _Growths

    takes = [sch._expected(r) for r in reqs]
    cols = sch._columns(reqs)
    assert cols.take.tolist() == takes
    for ahead in (0, 2):
        assert sch._rises_of(cols, ahead) == sch._rises(reqs, takes, ahead)
        k = len(reqs) // 2
        assert sch._rises_of(cols, ahead, 0, k) == sch._rises(reqs[:k], takes[:k], ahead)
        assert sch._rises_of(cols, ahead, k, len(reqs)) == sch._rises(reqs[k:], takes[k:], ahead)
    late = [t * 0.5 for t in takes[-3:]]  # (the takes counted where the last requests joined)
    assert sch._columns(reqs, late).take.tolist() == [*takes[: len(takes) - len(late)], *late]
    timing = sch._timing(reqs)
    got, want = sch._growths(cols, timing), _Growths.of([sch._growth(r, t, timing) for r, t in zip(reqs, takes)])
    for f in ("rate", "grow", "end", "own0", "ahead"):
        assert getattr(got, f).tobytes() == getattr(want, f).tobytes(), f
    for f in ("w", "own", "locked"):
        assert [x.tobytes() for x in getattr(got, f)] == [x.tobytes() for x in getattr(want, f)], f
    return np.count_nonzero(np.concatenate([np.zeros(1), *got.locked])), timing


@pytest.mark.parametrize("arch,cached,page_size", [("iquest", True, 1), ("iquest", False, 1), ("iquest", True, 4),
                                                   ("iquest", False, 8), ("ouro", True, 1), ("dory", True, 1)])
def test_a_round_s_requests_are_read_at_once_as_one_by_one(arch, cached, page_size, monkeypatch):
    """The steps ahead of a round's requests are counted and laid out from their fields read in one pass
    (``Scheduler._columns``, as arrays): the values counting them request by request gives (``_rises``, ``_growth``:
    one ``_read`` for both), bit for bit, at every admission of a load whose pool binds (requests decoding with windows
    of their own, in whole pages too, prompts not computed yet, prefix hits that lock a prompt's window, requests that may
    stop early and that cannot). Request by request, a round at a running bound of 512 cost TML on B200 up to 1.8 of the
    3.14 s its admission took per load."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    cfg = CONFIGS[arch](loop_window_size=16) if arch == "iquest" else None
    engine = strong_engine(arch, cfg=cfg, disable_radix_cache=not cached, max_running_requests=24,
                           max_total_tokens=1200, chunked_prefill_size=64, page_size=page_size)
    sch, runner = engine.scheduler, engine.runner
    assert page_size == 1 or all(pg == page_size for _, _, pg in sch._windows)
    seen = {"checks": 0, "locked": 0}
    real = sch._make_room

    def make_room(needs, future, req, *a):
        locked, _ = _assert_read_at_once_as_one_by_one(sch, [*sch.running, *sch._ahead(), req])
        seen["checks"] += 1
        seen["locked"] += locked
        return real(needs, future, req, *a)

    monkeypatch.setattr(sch, "_make_room", make_room)
    shared = random_prompts(2, 30, 40, seed=3)
    for i, p in enumerate(random_prompts(60, 4, 50, seed=4)):
        p = shared[i % 2] + p[:8] if cached and i % 3 == 0 else p
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=5 + 7 * (i % 9), temperature=0.0, ignore_eos=True,
                                                       stop_token_ids=[runner.vocab_size - 1] if i % 2 else None),
                            runner.default_loops, runner.runtime.kv_policy))
    while sch.has_work():
        sch.step()
    sch.flush()
    assert seen["checks"] > 20
    if cached and arch == "iquest":
        assert seen["locked"] > 0  # (prompt windows the cache holds for one request alone were read)


@pytest.mark.parametrize("page_size", [1, 4, 8])
def test_the_windowed_rows_admission_reads_are_those_the_pools_hold(page_size):
    """What admission reads a decoding request holds in each windowed family (``Scheduler._read``: its own rows, whole
    pages in a paged family) is what the pools hold for it: without the prefix cache, at every step where every running
    request decodes, the rows read add up to the rows each windowed pool has handed out. Counted a page more (or less)
    per request, admission reserved a page too few (too many) for each running request's window."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16), disable_radix_cache=True,
                           disable_overlap_schedule=True, page_size=page_size)
    sch, runner = engine.scheduler, engine.runner
    for i, p in enumerate(random_prompts(6, 4, 40, seed=21)):
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=10 + 9 * i, temperature=0.0, ignore_eos=True),
                            runner.default_loops, runner.runtime.kv_policy))
    checks = 0
    while sch.has_work():
        sch.step()
        reqs = [r for r in sch.running if not r.finished]
        if reqs and all(r.kv_committed_len >= len(r.origin_input_ids) for r in reqs) and len(reqs) == len(sch.running):
            cols = sch._columns(reqs)
            for (g, _, _), own in zip(sch._windows, cols.own):
                assert own.sum() == runner.family_capacity[g] - runner.allocators[g].available_size(), (g, checks)
            checks += 1
    sch.flush()
    assert checks > 20
    _assert_no_leak(engine)


@pytest.mark.parametrize("page_size", [1, 4])
def test_the_prompt_window_admission_reads_as_locked_covers_what_the_cache_holds_for_it(page_size, monkeypatch):
    """The rows of a decoding request's prompt window that the prefix cache holds for it alone, which go back once its
    own rows hold a window (``Scheduler._read``: ``locked``), are at least the rows its lock holds in the cache (the
    nodes up to the lock's boundary that no other request locks), at every admission of a load of shared prefixes:
    counted fewer, admission would hand them out while they are still held. (It counts the window, a row more than the
    window less one a query reads; nodes another request locks too count as its.)"""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16), max_running_requests=24,
                           max_total_tokens=1200, chunked_prefill_size=64, page_size=page_size)
    sch, runner = engine.scheduler, engine.runner
    seen = {"locked": 0}
    real = sch._make_room

    def make_room(needs, future, req, *a):
        reqs = [r for r in sch.running if r.win_start and r.kv_committed_len >= len(r.origin_input_ids)]
        cols = sch._columns(reqs)
        for i, r in enumerate(reqs):
            for j, (g, _, _) in enumerate(sch._windows):
                lock, held = r.win_locks[g] if r.win_locks else None, 0
                if lock is not None and lock[0].win_lock[g] == 1:
                    node, top = lock
                    while node is not None and node.parent is not None:
                        held += len(node.key) if node.win[g] is not None and node.win_lock[g] == 1 else 0
                        if node.uid == top:
                            break
                        node = node.parent
                assert cols.locked[j][i] >= held, (r.rid, g, cols.locked[j][i], held)
                seen["locked"] += held > 0
        return real(needs, future, req, *a)

    monkeypatch.setattr(sch, "_make_room", make_room)
    shared = random_prompts(2, 30, 40, seed=3)
    for i, p in enumerate(random_prompts(60, 4, 50, seed=4)):
        sch.add_request(Req(f"r{i}", shared[i % 2] + p[:8] if i % 3 == 0 else p,
                            SamplingParams(max_new_tokens=5 + 7 * (i % 9), temperature=0.0, ignore_eos=True),
                            runner.default_loops, runner.runtime.kv_policy))
    while sch.has_work():
        sch.step()
    sch.flush()
    assert seen["locked"] > 100, seen
    _assert_no_leak(engine)


@pytest.mark.parametrize("kept", [False, True])
def test_a_round_lays_out_the_requests_it_counted_and_those_that_joined_since(kept):
    """A round reads its requests once (``Scheduler._columns``) for the bound and the layout after it
    (``_FutureRows``: made without a kept bound, or counted afresh by ``refresh``); a request that joins in between
    (``add``, not weighed) is read again with them, and the layout is that of every request at once."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16))
    sch, runner = engine.scheduler, engine.runner
    for i, p in enumerate(random_prompts(5, 8, 40, seed=11)):
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=30, temperature=0.0, ignore_eos=True),
                            runner.default_loops, runner.runtime.kv_policy))
    while not sch.running or any(r.kv_committed_len < len(r.origin_input_ids) for r in sch.running):
        sch.step()
    sch.step()
    new = [Req(f"n{i}", p, SamplingParams(max_new_tokens=200 - 150 * i, temperature=0.0, ignore_eos=True),
               runner.default_loops, runner.runtime.kv_policy) for i, p in enumerate(random_prompts(2, 6, 30, seed=12))]
    held = list(sch.running)
    # (a bound kept from earlier rounds, stale since a decode step; or none: counted where the set is made)
    sch._bound, sch._bound_fresh = ([0.0] * len(runner.allocators) if kept else None), False
    future = sch._future(held, track=True)
    assert future.refresh() == kept  # (read for the bound: by the recount, or where the set was made)
    future.add(new[0])  # (admitted without a weighing: read again at the layout)
    assert future.exact(new[1]) == sch._future([*held, new[0]]).exact(new[1])
    sch.flush()


def test_a_fresh_count_of_the_bound_holds_the_requests_only_weighed_beside_the_running_ones():
    """A bound counted afresh (``_FutureRows.refresh``) is that of the requests that hold rows (the scheduler's, kept for
    later rounds) and, for this round, of those only weighed beside them (``add(admitted=False)``: a backlog's prompts,
    ``_backlog_follows``): at least the peak of the steps of all of them laid out."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16))
    sch, runner = engine.scheduler, engine.runner
    for i, p in enumerate(random_prompts(4, 8, 40, seed=13)):
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=20, temperature=0.0, ignore_eos=True),
                            runner.default_loops, runner.runtime.kv_policy))
    while not sch.running or any(r.kv_committed_len < len(r.origin_input_ids) for r in sch.running):
        sch.step()
    held = list(sch.running)
    guests = [Req(f"g{i}", p, SamplingParams(max_new_tokens=300, temperature=0.0, ignore_eos=True), runner.default_loops,
                  runner.runtime.kv_policy) for i, p in enumerate(random_prompts(3, 30, 40, seed=14))]
    sch._bound, sch._bound_fresh = [0.0] * len(runner.allocators), False  # (kept from earlier rounds, stale)
    future = sch._future(held, track=True)
    for g in guests:
        future.add(g, admitted=False)
    assert future.refresh()
    assert sch._bound == sch._future(held).bound  # (the scheduler keeps the running requests' alone)
    whole = sch._future([*held, *guests]).exact()
    assert all(u >= x for u, x in zip(future.upper(), whole)) and future.upper()[0] > sch._future(held).upper()[0] + 800
    sch.flush()


@pytest.mark.parametrize("cached", [True, False])
def test_a_request_admitted_after_it_was_weighed_joins_the_steps_laid_out(cached, monkeypatch):
    """A request admitted right after ``_FutureRows.exact`` weighed it joins the steps laid out with the curve weighed
    (``_FutureRows.add``): no layout of it alone at the next weighing (numpy's calls cost more than the weighing), and the
    steps ahead and their peak are those of a layout of every request at once."""
    import numpy as np

    from simpleloop.managers import scheduler as sm
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", cfg=CONFIGS["iquest"](loop_window_size=16), disable_radix_cache=not cached)
    sch, runner = engine.scheduler, engine.runner
    for i, p in enumerate(random_prompts(6, 8, 40, seed=7)):
        sch.add_request(Req(f"r{i}", p, SamplingParams(max_new_tokens=20 + 3 * i, temperature=0.0, ignore_eos=i % 2 == 0),
                            runner.default_loops, runner.runtime.kv_policy))
    while not sch.running or any(r.kv_committed_len < len(r.origin_input_ids) for r in sch.running):
        sch.step()
    sch.step()  # (a decode step: every running request holds rows of its own in the windowed family)
    new = [Req(f"n{i}", p, SamplingParams(max_new_tokens=12 + 5 * i, temperature=0.0, ignore_eos=i == 1),
               runner.default_loops, runner.runtime.kv_policy) for i, p in enumerate(random_prompts(3, 6, 30, seed=8))]
    lays = []
    real_lay = sm._FutureRows._lay
    monkeypatch.setattr(sm._FutureRows, "_lay", lambda self, xs: lays.append(len(xs)) or real_lay(self, xs))
    future = sch._future(list(sch.running))
    for req in new:
        weighed = future.exact(req)
        future.add(req)
        assert future.exact() == weighed  # (its curve joined: the peak weighed is the peak now)
    assert lays == [len(sch.running)]  # (the running requests at the first weighing, none alone after it)
    monkeypatch.setattr(sm._FutureRows, "_lay", real_lay)
    whole = sch._future([*sch.running, *new])
    assert whole.exact() == future.exact()
    assert np.allclose(whole.v[:, : future.v.shape[1]], future.v, atol=1e-9)
    sch.flush()


@pytest.mark.parametrize("cached", [True, False])
def test_the_admission_bounds_hold_the_windows_the_layout_finds(cached, monkeypatch):
    """Where the bound of the steps ahead holds an admission, the steps are not laid out (``_FutureRows.upper``,
    ``Scheduler._bound``): it is at least their peak (``exact``) at every admission of loads that mix requests that may stop
    early and requests that cannot, in a small windowed pool. A prompt not computed yet was counted at its prompt's window,
    where its forward leaves it the window less the row of its first token: without the prefix cache the bound fell 1-4 rows
    short of the peak (130 of 3,486 admissions), and whether a request was admitted depended on whether the bound was kept or
    counted afresh."""
    import random

    seen = admission_bounds(monkeypatch)
    for seed in range(2):
        engine = strong_engine("iquest", windowed_kv_ratio=0.01, chunked_prefill_size=16, disable_radix_cache=not cached,
                               max_total_tokens=1500)
        rng = random.Random(seed)
        prompts = random_prompts(40, 4, 60, seed=seed)
        sp = [{"max_new_tokens": rng.randint(4, 60), "temperature": 0.0,
               **({"ignore_eos": True} if rng.random() < 0.5 else {"stop_token_ids": [rng.randint(3, 90)]})} for _ in prompts]
        engine.generate(input_ids=prompts, sampling_params=sp)
        _assert_no_leak(engine)
    assert seen["weighed"] > 100 and seen["kept"] > 100, seen


@pytest.mark.parametrize("arch", ["iquest", "ouro"])
def test_the_kept_admission_bound_holds_through_retractions(arch, monkeypatch):
    """A retraction raises what each running request takes (``new_token_ratio``): the bound admission keeps across rounds
    (``Scheduler._bound``) is dropped there and counted afresh at the next admission. Kept across it (it only adds what the
    requests admitted since take), it was below what the requests holding rows grow by at the next admissions of 11 of 12
    small-pool loads with retractions (27.5 rows against 92), and admission went by it."""
    import random

    seen = admission_bounds(monkeypatch)
    retractions = 0
    for seed in range(3):
        rng = random.Random(seed)
        prompts = random_prompts(16, 6, 40, seed=seed)
        sp = [{"max_new_tokens": rng.randint(8, 48), "temperature": 0.0, "stop_token_ids": [rng.randint(3, 50)]} for _ in prompts]
        engine = strong_engine(arch, max_total_tokens=400, chunked_prefill_size=32, schedule_conservativeness=0.3,
                               **({"max_loops": 3} if arch == "ouro" else {}))
        engine.generate(input_ids=prompts, sampling_params=sp)
        retractions += engine.scheduler.num_retractions
        _assert_no_leak(engine)
    assert retractions >= 3 and seen["kept"] and seen["weighed"], (retractions, seen)


def test_a_chunked_prompt_that_fits_alone_keeps_its_future_reserved():
    """A prompt computed in chunks, admitted beside a running request, is admitted with its own future rows wherever it would
    fit the pool alone (``Scheduler._rows_to_hold``): both requests cannot stop early, so the layout of the steps ahead is
    exact and the second waits for the first. Dropped wherever the pool could not hold every request's future at once, the
    prompt was admitted at once, and the running request was retracted after 74 tokens."""
    for overlap in (True, False):
        engine = strong_engine("ouro", max_total_tokens=400, chunked_prefill_size=64, disable_radix_cache=True,
                               disable_overlap_schedule=not overlap)
        sch, runner = engine.scheduler, engine.runner
        run = Req("R", random_prompts(1, 10, 10, seed=1)[0], SamplingParams(max_new_tokens=125, temperature=0.0, ignore_eos=True),
                  runner.default_loops, runner.runtime.kv_policy)
        new = Req("Q", random_prompts(1, 250, 250, seed=2)[0], SamplingParams(max_new_tokens=100, temperature=0.0, ignore_eos=True),
                  runner.default_loops, runner.runtime.kv_policy)
        sch.add_request(run)
        for _ in range(3):
            sch.step()
        sch.add_request(new)
        while sch.has_work():
            sch.step()
        sch.flush()
        assert len(run.output_ids) == 125 and len(new.output_ids) == 100
        assert sch.num_retractions == 0, overlap  # (10 + 125 and 250 + 100 rows do not fit 400 at once)
        _assert_no_leak(engine)


@pytest.mark.parametrize("seed", [1, 2, 6, 36, 40, 78, 84, 98, 136, 153, 185])
def test_requests_that_cannot_stop_early_are_never_retracted(seed):
    """Requests that cannot stop early (``ignore_eos``, no stop tokens) in an engine of one KV family: the layout of the steps
    ahead is exact for them (``_FutureRows``), so admission never takes in a request that a later step has to retract,
    whatever the pool, chunk and running bound, arrivals while others decode, shared prefixes, with and without overlap
    scheduling. These loads each retracted a request where a chunked prompt's own future was dropped beside everyone's peak
    (``_rows_to_hold``)."""
    import random

    rng = random.Random(seed)
    cached = rng.random() < 0.5
    kw = dict(max_total_tokens=rng.choice([200, 300, 500, 800]), chunked_prefill_size=rng.choice([16, 32, 64]),
              max_running_requests=rng.choice([4, 8, 16]), disable_radix_cache=not cached)
    if rng.random() < 0.3:
        kw["disable_overlap_schedule"] = True
    engine = strong_engine("ouro", **kw)
    sch, runner = engine.scheduler, engine.runner
    base, reqs = random_prompts(3, 4, 40, seed=seed), []
    for i in range(rng.randint(4, 24)):
        p = random_prompts(1, 1, 60, seed=seed * 100 + i)[0]
        if cached and rng.random() < 0.5:
            p = base[rng.randrange(3)] + p[: rng.randint(0, 10)]
        n = max(1, min(rng.choice([1, 2, 5, 20, 60, 120]), runner.max_context_len - len(p) - 1))
        reqs.append((rng.randint(0, 40), Req(f"r{i}", p, SamplingParams(max_new_tokens=n, temperature=0.0, ignore_eos=True),
                                             runner.default_loops, runner.runtime.kv_policy)))
    reqs.sort(key=lambda x: x[0])
    step = k = 0
    while k < len(reqs) or sch.has_work():
        while k < len(reqs) and reqs[k][0] <= step:
            sch.add_request(reqs[k][1])
            k += 1
        if sch.has_work():
            sch.step()
        step += 1
    sch.flush()
    assert all(len(r.output_ids) == r.sampling_params.max_new_tokens or r.finished_reason == "length" for _, r in reqs)
    assert sch.num_retractions == 0
    _assert_no_leak(engine)


def test_the_kept_admission_bound_is_counted_afresh_once_per_decode_step():
    """The bound admission keeps across rounds (``Scheduler._bound``) decides alone where it holds the admission. Where it
    does not, it is counted afresh from the rows the requests hold now (``_FutureRows.refresh``): once between two decode
    steps (what each request takes changes only with a step, ``new_token_ratio``; an admission and the backlog's check after
    it would count the same twice), then from the first admission after the next step. Requests admitted add what they take."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine("iquest", disable_radix_cache=True)
    sch, runner = engine.scheduler, engine.runner

    def req(i, p):
        return Req(f"r{i}", p, SamplingParams(max_new_tokens=40, temperature=0.0, stop_token_ids=[95]), runner.default_loops,
                   runner.runtime.kv_policy)

    for i, p in enumerate(random_prompts(4, 8, 20, seed=3)):
        sch.add_request(req(i, p))
    while len(sch.running) < 4 or sch._ahead():
        sch.step()

    def fresh():
        held = [*sch.running, *sch._ahead()]
        return sch._rises(held, list(map(sch._expected, held)), 0)

    sch._bound = None
    f = sch._future(list(sch.running), track=True)
    assert sch._bound == fresh() and sch._bound_fresh and not f.stale and not f.refresh()
    loose = [b + 1000 for b in sch._bound]
    sch._bound = list(loose)
    f = sch._future(list(sch.running), track=True)
    assert f.bound == loose and not f.refresh() and sch._bound == loose  # (counted in this step already)
    extra = req(9, random_prompts(1, 8, 8, seed=4)[0])
    f.add(extra)  # (admitted: what it grows by at most joins the bound kept)
    more = sch._rises([extra], [sch._expected(extra)], 0)
    assert sch._bound == [b + x for b, x in zip(loose, more)]
    sch.step()  # (a decode step: what each request takes changed)
    assert not sch._bound_fresh
    f = sch._future(list(sch.running), track=True)
    assert f.stale and f.refresh() and sch._bound == fresh() and sch._bound_fresh and f.bound == sch._bound
    sch.flush()


@pytest.mark.parametrize("window", [64, 8192])
def test_kv_capacity_of_a_long_window_uses_the_whole_budget(window):
    """``ModelRunner._kv_capacity`` on a GPU budget (stubbed): a windowed family whose share would be more rows than
    family 0 has tokens (IQuest-Coder-V1-40B-Loop-Thinking's 8192-token window at a running bound of 256) and family 0
    hold the same number of rows and the whole budget, instead of leaving the clipped share unused; a short window
    keeps the sizes of before (every running request at a full window and two forwards' rows, the rest family 0)."""
    from types import SimpleNamespace

    from simpleloop.model_executor import model_runner as mr

    per0 = per1 = 320 * 1024  # bytes per token of one loop's KV, 80 layers (IQuest-40B, bf16)
    free, frac, reqs, chunk = 90 << 30, 0.85, 256, 8192
    fams = [SimpleNamespace(window=None, bytes_per_token=lambda layout, size: per0),
            SimpleNamespace(window=window, bytes_per_token=lambda layout, size: per1)]
    args = SimpleNamespace(max_total_tokens=None, mem_fraction_static=frac, max_running_requests=reqs,
                           windowed_kv_ratio=None, speculative_algorithm=None, chunked_prefill_size=chunk)
    stub = SimpleNamespace(args=args, families=fams, cache_layout=None, dtype=torch.bfloat16, max_context_len=1 << 17,
                           device=torch.device("cuda", 0), tp=SimpleNamespace(free_memory=lambda: free),
                           family_page_sizes=[64, 64], forward_rows=lambda g, tokens, requests: tokens,
                           least_window_rows=lambda g, chunk: mr.ModelRunner.least_window_rows(stub, g, chunk))
    n0, n1 = mr.ModelRunner._kv_capacity(stub)
    budget = free * frac
    want = reqs * (window + 2 * 64) + 2 * chunk + 64
    if want * per1 <= mr.WINDOW_POOL_MAX_FRACTION * budget and want < n0:  # a short window: as before
        assert n1 == want and n0 == int((budget - want * per1) // per0)
    else:
        assert window == 8192 and n1 == n0 == int(budget // (per0 + per1))
    assert n0 * per0 + n1 * per1 <= budget < n0 * per0 + n1 * per1 + per0 + per1
    # one running request and a chunk shorter than the window, where the least a long prompt needs is more than the rule's rows
    args.max_running_requests, args.chunked_prefill_size = 1, 1024
    n0, n1 = mr.ModelRunner._kv_capacity(stub)
    assert n1 == max(window + 3 * 64 + 2 * 1024, 2 * window + 1024 + 4 * 64) and n0 * per0 + n1 * per1 <= budget < (n0 + 1) * per0 + n1 * per1
    args.max_running_requests, args.chunked_prefill_size = reqs, chunk
    # a share of family 0's tokens: as asked, but never fewer rows than one long prompt needs, and within the budget
    least = 2 * window + chunk + 4 * 64
    for ratio in (0.001, 0.5):
        args.windowed_kv_ratio = ratio
        n0, n1 = mr.ModelRunner._kv_capacity(stub)
        assert n1 == max(least, int(ratio * n0)) and n0 * per0 + n1 * per1 <= budget < n0 * per0 + n1 * per1 + 2 * per0 + per1



def _r22_rows(rows, per, budget):
    """The rule before the shared budget (round 22): family 0 gets what the windowed shares leave, a windowed
    family is clipped to family 0's rows and its clipped bytes stay unused."""
    n0 = int((budget - sum(n * b for n, b in zip(rows, per[1:]))) // per[0])
    return [n0] + [min(n, n0) for n in rows]


@pytest.mark.parametrize("layout", [
    # (bytes per token of family 0, then (share in rows, bytes per row) of every windowed family)
    (768 << 10, [(8383, 4 << 10), (59835, 640 << 10), (2_000_000, 16 << 10)]),  # one family far above family 0
    (768 << 10, [(8383, 4 << 10), (120_000, 640 << 10), (2_000_000, 16 << 10)]),  # two above it at first: one drops out
    (320 << 10, [(33281, 64 << 10), (2_114_049, 160 << 10)]),  # a short and a long window, unequal bytes
    (320 << 10, [(33281, 320 << 10)]),  # every share below family 0: the sizes of before
])
def test_windowed_families_above_family_0_share_the_budget(layout):
    """``share_kv_budget`` (the rule of ``ModelRunner._kv_capacity`` and of every device of a layer split): the
    windowed families whose share is more rows than family 0 gets and family 0 hold the same number of rows; the
    others keep their shares; the whole budget is used (less than one row of each short of it); no family holds
    fewer rows than under the rule of before. Unequal bytes per row and a second family below family 0 tell apart
    the index (``per[1 + g]``), the denominator (the clipped families only) and the bytes the others keep."""
    from simpleloop.model_executor.model_runner import share_kv_budget

    per0, fams = layout
    rows, per = [n for n, _ in fams], [per0] + [b for _, b in fams]
    budget = float(128 << 30)
    n0 = share_kv_budget(rows, [[b] for b in per], [budget])
    got = [n0] + [min(n, n0) for n in rows]
    big = [g for g, n in enumerate(rows) if n > n0]
    assert all(got[1 + g] == n0 for g in big) and all(got[1 + g] == n for g, n in enumerate(rows) if g not in big)
    used = sum(n * b for n, b in zip(got, per))
    assert used <= budget < used + per0 + sum(per[1 + g] for g in big)
    assert all(a >= b for a, b in zip(got, _r22_rows(rows, per, budget)))
    if not any(n > _r22_rows(rows, per, budget)[0] for n in rows):  # nothing above family 0: unchanged
        assert got == _r22_rows(rows, per, budget)


@PAGES
def test_windowed_prefix_cache_under_window_pressure(page_size):
    """Shared prefixes with windowed rows evicted (tombstoned) under pressure: matches are
    cut back to where the window's rows exist, and outputs still match recompute."""
    engine = strong_engine("iquest", page_size=page_size, windowed_kv_ratio=0.3, max_total_tokens=640,
                           chunked_prefill_size=8, max_running_requests=4)
    system = random_prompts(1, 26, 26, seed=40)[0]
    prompts = [system + q for q in random_prompts(8, 2, 6, seed=41)]
    first = engine.generate(input_ids=prompts[:4], sampling_params=_greedy(12))
    engine.scheduler.tree_cache.evict_window(1, 10_000)  # tombstone every unlocked windowed row
    second = engine.generate(input_ids=prompts[4:], sampling_params=_greedy(12))
    third = engine.generate(input_ids=prompts[:4], sampling_params=_greedy(12))
    _check_against_oracle(engine, prompts, first + second)
    assert [o["output_ids"] for o in third] == [o["output_ids"] for o in first]
    assert any(o["meta_info"]["cached_tokens"] for o in second + third)
    _assert_no_leak(engine)


@PAGES
def test_window_eviction_keeps_the_rows_a_branch_reads(page_size):
    """Windowed rows evicted head first (``KEEP_WINDOW_TAILS``): a cached prompt inserted chunk by chunk keeps the
    rows a query at each chunk's end reads, so a later prompt that branches at a chunk boundary reuses the whole
    prefix (with whole nodes evicted least recently used first, the branch's rows went with the older chunks)."""
    from simpleloop.mem_cache import radix_cache

    engine = strong_engine("iquest", page_size=page_size, chunked_prefill_size=8, max_running_requests=4,
                           windowed_kv_ratio=1.0)  # (room for the oracle's unchunked forward)
    tree = engine.scheduler.tree_cache
    system = random_prompts(1, 40, 40, seed=42)[0]  # five chunks of 8
    a, b = (system + q for q in random_prompts(2, 3, 3, seed=43))
    first = engine.generate(input_ids=[a], sampling_params=_greedy(4))
    keep = tree._tail_rows(1)
    nodes = [n for n in tree._iter_nodes() if n.win[1] is not None]
    assert radix_cache.KEEP_WINDOW_TAILS and len(nodes) >= 4 and keep < 8
    tree.evict_window(1, tree.window_size(1) - keep * len(nodes))  # every head, no tail
    assert tree.window_size(1) == keep * len(nodes)
    second = engine.generate(input_ids=[b], sampling_params=_greedy(4))
    assert second[0]["meta_info"]["cached_tokens"] == len(system)
    _check_against_oracle(engine, [a, b], first + second)
    _assert_no_leak(engine)


@pytest.mark.parametrize("arch,kw", [("iquest", dict(windowed_kv_ratio=0.3, max_total_tokens=640)),
                                     ("ouro", dict(max_total_tokens=480))])
def test_evictions_walk_no_tree(arch, kw, monkeypatch):
    """Requests admitted one after another each evict a little (``Scheduler._ensure``), and so do decode steps:
    ``evict`` and ``evict_window`` take what goes next from heaps the tree keeps up to date, never by walking (and
    sorting) the tree, neither at every call nor after every step that changed it (TML on a B200: 2-4 ms a walk, 3.1 s
    of a 5.6-second load of 768 short prompts after a load of long ones)."""
    from simpleloop.mem_cache import radix_cache

    engine = strong_engine(arch, chunked_prefill_size=8, max_running_requests=4, **kw)
    tree = engine.scheduler.tree_cache
    inside, walks, calls = [False], [], []
    walk = radix_cache.RadixCache._iter_nodes

    def counted(self):
        if inside[0]:
            walks.append(1)
        return walk(self)

    def watched(name):
        real = getattr(radix_cache.RadixCache, name)

        def f(self, *a):
            inside[0] = True
            calls.append(name)
            try:
                return real(self, *a)
            finally:
                inside[0] = False
        return f

    monkeypatch.setattr(radix_cache.RadixCache, "_iter_nodes", counted)
    for name in ("evict", "evict_window"):
        monkeypatch.setattr(radix_cache.RadixCache, name, watched(name))
    system = random_prompts(1, 26, 26, seed=61)[0]
    prompts = [system + q for q in random_prompts(12, 2, 9, seed=62)] + random_prompts(18, 8, 16, seed=63)
    for k in range(0, len(prompts), 6):
        engine.generate(input_ids=prompts[k : k + 6], sampling_params=_greedy(10))
    assert len(calls) > 5 and not walks
    _assert_no_leak(engine)


@PAGES
def test_eviction_order_kept_with_the_tree_is_the_order_of_a_walk(page_size):
    """At every ``evict_window`` and ``evict`` call of workloads under KV pressure (windowed rows short, then the
    full-attention KV alone; shared prefixes, chunks, requests beside one another, explicit evictions in between), the
    order the heaps give is the one a walk of the tree would take now: the unlocked nodes with rows (and those longer
    than their tail, taken first) or the unlocked leaves, least recently used first. Outputs still match recompute."""
    from simpleloop.mem_cache import radix_cache

    calls, leaf_calls = [], []

    class Checked(radix_cache.RadixCache):
        def evict_window(self, family, num_rows):
            fresh = sorted((n for n in self._iter_nodes() if n.win[family] is not None and n.win_lock[family] == 0),
                           key=lambda n: n.last_access_time)
            assert self.eviction_order(family) == fresh
            keep = self._tail_rows(family)
            assert self.eviction_order(family, heads=True) == [n for n in fresh if len(n.key) > keep]
            calls.append(num_rows)
            super().evict_window(family, num_rows)

        def evict(self, num_tokens):
            fresh = sorted((n for n in self._iter_nodes() if not n.children and n.lock_ref == 0),
                           key=lambda n: n.last_access_time)
            assert self.eviction_order(0) == fresh
            leaf_calls.append(num_tokens)
            super().evict(num_tokens)

    system = random_prompts(1, 26, 26, seed=61)[0]
    prompts = [system + q for q in random_prompts(12, 2, 9, seed=62)] + random_prompts(18, 8, 16, seed=63)
    # (windowed rows short first; then the full-attention KV alone, evicted by admissions)
    for arch, kw, explicit in (("iquest", dict(windowed_kv_ratio=0.3, max_total_tokens=640), True),
                               ("ouro", dict(max_total_tokens=480), False)):
        engine = strong_engine(arch, page_size=page_size, chunked_prefill_size=8, max_running_requests=4, **kw)
        tree = engine.scheduler.tree_cache
        tree.__class__ = Checked
        outs = []
        for k in range(0, len(prompts), 6):
            outs += engine.generate(input_ids=prompts[k : k + 6], sampling_params=_greedy(10))
            for rows in (1, 3, 7) if explicit else ():
                tree.evict_window(1, rows)
                tree.evict(rows)
        tree.evict(tree.evictable_size())  # (room for the oracle's forwards)
        _check_against_oracle(engine, prompts, outs)
        _assert_no_leak(engine)
    assert len(calls) > 12 and len(leaf_calls) > 15  # (the ouro engine's admissions evicted on their own)


@PAGES
@pytest.mark.parametrize("arch", ["ouro", "iquest", "nanbeige"])
def test_mixed_chunk_matches_separate_steps(arch, page_size):
    """Prefill chunks that carry the decoding requests' next tokens give the same results."""
    prompts = random_prompts(7, 3, 14, seed=51)
    ref = strong_engine(arch, page_size=page_size).generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine(arch, page_size=page_size, enable_mixed_chunk=True, chunked_prefill_size=6,
                           max_running_requests=4)
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(10))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    _check_against_oracle(engine, prompts, out)
    _assert_no_leak(engine)


def _trace_steps(sch):
    """Record what each ``step()`` ran: "P<n>" (a prefill of n requests, read back in the
    same step; "P<n>d" when the decode step the running requests are owed was launched
    behind it), "FP<n>" (a prefill of n requests launched behind the decode step in
    flight, whose tokens the step read back), "CP<n>" (the slot's next n requests launched
    behind the prefill in flight, which the step read back), "R<n>d" / "R<n>" (read a
    prefill back, after launching the owed decode step behind it or not), "D" (decode),
    "M" (a decode step that carries a fresh prompt: a mixed step) or "F" (only read the
    in-flight decode step back)."""
    kinds, cur = [], []
    launch, chain, finish = sch._launch_prefill, sch._chain_decode, sch._finish_prefill
    run_overlap, run_decode, step = sch._run_decode_overlap, sch._run_decode, sch.step

    def traced_launch(reqs, chunks):
        behind = "CP" if sch._inflight_prefill is not None else "FP" if sch._inflight is not None else "P"
        cur.append(behind + str(len(reqs)))
        return launch(reqs, chunks)

    def traced_chain():
        out = chain()
        if sch._inflight is not None:
            cur.append("d")
        return out

    def traced_finish(p):
        if not any("P" in k for k in cur):
            cur.insert(0, f"R{len(p.reqs)}")
        return finish(p)

    def traced_overlap(fresh=None):
        cur.append("D" if fresh is None else "M")
        return run_overlap() if fresh is None else run_overlap(fresh)

    def traced_decode():
        if not cur:
            cur.append("D")
        return run_decode()

    def traced_step():
        cur.clear()
        out = step()
        kinds.append("".join(cur) if cur else "F")
        return out

    sch._launch_prefill, sch._chain_decode, sch._finish_prefill = traced_launch, traced_chain, traced_finish
    sch._run_decode_overlap, sch._run_decode, sch.step = traced_overlap, traced_decode, traced_step
    return kinds


@PAGES
@pytest.mark.parametrize("arch", ["ouro", "iquest", "nanbeige"])
def test_interleaved_prefill_bounds_the_decoding_stall(arch, page_size):
    """While requests decode and few wait, a prefill takes one request: it is launched behind
    the decode step in flight, whose tokens are read back in the same step, and the decode
    step after it is launched before the prefill's own tokens are read back; a deeper queue
    is drained by one slot, its requests launched back to back. Same tokens either way."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(12, 5, 14, seed=71)
    ref = strong_engine(arch, page_size=page_size, prefill_interleave_waiting=0).generate(
        input_ids=prompts, sampling_params=_greedy(12))
    engine = strong_engine(arch, page_size=page_size)
    assert engine.args.prefill_interleave_waiting == 4
    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(12)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    kinds = _trace_steps(sch)
    # nothing decodes yet: both prompts in one prefill
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    assert kinds == ["P2"] and len(sch.running) == 2
    sch.step(), sch.step()
    # three arrive while two decode: one prefill each (fresh prompts, a few tokens each, do
    # not share a step: each replays a prefill graph alone on GPUs), launched behind the
    # decode step in flight and read back one step later, after the decode step owed to the
    # decoding requests was launched behind it: they get a token between two prefills, and
    # the in-flight step's tokens come back before the prefill's
    for q in reqs[2:5]:
        sch.add_request(q)
    start, at_launch = len(kinds), []
    while len(sch.running) < 5 or sch._inflight_prefill is not None:
        sch.step()
        if kinds[-1].startswith("FP"):
            assert sch._inflight is None and sch._inflight_prefill is not None
            at_launch.append([len(q.output_ids) for q in reqs[:2]])
    assert [k for k in kinds[start:] if "P" in k] == ["FP1"] * 3
    assert [k for k in kinds[start:] if k.startswith("R")] == ["R1d"] * 3
    assert all(y > x for a, b in zip(at_launch, at_launch[1:]) for x, y in zip(a, b))
    # seven arrive at once (more than the limit): one slot takes them all, still one forward
    # each (a prefill graph on GPUs): each is launched behind the one before, which is read
    # back while the next runs, and the owed decode step follows the last
    for q in reqs[5:]:
        sch.add_request(q)
    start, firsts = len(kinds), []
    while sch.waiting or sch._inflight_prefill is not None:
        sch.step()
        firsts.append(sum(bool(q.output_ids) for q in reqs[5:]))
    assert kinds[start:] == ["FP1"] + ["CP1"] * 6 + ["R1d"]
    assert firsts == list(range(8))  # a first token per step: no request waits for the slot's end
    while sch.has_work():
        sch.step()
    sch.flush()
    assert [q.output_ids for q in reqs] == [o["output_ids"] for o in ref]
    _check_against_oracle(engine, prompts, [engine._output(q) for q in reqs])
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("arch", ["ouro", "iquest", "nanbeige", "dory"])
def test_mixed_steps_carry_fresh_prompts_in_the_decode_pipeline(arch, page_size):
    """Mixed steps (``prefill_mixed_step``): a fresh prompt that arrives while requests decode
    rides in the next decode step, one forward with one token of every decoding request. The
    step stays in the decode pipeline (launched before the step in flight is read back), the
    decoding requests get a token in every step, and the prompt's request decodes from the
    step after it. A queue deeper than ``prefill_interleave_waiting`` is drained in slots,
    as without mixed steps. Same tokens as with prefill first."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(10, 5, 14, seed=73)
    ref = strong_engine(arch, page_size=page_size, prefill_interleave_waiting=0).generate(
        input_ids=prompts, sampling_params=_greedy(12))
    engine = strong_engine(arch, page_size=page_size, prefill_mixed_step=True)
    sch, r = engine.scheduler, engine.runner
    assert sch._mixed is not None and sch.overlap
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(12)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    kinds = _trace_steps(sch)
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    assert kinds == ["P2"] and len(sch.running) == 2
    sch.step(), sch.step()
    # three arrive while two decode: each rides in one decode step, no prefill forward runs,
    # and the decoding requests get a token with every step
    for q in reqs[2:5]:
        sch.add_request(q)
    start, mixed0, tokens = len(kinds), sch.num_mixed_steps, []
    for _ in range(5):
        sch.step()
        tokens.append([len(q.output_ids) for q in reqs[:2]])
        assert sch._inflight_prefill is None
    assert sch.num_mixed_steps - mixed0 == 3 and not [k for k in kinds[start:] if "P" in k or k.startswith("R")]
    assert all(y == x + 1 for a, b in zip(tokens, tokens[1:]) for x, y in zip(a, b))
    # each prompt's request got its first token with the step after its mixed step and one per step since
    assert [len(q.output_ids) for q in reqs[2:5]] == [4, 3, 2] and len(sch.running) == 5
    # five more arrive at once, a deeper queue than prefill_interleave_waiting (4): it is
    # drained in a slot, prompt after prompt (the slot's token budget covers all five)
    for q in reqs[5:]:
        sch.add_request(q)
    mixed1, start = sch.num_mixed_steps, len(kinds)
    while sch.waiting or sch._inflight_prefill is not None:
        sch.step()
    drained = sum(int(k[2:].split("+")[0] or 1) for k in kinds[start:] if k[:2] in ("FP", "CP"))
    assert drained == 5 and sch.num_mixed_steps == mixed1
    while sch.has_work():
        sch.step()
    sch.flush()
    assert [q.output_ids for q in reqs] == [o["output_ids"] for o in ref]
    _check_against_oracle(engine, prompts, [engine._output(q) for q in reqs])
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("arch", ["ouro", "dory", "iquest"])
def test_long_prompts_ride_in_several_mixed_steps(arch, page_size):
    """A prompt longer than a mixed step may carry (``prefill_mixed_tokens``) rides in several
    consecutive decode steps, in equal chunks, each behind the chunks before it: the decoding
    requests get a token with every step, the prompt's request its first token with the step
    after its last chunk. If the decoding requests end meanwhile, the rest of the prompt is a
    prefill forward. Same tokens as with prefill first."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(2, 5, 9, seed=83) + random_prompts(3, 17, 23, seed=89)
    ref = strong_engine(arch, page_size=page_size, prefill_interleave_waiting=0).generate(
        input_ids=prompts, sampling_params=_greedy(14))
    engine = strong_engine(arch, page_size=page_size, prefill_mixed_step=True, prefill_mixed_tokens=8)
    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(14)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    kinds = _trace_steps(sch)
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    for _ in range(3):
        sch.step()
    # a prompt of 17-23 tokens at 8 tokens a step: three equal chunks, three mixed steps
    sch.add_request(reqs[2])
    start, tokens, riding = len(kinds), [], []
    for _ in range(3):
        sch.step()
        tokens.append([len(q.output_ids) for q in reqs[:2]])
        riding.append(sch._ride is reqs[2])
    n = len(prompts[2])
    assert kinds[start:] == ["M"] * 3 and riding == [True, True, False] and sch.num_mixed_prompts == 1
    assert reqs[2].kv_committed_len == n and reqs[2] in sch.running and not reqs[2].output_ids
    assert all(y == x + 1 for a, b in zip(tokens, tokens[1:]) for x, y in zip(a, b))
    sch.step()
    assert len(reqs[2].output_ids) == 1
    # two more arrive together: one rides after the other (one prompt pending beside each: still in chunks)
    sch.add_request(reqs[3]), sch.add_request(reqs[4])
    start = len(kinds)
    while sch.waiting or sch._ride is not None:
        sch.step()
    assert kinds[start:] == ["M"] * 6 and sch.num_mixed_prompts == 3
    while sch.has_work():
        sch.step()
    sch.flush()
    assert [q.output_ids for q in reqs] == [o["output_ids"] for o in ref]
    _check_against_oracle(engine, prompts, [engine._output(q) for q in reqs])
    _assert_no_leak(engine)


def test_a_ride_ends_as_a_prefill_when_nothing_decodes_any_more():
    """The decoding requests finish while a prompt still rides: its remaining tokens are one
    prefill forward (behind the chunks already computed)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(1, 6, 6, seed=97) + random_prompts(1, 30, 30, seed=101)
    engine = strong_engine("ouro", prefill_mixed_step=True, prefill_mixed_tokens=8)
    sch, r = engine.scheduler, engine.runner
    ref = strong_engine("ouro", prefill_interleave_waiting=0)
    a = Req(rid="a", origin_input_ids=list(prompts[0]), sampling_params=SamplingParams.from_dict(_greedy(5)),
            num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
    b = Req(rid="b", origin_input_ids=list(prompts[1]), sampling_params=SamplingParams.from_dict(_greedy(6)),
            num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
    kinds = _trace_steps(sch)
    sch.add_request(a)
    sch.step(), sch.step()
    sch.add_request(b)  # 30 tokens at 8 a step: four chunks, but ``a`` has three tokens left
    while sch.has_work():
        sch.step()
    sch.flush()
    # (the step that found nothing to carry the next chunk ran the prefill itself: "MP1")
    assert sch.num_mixed_steps >= 1 and any("P1" in k for k in kinds[2:]) and sch._ride is None
    assert a.output_ids == ref.generate(input_ids=[prompts[0]], sampling_params=_greedy(5))[0]["output_ids"]
    assert b.output_ids == ref.generate(input_ids=[prompts[1]], sampling_params=_greedy(6))[0]["output_ids"]
    _assert_no_leak(engine)


def test_a_ride_survives_a_full_kv_pool():
    """KV runs out while a prompt rides in the decode steps (no reservation at admission): the
    step in flight is settled, the serial path retracts a decoding request, and the prompt
    rides on with the next step. Same tokens as with a large pool."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(2, 6, 6, seed=103) + random_prompts(1, 40, 40, seed=107)
    lens = (60, 60, 8)
    ref = strong_engine("ouro", max_total_tokens=4096)
    refs = [ref.generate(input_ids=[p], sampling_params=_greedy(n))[0]["output_ids"] for p, n in zip(prompts, lens)]
    eng = strong_engine("ouro", max_total_tokens=100, schedule_conservativeness=0.0, prefill_mixed_step=True,
                        prefill_mixed_tokens=8)
    sch, r = eng.scheduler, eng.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(n)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, (p, n) in enumerate(zip(prompts, lens))]
    riding, serial = [], sch._run_decode

    def traced(*a, **k):  # the serial decode path (it retracts), and whether a prompt was riding
        riding.append(sch._ride is not None)
        return serial(*a, **k)

    sch._run_decode = traced
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    for _ in range(22):
        sch.step()
    sch.add_request(reqs[2])  # 40 tokens at 8 a step: the pool is full before its last chunk
    while sch.has_work():
        sch.step()
    sch.flush()
    assert any(riding) and sch.num_mixed_steps == 5 and sch.num_retractions > 0
    assert [q.output_ids for q in reqs] == refs
    _assert_no_leak(eng)


def test_split_rule_reads_the_step_times():
    """``Scheduler._chunk_tokens`` (``prefill_mixed_split``): a prompt rides in k equal chunks,
    and k grows while a further chunk shortens the decoding requests' gap (the step's time)
    by at least the exchange rate times what it adds to first tokens (k steps against k - 1),
    counted once more per request waiting behind. Step times: the graphs' start-up timing,
    plus what the decode rows' contexts cost now (a decode step's measured time less its
    start-up timing), which every chunk pays again. ``_mixed_pays``: the same numbers."""
    sch = strong_engine("ouro", prefill_mixed_step=True).scheduler

    class Graphs:
        mixed_buckets = [64, 128, 256, 384, 512, 768, 1024]
        mixed_sizes = [8, 16]

        def mixed_size(self, tokens, rows, depth):
            if not (0 < tokens <= 1024 and 0 <= rows <= 16):
                return None
            return next(b for b in self.mixed_buckets if b >= tokens), 8 if rows <= 8 else 16

        def decode_bucket(self, n):
            return 8 if n <= 8 else 16

    def table(fixed, per_token, decode=4e-3, rows=1e-3):
        # a prefill: a forward's fixed cost and a cost per token; a decode step; a mixed step: the prefill and the rows
        out = {("d", m): decode for m in Graphs.mixed_sizes}
        for n in Graphs.mixed_buckets:
            out[("p", n)] = fixed + per_token * n
            out.update({("m", n, m): fixed + per_token * n + rows for m in Graphs.mixed_sizes})
        return out

    g = sch._mixed = Graphs()
    sch.args.prefill_mixed_split, sch.args.prefill_mixed_tokens = 1.0, None
    # bound by computation (5 ms + 20 us a token, 1 ms for the decode rows): 1024 tokens are one
    # step of 26.5 ms or two of 16.2 (the gap 10.2 ms shorter, the first token 6 ms later);
    # three of 13.7 would win 2.6 for 8.6
    g.cost = table(5e-3, 20e-6)
    assert sch._chunk_tokens(1024, 8) == 512
    assert sch._chunk_tokens(600, 8) == 300  # 768 in one step, 384 in each of two: 7.7 ms for 6
    assert sch._chunk_tokens(300, 8) == 300  # 384 or 256 twice: 2.6 ms for 6
    assert sch._chunk_tokens(1024, 8, behind=1) == 1024  # the delay counts for the request behind too
    assert sch._chunk_tokens(513, 16) == 257  # (the second chunk is then the remaining 256)
    sch.args.prefill_mixed_split = 2.0
    assert sch._chunk_tokens(1024, 8) == 1024
    sch.args.prefill_mixed_split = 0.25
    assert sch._chunk_tokens(1024, 8) == 256  # 10.2 ms for 6, 2.6 for 8.6, 2.6 for 3.4: four steps (the most)
    sch.args.prefill_mixed_split = 1.0
    # bound by launches (8 ms + 10 us a token): two steps would win 5.1 ms for 9
    g.cost = table(8e-3, 10e-6)
    assert sch._chunk_tokens(1024, 8) == 1024
    # decode steps of 8 rows take 9.5 ms now, 4 by the start-up timing: the rows' contexts cost
    # 5.5 ms in every step, so a second chunk delays the first token by 11.5 ms for the same 10.2
    g.cost = table(5e-3, 20e-6)
    assert sch._carry_cost(1000, 8) == pytest.approx((1e-3, 4e-3, 26.48e-3))
    sch._dur[("d", 8)] = 9.5e-3
    assert sch._carry_cost(1000, 8) == pytest.approx((6.5e-3, 9.5e-3, 31.98e-3))
    assert sch._chunk_tokens(1024, 8) == 1024 and sch._chunk_tokens(1024, 16) == 512
    # the prompt rides while the rows cost it at most prefill_mixed_share of their decode step
    assert sch._side is None and not sch._mixed_pays(1000, 8) and sch._mixed_pays(1000, 16)  # 6.5 of 9.5 ms; 1 of 4
    sch._dur.clear()
    # None: whole prompts; a token limit: equal chunks within it
    sch.args.prefill_mixed_split = None
    assert sch._chunk_tokens(1024, 8) == 1024
    sch.args.prefill_mixed_tokens = 400
    assert sch._chunk_tokens(1024, 8) == 342 and sch._chunk_tokens(342, 8) == 342


def test_a_burst_drains_in_a_slot_where_mixed_steps_carry_single_prompts():
    """``prefill_mixed_burst``: two prompts that wait together are drained in a slot (their
    prefills back to back, then the decode step); one alone rides in a mixed step. Same
    tokens as with prefill first."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(5, 6, 12, seed=109)
    ref = strong_engine("ouro", prefill_interleave_waiting=0).generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine("ouro", prefill_mixed_step=True, prefill_mixed_burst=2)
    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(10)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    kinds = _trace_steps(sch)
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step(), sch.step(), sch.step()
    sch.add_request(reqs[2])  # alone: a mixed step
    start = len(kinds)
    sch.step()
    assert kinds[start:] == ["M"] and sch.num_mixed_prompts == 1
    sch.add_request(reqs[3]), sch.add_request(reqs[4])  # a burst: one slot, back to back
    assert sch._interleave_budget() == sch.args.prefill_drain_tokens
    # beyond the mixed steps' bound no prompt would ride: the queue's own rule (four waiting) holds
    bound, sch.args.prefill_mixed_max_running = sch.args.prefill_mixed_max_running, len(sch.running) - 1
    assert sch._interleave_budget() == 0
    sch.args.prefill_mixed_max_running = bound
    start = len(kinds)
    while sch.waiting or sch._inflight_prefill is not None:
        sch.step()
    assert sch.num_mixed_prompts == 1 and [k[:2] for k in kinds[start:] if k[:2] in ("FP", "CP")] == ["FP", "CP"]
    while sch.has_work():
        sch.step()
    sch.flush()
    assert [q.output_ids for q in reqs] == [o["output_ids"] for o in ref]
    _assert_no_leak(engine)


def test_mixed_steps_leave_other_prompts_to_slots():
    """What a mixed step does not carry takes a slot: a prompt of another depth than the
    decoding requests, and a prompt the prefix cache holds (a few tokens to compute)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(4, 8, 14, seed=79)
    engine = strong_engine("ouro", prefill_mixed_step=True, disable_radix_cache=False)
    sch, r = engine.scheduler, engine.runner

    def req(i, ids, depth):
        return Req(rid=str(i), origin_input_ids=list(ids), sampling_params=SamplingParams.from_dict(_greedy(10)),
                   num_loops=depth, kv_policy=r.runtime.kv_policy)

    deep = r.default_loops
    a, b = req(0, prompts[0], deep), req(1, prompts[1], deep)
    sch.add_request(a), sch.add_request(b)
    for _ in range(3):
        sch.step()
    kinds = _trace_steps(sch)
    shallow = req(2, prompts[2], deep - 1)  # another depth: a slot
    hit = req(3, prompts[0] + [5, 6], deep)  # the cache holds its prefix: a slot
    sch.add_request(shallow)
    sch.step(), sch.step()
    sch.add_request(hit)
    sch.step(), sch.step()
    assert sch.num_mixed_steps == 0 and [k for k in kinds if k.startswith("FP")] == ["FP1", "FP1"]
    fresh = req(4, prompts[3], deep)  # the running requests now have two depths: a slot as well
    sch.add_request(fresh)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert sch.num_mixed_steps == 0 and hit.cached_prefix_len >= len(prompts[0]) - 1
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("together", [True, False])
@pytest.mark.parametrize("interleave", [0, 4])
def test_reuses_of_a_cached_prompt_run_together_and_stay_adjacent(page_size, interleave, together, monkeypatch):
    """Requests whose prompt is cached are admitted in one round, also with paged KV, where
    each recomputes its last partial page (waiting a round would not change that). Submitted
    with the prompts' first requests they follow them at once; arriving while those decode
    they are small enough to share one interleaved prefill step. In the decode batch,
    requests sharing a prompt sit next to each other."""
    from simpleloop.managers import scheduler
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    # sharing blocks of 2 tokens, so that a 4-token page's remainder counts as shared tokens
    # (as 64-token pages do against the 32-token blocks)
    monkeypatch.setattr(scheduler, "_PREFIX_BLOCK", 2)
    monkeypatch.setattr(scheduler, "IN_BATCH_PREFIX_MIN", 2)
    engine = strong_engine("nanbeige", page_size=page_size, prefill_interleave_waiting=interleave)
    sch, r = engine.scheduler, engine.runner
    a, b = random_prompts(2, 40, 40, seed=81)  # 40 tokens: whole pages, a reuse recomputes the last one

    def req(rid, prompt):
        return Req(rid=rid, origin_input_ids=list(prompt), sampling_params=SamplingParams.from_dict(_greedy(6)),
                   num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)

    reqs = [req(f"{g}{i}", p) for i in range(3) for g, p in (("a", a), ("b", b))]  # a0 b0 a1 b1 a2 b2
    kinds = _trace_steps(sch)
    for q in reqs[: len(reqs) if together else 2]:
        sch.add_request(q)
    sch.step()
    for q in reqs[len(sch.running) + len(sch.waiting):]:  # the reuses arrive while a0 and b0 decode
        sch.add_request(q)
    while sch.waiting or sch._inflight_prefill is not None:  # (launched, read back next step)
        sch.step()
    seen = [k for k in kinds if k != "F"]
    # both prompts, then every reuse at once; a decode step between the prefills, with the
    # reuses launched behind it, only for reuses that arrived while requests decoded
    interleaved = bool(interleave) and not together
    assert [k for k in seen if "P" in k] == ["P2", "FP4" if interleaved else "P4"]
    assert ("D" in seen) == interleaved
    recompute = page_size if page_size > 1 else 1
    assert sorted(q.cached_prefix_len for q in reqs) == [0, 0] + [40 - recompute] * 4
    order = [q.rid[0] for q in sch.running]
    assert order in (["a"] * 3 + ["b"] * 3, ["b"] * 3 + ["a"] * 3)
    while sch.has_work():
        sch.step()
    sch.flush()
    ref = strong_engine("nanbeige", page_size=page_size).generate(input_ids=[a, b], sampling_params=_greedy(6))
    assert all(q.output_ids == ref[q.rid[0] == "b"]["output_ids"] for q in reqs)
    _assert_no_leak(engine)


def test_refill_gate_default_follows_the_bound():
    """``prefill_refill_min=None``: 1/8 of the bound from a bound of 128; below it every
    freed slot is refilled at once (a slot is a large share of a small decode batch)."""
    from simpleloop.managers.scheduler import default_refill_min

    assert [default_refill_min(b) for b in (1, 8, 32, 64, 127, 128, 256, 512)] == [1, 1, 1, 1, 1, 16, 32, 64]
    assert strong_engine("nanbeige", max_running_requests=32).scheduler.refill_min == 1
    assert strong_engine("nanbeige", max_running_requests=256).scheduler.refill_min == 32
    assert strong_engine("nanbeige", max_running_requests=32, prefill_refill_min=4).scheduler.refill_min == 4


@PAGES
def test_requests_ending_one_by_one_are_refilled_in_batches(page_size):
    """Prefill first while requests decode (an offline batch): requests that end one by one
    free slots that are refilled once ``prefill_refill_min`` of them can be (or all that
    wait), not by a prefill step per slot. Same tokens as refilling at once; with fixed
    lengths (every request ends in the same step) the same steps."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(24, 5, 14, seed=101)

    def run(refill_min, out_lens):
        engine = strong_engine("nanbeige", page_size=page_size, max_running_requests=8, prefill_refill_min=refill_min)
        assert engine.scheduler.refill_min == refill_min
        sch, r = engine.scheduler, engine.runner
        reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(n)),
                    num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, (p, n) in enumerate(zip(prompts, out_lens))]
        kinds = _trace_steps(sch)
        for q in reqs:
            sch.add_request(q)
        while sch.has_work():
            sch.step()
        sch.flush()
        _assert_no_leak(engine)
        return [int(k.lstrip("FP").rstrip("d")) for k in kinds if "P" in k], [q.output_ids for q in reqs]

    varied = [2 + (7 * i) % 13 for i in range(24)]
    at_once, ref = run(1, varied)
    batched, out = run(4, varied)
    assert out == ref and sum(at_once) == sum(batched) == 24
    assert at_once[0] == batched[0] == 8 and 1 in at_once[1:]  # a refill of one slot at a time
    assert all(n >= 4 for n in batched[1:-1]) and len(batched) < len(at_once)  # (the last: what is left)
    fixed = [6] * 24
    assert run(1, fixed)[0] == run(4, fixed)[0] == [8, 8, 8]

    # a wave filled by a chain of budget-limited prefill steps goes on to the bound (its last
    # step takes the 2 slots left, fewer than refill_min), with fixed and variable lengths
    def steps(refill_min, out_lens):
        engine = strong_engine("nanbeige", page_size=page_size, max_running_requests=8, prefill_refill_min=refill_min,
                               chunked_prefill_size=36)
        sch, r = engine.scheduler, engine.runner
        reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(n)),
                    num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
                for i, (p, n) in enumerate(zip(random_prompts(24, 12, 12, seed=103), out_lens))]
        for q in reqs:
            sch.add_request(q)
        peak = 0
        while sch.has_work():
            sch.step()
            peak = max(peak, len(sch.running))
        sch.flush()
        _assert_no_leak(engine)
        return peak, sch.num_retractions, [q.output_ids for q in reqs]

    for lens in (fixed, varied):
        a, b = steps(1, lens), steps(4, lens)
        assert a[0] == b[0] == 8 and a[2] == b[2]


@PAGES
@pytest.mark.parametrize("serial", [False, True])
def test_a_deeper_queue_is_drained_in_slots(page_size, serial):
    """More requests waiting than ``prefill_interleave_waiting`` while requests decode: a
    prefill slot takes requests up to ``prefill_drain_tokens``, one forward each, and a decode
    step follows each slot; ``prefill_drain_tokens=0`` prefills such a queue first, in one
    batch. Also with serial decoding (what speculative decoding runs). Same tokens."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(9, 10, 10, seed=73)

    def run(drain):
        engine = strong_engine("nanbeige", page_size=page_size, prefill_interleave_waiting=1,
                               prefill_drain_tokens=drain, disable_overlap_schedule=serial)
        sch, r = engine.scheduler, engine.runner
        reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(12)),
                    num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
        kinds = _trace_steps(sch)
        sch.add_request(reqs[0]), sch.add_request(reqs[1])
        sch.step(), sch.step(), sch.step()
        for q in reqs[2:]:  # seven arrive while two decode
            sch.add_request(q)
        start = len(kinds)
        while sch.waiting or sch._inflight_prefill is not None:
            sch.step()
        seen = kinds[start:]
        while sch.has_work():
            sch.step()
        sch.flush()
        _assert_no_leak(engine)
        return seen, [engine._output(q) for q in reqs], engine

    # a slot of 24 tokens more than a forward costs at least (``PREFILL_FORWARD_TOKENS``): two 10-token prompts; the seventh
    # waits alone and takes a slot of its own
    from simpleloop.managers.scheduler import PREFILL_FORWARD_TOKENS

    seen, out, engine = run(PREFILL_FORWARD_TOKENS + 24)
    if serial:
        assert seen == ["P1", "P1", "D"] * 3 + ["P1"]
    else:
        assert seen == ["FP1", "CP1", "R1d"] * 3 + ["FP1", "R1d"]
    _check_against_oracle(engine, prompts, out)
    # no slots for a deeper queue: prefilled first, in one batch
    first, ref, _ = run(0)
    assert int([k for k in first if "P" in k][0].strip("FPd")) > 1
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]


def test_a_draining_slot_respects_the_bound():
    """The requests a slot has launched count as running for the bound, also the one whose
    forward is still in flight when the next is admitted."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(10, 6, 6, seed=75)
    engine = strong_engine("nanbeige", max_running_requests=5, prefill_interleave_waiting=1, prefill_refill_min=1)
    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(10)),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step(), sch.step()
    for q in reqs[2:]:
        sch.add_request(q)
    peak = 0
    while sch.has_work():
        sch.step()
        inflight = len(sch._inflight_prefill.reqs) if sch._inflight_prefill is not None else 0
        peak = max(peak, len(sch.running) + inflight)
        assert len(sch.running) + inflight <= 5
    sch.flush()
    assert peak == 5 and all(q.finished for q in reqs)
    _check_against_oracle(engine, prompts, [engine._output(q) for q in reqs])
    _assert_no_leak(engine)


@PAGES
def test_a_backlog_is_prefilled_as_with_prefill_first(page_size):
    """Requests submitted together are a backlog: also when its last few are within
    ``prefill_interleave_waiting`` while the first ones decode, they are prefilled back to
    back, step for step as with prefill always first (one per step, with decode steps
    between, would only start them later)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(10, 5, 14, seed=91)

    def run(interleave):
        engine = strong_engine("nanbeige", page_size=page_size, chunked_prefill_size=30,
                               prefill_interleave_waiting=interleave)
        sch, r = engine.scheduler, engine.runner
        reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(8)),
                    num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
        kinds = _trace_steps(sch)
        for q in reqs:
            sch.add_request(q)
        while sch.has_work():
            sch.step()
        sch.flush()
        _assert_no_leak(engine)
        return kinds, [q.output_ids for q in reqs]

    first, ref = run(0)
    kinds, out = run(4)
    prefills = [k for k in first if k.startswith("P")]
    assert len(prefills) >= 3 and 1 <= int(prefills[-1][1:]) <= 4  # several steps, a tail within the limit
    assert kinds == first and out == ref


@PAGES
def test_window_locks_pin_only_the_window(page_size):
    """Many groups of identical long prompts and a windowed pool smaller than all of them:
    a running request locks only the last window - 1 cached positions, so the rest of each
    cached prompt stays evictable and nothing is retracted."""
    prompt_len, groups, n = 48, 6, 3
    engine = strong_engine("iquest", page_size=page_size, windowed_kv_ratio=0.1, max_total_tokens=2048,
                           chunked_prefill_size=64, max_running_requests=16)
    assert engine.runner.family_capacity[1] < groups * prompt_len
    prompts = [p for p in random_prompts(groups, prompt_len, prompt_len, seed=61) for _ in range(n)]
    outs = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
    assert engine.scheduler.num_retractions == 0
    assert sum(o["meta_info"]["cached_tokens"] > 0 for o in outs) >= groups * (n - 1)
    _check_against_oracle(engine, prompts[::n], outs[::n])
    _assert_no_leak(engine)


def test_prompt_is_cached_while_its_request_decodes():
    """A prompt enters the prefix cache after its prefill, not when its request finishes."""
    engine = strong_engine("iquest")
    prompt = random_prompts(1, 30, 30, seed=24)[0]
    sch = engine.scheduler
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    first = Req(rid="a", origin_input_ids=prompt, sampling_params=SamplingParams(max_new_tokens=20, temperature=0.0),
                num_loops=engine.runner.default_loops, kv_policy=engine.runner.runtime.kv_policy)
    sch.add_request(first)
    sch.step()  # prefill
    assert not first.finished and sch.tree_cache.total_size() >= len(prompt)
    second = engine.generate(input_ids=prompt, sampling_params=_greedy(4))
    assert second["meta_info"]["cached_tokens"] == len(prompt) - 1
    while not first.finished:
        sch.step()
    sch.flush()
    assert first.output_ids[:4] == second["output_ids"]
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("arch", ["ouro", "iquest", "nanbeige"])
def test_overlap_schedule_matches_serial_with_stop_tokens(arch, page_size):
    """Overlap scheduling notices stop tokens one step late; outputs, logprobs and memory
    accounting must still equal the serial scheduler's."""
    prompts = random_prompts(6, 4, 12, seed=8)
    ref = strong_engine(arch, disable_overlap_schedule=True).generate(input_ids=prompts, sampling_params=_greedy(12))
    stops = [ref[0]["output_ids"][3], ref[2]["output_ids"][1], ref[4]["output_ids"][6]]
    params = [_greedy(12, stop_token_ids=stops)] * 4 + [_greedy(12)] * 2  # some requests ignore the stops
    serial = strong_engine(arch, disable_overlap_schedule=True, page_size=page_size)
    overlap = strong_engine(arch, page_size=page_size)
    assert overlap.scheduler.overlap and not serial.scheduler.overlap
    a = serial.generate(input_ids=prompts, sampling_params=params)
    b = overlap.generate(input_ids=prompts, sampling_params=params)
    assert [o["output_ids"] for o in b] == [o["output_ids"] for o in a]
    assert [o["meta_info"]["finish_reason"] for o in b] == [o["meta_info"]["finish_reason"] for o in a]
    assert any(len(o["output_ids"]) < 12 for o in a) and any(len(o["output_ids"]) == 12 for o in a)
    for x, y in zip(a, b):
        assert max(abs(p - q) for p, q in zip(x["meta_info"]["output_token_logprobs"], y["meta_info"]["output_token_logprobs"])) < ATOL
    _check_against_oracle(overlap, prompts, b)
    for engine in (serial, overlap):
        _assert_no_leak(engine)
    # the prefix cache written under overlap is reusable: same outputs from cached prompts
    again = overlap.generate(input_ids=prompts, sampling_params=params)
    assert [o["output_ids"] for o in again] == [o["output_ids"] for o in b]
    assert sum(o["meta_info"]["cached_tokens"] for o in again) > 0
    _assert_no_leak(overlap)


@PAGES
def test_ngram_speculative_decoding_is_lossless(arch, page_size):
    prompts = [[5, 6, 7, 8] * 4, [9, 10, 11] * 5, random_prompts(1, 10, 10, seed=5)[0]]
    ref = strong_engine(arch).generate(input_ids=prompts, sampling_params=_greedy(12))
    spec = strong_engine(arch, speculative_algorithm="ngram", speculative_num_draft_tokens=3, page_size=page_size)
    out = spec.generate(input_ids=prompts, sampling_params=_greedy(12))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    for o, r in zip(out, ref):
        diffs = [abs(a - b) for a, b in zip(o["meta_info"]["output_token_logprobs"], r["meta_info"]["output_token_logprobs"])]
        assert max(diffs) < ATOL
    assert sum(o["meta_info"].get("spec_verify_steps", 0) for o in out) > 0


def test_queue_rules_are_chosen_by_gpu(monkeypatch):
    """The online queue's rules left to the GPU (None, the defaults) are resolved once at
    start-up: on compute capability 9 (H200) a queue of three or more is drained two 1024-token
    prompts per slot, two waiting prompts do not ride and a prompt rides in chunks of at most
    896 tokens; otherwise four, 4096 tokens, no burst rule and whole prompts, also without a
    GPU. An explicit value wins."""
    from types import SimpleNamespace

    from simpleloop.config.server_args import ServerArgs
    from simpleloop.model_executor.model_runner import QUEUE_RULES, resolve_queue_rules

    names = list(QUEUE_RULES)
    assert all(getattr(ServerArgs(model_path="x"), n) is None for n in names)
    gpu = torch.device("cuda:0")
    for cap, want in (((8, 9), (4, 4096, 0, 0)), ((9, 0), (2, 4096, 2, 896)), ((10, 0), (4, 4096, 0, 0)),
                      ((12, 1), (4, 4096, 0, 0))):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cap=cap: cap)
        args = SimpleNamespace(**dict.fromkeys(names))
        resolve_queue_rules(args, gpu)
        assert tuple(getattr(args, n) for n in names) == want, cap
        args = SimpleNamespace(prefill_interleave_waiting=1, prefill_drain_tokens=0, prefill_mixed_burst=3,
                               prefill_mixed_tokens=512)
        resolve_queue_rules(args, gpu)
        assert tuple(getattr(args, n) for n in names) == (1, 0, 3, 512)
    monkeypatch.undo()
    args = SimpleNamespace(**dict.fromkeys(names))
    resolve_queue_rules(args, torch.device("cpu"))
    assert tuple(getattr(args, n) for n in names) == (4, 4096, 0, 0)
    # the engine reads the resolved rules (the test factory pins them; left unset, the device's)
    eng = strong_engine(REF_ARCHS[0], **dict.fromkeys(names))
    expect = SimpleNamespace(**dict.fromkeys(names))
    resolve_queue_rules(expect, eng.runner.device)
    assert all(getattr(eng.scheduler.args, n) == getattr(expect, n) for n in names)


def test_side_stream_prefill_default_is_chosen_by_gpu(monkeypatch):
    """``prefill_side_stream=None`` (the default) is resolved once at start-up: on for compute
    capability 10.0 or newer, off otherwise and without a GPU; an explicit value wins."""
    from simpleloop.model_executor.model_runner import resolve_prefill_side_stream

    gpu = torch.device("cuda:0")
    for cap, want in (((8, 9), False), ((9, 0), False), ((10, 0), True), ((12, 1), True)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cap=cap: cap)
        assert resolve_prefill_side_stream(None, gpu) is want, cap
        assert resolve_prefill_side_stream(True, gpu) is True and resolve_prefill_side_stream(False, gpu) is False
    monkeypatch.undo()
    assert resolve_prefill_side_stream(None, torch.device("cpu")) is False
    assert resolve_prefill_side_stream(True, torch.device("cpu")) is True
    eng = strong_engine(REF_ARCHS[0])
    if eng.runner.device.type != "cpu":
        # the suite on a GPU: the choice is the device's (tests/test_cuda.py checks the engine there)
        assert eng.runner.prefill_side_stream is resolve_prefill_side_stream(None, eng.runner.device)
        return
    # no GPU: off, and the start-up line says who decided
    assert eng.args.prefill_side_stream is None and eng.runner.prefill_side_stream is False
    assert eng.scheduler._side is None and eng.runner._side_stream_summary() == "off (by GPU)"
    assert strong_engine(REF_ARCHS[0], prefill_side_stream=True).runner._side_stream_summary() == "off"


def test_sampling_is_seeded():
    params = {"max_new_tokens": 8, "temperature": 0.8, "top_p": 0.9}
    a = strong_engine("ouro").generate(input_ids=[[1, 2, 3]] * 2, sampling_params=params)
    b = strong_engine("ouro").generate(input_ids=[[1, 2, 3]] * 2, sampling_params=params)
    assert [o["output_ids"] for o in a] == [o["output_ids"] for o in b]
    spec = strong_engine("ouro", speculative_algorithm="ngram")
    out = spec.generate(input_ids=[[4, 5, 6] * 4], sampling_params={"max_new_tokens": 10, "temperature": 1.0})
    assert len(out[0]["output_ids"]) == 10


def test_speculative_sampling_preserves_distribution():
    """Rejection sampling over deterministic drafts must leave p unchanged."""
    from simpleloop.layers.sampler import Sampler, SamplingBatchInfo
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.speculative.verify import verify_chain

    torch.manual_seed(0)
    logits = torch.randn(2, 6) * 1.5  # row 0 verifies draft token 2, row 1 is the bonus
    p = torch.softmax(logits[0], -1)
    sampler = Sampler(0, "cpu")
    info = SamplingBatchInfo.from_params([SamplingParams(temperature=1.0)], 6, "cpu")
    counts = torch.zeros(6)
    n = 20000
    for _ in range(n):
        (toks, _), = verify_chain(sampler, logits, [[2]], info)
        counts[toks[0]] += 1
    assert (counts / n - p).abs().max() < 0.015


def test_a_draft_past_the_logits_width_is_rejected():
    """A model may embed more ids than its logits cover (Inkling 2 Mini), and an n-gram draft copies prompt ids: a
    draft id at or past the logits' width has probability 0. It is rejected in greedy, sampled and mixed batches (a
    sampled row indexed its probabilities past their end and failed the round), and the token drawn in its place
    follows p."""
    from simpleloop.layers.sampler import Sampler, SamplingBatchInfo
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.speculative.verify import verify_chain

    torch.manual_seed(0)
    width = 6
    logits = torch.randn(4, width) * 1.5  # two requests with a draft of one token each: rows 0-1 and 2-3
    for temps in ([0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]):
        info = SamplingBatchInfo.from_params([SamplingParams(temperature=t) for t in temps], width, "cpu")
        for (toks, lps), t, row in zip(verify_chain(Sampler(0, "cpu"), logits, [[width], [width + 3]], info), temps,
                                       (0, 2)):
            assert len(toks) == len(lps) == 1 and 0 <= toks[0] < width
            if t == 0.0:
                assert toks[0] == int(logits[row].argmax())
    sampler, n = Sampler(0, "cpu"), 6000
    info = SamplingBatchInfo.from_params([SamplingParams(temperature=1.0)], width, "cpu")
    counts = torch.zeros(width)
    for _ in range(n):
        (toks, _), = verify_chain(sampler, logits[:2], [[width]], info)
        counts[toks[0]] += 1
    assert (counts / n - torch.softmax(logits[0], -1)).abs().max() < 0.03


def test_speculative_counts_keep_only_the_drafts_the_output_kept(monkeypatch):
    """``spec_accepted_tokens``: the accepted draft tokens the output kept. A stop token among them ends the commit,
    and the drafts accepted past it were counted all the same. ``spec_verify_steps``: the rounds a request took part
    in, one in which it had no draft too. The KV of the positions past the stop token is freed."""
    from simpleloop.managers import scheduler as scheduler_mod

    prompts = [[5, 6, 7, 8] * 3, [9, 10, 11] * 4]
    sp = [{**_greedy(6), "ignore_eos": True}, {**_greedy(6), "ignore_eos": True}]
    ref = strong_engine("ouro").generate(input_ids=prompts, sampling_params=sp)
    stop = next(t for t in range(30, 60) if t not in ref[0]["output_ids"])
    sp[0]["stop_token_ids"] = [stop]
    engine = strong_engine("ouro", speculative_algorithm="ngram", speculative_num_draft_tokens=3)
    # the first request drafts [stop, x, y] in its first round, and every draft is accepted; the second drafts nothing
    first = prompts[0]
    monkeypatch.setattr(engine.scheduler.spec_worker, "propose", lambda reqs: [
        [stop, stop + 1, stop + 2] if r.origin_input_ids == first and len(r.output_ids) == 1 else [] for r in reqs])
    verify = scheduler_mod.verify_chain

    def accept_all(sampler, logits, drafts, info):
        out = verify(sampler, logits, drafts, info)
        return [(d + toks[-1:], [0.0] * (len(d) + 1)) if d else (toks, lps) for d, (toks, lps) in zip(drafts, out)]

    monkeypatch.setattr(scheduler_mod, "verify_chain", accept_all)
    a, b = engine.generate(input_ids=prompts, sampling_params=sp)
    assert a["output_ids"] == [ref[0]["output_ids"][0], stop] and a["meta_info"]["finish_reason"] == "stop"
    assert (a["meta_info"]["spec_verify_steps"], a["meta_info"]["spec_accepted_tokens"]) == (1, 1)
    assert b["output_ids"] == ref[1]["output_ids"]
    assert (b["meta_info"]["spec_verify_steps"], b["meta_info"]["spec_accepted_tokens"]) == (1, 0)
    _assert_no_leak(engine)


@PAGES
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_tensor_packed_batches_equal_the_list_built_ones(arch, page_size, monkeypatch):
    """Forwards of 512 tokens or more assemble their inputs with tensor ops
    (``schedule_batch._pack_rows``): with the threshold at one token, every prefill chunk,
    decode step and cache hit takes that path and must give the tokens and logprobs of the
    list-built batches (chunked prefill, a shared prefix, prompts of unequal lengths)."""
    from simpleloop.managers import schedule_batch

    prompts = random_prompts(5, 3, 40, seed=7)
    prompts.append(prompts[0][:9] + [11, 12, 13])  # shares a prefix with prompt 0
    kw = dict(page_size=page_size, chunked_prefill_size=16, max_running_requests=4)
    outs = []
    for threshold in (10**9, 1):
        monkeypatch.setattr(schedule_batch, "VECTORIZE_FROM", threshold)
        outs.append(strong_engine(arch, **kw).generate(input_ids=prompts, sampling_params=_greedy(6)))
    for a, b in zip(*outs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]
        assert a["meta_info"]["cached_tokens"] == b["meta_info"]["cached_tokens"]


def test_chunked_prefill_default_is_chosen_by_gpu(monkeypatch):
    """``chunked_prefill_size=None`` (the default) is resolved once at start-up, before the pools
    are sized: 16384 tokens per prefill forward on compute capability 10.0 or newer for a KV
    layout without windowed families, 8192 otherwise and without a GPU; an explicit value wins,
    and the scheduler reads the resolved number."""
    from simpleloop.model_executor import model_runner as mr

    gpu = torch.device("cuda:0")
    for cap, want in (((8, 9), 8192), ((9, 0), 8192), ((10, 0), 16384), ((12, 1), 16384)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cap=cap: cap)
        assert mr.resolve_chunked_prefill_size(None, gpu) == want, cap
        assert mr.resolve_chunked_prefill_size(None, gpu, windowed=True) == 8192, cap
        assert mr.resolve_chunked_prefill_size(4096, gpu, windowed=True) == 4096
    monkeypatch.undo()
    assert mr.resolve_chunked_prefill_size(None, torch.device("cpu")) == 8192
    for arch in REF_ARCHS:
        eng = strong_engine(arch)
        windowed = len(eng.runner.families) > 1
        assert eng.scheduler.args.chunked_prefill_size == mr.resolve_chunked_prefill_size(None, eng.runner.device, windowed)
    assert strong_engine("iquest", chunked_prefill_size=24).scheduler.args.chunked_prefill_size == 24


@pytest.mark.parametrize("arch", ["iquest", "dory"])
@PAGES
def test_backlog_fills_windowed_families_without_exhaustion(arch, page_size):
    """A pipelined backlog of 24 prompts at a running bound of 8 on a model with windowed KV:
    the windowed families run near full (pools sized for every running request's window and two
    forwards' tokens, ``ModelRunner._kv_capacity``), yet no family runs short: a forward is
    admitted only when every family, windowed ones included, has its rows
    (``Scheduler._get_prefill_batch``: ``kv_needs``, ``_ensure``), and a second forward is
    launched early only when a whole forward fits beside the first (``_backlog_follows``).
    Nothing is retracted, the tokens are the recompute's and the forwards use their budget."""
    prompts = random_prompts(24, 20, 40, seed=31)
    eng = strong_engine(arch, max_running_requests=8, page_size=page_size, chunked_prefill_size=32)
    sch, runner = eng.scheduler, eng.runner
    assert len(runner.allocators) > 1
    log = []
    launch = sch._launch_prefill

    def launch_prefill(reqs, chunks):
        out = launch(reqs, chunks)
        log.append((sum(chunks), min(a.available_size() for a in runner.allocators[1:])))
        return out

    sch._launch_prefill = launch_prefill
    outs = eng.generate(input_ids=prompts, sampling_params=_greedy(6, ignore_eos=True))
    _check_against_oracle(eng, prompts, outs)
    assert sch.num_retractions == 0 and sch.num_pipelined_prefills > 0
    assert max(t for t, _ in log) == 32 and min(free for _, free in log) >= 0
    assert min(free for _, free in log) < min(a.size for a in runner.allocators[1:]) // 8  # the windowed families did run near full


def _backlog_run(arch, pipeline, monkeypatch, prompts, **kw):
    from simpleloop.managers import scheduler

    monkeypatch.setattr(scheduler, "BACKLOG_PIPELINE", pipeline)
    eng = strong_engine(arch, **kw)
    outs = eng.generate(input_ids=prompts, sampling_params=_greedy(5))
    sch = eng.scheduler
    assert sch._inflight_backlog is None and not sch.has_work()
    return eng, outs


@PAGES
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_backlog_prefill_pipelined_equals_read_back_each_forward(arch, page_size, monkeypatch):
    """A backlog whose forwards run out of token budget is pipelined (the next forward is
    launched before the one in flight is read back): prompts that span several forwards
    (a request being chunked), forwards of several prompts, a last forward that nothing
    follows. Without a prefix cache the admission cannot differ, so the batches, tokens and
    logprobs are those of reading every forward back first."""
    prompts = random_prompts(9, 5, 30, seed=5) + random_prompts(2, 50, 70, seed=6) + random_prompts(3, 16, 16, seed=8)
    kw = dict(page_size=page_size, chunked_prefill_size=16, max_running_requests=32, disable_radix_cache=True)
    eng, base = _backlog_run(arch, False, monkeypatch, prompts, **kw)
    assert eng.scheduler.num_pipelined_prefills == 0
    eng, outs = _backlog_run(arch, True, monkeypatch, prompts, **kw)
    assert eng.scheduler.num_pipelined_prefills >= 10
    for a, b in zip(base, outs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]
    _check_against_oracle(eng, prompts, outs)
    for a in eng.runner.allocators:  # every row and page went back
        assert a.available_size() == a.size


@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_backlog_prefill_pipelined_admits_the_same_forwards(arch, monkeypatch):
    """Offline waves: more requests than may run, prompts that end inside a forward's token
    budget (so a request is being chunked at most boundaries) and outputs of one length.
    The pipelined admission must form the forwards that reading back first forms, request by
    request: one request less per wave leaves stragglers that decode alone at the end (B200,
    Nanbeige, real text at 256 running: 4 of 1024 requests, 19% fewer requests per step)."""
    from simpleloop.managers import scheduler

    prompts = random_prompts(40, 5, 30, seed=12)
    forwards = {}
    for pipeline in (False, True):
        monkeypatch.setattr(scheduler, "BACKLOG_PIPELINE", pipeline)
        eng = strong_engine(arch, chunked_prefill_size=48, max_running_requests=8, disable_radix_cache=True)
        sch, log, steps = eng.scheduler, [], [0, 0]
        launch, decode = sch._launch_prefill, sch._launch_decode

        def launch_prefill(reqs, chunks, log=log, launch=launch):
            log.append([(r.rid, n) for r, n in zip(reqs, chunks)])
            return launch(reqs, chunks)

        def launch_decode(reqs, *a, steps=steps, decode=decode):
            steps[0] += 1
            steps[1] += len(reqs)
            return decode(reqs, *a)

        sch._launch_prefill, sch._launch_decode = launch_prefill, launch_decode
        outs = eng.generate(input_ids=prompts, sampling_params=_greedy(6, ignore_eos=True))
        base = min(int(o["meta_info"]["id"]) for o in outs)
        forwards[pipeline] = ([[(int(rid) - base, n) for rid, n in f] for f in log], tuple(steps), [o["output_ids"] for o in outs])
        if pipeline:
            assert sch.num_pipelined_prefills >= 8
    assert forwards[True] == forwards[False]


@PAGES
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_backlog_prefill_pipelined_with_prefix_cache_and_bounds(arch, page_size, monkeypatch):
    """With the prefix cache, a request that shares a prefix with a forward in flight waits
    one more forward and takes the same hit; a prompt that spans forwards has each chunk in
    the cache before the next one is built; with a bound on running requests, a short KV
    pool or one token per request the pipeline falls back to reading back first. Tokens
    stay those of the recompute and nothing is left in flight."""
    shared = random_prompts(1, 40, 40, seed=3)[0]
    prompts = [shared + t for t in random_prompts(6, 3, 12, seed=4)] + random_prompts(8, 8, 28, seed=9)
    kw = dict(page_size=page_size, max_running_requests=32)
    # the shared prefix fits a forward: held back while it is in flight, then the same hits
    eng, base = _backlog_run(arch, False, monkeypatch, prompts, chunked_prefill_size=64, **kw)
    eng, outs = _backlog_run(arch, True, monkeypatch, prompts, chunked_prefill_size=64, **kw)
    assert eng.scheduler.num_pipelined_prefills > 0
    assert [o["output_ids"] for o in outs] == [o["output_ids"] for o in base]
    hits = [o["meta_info"]["cached_tokens"] for o in outs]
    assert sum(hits) == sum(o["meta_info"]["cached_tokens"] for o in base) >= 5 * 36
    _check_against_oracle(eng, prompts, outs)
    # prompts and the shared prefix span forwards; a bound of 3 running; a short KV pool
    for extra in (dict(), dict(max_running_requests=3), dict(max_total_tokens=640)):
        cfg = {**kw, **extra}
        eng, base = _backlog_run(arch, False, monkeypatch, prompts, chunked_prefill_size=24, **cfg)
        eng, outs = _backlog_run(arch, True, monkeypatch, prompts, chunked_prefill_size=24, **cfg)
        assert [o["output_ids"] for o in outs] == [o["output_ids"] for o in base]
        _check_against_oracle(eng, prompts, outs)
        if not extra:
            assert eng.scheduler.num_pipelined_prefills > 0
    # one token per request: every request ends in the forward that prefills it
    eng = strong_engine(arch, chunked_prefill_size=24, **kw)
    one = eng.generate(input_ids=prompts, sampling_params=_greedy(1))
    assert eng.scheduler.num_pipelined_prefills > 0 and not eng.scheduler.has_work()
    _check_against_oracle(eng, prompts, one)


@PAGES
@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_refill_behind_decode_forms_the_same_forwards(arch, page_size, monkeypatch):
    """A prefill-first refill launched behind the decode step in flight, before that step is read back
    (``REFILL_BEHIND_DECODE``), against reading the step back first: offline, outputs of varied lengths (requests
    end one by one and are refilled while others decode), with and without the prefix cache (shared prefixes),
    prompts that span forwards (a request being chunked; the backlog pipelined behind the refill) and a short KV
    pool (whether the backlog goes on behind the refill is decided with the refill's rows taken). Every prefill
    forward and decode step holds the same requests and tokens, the same forwards are pipelined, and the outputs and
    log-probabilities are the same."""
    from simpleloop.managers import scheduler
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    shared = random_prompts(1, 20, 20, seed=31)[0]
    prompts = random_prompts(14, 4, 30, seed=32) + [shared + t for t in random_prompts(6, 2, 10, seed=33)]
    out_lens = [2 + (5 * i) % 11 for i in range(len(prompts))]
    cases = [dict(), dict(disable_radix_cache=True), dict(chunked_prefill_size=24), dict(max_total_tokens=320),
             dict(chunked_prefill_size=16, max_total_tokens=256)]
    for extra in cases:
        got = {}
        for behind in (False, True):
            monkeypatch.setattr(scheduler, "REFILL_BEHIND_DECODE", behind)
            eng = strong_engine(arch, page_size=page_size, max_running_requests=6, **extra)
            sch, r, log = eng.scheduler, eng.runner, []
            launch, decode = sch._launch_prefill, sch._launch_decode

            def launch_prefill(reqs, chunks, log=log, launch=launch):
                log.append(("p", tuple((q.rid, n) for q, n in zip(reqs, chunks))))
                return launch(reqs, chunks)

            def launch_decode(reqs, *a, log=log, decode=decode):
                log.append(("d", tuple(q.rid for q in reqs)))
                return decode(reqs, *a)

            sch._launch_prefill, sch._launch_decode = launch_prefill, launch_decode
            reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(n)),
                        num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
                    for i, (p, n) in enumerate(zip(prompts, out_lens))]
            for q in reqs:
                sch.add_request(q)
            while sch.has_work():
                sch.step()
            sch.flush()
            _assert_no_leak(eng)
            got[behind] = (log, [q.output_ids for q in reqs], [q.output_logprobs for q in reqs],
                           sum(q.cached_prefix_len for q in reqs), sch.num_retractions, sch.num_pipelined_prefills)
            assert (sch.num_refills_behind_decode > 0) == behind, extra
        assert got[True] == got[False], extra


def test_sampler_skips_logprobs_nobody_asked_for():
    """Without ``return_logprob`` the sampler computes no log-probabilities (a gather and a
    logsumexp over [B, V] per decode step); the tokens are the same either way, and a batch
    with one request that asks computes them for all."""
    from simpleloop.layers.sampler import Sampler, SamplingBatchInfo
    from simpleloop.managers.io_struct import SamplingParams

    torch.manual_seed(0)
    logits = torch.randn(5, 37)
    for temp in (0.0, 0.7):
        plain = SamplingBatchInfo.from_params([SamplingParams(temperature=temp) for _ in range(5)], 37, "cpu")
        asked = SamplingBatchInfo.from_params(
            [SamplingParams(temperature=temp, return_logprob=i == 3) for i in range(5)], 37, "cpu")
        assert not plain.need_logprobs and asked.need_logprobs
        assert plain.expand([2, 1, 1, 1, 1]).need_logprobs is False
        ids_a, lps_a = Sampler(0, "cpu").sample(logits, plain)
        ids_b, lps_b = Sampler(0, "cpu").sample(logits, asked)
        assert ids_a.tolist() == ids_b.tolist()
        assert lps_a.shape == lps_b.shape and float(lps_a.abs().max()) == 0.0
        ref = torch.log_softmax(logits, -1).gather(-1, ids_b[:, None])[:, 0]
        assert float((lps_b - ref).abs().max()) < 1e-5
    # end to end: the outputs do not depend on whether log-probabilities are returned
    for arch in ("nanbeige", "ouro"):
        outs = [strong_engine(arch).generate(input_ids=[[5, 6, 7, 8], [9, 10, 11]],
                                             sampling_params={"max_new_tokens": 6, "temperature": 0.0, "return_logprob": lp})
                for lp in (False, True)]
        assert [o["output_ids"] for o in outs[0]] == [o["output_ids"] for o in outs[1]]
        assert "output_token_logprobs" not in outs[0][0]["meta_info"] and len(outs[1][0]["meta_info"]["output_token_logprobs"]) == 6


def test_strict_weight_loading_rejects_unknown_tensors():
    engine = strong_engine("iquest")
    sd = checkpoint_for("iquest", CONFIGS["iquest"]())
    with pytest.raises(KeyError):
        engine.runner.model.load_weights([*sd.items(), ("model.unexpected.weight", torch.zeros(1))])
    sd.pop("model.gate_projections.0.weight")
    with pytest.raises(KeyError):
        engine.runner.model.load_weights(sd.items())
    assert hf_dory_to_checkpoint  # imported helper used by other tests


def test_a_draining_slot_waits_for_arrivals_before_its_owed_decode_step(monkeypatch):
    """Late commit for a slot that drains a queue (tokens left, nothing waiting): the decode step the running requests
    are owed is not launched behind the slot's prefill in flight until that prefill is about to end; a prompt that
    arrives meanwhile (the arrival hook) is in the queue when the slot decides, so it can join the slot. Without
    arrivals the hold ends by the prefill graph's start-up timing (less the launch lead), or when the prefill ends."""
    import time
    from types import SimpleNamespace

    engine = strong_engine("ouro")
    sch = engine.scheduler
    calls = []

    class Done:
        def __init__(self):
            self.ended = False

        def query(self):
            return self.ended

    monkeypatch.setattr(engine.runner, "graph_runner", SimpleNamespace(prefill_cost=lambda tokens: 0.2))
    monkeypatch.setattr(sch, "_late", True)
    monkeypatch.setattr(sch, "_interleave_budget", lambda: 2048)
    p = SimpleNamespace(reqs=["r"], chunks=[300], done=Done())

    def hook():  # a prompt arrives at the third poll
        calls.append(time.perf_counter())
        return int(len(calls) == 3)

    sch.arrival_hook = hook
    t = time.perf_counter()
    sch._hold_slot(p)
    assert len(calls) == 3 and time.perf_counter() - t < 0.1
    calls.clear()
    sch.arrival_hook = lambda: calls.append(1) and 0
    t = time.perf_counter()
    sch._hold_slot(p)
    assert 0.15 < time.perf_counter() - t < 0.4 and len(calls) > 3  # held until the prefill is about to end
    p.done.ended = True
    calls.clear()
    sch._hold_slot(p)
    assert len(calls) == 1  # the prefill had ended: no hold
    sch.arrival_hook = None


def test_a_prompt_in_a_burst_rides_whole(monkeypatch):
    """``prefill_mixed_tokens`` chunks a prompt that rides alone or beside one other pending prompt; with
    ``SPLIT_PENDING`` (2) or more others waiting behind it or ahead of it in the pipeline it rides whole (each further
    chunk would delay them by a forward and the decode rows once more). A ride already split goes on in its chunks."""
    from simpleloop.managers import scheduler as S

    engine = strong_engine("ouro", prefill_mixed_step=True, prefill_mixed_tokens=8)
    sch = engine.scheduler
    assert S.SPLIT_PENDING == 2 and sch._mixed is not None
    ahead = [0]
    monkeypatch.setattr(sch, "_prompt_ahead", lambda: ahead[0])
    assert sch._chunk_tokens(20, 2, behind=0) == 7  # (three chunks of 7 / 7 / 6)
    assert sch._chunk_tokens(20, 2, behind=1) == 7
    ahead[0] = 1
    assert sch._chunk_tokens(20, 2, behind=0) == 7 and sch._chunk_tokens(20, 2, behind=1) == 20
    ahead[0] = 0
    assert sch._chunk_tokens(20, 2, behind=2) == 20
    monkeypatch.setattr(sch, "_ride", object())  # a ride already in chunks keeps them
    assert sch._chunk_tokens(13, 2, behind=3) == 7


def test_generate_rejects_token_ids_outside_the_vocabulary():
    """``Engine.generate`` checks token ids as the HTTP front does (``protocol._token_ids``), every prompt before any
    is queued: an id outside the embedding table would be read past its end on the device (``embed_rows``, decode-size
    token counts, has no bounds check; ``F.embedding`` raised a device-side assert)."""
    engine = strong_engine("nanbeige")
    v = engine.runner.input_vocab_size
    for bad in ([v], [3, -1], [[1, 2], [v + 7]]):
        with pytest.raises(ValueError, match="outside"):
            engine.generate(input_ids=bad, sampling_params={"max_new_tokens": 2})
        assert not engine.scheduler.has_work()  # (the valid prompt of a rejected call was not queued)
    out = engine.generate(input_ids=(1, v - 1), sampling_params={"max_new_tokens": 2, "temperature": 0.0})
    assert len(out["output_ids"]) == 2


def test_an_engine_whose_fused_kernel_setting_a_later_engine_changed_refuses_to_run():
    """``disable_fused_kernels`` sets a process-wide switch when an engine is built: an engine built after another
    with the other setting changed the kernels the first one's eager forwards run (an A/B pair compared one setting
    with itself). The first one refuses to run then, in either order, and its call leaves nothing queued. Engines of
    one setting, and a direct ``set_fused_kernels`` call (an oracle's choice for every engine), run as before."""
    from simpleloop import kernels

    prompt, sp = [5, 6, 7], _greedy(3)
    try:
        for first in (False, True):
            a = strong_engine("ouro", disable_fused_kernels=first)
            ref = a.generate(input_ids=prompt, sampling_params=sp)["output_ids"]
            b = strong_engine("ouro", disable_fused_kernels=not first)
            assert kernels.fused_kernels_enabled() is first  # (b's setting: fused unless disabled)
            # (on CPU every op is the reference one: the same tokens)
            assert b.generate(input_ids=prompt, sampling_params=sp)["output_ids"] == ref
            with pytest.raises(RuntimeError, match="process-wide"):
                a.generate(input_ids=prompt, sampling_params=sp)
            assert not a.scheduler.has_work()
            with pytest.raises(RuntimeError, match="process-wide"):
                full_logits(a, prompt)
            strong_engine("ouro", disable_fused_kernels=first)  # a's setting again: a runs
            assert a.generate(input_ids=prompt, sampling_params=sp)["output_ids"] == ref
            kernels.set_fused_kernels(first)  # chosen for every engine: both run
            assert a.generate(input_ids=prompt, sampling_params=sp)["output_ids"] == ref
            assert b.generate(input_ids=prompt, sampling_params=sp)["output_ids"] == ref
            _assert_no_leak(a)
    finally:
        kernels.set_fused_kernels(True)


# ------------------------------------------------------------------ loop-split slots (prefill_split_loops), on CPU
class _SplitGraphs:
    """A graph runner of loop-split slots only, for the scheduler's split path without a GPU: every fresh prompt at
    the default depth "has" split graphs; piece 0 does nothing and piece 1 runs the prompt's whole forward eagerly (its
    KV complete when piece 1 is, as on the GPU); every other forward is eager. ``split=False``: no split graphs."""

    side_stream = None
    mixed_ok = False
    chunk = None

    def __init__(self, runner, split: bool = True):
        self.runner, self.cost, self.split_replays = runner, {}, 0
        self.split_graphs = {"any": None} if split else {}

    def can_run(self, fb):
        return False

    can_run_prefill = can_run_mixed = can_run_prefix = can_run

    def extend_shape(self, fb, slot=None):
        return None

    def decode_bucket(self, n):
        return n

    def prefill_cost(self, tokens):
        return None

    def prefill_graph_ready(self, tokens, depth):
        return False

    def split_ready(self, tokens, depth):
        return bool(self.split_graphs) and depth == self.runner.default_loops

    def replay_split(self, fb, piece):
        if piece == 0:
            return None
        runner, runner.graph_runner = self.runner, None
        try:
            out = runner.forward(fb)
        finally:
            runner.graph_runner = self
        self.split_replays += 1
        return out


def _split_slots(split: bool, sps: list, hook=None, engine_hook=None, **engine_kw):
    """3 prompts at once, then 5 longer ones, each 4 decode steps after the last one's arrival with nothing in flight
    or waiting (so that each takes a slot of its own), or once nothing is left to do; ``hook(sch, reqs, decodes)``
    before every step (``decodes``: decode forwards so far). Returns the requests, the forwards the scheduler built
    in the order it built them (kind, rids, tokens of each), the engine."""
    from simpleloop.managers import scheduler as sched_mod
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = strong_engine("iquest", **{"prefill_mixed_step": False, "max_running_requests": 16, **engine_kw})
    engine.runner.graph_runner = _SplitGraphs(engine.runner, split)
    sch, r = engine.scheduler, engine.runner
    sch._test_burst = []
    if engine_hook is not None:
        engine_hook(engine)
    prompts = random_prompts(3, 8, 40, seed=31) + random_prompts(5, 64, 120, seed=32)
    reqs = [Req(rid=f"r{i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(sp),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, (p, sp) in enumerate(zip(prompts, sps))]
    log, build = [], sched_mod.build_forward_batch

    def logged(runner, mode, batch, tokens, *a, **kw):
        fb = build(runner, mode, batch, tokens, *a, **kw)
        if fb is not None:
            log.append(("d" if mode == ForwardMode.DECODE else "e", tuple(q.rid for q in batch),
                        tuple(len(t) for t in tokens)))
        return fb

    sched_mod.build_forward_batch = logged
    try:
        for q in reqs[:3]:
            sch.add_request(q)
        late, due = reqs[3:], 0
        for _ in range(2000):
            if not (late or sch.has_work()):
                break
            decodes = sum(1 for k in log if k[0] == "d")
            if late and (not sch.has_work() or (decodes >= due and sch._inflight_prefill is None and not sch.waiting
                                                and sch.running)):
                sch.add_request(late.pop(0))
                due = decodes + 4
            if hook is not None:
                hook(sch, reqs, decodes)
            sch.step()
        sch.flush()
    finally:
        sched_mod.build_forward_batch = build
    assert not late and not sch.has_work()
    return reqs, log, engine


def _split_probe(stats: dict):
    """An ``engine_hook`` that counts, in ``stats``, the split slots' prompts ("split", rids) and the requests that a
    stop token ended in the decode step between a slot's halves and that rode the next decode step ("rode")."""

    def hook(engine):
        sch = engine.scheduler
        launch, end = sch._launch_split, sch._end_riding

        def launch_split(reqs, chunks):
            stats.setdefault("split", set()).add(reqs[0].rid)
            return launch(reqs, chunks)

        def end_riding(nxt):
            ids = {id(q) for q in nxt.reqs} if nxt is not None else set()
            stats["rode"] = stats.get("rode", 0) + sum(1 for q in sch._riding.values() if id(q) in ids)
            return end(nxt)

        sch._launch_split, sch._end_riding = launch_split, end_riding

    return hook


def _stop_cases(base: list, ref: list) -> list:
    """Sampling parameters whose stop tokens end requests at various steps (each request's token at output position
    k, k + 1, ... of the run without stops, or where that token first comes), and max_new_tokens of 1 and 2 (a split
    prompt each, and a decoding request) beside a split prompt whose first token stops."""
    cases = [[dict(sp, stop_token_ids=[q.output_ids[(i + k) % 6]]) for i, (sp, q) in enumerate(zip(base, ref))]
             for k in range(6)]
    short = list(base)
    short[0], short[3], short[4] = dict(base[0], max_new_tokens=2), dict(base[3], max_new_tokens=1), dict(
        base[4], max_new_tokens=2)
    short[5] = dict(base[5], stop_token_ids=[ref[5].output_ids[0]])
    return cases + [short]


def test_split_slots_on_cpu_form_the_same_forwards():
    """The scheduler's loop-split path (``_splits`` / ``_launch_split`` / ``_advance_split`` / ``_riding``), with a
    stand-in graph runner: the scheduler builds the forwards it builds without the split, holding the same requests
    and tokens, in the same order, and the outputs are the same. Without stop tokens; with stop tokens that end a
    request in the decode step between a slot's halves (it rides the next decode step, its token dropped, as without
    the split) or at a split prompt's first token (its request then decodes in no step); with max_new_tokens of 1 and
    2."""
    base = [_greedy(16, return_logprob=False)] * 8
    ref, ref_log, _ = _split_slots(False, base)
    out, log, engine = _split_slots(True, base)
    assert engine.scheduler.num_split_prefills >= 4 and engine.runner.graph_runner.split_replays >= 4
    assert [q.output_ids for q in out] == [q.output_ids for q in ref] and log == ref_log
    _assert_no_leak(engine)
    rode = first = splits = 0
    for sps in _stop_cases(base, ref):
        ref_c, ref_log_c, _ = _split_slots(False, sps)
        stats = {}
        out, log, engine = _split_slots(True, sps, engine_hook=_split_probe(stats))
        assert log == ref_log_c
        assert [(q.output_ids, q.finished_reason) for q in out] == [(q.output_ids, q.finished_reason) for q in ref_c]
        _assert_no_leak(engine)
        splits += engine.scheduler.num_split_prefills
        rode += stats.get("rode", 0)
        first += sum(1 for q in out if q.rid in stats.get("split", ()) and q.finished_reason == "stop"
                     and len(q.output_ids) == 1)
    assert splits >= 10 and rode >= 2 and first >= 2


def test_split_slots_on_cpu_draw_the_same_sampling_noise():
    """Sampled requests (one generator for the whole engine, drawn from at each launch): with the split, the decode step
    between a slot's halves is launched before the prompt's sampling, which a slot of one graph launches first. The
    prompt draws from the generator state kept at the first half's launch and the decode step from where that draw
    leaves it, so the outputs are those without the split: every request sampled, only the split prompts, only the
    decoding requests, and with top-k (another sampling path)."""
    hot = dict(_greedy(16, return_logprob=True), temperature=1.0)
    cases = {
        "all": [hot] * 8,
        "prompts": [_greedy(16, return_logprob=True)] * 3 + [hot] * 5,
        "decoding": [hot] * 3 + [_greedy(16, return_logprob=True)] * 5,
        "top_k": [dict(hot, top_k=20)] * 8,
    }
    for name, sps in cases.items():
        ref, ref_log, _ = _split_slots(False, sps)
        ref2, _, _ = _split_slots(False, sps)
        assert [q.output_ids for q in ref2] == [q.output_ids for q in ref], name  # (the engine's seed fixes the draws)
        stats = {}
        out, log, engine = _split_slots(True, sps, engine_hook=_split_probe(stats))
        assert len(stats.get("split", ())) >= 3, name
        assert log == ref_log, name
        assert [(q.output_ids, q.output_logprobs) for q in out] == [(q.output_ids, q.output_logprobs) for q in ref], name
        _assert_no_leak(engine)


def _between_halves(plan: list, record: list):
    """A ``hook`` that takes ``plan``'s (window, action) on the split slots in turn and records (decode forwards so
    far, window, action, the target's rid, whether requests ride) in ``record``. Windows: "first half" (piece 0 in
    flight), "second half" (piece 1 in flight behind the decode step read back early), "after" (the step after: piece
    1 committed, the decode step after it launched). Actions: abort the prompt's request, abort a decoding request,
    ``flush()``, a KV shortfall for the next decode step ("kv short", ``_short_kv``), five short prompts at once
    ("burst", ``_act``). (An "after" entry right behind a "second half" one would take the same slot: keep another
    entry between them.)"""
    seen = {"second": False}

    def hook(sch, reqs, decodes):
        p = sch._inflight_prefill
        if len(record) < len(plan):
            window, action = plan[len(record)]
            hit = {"first half": p is not None and p.kind is Launch.SPLIT,
                   "second half": p is not None and p.kind is Launch.AFTER_SPLIT,
                   "after": p is None and seen["second"]}[window]
            if hit:
                target = None
                if action == "abort prompt":
                    target = p.reqs[0]
                elif action == "abort running":  # (every request a stop ended between the halves: a flush)
                    target = next((q for q in sch.running if not q.finished), None)
                    action = action if target is not None else "flush"
                record.append((decodes, window, action, target and target.rid, sch._riding is not None))
                _act(sch, action, target)
        seen["second"] = p is not None and p.kind is Launch.AFTER_SPLIT

    return hook


def _replay(record: list, done: list):
    """The ``hook`` of the run without the split for ``_between_halves``' ``record``: each action at the matching
    point, the same number of decode forwards in. "first half": the slot's prefill in flight; "second half": the decode
    step chained behind it in flight (the prefill committed); "after", and prompts that arrive during the second half
    (the decode step after it is launched without them): the step after that one."""
    armed = {"next": False}

    def hook(sch, reqs, decodes):
        if len(done) == len(record):
            return
        d, window, action, rid, _ = record[len(done)]
        p = sch._inflight_prefill
        later = window == "after" or action == "burst"
        if armed["next"]:
            hit, armed["next"] = True, False
        elif window == "first half":
            hit = decodes == d and p is not None
        else:
            hit = decodes == d and p is None and sch._inflight is not None and not later
            armed["next"] = later and decodes == (d if window == "second half" else d - 1) and p is None \
                and sch._inflight is not None
        if hit:
            done.append(window)
            _act(sch, action, next(q for q in reqs if q.rid == rid) if rid else None)

    return hook


def _act(sch, action, target):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    if action.startswith("abort"):
        sch.abort([target])
    elif action == "flush":
        sch.flush()
    elif action == "burst":
        r, k = sch.runner, len(sch._test_burst)
        for i, p in enumerate(random_prompts(5, 8, 24, seed=33 + k)):
            q = Req(rid=f"b{k + i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(_greedy(6)),
                    num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)
            sch._test_burst.append(q)
            sch.add_request(q)
    else:
        sch._test_short = True


def _short_kv(engine):
    """``engine_hook``: the first KV reservation after ``sch._test_short`` is set fails."""
    sch = engine.scheduler
    ensure = sch._ensure
    sch._test_short = False

    def short(needs):
        if sch._test_short:
            sch._test_short = False
            return False
        return ensure(needs)

    sch._ensure = short


def test_split_slots_on_cpu_abort_flush_and_kv_shortfall_between_the_halves():
    """Between the halves of a split slot and before the decode step after them: aborting the prompt's request,
    aborting a decoding one, ``flush()`` and a KV shortfall for that decode step (the serial path then retracts; the
    requests a stop ended between the halves give their memory back without riding, as without the split) give the
    forwards and outputs of the same calls without the split at the matching points, finish every request and free
    every KV token and request row; so does a burst of prompts that the queue's rule prefills first
    (``prefill_drain_tokens=0``) arriving during the second half, matched without the split by the same burst a step
    later (the decode step after the second half is launched before it is seen). Without stop tokens and with the
    stops of ``_stop_cases``."""
    base = [_greedy(16, return_logprob=False)] * 8
    ref, _, _ = _split_slots(False, base)
    plans = [[("first half", "abort prompt"), ("second half", "abort running"), ("first half", "flush"),
              ("second half", "flush")],
             [("second half", "kv short"), ("first half", "flush"), ("after", "kv short"), ("second half", "flush")],
             [("second half", "burst"), ("first half", "flush"), ("after", "burst")]]
    riding, refills = 0, 0
    for plan, aborts, kw in zip(plans, (2, 0, 0), ({}, {}, {"prefill_drain_tokens": 0})):
        for i, sps in enumerate([base] + _stop_cases(base, ref)):
            record, done = [], []
            out, log, engine = _split_slots(True, sps, hook=_between_halves(plan, record), engine_hook=_short_kv, **kw)
            ref_c, ref_log_c, ref_engine = _split_slots(False, sps, hook=_replay(record, done), engine_hook=_short_kv,
                                                        **kw)
            if i == 0:
                assert len(record) == len(plan)
                assert sorted(q.finished_reason for q in out) == ["abort"] * aborts + ["length"] * (8 - aborts)
            assert len(done) == len(record) and log == ref_log_c
            out, ref_c = out + engine.scheduler._test_burst, ref_c + ref_engine.scheduler._test_burst
            assert [(q.output_ids, q.finished_reason) for q in out] == [(q.output_ids, q.finished_reason) for q in ref_c]
            refills += engine.scheduler.num_refills_behind_decode
            assert not engine.scheduler._first_pending and engine.scheduler._riding is None
            _assert_no_leak(engine)
            _assert_no_leak(ref_engine)
            riding += sum(1 for rec in record if rec[4])
    assert riding >= 2 and refills >= 1
