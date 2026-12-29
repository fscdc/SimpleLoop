"""One test per error found after 0.0.1 that a user could meet, by what the user sees: outputs, exceptions, memory. (Internals
only where an error needs its order of events: a forward that fails, a prefill that has not ended when the scheduler looks.)
The errors whose test lives with its subject: calls from several threads, engines that share a GPU, interrupted calls (``test_engine.py``); a
server's shutdown and a dying loop (``test_http_server.py``); GEMMs timed while serving, cuBLAS on another thread
(``test_cuda.py``, ``test_layer_split.py``); the dtypes of Inkling's kernels (``test_inkling.py``); Qwen3-MoE without
fused kernels (``test_retrofit_arch.py``); what a kernel may load before its wait (``test_pdl_order.py``)."""

from __future__ import annotations

import contextlib
import os
import random
import subprocess
import sys
import threading

import pytest
import torch

from conftest import CONFIGS, interrupts, random_prompts, strong_engine

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF16 = dict(device="cuda", dtype="bfloat16")


def greedy(n, **kw):
    return {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True, **kw}


def tokens(outs):
    return [o["output_ids"] for o in outs]


def agreement(got, want) -> float:
    """The share of the outputs' tokens that are equal up to each output's first difference."""
    same = sum(next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), len(y)) for x, y in zip(got, want))
    return same / sum(map(len, want))


@pytest.mark.parametrize("kw", [{}, dict(disable_overlap_schedule=True), dict(page_size=4), dict(chunked_prefill_size=16)],
                         ids=["overlap", "serial", "pages", "chunks"])
def test_an_error_inside_a_step_does_not_reach_later_calls(kw):
    """A forward that raises (out of memory) ends its call and nothing else: the engine lost the KV rows of that call, and
    kept prompts in the prefix cache whose rows no forward had written, so later calls ran out of memory or continued
    from garbage."""
    prompts = random_prompts(5, 8, 20, seed=1)
    ref = strong_engine("ouro", disable_radix_cache=True)
    longer = [p + o[:6] for p, o in zip(prompts, tokens(ref.generate(input_ids=prompts, sampling_params=greedy(12))))]
    want = tokens(ref.generate(input_ids=longer, sampling_params=greedy(8)))
    engine = strong_engine("ouro", max_running_requests=4, max_total_tokens=256, **kw)
    forward = engine.runner.forward
    for k in range(1, 15):  # (the call's k-th forward: prefills, chunks, decode steps)
        left = [k]

        def failing(*args, **kwargs):
            left[0] -= 1
            if left[0] == 0:
                raise RuntimeError("out of memory")
            return forward(*args, **kwargs)

        engine.runner.forward = failing
        try:
            with pytest.raises(RuntimeError, match="out of memory"):
                engine.generate(input_ids=prompts, sampling_params=greedy(12))
        finally:
            engine.runner.forward = forward
        assert tokens(engine.generate(input_ids=longer, sampling_params=greedy(8))) == want, k


@pytest.mark.parametrize("stop_at", [0, 1, 4])
def test_a_prompt_goes_on_from_a_request_that_stopped_early(stop_at):
    """A stop token ends a request while later steps hold rows for it: a chat's next turn, which goes on from its prompt and
    output in the prefix cache, gets its own tokens."""
    prompts = random_prompts(6, 8, 20, seed=2)
    ref = strong_engine("ouro", disable_radix_cache=True)
    outs = tokens(ref.generate(input_ids=prompts, sampling_params=greedy(12)))
    longer = [p + o[: o.index(o[stop_at]) + 1] + [5, 7, 9] for p, o in zip(prompts, outs)]
    want = tokens(ref.generate(input_ids=longer, sampling_params=greedy(8)))
    engine = strong_engine("ouro", max_running_requests=4)
    got = engine.generate(input_ids=prompts, sampling_params=[greedy(12, stop_token_ids=[o[stop_at]]) for o in outs])
    assert all(o["meta_info"]["finish_reason"] == "stop" for o in got)
    got = engine.generate(input_ids=longer, sampling_params=greedy(8))
    assert all(o["meta_info"]["cached_tokens"] for o in got) and tokens(got) == want


def test_eager_forwards_of_an_engine_with_graphs_time_no_gemm(monkeypatch, tmp_path):
    """Every GEMM of every eager forward of such an engine (prefills, prompts behind a cached prefix, prompts whose depth is
    chosen on the way, decode steps past the graphs) runs where new shapes are not timed: timed while requests wait and
    beside a full KV pool, they stalled the server and ran out of memory (Dory behind cached prefixes, TML with 512
    requests of mixed depths)."""
    from simpleloop.kernels import gemm
    from simpleloop.model_executor.model_runner import ModelRunner
    from test_depth_auto import auto_engine

    engine, auto = strong_engine("dory", max_running_requests=8), auto_engine("dory", tmp_path)
    # (this machine has no graphs: the engines take themselves for ones that have)
    monkeypatch.setattr(ModelRunner, "_times_at_start_up_only", lambda self, graphs: True)
    monkeypatch.setattr(gemm, "_BASE_ONLY", False)  # (set for good by a multi-device engine of an earlier test)
    linear, timed = torch.nn.functional.linear, []

    def recorded(*args, **kw):
        timed.append(gemm._THREAD.pinning == 0)
        return linear(*args, **kw)

    monkeypatch.setattr(torch.nn.functional, "linear", recorded)
    prompts = random_prompts(5, 8, 20, seed=3)
    depths = [1 + i % engine.runner.max_loops for i in range(5)]
    engine.generate(input_ids=prompts, sampling_params=[greedy(6, num_loops=d) for d in depths])
    engine.generate(input_ids=[p + [7, 8] for p in prompts], sampling_params=[greedy(3, num_loops=d) for d in depths])
    fixed = len(timed)
    auto.generate(input_ids=prompts, sampling_params=greedy(3, num_loops="auto"))
    assert fixed > 100 and len(timed) > fixed + 50 and not any(timed)


@cuda
def test_cuda_deeper_requests_of_an_engine_of_default_depth_one(tiny_varloop):
    """``num_loops=1`` with ``max_loops`` above it: the requests that ask for more loops get the tokens they get from an
    engine whose default is deeper (every other forward of theirs read a buffer that nothing had written)."""
    from test_inkling import _engine

    prompts, kw = random_prompts(12, 6, 40, seed=4), dict(**BF16, max_loops=3, max_context_len=512, disable_radix_cache=True)
    params = [greedy(10, num_loops=1 + i % 3) for i in range(12)]
    want = tokens(_engine(tiny_varloop, num_loops=3, **kw).generate(input_ids=prompts, sampling_params=params))
    got = tokens(_engine(tiny_varloop, num_loops=1, **kw).generate(input_ids=prompts, sampling_params=params))
    assert agreement(got, want) >= 0.9, (got, want)


@cuda
def test_cuda_a_moe_call_interrupted_between_its_launches(tiny_routed):
    """A Ctrl-C between the launches of a MoE layer: the kernels count in scratch that each call leaves zeroed for the next,
    and a count left half-way sent the next call's expert GEMMs to addresses of nothing."""
    from test_inkling import _engine

    engine = _engine(tiny_routed, **BF16, expert_precision="checkpoint", disable_radix_cache=True, disable_cuda_graph=True)
    prompts, params = random_prompts(4, 6, 40, seed=5), greedy(6)
    want = tokens(engine.generate(input_ids=prompts, sampling_params=params))
    places = set()
    for k in range(24):
        with interrupts(300 + 211 * k) as hit:
            try:
                engine.generate(input_ids=prompts, sampling_params=params)
            except KeyboardInterrupt:
                pass
        places.update(hit)
        assert tokens(engine.generate(input_ids=prompts, sampling_params=params)) == want, hit
    assert any(p.startswith("kernels/") for p in places), places


@cuda
def test_cuda_a_request_that_stops_at_the_token_of_its_prefill_on_the_side_stream():
    """Such a request is in the decode steps behind its prefill by the time its first token is read, which take rows for it
    (two of them, where the decode step in flight ends before the prefill: made so here): the prefix cache kept those with
    its tokens, one row too many, and the next prompt that went on from it failed."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    cfg = CONFIGS["nanbeige"](hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2)
    kw = dict(**BF16, attention_backend="flashinfer")
    prompts, plain = random_prompts(24, 20, 90, seed=6), strong_engine("nanbeige", cfg, **kw, disable_radix_cache=True)
    first = [o[0] for o in tokens(plain.generate(input_ids=prompts, sampling_params=greedy(1)))]
    engine = strong_engine("nanbeige", cfg, **kw, prefill_side_stream=True, max_running_requests=6)
    sch, r = engine.scheduler, engine.runner
    poll = sch._poll_side  # (the prefill of a request that joined a step has not ended when the scheduler looks)
    sch._poll_side = lambda: ([], 0) if sch._side_prefills and sch._side_prefills[0].joined else poll()
    sch._decode_first = lambda step: True

    def request(i, sp):
        return Req(rid=str(i), origin_input_ids=list(prompts[i]), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict(sp))

    reqs = [request(i, greedy(120)) for i in range(2)]
    reqs += [request(i, greedy(20, stop_token_ids=[first[i]])) for i in range(2, 24)]
    for q in reqs:  # (one arrival per step, beside two that decode)
        sch.add_request(q)
        sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    stopped = [i for i, q in enumerate(reqs) if len(q.output_ids) == 1]
    assert sch.num_side_joins > 0 and len(stopped) >= 10
    assert all(len(node.key) == len(node.value) for node in sch.tree_cache._iter_nodes())  # (a row per token)
    longer = [prompts[i] + [first[i], 5, 7, 9] for i in stopped]
    outs = engine.generate(input_ids=longer, sampling_params=greedy(8))
    assert all(o["meta_info"]["cached_tokens"] >= len(p) - 5 for o, p in zip(outs, longer))
    assert agreement(tokens(outs), tokens(plain.generate(input_ids=longer, sampling_params=greedy(8)))) >= 0.85
    cached = sch.tree_cache.total_size()
    assert r.token_allocator.available_size() + cached == r.max_total_tokens


def _late_side_stream(engine, between=False):
    """The engine's side stream runs far behind the main one: each of its prefills waits (about 50 ms), ``between``: with its
    inputs written and its graph not started. Returns how often."""
    sch, backend = engine.scheduler, engine.runner.graph_runner.backend
    name, of, waits = ("init_forward_metadata_replay_prefill_graph", backend, []) if between else ("_launch_prefill", sch, [])
    call = getattr(of, name)

    def late(*args, **kw):
        out = call(*args, **kw) if between else None
        if torch.cuda.current_stream() == sch._side:
            torch.cuda._sleep(100_000_000)
            waits.append(1)
        return out if between else call(*args, **kw)

    setattr(of, name, late)
    return waits


def _beside_a_decoding_request(engine, prompts, new, last=None):
    """``prompts`` arrive together while one request decodes, ``last`` once one of them decodes too and another still runs on the
    side stream: their tokens."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r = engine.scheduler, engine.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                sampling_params=SamplingParams.from_dict(greedy(n)))
            for i, (p, n) in enumerate([(random_prompts(1, 30, 30, seed=21)[0], 200), *((p, new) for p in prompts + [last or []])])]
    sch.add_request(reqs[0])
    for _ in range(4):
        sch.step()
    for q in reqs[1:-1]:
        sch.add_request(q)
    while sch.has_work():
        if last and len(sch.running) > 1 and sch._side_prefills:
            sch.add_request(reqs[-1])
            last = None
        sch.step()
    sch.flush()
    return [q.output_ids for q in reqs[1:]]


SIDE_CFG = dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2)


@cuda
def test_cuda_a_prompt_that_joins_the_batch_from_the_side_stream_is_cached_with_its_own_rows():
    """The request's table row was read, for the prefix cache, on the main stream before the side stream had written it: the
    next prompt that went on from the request continued from KV rows of other requests, or of none."""
    cfg, kw = CONFIGS["nanbeige"](**SIDE_CFG), dict(**BF16, max_running_requests=8, max_total_tokens=8192)
    prompts, plain = random_prompts(5, 150, 200, seed=22), strong_engine("nanbeige", cfg, **kw, disable_radix_cache=True)
    engine = strong_engine("nanbeige", cfg, **kw, prefill_side_stream=True, prefill_side_gate=None)
    runner = engine.runner
    assert all(pool.track_releases for pool in (runner.req_to_token_pool, *runner.allocators))  # (the pages' test sets it itself)
    waits = _late_side_stream(engine)
    outs = _beside_a_decoding_request(engine, prompts, 12)[:-1]
    assert len(waits) >= 5 and engine.scheduler.num_side_joins >= 1
    longer = [p + o + [5, 7, 9] for p, o in zip(prompts, outs)]
    got = engine.generate(input_ids=longer, sampling_params=greedy(12))
    assert all(o["meta_info"]["cached_tokens"] >= 128 for o in got)
    assert agreement(tokens(got), tokens(plain.generate(input_ids=longer, sampling_params=greedy(12)))) >= 0.85


@cuda
@pytest.mark.parametrize("why", ["chunk", "many_decode"])
def test_cuda_a_prefill_graph_on_the_main_stream_beside_one_on_the_side_stream(why):
    """A long prompt's chunk, and any prompt once more than ``prefill_side_max_running`` requests decode, take a slot on the main
    stream. Their graph is the one that a prompt before them may still run on the side stream: they wrote their tokens over that
    prompt's, and both went on from garbage."""
    cfg, kw = CONFIGS["nanbeige"](**SIDE_CFG), dict(**BF16, max_running_requests=8, max_total_tokens=8192, disable_radix_cache=True)
    prompts, plain = [random_prompts(1, n, n, seed=n)[0] for n in (100, 110, 300)], strong_engine("nanbeige", cfg, **kw)
    if why == "chunk":
        kw.update(chunked_prefill_size=128)
    else:
        kw.update(prefill_side_max_running=1, prefill_side_gate=None)
    engine = strong_engine("nanbeige", cfg, **kw, prefill_side_stream=True)
    sch, gr = engine.scheduler, engine.runner.graph_runner
    waits, replay, beside = _late_side_stream(engine, between=True), gr.replay_prefill, []

    def replayed(fb):
        if torch.cuda.current_stream() != sch._side:
            beside.append(any(not p.done.query() for p in sch._side_prefills))
        return replay(fb)

    gr.replay_prefill = replayed
    got = _beside_a_decoding_request(engine, prompts, 12) if why == "chunk" else _beside_a_decoding_request(engine, prompts[:2], 12, prompts[2])
    assert waits and any(beside), (waits, beside)
    want = tokens(plain.generate(input_ids=prompts, sampling_params=greedy(12)))
    assert agreement([o for o in got if o], want) >= 0.85, (got, want)


def _launch_the_release_kernels(device, side):
    """Run once, on the current stream and on ``side``, the kernels the release tests below launch while the work ahead
    of a release still runs (a slot allocator's copies, slices and ``torch.cat`` of int64 slots, an ``arange``, a fill):
    the first launch of a kernel a process has not loaded yet waits for every stream's queued work (CUDA loads modules
    lazily), so the stream under test would act only after the ``torch.cuda._sleep`` that stands for that work."""
    from simpleloop.mem_cache.memory_pool import TokenToKVPoolAllocator

    for stream in (torch.cuda.current_stream(device), side):
        with torch.cuda.stream(stream):
            a = TokenToKVPoolAllocator(64, device)
            a.track_releases = True
            held = a.alloc(60)
            a.free(held[:20])
            held[:20] = 0
            a.alloc(24).clone()  # (the free list short: from behind the release)
            torch.cuda.synchronize()
            a.alloc(10)  # (the free list rebuilt on the allocator's stream)
            torch.full((20,), -1, dtype=torch.int64, device=device).tolist()
            sorted(torch.cat([a.all_free(), torch.arange(10, 30, device=device)]).tolist())
    torch.cuda.synchronize()


@cuda
def test_cuda_slots_taken_from_behind_another_streams_work_keep_their_storage_until_read():
    """A stream that takes slots still behind another stream's work (its free list ran short) waits for that work and copies
    them out. The slots' storage, which the other stream made and gives up there, must not go to that stream's next tensor
    before the copy has run (``record_stream``): TML's side-stream prompts took its small conv-state family's slots that way,
    and a few loads in, a forward read slots that were never free (an illegal memory access)."""
    from simpleloop.mem_cache.memory_pool import TokenToKVPoolAllocator

    device = torch.device("cuda", torch.cuda.current_device())
    a, side = TokenToKVPoolAllocator(64, device), torch.cuda.Stream(device)
    _launch_the_release_kernels(device, side)
    a.track_releases = True  # (as the scheduler sets it with side-stream prefill)
    a.alloc(60)  # (4 slots left: 61-64)
    torch.cuda.synchronize()
    torch.cuda._sleep(400_000_000)  # the main stream's work ahead of the release
    a.free(torch.arange(10, 30, device=device))
    storage = a.behind[-1][2].untyped_storage().data_ptr()
    with torch.cuda.stream(side):
        got = a.alloc(24).clone()  # the 4 free slots and the 20 behind the main stream's work
    fresh = [torch.full((20,), -1, dtype=torch.int64, device=device) for _ in range(8)]  # the main stream's next tensors
    assert not any(t.untyped_storage().data_ptr() == storage for t in fresh)
    torch.cuda.synchronize()
    assert sorted(got.tolist()) == list(range(10, 30)) + list(range(61, 65))


@cuda
def test_cuda_pages_freed_behind_a_running_step_are_not_handed_to_another_stream_before_it_ends():
    """The launch of a decode step frees the windowed pages it no longer reads, which the step before still reads: a prompt on the
    side stream wrote its KV there. Such pages go last, and to another stream behind that step."""
    from simpleloop.mem_cache.memory_pool import PagedTokenToKVPoolAllocator

    device, page = torch.device("cuda", torch.cuda.current_device()), 64
    pool, side = PagedTokenToKVPoolAllocator(8 * page, page, device), torch.cuda.Stream(device)
    pool.track_releases = True  # (as the scheduler sets it with side-stream prefill)
    pages = pool.alloc_pages(6)
    torch.cuda._sleep(400_000_000)  # the step that reads them
    pool.free_pages(pages[:4])
    step = torch.cuda.current_stream().record_event()
    assert pool.available_size() == 6 * page
    with torch.cuda.stream(side):
        settled = pool.alloc_pages(2)
        side.record_event().synchronize()
        assert not step.query() and not set(settled) & set(pages), "waited for the step, or did not go first"
        fresh = pool.alloc_pages(3)
        side.record_event().synchronize()
        assert step.query() and set(fresh) <= set(pages[:4]) and pool.available_size() == page
    assert pool.alloc_pages(2) is None and set(pool.alloc_pages(1) + fresh) == set(pages[:4])
    pool.free_pages(pages)
    assert pool.available_size() == 6 * page


@cuda
def test_cuda_slots_and_rows_given_back_behind_a_running_step_go_to_another_stream_after_it_only():
    """As pages: the launch of a decode step gives back the windowed slots it no longer reads (one slot is a page there:
    Inkling's conv states), which the step before still reads, and a request's release its table row, which that step
    may still read. A prompt on the side stream must not write them before the step ends, and takes those given back
    earlier at once. (With one event for the last release a side-stream prompt waited for every release: TML waited for
    the decode step in flight in 9 of 10 launches, 5-6 ms of a 15-20 ms first token.) The slots are kept as they were
    when given back, though their source is written later (a table row)."""
    from simpleloop.mem_cache.memory_pool import ReqToTokenPool, TokenToKVPoolAllocator

    device = torch.device("cuda", torch.cuda.current_device())
    a, pool, side = TokenToKVPoolAllocator(64, device), ReqToTokenPool(4, 16, device), torch.cuda.Stream(device)
    _launch_the_release_kernels(device, side)
    a.track_releases = pool.track_releases = True  # (as the scheduler sets it with side-stream prefill)
    old, held = a.alloc(16), a.alloc(40)  # (8 slots left: 57-64)
    rows = [pool.alloc() for _ in range(4)]
    a.free(old)
    pool.free(rows[0])  # given back long ago
    given = held[:20].tolist()
    torch.cuda.synchronize()
    torch.cuda._sleep(400_000_000)  # the step that reads what is given back next
    a.free(held[:20])
    held[:20] = 0  # (its source written again, on the same stream)
    pool.free(rows[1])
    step = torch.cuda.current_stream().record_event()
    assert a.available_size() == 44 and pool.available_size() == 2
    with torch.cuda.stream(side):
        early, row = a.alloc(24), pool.alloc()
        side.record_event().synchronize()
        assert not step.query(), "waited for the step"
        assert sorted(early.tolist()) == list(range(1, 17)) + list(range(57, 65)) and row == rows[0]
        late, late_row = a.alloc(10), pool.alloc()
        side.record_event().synchronize()
        assert step.query() and set(late.tolist()) <= set(given) and late_row == rows[1]
    assert a.available_size() == 10 and pool.available_size() == 0
    assert sorted(a.all_free().tolist() + late.tolist()) == sorted(given)


@cuda
def test_cuda_a_side_stream_prompt_does_not_wait_for_pages_evicted_behind_the_running_step():
    """Once cached prefixes fill the pool of a windowed family, a prompt's pages are evicted for it: at the prompt before, so that
    the step that may still read them has ended by the time it comes."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    from test_layer_split import KERNEL_SHAPES, _cfg

    engine = strong_engine("dory", _cfg("dory", **KERNEL_SHAPES["dory"]), **BF16, attention_backend="flashinfer", page_size=16,
                           prefill_side_stream=True, max_running_requests=4, max_total_tokens=2048)
    sch, r = engine.scheduler, engine.runner
    pool, took, evicted = r.allocators[1], [], []
    alloc, evict = pool.alloc_pages, sch.tree_cache.evict_window
    sch.tree_cache.evict_window = lambda g, n: (evicted.append(n), evict(g, n))

    def recorded(n):
        if n and torch.cuda.current_stream() == sch._side:
            took.append(n > len(pool.free_list) + sum(len(p) for _, event, p in pool.behind if event.query()))
        return alloc(n)

    alloc(len(pool.free_list) - 16)  # (a small pool: four pages a prompt)
    pool.alloc_pages = recorded
    prompts = random_prompts(41, 60, 60, seed=31)
    reqs = [Req(rid=str(i), origin_input_ids=p, num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                sampling_params=SamplingParams.from_dict(greedy(4 if i else 430))) for i, p in enumerate(prompts)]
    sch.add_request(reqs[0])
    for q in reqs[1:]:
        for _ in range(8):
            sch.step()
        torch.cuda._sleep(20_000_000)  # (the step that runs when the prompt comes takes some 10 ms)
        sch.add_request(q)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert len(took) == 40 and len(evicted) >= 10, (len(took), evicted, pool.size)
    assert sum(took[-15:]) <= 2, took


def test_a_window_shorter_than_a_page_keeps_its_lock_until_the_page_is_whole():
    """IQuest-Coder-V1-40B-Loop-Instruct (a window of 64) with ``page_size=128``; here 4 and 16. A long prompt's last chunk that starts
    a window past the cached pages and ends inside a page reads only its own windowed rows, so the cached ones were unlocked at its
    launch; its commit then locks them again (the whole pages end where they did). An eviction in between, for the next prompt,
    freed them: "windowed rows missing in a usable prefix" ended the scheduler loop."""
    engine = strong_engine("iquest", page_size=16, chunked_prefill_size=48, max_running_requests=4, max_total_tokens=2048)
    sch = engine.scheduler
    assert engine.runner.families[1].window < engine.runner.allocators[1].page_size
    launch = sch._launch_prefill

    def launched(reqs, chunks):
        out = launch(reqs, chunks)
        sch.tree_cache.evict_window(1, 10**9)  # (what ``_ensure`` does for a prompt admitted while this one runs)
        return out

    sch._launch_prefill = launched
    outs = engine.generate(input_ids=[list(range(1, 23)), list(range(30, 60))], sampling_params=dict(max_new_tokens=4, temperature=0.0))
    assert all(len(o["output_ids"]) == 4 or o["meta_info"]["finish_reason"] == "stop" for o in outs)


def test_pages_evicted_ahead_for_the_side_stream_are_a_small_part_of_the_cache():
    """What a prompt on the side stream took is evicted for the next one, a thirty-second of the pool at most. (As much as any admitted
    prompt took, a long document in chunks too, cost small pools 20-40% more prompt tokens.)"""
    engine = strong_engine("dory", page_size=16, max_running_requests=4, max_total_tokens=16384)
    sch, pool = engine.scheduler, engine.runner.allocators[1]
    engine.generate(input_ids=random_prompts(60, 60, 60, seed=5), sampling_params=greedy(4))
    pool.alloc_pages(len(pool.free_list) - 1)  # (cached prefixes hold the rest)
    share, cached = pool.size // 32, sch.tree_cache.window_size(1)
    assert share >= 32 and cached > 4 * share
    for took, ready in ((16, 16), (10**6, share)):  # (one page of headroom for the next request, as at its admission)
        sch._evict_ahead([took, took])
        assert ready + 16 <= pool.available_size() < ready + 32
    assert sch.tree_cache.window_size(1) >= cached - share - 32


def test_rows_evicted_ahead_for_the_side_stream_in_a_family_of_single_rows():
    """``_evict_ahead`` frees cached windowed rows for the next side-stream prompt in families of single rows too (TML's
    small convolution-state family, page size 1): there, without it, 8 of 10 side-stream prompts took rows still behind
    the step in flight. A thirty-second of the pool at most, beside a row per running request."""
    engine = strong_engine("dory", page_size=1, max_running_requests=4, max_total_tokens=16384)
    sch, pool = engine.scheduler, engine.runner.allocators[1]
    assert pool.page_size == 1
    engine.generate(input_ids=random_prompts(60, 60, 60, seed=5), sampling_params=greedy(4))
    held = pool.alloc(pool.available_size() - 1)  # (cached prefixes hold the rest)
    share, cached = pool.size // 32, sch.tree_cache.window_size(1)
    assert held is not None and share >= 32 and cached > 4 * share
    for took, ready in ((16, 16), (10**6, share)):  # (a row of headroom for the next request, as at its admission)
        sch._evict_ahead([took, took])
        assert ready + 1 <= pool.available_size() < ready + 1 + 64  # (whole cached nodes' rows: 34 more here)
    assert sch.tree_cache.window_size(1) >= cached - share - 64
    pool.free(held)


@cuda
def test_cuda_engines_of_one_gpu_keep_their_own_rule_for_plans_with_a_workspace():
    """A cuBLASLt plan's workspace is the device's: not for an engine that runs two streams at once. The engine built last decided
    for both; now the one that has the device does."""
    from simpleloop.kernels import cublaslt

    kw = dict(**BF16, max_running_requests=4, max_total_tokens=2048)
    cfg = CONFIGS["nanbeige"](**SIDE_CFG)
    two, one = (strong_engine("nanbeige", cfg, **kw, prefill_side_stream=side) for side in (True, False))
    device = two.runner.device.index
    assert device not in cublaslt._OVERLAP
    for engine in (two, one, two):
        engine.generate(input_ids=[5, 6, 7], sampling_params=greedy(2))
        assert (device in cublaslt._OVERLAP) == (engine is two)


def _split_beside_a_first_capture(engine):
    """A prompt of 600 tokens at the default depth that arrives while one request decodes at depth 1, its slot in two halves, and
    the decode step between them the first of its size at that depth: its graph is captured there. The prompt's tokens then,
    and with every graph there already."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r = engine.scheduler, engine.runner
    runner, prompt = r.graph_runner, random_prompts(1, 600, 600, seed=12)[0]
    small, there, between = random_prompts(2, 9, 9, seed=13), set(runner.graphs), []
    capture = runner._capture_one

    def recorded(*args, **kw):
        between.append(sch._inflight_prefill is not None)
        return capture(*args, **kw)

    def outputs(behind):
        reqs = [Req(rid=str(i), origin_input_ids=list(p), num_loops=d, kv_policy=r.runtime.kv_policy,
                    sampling_params=SamplingParams.from_dict(greedy(n)))
                for i, (p, d, n) in enumerate([(small[0], 1, 24), (small[1], 1, 6), (prompt, r.default_loops, 16)])]
        sch.add_request(reqs[0]), sch.add_request(reqs[1])
        while len(sch.running) < 2:
            sch.step()
        for _ in range(behind):
            sch.step()
        sch.add_request(reqs[2])
        while sch.has_work():
            sch.step()
        sch.flush()
        return reqs[2].output_ids

    runner._capture_one = recorded
    outs = []
    for behind in range(9):  # (the second request ends after its sixth token: one of them meets the capture)
        for key in set(runner.graphs) - there:
            del runner.graphs[key]
        first = outputs(behind)
        outs.append((first, outputs(behind)))
    return outs, between, sch.num_split_prefills


@cuda
def test_cuda_a_graph_captured_between_the_halves_of_a_split_prompt(tiny_varloop):
    """The capture resets the prefill graphs' inputs: the second half wrote the prompt's later loops to the dummy KV row, and the
    prompt continued from rows that no forward had written, which went to the prefix cache too."""
    from test_inkling import _engine

    engine = _engine(tiny_varloop, **BF16, max_loops=3, max_context_len=1024, chunked_prefill_size=1024, max_running_requests=4,
                     prefill_split_loops=True, prefill_side_stream=False, disable_radix_cache=True)
    outs, between, splits = _split_beside_a_first_capture(engine)
    assert splits >= 4 and any(between), (splits, between)
    assert all(first == again for first, again in outs), outs


@cuda
def test_cuda_split_prefill_graphs_of_a_model_with_state_slots(tiny_varloop):
    """``prefill_split_loops=True`` on Inkling where the side stream is on by the GPU's rule (B200): the model never uses that
    stream, so the option gives what it says (it was refused, or gave no split graph)."""
    from test_inkling import _engine

    engine = _engine(tiny_varloop, **BF16, max_loops=3, max_context_len=1024, chunked_prefill_size=1024, prefill_split_loops=True)
    assert engine.settings["prefill_split_loops"].value and engine.runner.graph_runner.split_graphs
    prompts, plain = random_prompts(1, 600, 600, seed=8), _engine(tiny_varloop, **BF16, max_loops=3, max_context_len=1024,
                                                                  chunked_prefill_size=1024)
    got, want = (tokens(e.generate(input_ids=prompts, sampling_params=greedy(8))) for e in (engine, plain))
    assert got == want


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_an_engine_stays_on_the_gpu_that_was_current_when_it_was_built():
    """``device="cuda"`` names no index: the engine is on the GPU its caller had current then, also when another thread, whose
    current GPU is the first, serves it, and when a recovery clears the kernels' scratch."""
    from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest

    cfg = CONFIGS["ouro"](hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2)
    prompt, before = random_prompts(1, 12, 12, seed=9)[0], torch.cuda.current_device()
    torch.cuda.set_device(1)
    try:
        engine = strong_engine("ouro", cfg, **BF16)
        want = engine.generate(input_ids=prompt, sampling_params=greedy(8))["output_ids"]
    finally:
        torch.cuda.set_device(before)
    assert str(engine.runner.device) == "cuda:1" and {str(p.device) for p in engine.runner.model.parameters()} == {"cuda:1"}
    got, ended = [], threading.Event()

    def sink(batch):
        for _, ids, _, finish in batch:
            got.extend(ids)
            if finish is not None:
                ended.set()

    loop = EngineLoop(engine, sink).start()
    loop.submit([GenerateRequest("r", prompt, greedy(8))])
    assert ended.wait(60) and got == want
    loop.shutdown()
    with interrupts(1500), contextlib.suppress(KeyboardInterrupt):
        engine.generate(input_ids=prompt, sampling_params=greedy(8))
    assert engine.generate(input_ids=prompt, sampling_params=greedy(8))["output_ids"] == want


@pytest.mark.parametrize("bad", [{"min_p": 1.5}, {"min_p": -0.1}, {"top_p": -0.5}, {"top_p": 0.0}, {"top_p": 1.5},
                                 {"temperature": -1.0}, {"stop_token_ids": 5}, {"stop_token_ids": ["a"]}], ids=str)
def test_a_sampling_value_out_of_range_is_refused(bad):
    """As over HTTP: ``generate`` took them, and with no token left to sample from the step of every request in the batch
    failed, on a GPU with a device-side assert that ends the process's CUDA."""
    engine = strong_engine("ouro")
    with pytest.raises(ValueError, match=next(iter(bad))):
        engine.generate(input_ids=[5, 6, 7], sampling_params={"max_new_tokens": 3, "temperature": 0.8, **bad})
    for ids in ([1], {1}, frozenset([1]), range(1, 3), {1: "end"}.keys()):
        assert len(engine.generate(input_ids=[5, 6, 7], sampling_params={"max_new_tokens": 3, "temperature": 0.8, "top_p": 1.0,
                                                                         "min_p": 1.0, "stop_token_ids": ids})["output_ids"]) <= 3


def as_others_leave(engine, params, seed):
    """Random prompts that arrive while others decode, one request joining the batch as another leaves it: the finished requests."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r, rng = engine.scheduler, engine.runner, random.Random(seed)
    reqs = [Req(rid=str(i), origin_input_ids=ids, num_loops=p.get("num_loops", r.default_loops), kv_policy=r.runtime.kv_policy,
                sampling_params=SamplingParams.from_dict(p)) for i, (ids, p) in enumerate(zip(random_prompts(len(params), 5, 9, seed=seed), params))]
    late = list(reqs)
    while late or sch.has_work():
        if late and rng.random() < 0.6:
            sch.add_request(late.pop(0))
        sch.step()
    sch.flush()
    return reqs


def sampled_and_greedy(n, depths=(None,)):
    """Requests sampled at a high temperature and, every other one, greedy at the same (``top_k`` 1)."""
    return [dict(max_new_tokens=2 + 5 * i % 7, temperature=8.0, ignore_eos=True, top_k=1 if i % 2 else -1,
                 **({"num_loops": depths[i % len(depths)]} if depths[0] else {})) for i in range(n)]


def test_a_request_that_takes_anothers_place_is_sampled_with_its_own_parameters():
    """A decode step takes the sampling parameters of the step before while its batch is the same requests, not while it has as many."""
    engine, params = strong_engine("ouro", max_running_requests=3), sampled_and_greedy(40)
    outs = [q.output_ids for q in as_others_leave(engine, params, seed=1)]
    want = tokens(engine.generate(input_ids=random_prompts(40, 5, 9, seed=1), sampling_params=[dict(p, temperature=0.0) for p in params]))
    assert outs[1::2] == want[1::2]
    assert sum(x != y for x, y in zip(outs[::2], want[::2])) >= 15


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_a_layer_split_of_dory_takes_requests_of_different_depths():
    """Requests of 1 and 2 loops in one batch on a layer split: what a loop carries on unchanged (Dory's ``x``) comes back on the
    last layer's GPU, and the stopped requests' rows of it were still on the first: every such batch failed."""
    from test_layer_split import KERNEL_SHAPES, _cfg

    cfg, prompts = _cfg("dory", **KERNEL_SHAPES["dory"]), random_prompts(6, 20, 60, seed=11)
    params = [greedy(8, num_loops=1 + i % 2) for i in range(6)]
    one, two = (strong_engine("dory", cfg, dtype="bfloat16", **kw)
                for kw in (dict(device="cuda:0"), dict(device_map="cuda:0,cuda:1")))
    want, got = (tokens(e.generate(input_ids=prompts, sampling_params=params)) for e in (one, two))
    assert agreement(got, want) >= 0.85, (got, want)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_the_vision_tower_of_an_engine_on_a_second_gpu_has_its_graphs(tmp_path):
    """PyTorch captures without a stream on one of the process's, on the GPU of its first use: the encoder graphs of an engine on
    another GPU failed (a warning, and the encoder eager from then on)."""
    import json

    from safetensors.torch import save_file
    from transformers.models.inkling2_loop import Inkling2LoopConfig, Inkling2LoopTextConfig

    from simpleloop import Engine
    from test_inkling import TINY, random_checkpoint
    from test_inkling_vision import IMG, TINY_VISION, random_vision

    vision, text = dict(TINY_VISION, hidden_size=128), Inkling2LoopTextConfig(**TINY)
    config = Inkling2LoopConfig(text_config=text.to_dict(), vision_config=vision, image_token_id=IMG).to_dict()
    config["architectures"] = ["Inkling2LoopForConditionalGeneration"]
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = {**random_checkpoint(text), **random_vision(vision)}
    save_file({k: v.contiguous() for k, v in weights.items()}, str(tmp_path / "model.safetensors"))
    on = []
    for i in range(2):
        engine = Engine(model_path=str(tmp_path), device=f"cuda:{i}", dtype="bfloat16", skip_tokenizer_init=True,
                        max_running_requests=4, max_total_tokens=2048, max_context_len=256)
        on += [m.graphs_on() for m in engine.runner.model.modules() if type(m).__name__ == "InklingVisionTower"]
    assert on == [True, True]


SECOND_GPU_FIRST = """
import json, random, sys
sys.path[:0] = {path!r}
from conftest import strong_engine
from test_layer_split import KERNEL_SHAPES, _cfg

kw = dict(dtype="bfloat16", max_total_tokens=6000, max_context_len=512, max_running_requests=4, cuda_graph_max_bs=4, disable_radix_cache=True)
rng = random.Random(7)
prompts = [[rng.randrange(80) for _ in range(n)] for n in (5, 40, 60, 300)]


def engine(arch, **more):
    return strong_engine(arch, _cfg(arch, **KERNEL_SHAPES[arch]), **kw, **more)


def tokens(e):
    return [e.generate(input_ids=[p], sampling_params=dict(max_new_tokens=8, temperature=0.0, ignore_eos=True))[0]["output_ids"] for p in prompts]


built = [engine(*a[:1], **a[1]) for a in {engines!r}]
print(json.dumps([tokens(built[{which}]), tokens(built[{which}])]))
"""


@pytest.mark.skipif(torch.cuda.device_count() < 2 or torch.cuda.get_device_capability()[0] != 10, reason="two GPUs, the TRT-LLM-gen kernels")
@pytest.mark.parametrize("engines,which", [
    ([("nanbeige", dict(device="cuda:1")), ("nanbeige", dict(device="cuda:0"))], 1),
    ([("nanbeige", dict(device="cuda:1")), ("nanbeige", dict(tp_size=2, tp_devices="cuda:0,cuda:1"))], 1),
    ([("ouro", dict(device="cuda:0", disable_cuda_graph=True)), ("nanbeige", dict(device="cuda:1"))], 0)],
    ids=["second_gpu_first", "tensor_parallel_after", "one_that_serves"])
def test_cuda_an_engine_on_the_second_gpu_leaves_those_on_the_first_right(engines, which):
    """A start-up check ran FlashInfer's attention kernels on cuda:1 before that GPU had its own copy of the library: the engines
    on cuda:0 launched kernels loaded for the other GPU, without an error, and gave other tokens at every call."""
    def child(engines, which):
        code = SECOND_GPU_FIRST.format(path=sys.path, engines=engines, which=which)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
        lines = [x for x in out.stdout.splitlines() if x.startswith("[[")]
        assert lines, out.stderr[-800:]
        import json

        return json.loads(lines[-1])

    alone = child(engines[which : which + 1], 0)
    assert alone[0] == alone[1] and child(engines, which) == alone


REBUILD = """
import inspect, sys
from simpleloop import Engine
from simpleloop.kernels import trtllm_moe

def make():
    return Engine(model_path=sys.argv[1], device="cuda:0", skip_tokenizer_init=True, max_loops=5, max_running_requests=4,
                  max_total_tokens=8192)

lines, first = inspect.getsourcelines(trtllm_moe.route)
stop = next(first + i for i, line in enumerate(lines) if "_bmm_offsets_kernel[" in line)

def trace(frame, event, arg):
    if frame.f_code is trtllm_moe.route.__code__ and event == "line" and frame.f_lineno == stop:
        raise KeyboardInterrupt
    return trace

sys.settrace(trace)
try:
    make()
except KeyboardInterrupt:
    print("interrupted")
sys.settrace(None)
make().generate(input_ids=[[5, 6, 7]] * 4, sampling_params={"max_new_tokens": 8})
print("served")
"""


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
                    reason="the TRT-LLM-gen MoE: sm_100")
def test_cuda_an_engine_built_after_an_interrupted_start(tiny_routed):
    """One Ctrl-C between the MoE routing's two launches while an engine is built, then the engine built again in the same
    process: an illegal memory access, the process lost."""
    out = subprocess.run([sys.executable, "-c", REBUILD, str(tiny_routed)], capture_output=True, text=True, timeout=600,
                         env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert "interrupted" in out.stdout and "served" in out.stdout, out.stderr[-600:]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_cuda_an_engine_serves_while_others_are_built_on_another_gpu(tiny_routed):
    """Two GPUs, a thread each: the graph captures of one engine's start-up made the CUDA calls of the other's thread fail, and
    both died; so did two engines built at once (PyTorch's default dtype is the process's)."""
    from test_inkling import _engine

    kw = dict(dtype="bfloat16", expert_precision="checkpoint", max_loops=3, disable_radix_cache=True)
    prompts, stop, outs, errors = random_prompts(4, 6, 40, seed=10), threading.Event(), [], []
    engine = _engine(tiny_routed, device="cuda:0", **kw)
    want = tokens(engine.generate(input_ids=prompts, sampling_params=greedy(8)))

    def serve():
        while not stop.is_set():
            outs.append(tokens(engine.generate(input_ids=prompts, sampling_params=greedy(8))))

    def build():
        outs.append(tokens(_engine(tiny_routed, device="cuda:1", **kw).generate(input_ids=prompts, sampling_params=greedy(8))))

    def guarded(call):
        try:
            call()
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e)[:300])

    server, builders = threading.Thread(target=guarded, args=(serve,)), [threading.Thread(target=guarded, args=(build,)) for _ in range(2)]
    for thread in (server, *builders):
        thread.start()
    for thread in builders:
        thread.join()
    stop.set()
    server.join()
    assert not errors, errors
    assert len(outs) > 3 and all(o == want for o in outs)


from test_inkling import tiny, tiny_routed, tiny_varloop  # noqa: E402,F401 (fixtures)


def _through_a_loop(engine, *waves, timeout=30.0):
    """({rid: (its end's reason, tokens)}, the loop's error) of ``waves`` of requests (rid, prompt, sampling) through an ``EngineLoop``,
    each sent once the first request has three tokens or has ended."""
    from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest

    got, ends, cv = {}, {}, threading.Condition()

    def sink(batch):
        with cv:
            for rid, ids, _, finish in batch:
                got.setdefault(rid, []).extend(ids)
                if finish is not None:
                    ends[rid] = (finish[0], got[rid])
            cv.notify_all()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    first = waves[0][0][0]
    for wave in waves:
        loop.submit([GenerateRequest(*r) for r in wave])
        with cv:
            cv.wait_for(lambda: len(got.get(first, ())) >= 3 or first in ends or loop.error is not None, timeout)
    with cv:
        cv.wait_for(lambda: len(ends) == sum(map(len, waves)) or loop.error is not None, timeout)
    loop.shutdown()
    return ends, loop.error


def _numbers(n, k=0):
    return [(j * j + 7 * k) % 91 for j in range(n)]


CHUNKED_BESIDE = pytest.mark.parametrize("arch, overlap, page_size", [("nanbeige", True, 1), ("ouro", False, 1), ("dory", True, 8)])


@CHUNKED_BESIDE
def test_a_prompt_being_chunked_does_not_cut_a_running_request_short(arch, overlap, page_size):
    """A pool smaller than the context, a request that decodes, a prompt nearly as long as the pool: it was admitted with room for its
    first chunk, its later chunks took the rows, and the decoding request ended as "length" with 25 of its 60 tokens, as if it were alone.
    The prompt waits for room for all of it."""
    kw = dict(max_total_tokens=512, max_context_len=640, chunked_prefill_size=64, page_size=page_size, max_running_requests=8,
              disable_overlap_schedule=not overlap)
    chat = ("chat", _numbers(40), dict(max_new_tokens=60, temperature=0, ignore_eos=True))
    long = ("long", _numbers(430, 1), dict(max_new_tokens=300, temperature=0, ignore_eos=True))
    engine = strong_engine(arch, **kw)
    ends, error = _through_a_loop(engine, [chat], [long])
    assert error is None and ends["chat"][0] == ends["long"][0] == "length"
    alone = strong_engine(arch, **kw).generate(input_ids=[chat[1]], sampling_params=chat[2])[0]["output_ids"]
    assert ends["chat"][1] == alone and len(alone) == 60
    assert len(ends["long"][1]) > 60 and engine.scheduler.num_kv_truncations == 1  # (only the pool's end cuts it)
    assert engine.scheduler.num_retractions == 0


@CHUNKED_BESIDE
def test_a_prompt_being_chunked_gives_way_to_the_last_running_request(arch, overlap, page_size):
    """The same where the reservation for the decoding request was too small (it is a guess; here nothing is reserved) and the prompt was
    admitted: the pool runs out while it is chunked, and it goes back to the queue, instead of the other request's end."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = strong_engine(arch, max_total_tokens=512, max_context_len=640, chunked_prefill_size=16, page_size=page_size, max_running_requests=8,
                           disable_overlap_schedule=not overlap)
    sch, r = engine.scheduler, engine.runner
    sch._expected = lambda req: 0.0
    chat, long = (Req(rid=rid, origin_input_ids=ids, num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                      sampling_params=SamplingParams(max_new_tokens=n, ignore_eos=True, temperature=0.0))
                  for rid, ids, n in (("chat", _numbers(40), 90), ("long", [], 300)))
    sch.add_request(chat)
    while len(chat.output_ids) < 3:
        sch.step()
    long.origin_input_ids = _numbers(r.token_allocator.available_size() - 2 * page_size - 2, 1)
    sch.add_request(long)
    gave_way = 0
    while sch.has_work():
        chunked = sch.chunked_req is long
        sch.step()
        gave_way += chunked and long in sch.waiting
    sch.flush()
    assert gave_way == sch.num_retractions == 1 and sch.num_kv_truncations == 1  # (the pool's end cuts the long one, alone by then)
    assert long.cached_prefix_len == 0  # (admitted again it finds its own chunks: nobody shared this prompt)
    want = strong_engine(arch, max_context_len=640).generate(input_ids=[chat.origin_input_ids, long.origin_input_ids], sampling_params=[
        dict(max_new_tokens=len(q.output_ids), ignore_eos=True, temperature=0.0) for q in (chat, long)])
    assert len(chat.output_ids) == 90 and [chat.output_ids, long.output_ids] == [o["output_ids"] for o in want]


@pytest.mark.parametrize("arch, page_size, device_map", [("dory", 1, None), ("dory", 8, None), ("iquest", 1, None), ("dory", 1, "cpu,cpu")])
def test_a_windowed_pool_always_holds_one_long_prompt(arch, page_size, device_map):
    """``windowed_kv_ratio`` took a pool with room for a chunk and not for a window and a chunk: a prompt's second chunk never fitted, the
    loop refused the short requests behind it one by one, and died. Also behind a cached prefix, whose window stays locked."""
    engine = strong_engine(arch, max_total_tokens=1000, max_context_len=500, chunked_prefill_size=8, max_running_requests=4, page_size=page_size,
                           windowed_kv_ratio=0.0105, **({"device_map": device_map} if device_map else {}))
    sp = dict(max_new_tokens=5, temperature=0, ignore_eos=True)
    short = [(f"short{k}", _numbers(4, k), sp) for k in range(3)]
    for prompt in (_numbers(100), _numbers(100) + _numbers(200, 3)):
        ends, error = _through_a_loop(engine, [("long", prompt, sp), *short])
        assert error is None and [(e[0], len(e[1])) for e in ends.values()] == [("length", 5)] * 4, ends


def test_a_chunk_that_does_not_fit_alone_ends_its_own_request():
    """The loop answered the head of the queue with an error for a prompt it had not even looked at."""
    engine = strong_engine("ouro", max_total_tokens=512, max_context_len=256, chunked_prefill_size=8, max_running_requests=4)
    sch, ensure, sp = engine.scheduler, engine.scheduler._ensure, dict(max_new_tokens=5, temperature=0, ignore_eos=True)
    sch._ensure = lambda needs: (sch.chunked_req is None or sch.chunked_req.kv_committed_len < 24) and ensure(needs)
    ends, error = _through_a_loop(engine, [("long", _numbers(100), sp), *((f"short{k}", _numbers(4, k), sp) for k in range(3))])
    assert error is None and ends["long"][0] == "error" and [ends[f"short{k}"][0] for k in range(3)] == ["length"] * 3
    assert sch.runner.req_to_token_pool.available_size() == sch.runner.req_to_token_pool.size


def _requests(engine, *specs):
    """Requests (prompt, tokens to generate, fields) of ``engine``."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    r = engine.runner
    return [Req(rid=str(i), origin_input_ids=ids, num_loops=r.default_loops, kv_policy=r.runtime.kv_policy, **fields,
                sampling_params=SamplingParams(max_new_tokens=n, ignore_eos=True, temperature=0.0)) for i, (ids, n, *more) in enumerate(specs)
            for fields in [more[0] if more else {}]]


def test_a_prompt_that_rides_in_chunks_gives_way_to_the_last_running_request():
    """The pool runs out while a prompt rides in the decode steps chunk by chunk (mixed steps) beside one request, which ended as
    "length" with 33 of its 60 tokens."""
    engine = strong_engine("ouro", max_total_tokens=70, max_context_len=80, schedule_conservativeness=0.0, prefill_mixed_step=True, prefill_mixed_tokens=8)
    sch = engine.scheduler
    (chat, long), gave_way = _requests(engine, (_numbers(6), 60), (_numbers(40, 1), 8)), 0
    sch.add_request(chat)
    while sch.runner.token_allocator.available_size() > 42:
        sch.step()
    sch.add_request(long)
    while sch.has_work():
        rides = sch._ride is long
        sch.step()
        gave_way += rides and long in sch.waiting
    sch.flush()
    assert gave_way == sch.num_retractions == 1 and sch.num_kv_truncations == 0
    assert [len(chat.output_ids), len(long.output_ids)] == [60, 8]


def test_a_prompt_admitted_without_its_reservation_runs_beside_the_others():
    """Prompt and budget exceed the pool, the prompt alone fits beside the request that decodes: it does not wait for that one's end."""
    engine = strong_engine("ouro", max_total_tokens=512, max_context_len=640, chunked_prefill_size=64, max_running_requests=8)
    sch, (chat, long) = engine.scheduler, _requests(engine, (_numbers(40), 60), (_numbers(300, 1), 300))
    sch.add_request(chat)
    while len(chat.output_ids) < 3:
        sch.step()
    sch.add_request(long)
    while not long.output_ids:
        sch.step()
    assert not chat.finished
    while sch.has_work():
        sch.step()
    assert len(chat.output_ids) == 60 and sch.num_retractions == 0 and sch.num_kv_truncations == 1  # (the pool's end cuts the long one)


@pytest.mark.parametrize("auto", [False, True], ids=["num_loops", "automatic depth"])
@pytest.mark.parametrize("specs, before", [
    ([(40, 60), (100, 20)], 1),  # a prompt in chunks beside a request that decodes: its later chunks count at its admission
    ([(100, 30), (20, 30)], 0),  # a request that comes while a prompt is in the middle of its chunks: what that one still takes counts
], ids=["the chunked one comes second", "the chunked one comes first"])
def test_what_a_chunked_prompt_still_takes_is_reserved(specs, before, auto, tmp_path):
    """Two requests that do not fit the pool together run one after the other, without a retraction, also where the depth head chooses the
    depth (``_admit_auto`` counted the first chunk only)."""
    from test_depth_auto import auto_engine, head_file

    kw = dict(max_total_tokens=160, max_context_len=200, chunked_prefill_size=32, max_running_requests=4)
    engine = auto_engine("ouro", tmp_path, head=head_file(tmp_path, 3), **kw) if auto else strong_engine("ouro", **kw)
    sch, (first, second) = engine.scheduler, _requests(engine, *((_numbers(n, i), out, dict(auto_depth=auto)) for i, (n, out) in enumerate(specs)))
    sch.add_request(first)
    while len(first.output_ids) < before or not first.kv_committed_len:
        sch.step()
    sch.add_request(second)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert sch.num_retractions == sch.num_kv_truncations == 0
    assert [len(first.output_ids), len(second.output_ids)] == [out for _, out in specs]


@pytest.mark.parametrize("victim, others, first_turn, clients, running, pool", [
    ((12, 2, 8), "auto", None, 12, 4, 1024),
    ((12, "auto", 8), 2, None, 12, 4, 1024),
    ((7, "auto", 8), "auto", (100, "auto", 10), 12, 4, 1024),
    ((200, "auto", 300), 2, None, 6, 8, 512),
    ((200, 2, 300), "auto", None, 6, 8, 512),
], ids=["a fixed depth beside automatic ones", "an automatic depth beside fixed ones", "the second turn of an automatic chat",
        "an automatic one that needs most of the pool", "a fixed one that needs most of the pool"])
def test_no_request_is_passed_by_for_ever(victim, others, first_turn, clients, running, pool, tmp_path):
    """First come, first served, over both queues (``waiting``, and ``auto_waiting`` for num_loops="auto"): beside clients that never stop
    asking, automatic depths were taken first, always: a request with a depth of its own got no token while 690 later ones were answered;
    nor did the second turn of an automatic chat (its depth probed, it went on at the end of the other queue), nor a long automatic prompt
    that waited for room, while requests with a depth of their own took it."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, request_depth
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=running, max_context_len=512,
                           max_total_tokens=pool, chunked_prefill_size=64)
    sch, r, rng, asked = engine.scheduler, engine.runner, random.Random(1), []

    def ask(n, loops, new, ids=()):
        depth, auto = request_depth(r, loops)
        asked.append(Req(rid=str(len(asked)), origin_input_ids=[*ids, *(rng.randrange(1, 90) for _ in range(n))], num_loops=depth, auto_depth=auto,
                         kv_policy=r.runtime.kv_policy, sampling_params=SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True)))
        sch.add_request(asked[-1])
        return asked[-1]

    history = ()
    if first_turn is not None:
        first = ask(*first_turn)
        while not first.finished:
            sch.step()
        history = first.origin_input_ids + first.output_ids
    live, it, later = [ask(rng.randint(5, 20), others, rng.randint(4, 24)) for _ in range(clients)], None, 0
    for step in range(1500):
        if step == 30:
            it = ask(*victim, ids=history)
        sch.step()
        for q in [q for q in live if q.finished]:
            live.remove(q)
            later += it is not None and asked.index(q) > asked.index(it)
            live.append(ask(rng.randint(5, 20), others, rng.randint(4, 24)))
        if it is not None and it.output_ids:
            break
    assert it.output_ids and later <= running, (step, later)  # (a forward's worth of later ones, at most the running bound)
    sch.abort([q for q in asked if not q.finished])
    assert not sch.has_work()


def _bound_of_128(running, tokens, prompt=8, more=0, **kw):
    """An engine at a bound of 128 (its refill gate: 16) with ``running`` requests that decode: request i, ``tokens(i)`` tokens. ``more``
    came with them and wait."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=128, max_total_tokens=60000, max_context_len=512, chunked_prefill_size=2048, **kw)
    sch = engine.scheduler
    held = _requests(engine, *((_numbers(8, i) if prompt == 8 else _random_ids(random.Random(i), prompt, prompt), tokens(i)) for i in range(running + more)))
    for q in held:
        sch.add_request(q)
    while not all(q.output_ids for q in held[:running]):
        sch.step()
    return engine, sch, held


def _steps_to_first_tokens(sch, reqs, limit=400):
    first = {}
    for step in range(1, limit):
        sch.step()
        for q in reqs:
            if q.output_ids:
                first.setdefault(q.rid, step)
        if len(first) == len(reqs):
            break
    return sorted(first.values())


@pytest.mark.parametrize("burst", [15, 16, 40])
def test_a_burst_takes_the_slots_that_are_free(burst):
    """113 long answers decode, 15 slots are free. The refill gate, made for slots that requests free one by one, held a burst of 16
    prompts until all of those had ended (296 steps; B200, Nanbeige at the default bound: 21 s), a burst of 15 for 2 steps."""
    engine, sch, held = _bound_of_128(113, lambda i: 300)
    new = _requests(engine, *((_numbers(12, 200 + i), 4) for i in range(burst)))
    for q in new:
        q.rid = "new" + q.rid
        sch.add_request(q)
    steps = _steps_to_first_tokens(sch, new)
    assert len(steps) == burst and steps[14] <= 8 and not any(q.finished for q in held), steps
    sch.abort([*held, *new])
    assert not sch.has_work()


def test_free_slots_without_kv_do_not_open_the_refill_gate(monkeypatch):
    """A KV pool that holds fewer requests than the running bound leaves some slots free all the time. Counted as slots held back, they
    opened the gate for good, and requests that end one by one were refilled one by one. (A pool of 120 x 45 rows holds all 128 since
    admission follows the rows step by step, ``_FutureRows``: these requests end at different steps.)"""
    from simpleloop.managers import scheduler

    def refills(idle_steps):
        monkeypatch.setattr(scheduler, "REFILL_IDLE_STEPS", idle_steps)
        engine = strong_engine("ouro", max_loops=3, max_running_requests=128, max_total_tokens=80 * 45, max_context_len=512, chunked_prefill_size=2048)
        sch, rng, sizes = engine.scheduler, random.Random(3), []
        reqs = _requests(engine, *((_numbers(12, i), rng.randint(20, 56)) for i in range(500)))
        batch = sch._get_prefill_batch
        sch._get_prefill_batch = lambda *a: (lambda b: (sizes.append(len(b[0])) if b else None, b)[1])(batch(*a))
        for q in reqs:
            sch.add_request(q)
        while sch.has_work():
            sch.step()
        assert all(q.finished_reason == "length" for q in reqs) and max(sizes) < 128
        return len(sizes)

    default = scheduler.REFILL_IDLE_STEPS
    held, now = refills(10**6), refills(default)
    assert now <= 1.25 * held, (held, now)


@pytest.mark.parametrize("automatic", [lambda i: False, lambda i: True, lambda i: i % 2 == 0, lambda i: i % 2 == 1],
                         ids=["fixed depths", "automatic depths", "both, an automatic one first", "both, a fixed one first"])
def test_slots_that_requests_wait_for_are_refilled_together_and_in_time(automatic, tmp_path):
    """A full engine and 40 prompts waiting. Ten requests end, and no other for long: fewer slots than the gate, which held them empty
    until the rest ended. They are refilled together once they have stood empty for one step of the whole batch: 10 of 128, 13 steps.
    With automatic depths waiting, the other queue's (empty) admission started that time anew in every step."""
    from test_depth_auto import head_file

    engine, sch, held = _bound_of_128(128, lambda i: 20 if i < 10 else 300, depth_head=head_file(tmp_path, 3))
    new = _requests(engine, *((_numbers(12, 200 + i), 200, dict(auto_depth=automatic(i))) for i in range(40)))
    for q in new:
        q.rid = "new" + q.rid
        sch.add_request(q)
        q.backlog = True  # (an offline batch, or a queue past ``burst_queue``)
    while not all(q.finished for q in held[:10]):
        sch.step()
    assert not any(q.output_ids for q in new)
    steps = _steps_to_first_tokens(sch, new, limit=80)
    assert len(steps) == 10 and len(set(steps)) == 1 and 8 <= steps[0] <= 20, steps
    sch.abort([*held, *new])
    assert not sch.has_work()


def _beside_clients_that_never_stop(engine, victim, other, clients, steps, backlog=None, before=False):
    """Steps to ``victim``'s first token and its tokens after ``steps`` steps, beside ``clients`` clients that ask again as soon as they are
    answered. Requests: (prompt, num_loops, tokens). ``backlog``: the server's ``burst_queue``. ``before``: the victim decodes when they come."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, request_depth

    sch, r, rng, asked = engine.scheduler, engine.runner, random.Random(1), []

    def ask(prompt, loops, new):
        depth, auto = request_depth(r, loops)
        asked.append(Req(rid=str(len(asked)), origin_input_ids=list(prompt), num_loops=depth, auto_depth=auto, kv_policy=r.runtime.kv_policy,
                         sampling_params=SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True)))
        sch.add_request(asked[-1])
        asked[-1].backlog |= backlog is not None and len(sch.waiting) + len(sch.auto_waiting) > backlog  # (``EngineLoop._admit``)
        return asked[-1]

    it, first = ask(*victim) if before else None, None
    while before and not it.output_ids:
        sch.step()
    live = [ask(*other(rng)) for _ in range(clients)]
    for step in range(steps):
        if step == 30 and not before:
            it = ask(*victim)
        sch.step()
        for q in [q for q in live if q.finished]:
            live.remove(q)
            live.append(ask(*other(rng)))
        if it is not None and it.output_ids and first is None:
            first = step - 30
        if it is not None and it.finished:
            break
    tokens = len(it.output_ids)
    sch.abort([q for q in asked if not q.finished])
    assert not sch.has_work()
    return first, tokens


def _random_ids(rng, lo, hi):
    return [rng.randrange(1, 90) for _ in range(rng.randint(lo, hi))]


@pytest.mark.parametrize("loops", [2, "auto"])
def test_a_prompt_in_chunks_goes_on_beside_automatic_depths(loops, tmp_path):
    """Automatic depths were chosen before the next chunk of a prompt was computed, in every step that the decoding requests did not take:
    beside clients that keep asking with automatic depth, a prompt in the middle of its chunks got none (no token in 1,169 steps)."""
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=16, max_total_tokens=8192, max_context_len=2048,
                           chunked_prefill_size=64)
    first, _ = _beside_clients_that_never_stop(engine, (_random_ids(random.Random(2), 700, 700), loops, 8),
                                               lambda rng: (_random_ids(rng, 5, 20), "auto", rng.randint(1, 6)), 12, 400)
    assert first is not None and first <= 60, first


def test_a_decoding_request_goes_on_beside_requests_of_one_token():
    """A queue deeper than ``burst_queue`` is prefilled first. Requests that end with their first token never fill the batch, so as long as
    they came the decoding request got no step (3 tokens in 599)."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=32, max_total_tokens=16384, max_context_len=512, chunked_prefill_size=512)
    _, tokens = _beside_clients_that_never_stop(engine, (_numbers(20), 2, 40), lambda rng: (_random_ids(rng, 32, 96), 2, 1), 40, 400, backlog=8, before=True)
    assert tokens >= 20, tokens


def test_a_prompt_does_not_wait_for_another_depths_prefix():
    """Requests that share an opening wait for the one that computes it. The prefix cache keeps each depth's rows apart, so a prompt at
    another depth waited for nothing, once for each such prompt (407 steps instead of 16)."""
    opening = _random_ids(random.Random(5), 80, 80)
    first = [_beside_clients_that_never_stop(
        strong_engine("ouro", max_loops=3, max_running_requests=8, max_total_tokens=8192, max_context_len=2048, chunked_prefill_size=256),
        ([*start, *_numbers(20)], 1, 8), lambda rng: ([*opening, *_random_ids(rng, 600, 800)], 3, 1), 6, 500)[0]
        for start in (opening, _random_ids(random.Random(9), 80, 80))]
    assert None not in first and first[0] <= first[1] + 4, first


def test_automatic_depths_with_a_short_common_opening_share_a_forward(tmp_path):
    """They waited for one another to find the opening in the cache, and then were not probed (it is too short a part of them): 32 forwards."""
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=32, max_total_tokens=8192, max_context_len=512,
                           chunked_prefill_size=8192)
    opening = _random_ids(random.Random(5), 40, 40)
    engine.generate(input_ids=[[*opening, *_random_ids(random.Random(i), 120, 120)] for i in range(32)],
                    sampling_params=dict(max_new_tokens=2, num_loops="auto", ignore_eos=True))
    assert engine.scheduler.num_auto_forwards == 1


def test_automatic_and_fixed_depths_in_one_batch_are_refilled_together(tmp_path):
    """An offline batch of both kinds: the queues take turns, and the refill gate holds for both. Automatic depths were refilled one by one,
    as requests ended, and so were the fixed ones in between (168 prefill forwards for 53)."""
    from test_depth_auto import head_file

    def forwards(kinds):
        engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=128, max_total_tokens=30000, max_context_len=512,
                               chunked_prefill_size=2048)
        sch, rng, n = engine.scheduler, random.Random(3), [0]
        launch, decide = sch._launch_prefill, engine.runner.forward_decide
        sch._launch_prefill = lambda *a, **k: (n.__setitem__(0, n[0] + 1), launch(*a, **k))[1]
        engine.runner.forward_decide = lambda *a, **k: (n.__setitem__(0, n[0] + 1), decide(*a, **k))[1]
        out = engine.generate(input_ids=[_random_ids(rng, 10, 30) for _ in range(500)],
                              sampling_params=[dict(max_new_tokens=rng.randint(8, 80), num_loops=kinds[i % len(kinds)], ignore_eos=True) for i in range(500)])
        assert all(o["meta_info"]["finish_reason"] == "length" for o in out)
        return n[0]

    fixed, mixed, auto = forwards([2]), forwards([2, "auto"]), forwards(["auto"])
    assert mixed <= 2 * fixed and auto <= 1.5 * fixed, (fixed, mixed, auto)


def test_the_refill_gate_step_by_step():
    """``_RefillGate`` at a bound of 100 and a gate of 12, 50 requests waiting."""
    from simpleloop.managers.scheduler import REFILL_IDLE_STEPS, _RefillGate

    limit = REFILL_IDLE_STEPS * 100

    def held(gate, free, waiting=50):
        steps = 0
        while gate.holds(free, waiting, 12, 100):
            steps += 1
            assert steps <= 10 * limit
        return steps

    gate = _RefillGate()
    assert held(gate, 12) == 0 and gate.left == 12  # as many as the gate: open for as many as are free
    gate.admitted(12, 0)
    assert held(gate, 5, waiting=5) == 0 and gate.left == 5  # as many as wait
    gate.admitted(5, 0)
    assert held(gate, 5) == limit // 5 - 1 and gate.left == 5  # 5 slots, after the time they may stand empty
    # a refill of two forwards goes on, also with fewer slots free than the gate; then the time starts anew, whatever is free
    gate.admitted(3, 0)
    assert held(gate, 2) == 0 and gate.goes_on(2, 50, 12)
    gate.admitted(2, 0)
    assert not gate.goes_on(5, 50, 12) and held(gate, 5) == limit // 5 - 1  # (requests that left their slots free)
    gate.close()  # (no room in the KV pool, or nobody was admitted)
    assert held(gate, 5) == limit // 5 - 1
    assert gate.holds(0, 50, 12, 100) and not gate.left  # nothing is free
    # slots that were free before a request came: at once, as many as they were
    gate.open(5)
    assert held(gate, 5) == 0
    gate.admitted(5, 0)
    assert gate.holds(5, 50, 12, 100)


def test_a_refill_of_long_prompts_is_followed_by_as_much_decoding():
    """8 free slots of 256 and clients of one token with prompts of 6,000 tokens: a refill stalled the 248 long answers for 0.7-0.9 s and
    the next came 32 decode steps (0.3 s) later (B200, Nanbeige: 29 tokens/s per answer instead of 77). The gate holds until the
    decoding requests have had about the refill's time; short prompts leave the time that slots may stand empty as it is."""
    from simpleloop.managers.scheduler import REFILL_STEP_TOKENS, _RefillGate

    for prompt in (300, 6000):
        gate, steps = _RefillGate(), []
        gate.open(8)
        for _ in range(3):
            n = 0
            while gate.holds(8, 100, 32, 256):
                n += 1
            steps.append(n)
            for part in (5, 3):  # (a refill of two forwards)
                assert not gate.holds(8, 100, 32, 256)
                gate.admitted(part, part * prompt)
        by_time = 256 // 8 - 1
        assert steps == [0] + 2 * [max(by_time, -(-8 * prompt // (REFILL_STEP_TOKENS * 256)) - 1)], (prompt, steps)
    for _ in range(1000):  # (requests admitted one by one without asking the gate, the queue never empty)
        gate.admitted(1, 6000)
    n = 0
    while gate.holds(8, 100, 32, 256):
        n += 1
    assert n == by_time


def test_the_first_fill_is_no_refill_to_make_up_for():
    """168 long prompts on an idle engine at a bound of 128; twelve of the first 128 end early. The whole first fill counted as a refill
    that had stalled somebody: the slots stood empty for its 25,600 tokens' time (100 steps) instead of one step of the batch."""
    engine, sch, held = _bound_of_128(128, lambda i: 20 if i < 12 else 150, prompt=200, more=40)
    waiting = held[128:]
    while not all(q.finished for q in held[:12]):
        sch.step()
    assert not any(q.output_ids for q in waiting)
    steps = _steps_to_first_tokens(sch, waiting, limit=128 // 12 + 8)
    assert len(steps) == 12, steps
    sch.abort(held)


def test_decoding_goes_on_beside_a_slot_that_drains_requests_of_one_token():
    """120 long answers at a bound of 128 and 30 clients of one short prompt and one token: too few to be a backlog, enough for a slot to
    drain them. The slot took request after request for 4,096 tokens whatever the gate said: up to 240 forwards between two decode steps."""
    engine, sch, held = _bound_of_128(120, lambda i: 480)
    rng, new = random.Random(2), []

    def ask():
        new.append(_requests(engine, (_random_ids(rng, 4, 30), 1))[0])
        sch.add_request(new[-1])

    for _ in range(30):
        ask()
    before = len(held[0].output_ids)
    for _ in range(300):
        done = sum(q.finished for q in new)
        sch.step()
        for _ in range(sum(q.finished for q in new) - done):
            ask()
    tokens = len(held[0].output_ids) - before
    assert tokens >= 100 and sum(q.finished for q in new) >= 30, (tokens, sum(q.finished for q in new))
    sch.abort([*held, *new])


def _prefills_between_tokens(engine, clients, prompt, forwards, backlog, together=False, **kw):
    """A chat that decodes beside ``clients`` clients of one token with prompts of ``prompt`` (lo, hi) tokens, who ask again as soon as they
    are answered (``backlog``: queued as a backlog, else in drain slots; ``together``: queued with the chat at an idle engine, else once it
    has its first token): the prefill forwards between two of the chat's tokens over ``forwards`` of them, and the clients answered."""
    sch, rng, live = engine.scheduler, random.Random(1), []
    chat, = _requests(engine, (_random_ids(rng, 20, 20), 100000))
    sch.add_request(chat)
    while not together and not chat.output_ids:
        sch.step()
    log = _forward_log(engine)

    def ask():
        q, = _requests(engine, (_random_ids(rng, *prompt), 1))
        q.rid = f"c{len(log)}-{len(live)}"
        sch.add_request(q)
        q.backlog = backlog
        live.append(q)

    for _ in range(clients):
        ask()
    gaps, last, answered = [], 0, 0
    while sum(x[0] == "P" for x in log) < forwards:
        n = len(chat.output_ids)
        sch.step()
        if len(chat.output_ids) > n:
            p = sum(x[0] == "P" for x in log)
            gaps.append(p - last)
            last = p
        for q in [q for q in live if q.finished]:
            live.remove(q)
            answered += 1
            ask()
    gaps.append(sum(x[0] == "P" for x in log) - last)
    sch.abort([chat, *live])
    return max(gaps), answered


def test_a_slot_drains_tiny_prompts_for_a_few_forwards():
    """A chat beside 40 clients of one token whose prompts have 4-10 tokens, too few for a backlog: a slot drains them, one forward each,
    for ``prefill_drain_tokens``. Counted by their own tokens that was about 590 forwards between two of the chat's tokens (TML, B200:
    3.7-4.8 s); each forward counts as at least ``PREFILL_FORWARD_TOKENS``."""
    from simpleloop.managers.scheduler import PREFILL_FORWARD_TOKENS

    engine = strong_engine("ouro", max_loops=3, max_running_requests=64, max_total_tokens=30000, max_context_len=2048, chunked_prefill_size=8192,
                           disable_radix_cache=True)
    most, answered = _prefills_between_tokens(engine, 40, (4, 10), 800, False)
    assert most <= engine.args.prefill_drain_tokens // PREFILL_FORWARD_TOKENS + 1 and answered >= 700, (most, answered)


def test_a_chat_goes_on_beside_a_backlog_of_tiny_prompts_of_one_token():
    """A backlog of 30 clients of one token whose prompts have 4-10 tokens, prefilled first: each forward holds all of them,
    a few hundred tokens, and each counts for the decode step that is due as at least ``PREFILL_FORWARD_TOKENS``
    (``_first_ends``): a step after a drain slot's worth of such forwards, not after twice as many."""
    from simpleloop.managers.scheduler import PREFILL_FORWARD_TOKENS

    engine = strong_engine("ouro", max_loops=3, max_running_requests=64, max_total_tokens=30000, max_context_len=2048, chunked_prefill_size=8192,
                           disable_radix_cache=True)
    most, answered = _prefills_between_tokens(engine, 30, (4, 10), 60, True)
    assert most <= engine.args.prefill_drain_tokens // PREFILL_FORWARD_TOKENS + 2 and answered >= 500, (most, answered)


def test_a_first_fill_with_more_requests_of_one_token_than_the_bound_gives_the_others_a_step():
    """One offline call: 4 generating requests and 48 of one token, at a bound of 16. Its first fill keeps its forwards back to back
    only up to as many requests of one token as the bound (606e1a7's count, kept for a first fill's own batch): the generating requests
    then get a decode step, not one after every prompt of the call."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=16, max_total_tokens=30000, max_context_len=1024, chunked_prefill_size=256,
                           disable_radix_cache=True)
    rng = random.Random(3)
    reqs = _requests(engine, *[(_random_ids(rng, 40, 40), 1 if i % 13 else 20) for i in range(52)])
    log, sch = _forward_log(engine), engine.scheduler
    for q in reqs:
        sch.add_request(q)
    while not all(q.finished for q in reqs):
        sch.step()
    sch.flush()
    last = max(i for i, x in enumerate(log) if x[0] == "P")
    first = next(i for i, x in enumerate(log) if x[0] == "D")
    assert first < last, log  # (a decode step before the fill's last forward)
    assert sum(int(x[1:]) for x in log[:first] if x[0] == "P") >= 16, log  # (after as many prompts as the bound)


def test_a_chat_queued_with_a_backlog_of_one_token_clients_at_an_idle_engine_decodes():
    """A chat queued at an idle engine together with 30 clients of one token who ask again as soon as they are answered, all a backlog
    (prefilled first: a first fill, which keeps its forwards back to back). The clients that came with the chat count against the running
    bound, as a first fill's batch (queued before its first forward ended: ``_fill_mark``); those that ask again cost their prompt tokens,
    so the chat gets a decode step after a drain slot's worth of them, and from then on as beside any backlog of them. Without a decode step
    inside a first fill the chat never decoded. (A bound above the clients, so that only the costed ones bring the step: with the mark
    moved on after every forward, those that asked again before the chat's first token counted against the bound, 18 forwards.)"""
    from simpleloop.managers.scheduler import PREFILL_FORWARD_TOKENS

    engine = strong_engine("ouro", max_loops=3, max_running_requests=512, max_total_tokens=30000, max_context_len=2048, chunked_prefill_size=8192,
                           disable_radix_cache=True)
    most, answered = _prefills_between_tokens(engine, 30, (4, 10), 60, True, together=True)
    assert most <= engine.args.prefill_drain_tokens // PREFILL_FORWARD_TOKENS + 3 and answered >= 500, (most, answered)


def test_refills_after_a_first_fill_cost_its_own_one_token_requests_their_tokens():
    """An offline call of more requests than the running bound, most of them of one token: its first fill counts its own requests of one
    token against the bound, and once the generating ones have decoded, the refills that follow cost them their prompt tokens as any (a
    decode step after about a drain slot's worth, each forward at least ``PREFILL_FORWARD_TOKENS``): the mark of a first fill's batch
    (``_fill_mark``) holds while the fill goes on. Counted against the bound in the refills too, 16 requests of 40 tokens got a decode step
    every 4 forwards instead of every 9-10."""
    from simpleloop.managers.scheduler import PREFILL_FORWARD_TOKENS

    engine = strong_engine("ouro", max_loops=3, max_running_requests=16, max_total_tokens=30000, max_context_len=1024, chunked_prefill_size=256,
                           disable_radix_cache=True)
    rng = random.Random(3)
    reqs = _requests(engine, *[(_random_ids(rng, 40, 40), 1 if i % 50 else 400) for i in range(204)])
    log, sch = _forward_log(engine), engine.scheduler
    for q in reqs:
        sch.add_request(q)
    while not all(q.finished for q in reqs):
        sch.step()
    sch.flush()
    gaps, n = [], 0
    for x in log:
        if x[0] == "P":
            n += 1
        elif x[0] == "D" and n:
            gaps.append(n)
            n = 0
    drain = engine.args.prefill_drain_tokens // PREFILL_FORWARD_TOKENS
    assert len(gaps) >= 3 and gaps[0] < drain <= min(gaps[1:-1]), gaps  # (the last refill: what was left)


def test_a_chat_goes_on_beside_a_backlog_of_long_prompts_of_one_token():
    """A backlog of clients of one token with prompts of 1,000-1,500 tokens is prefilled first. A decode step was due after as many of them
    as the running bound (here 64: some 40 forwards; 256 prompts of 3,000-5,000 tokens between two tokens of a chat on B200, Nanbeige:
    12.6 s), now after about a drain slot's worth of their prompt tokens: 4,096, two forwards here, a third for the parts of prompts that
    end in the next one, and the forward launched behind them."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=64, max_total_tokens=60000, max_context_len=2048, chunked_prefill_size=2048,
                           disable_radix_cache=True)
    most, answered = _prefills_between_tokens(engine, 30, (1000, 1500), 120, True)
    assert most <= 2 * engine.args.prefill_drain_tokens // engine.args.chunked_prefill_size + 2 and answered >= 150, (most, answered)


def test_only_the_first_arrival_opens_the_refill_gate():
    """A queue that is never empty: requests that come do not have the slots filled that others wait for already."""
    engine, sch, held = _bound_of_128(128, lambda i: 20 if i < 6 else 300)
    waiting = _requests(engine, *((_numbers(12, 200 + i), 200) for i in range(30)))
    for q in waiting[:29]:
        sch.add_request(q)
    while not all(q.finished for q in held[:6]):
        sch.step()
    sch.step()
    sch.add_request(waiting[29])
    for _ in range(3):
        sch.step()
    assert not any(q.output_ids for q in waiting)
    sch.abort([*held, *waiting])


@pytest.mark.parametrize("probed", [True, False], ids=["probed", "decided before"])
def test_a_request_whose_depth_is_decided_keeps_its_place(probed, tmp_path):
    """The second turn of an automatic chat (probed), or a repeated automatic prompt (decided before), went on at the end of the other queue:
    behind 40 requests that came after it."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, request_depth
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=4, max_context_len=512, max_total_tokens=4096,
                           chunked_prefill_size=256)
    sch, r, rng = engine.scheduler, engine.runner, random.Random(1)

    def ask(ids, loops, new):
        depth, auto = request_depth(r, loops)
        req = Req(rid="", origin_input_ids=list(ids), num_loops=depth, auto_depth=auto, kv_policy=r.runtime.kv_policy,
                  sampling_params=SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True))
        sch.add_request(req)
        return req

    first = ask(_random_ids(rng, 100, 100), "auto", 10)
    while not first.finished:
        sch.step()
    busy = [ask(_random_ids(rng, 8, 8), 2, 40) for _ in range(4)]
    while len(sch.running) < 4:
        sch.step()
    it = ask([*first.origin_input_ids, *first.output_ids, *_random_ids(rng, 8, 8)] if probed else first.origin_input_ids, "auto", 8)
    later = [ask(_random_ids(rng, 8, 8), 2, 20) for _ in range(40)]
    while not it.output_ids:
        sch.step()
    assert sum(bool(q.output_ids) for q in later) <= 4 and (sch.num_auto_probes, sch.num_auto_reused) == ((1, 0) if probed else (0, 1))
    sch.abort([*busy, it, *later])


def test_decoding_requests_get_a_step_between_two_automatic_forwards(tmp_path):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=16, max_context_len=512, max_total_tokens=4096,
                           chunked_prefill_size=64, disable_radix_cache=True)
    sch, r, rng = engine.scheduler, engine.runner, random.Random(1)
    chat, = _requests(engine, (_numbers(8), 60))
    sch.add_request(chat)
    while len(chat.output_ids) < 3:
        sch.step()
    new = [Req(rid=str(i), origin_input_ids=_random_ids(rng, 60, 60), num_loops=r.max_loops, auto_depth=True, kv_policy=r.runtime.kv_policy,
               sampling_params=SamplingParams(max_new_tokens=4, temperature=0.0, ignore_eos=True)) for i in range(6)]
    for q in new:
        sch.add_request(q)
    before = len(chat.output_ids)
    while not all(q.output_ids for q in new):
        sch.step()
    assert sch.num_auto_forwards == 6 and len(chat.output_ids) - before >= 5
    sch.abort([chat, *new])


def test_requests_that_the_kv_pool_had_no_room_for_are_asked_again_in_time():
    """300 long answers at once: the pool holds fewer than the bound, by the tokens they are expected to generate, and fewer of those are
    expected as time goes on. The slots left free then were held back until as many more were free as the gate (16 s on B200)."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=128, max_total_tokens=165000, max_context_len=2200, chunked_prefill_size=2048)
    sch, reqs = engine.scheduler, _requests(engine, *((_numbers(12, i), 2000) for i in range(160)))
    for q in reqs:
        q.sampling_params.ignore_eos = False  # (reserved in part: ``new_token_ratio``, less from step to step)
        sch.add_request(q)
    sch.eos_token_ids = set()
    for _ in range(5):
        sch.step()
    before = len(sch.running)
    assert 112 < before < 128
    for _ in range(80):
        sch.step()
    assert len(sch.running) >= before + 8 and sch.num_retractions == 0
    sch.abort(reqs)


@pytest.mark.parametrize("auto_first", [True, False])
def test_the_blocked_request_is_the_older_head(auto_first, tmp_path):
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3))
    sch, (auto, fixed) = engine.scheduler, _requests(engine, (_numbers(8), 4, dict(auto_depth=True)), (_numbers(8, 1), 4))
    order = (auto, fixed) if auto_first else (fixed, auto)
    for q in order:
        sch.add_request(q)
    assert (sch.drop_blocked(), sch.drop_blocked(), sch.drop_blocked()) == (*order, None)


def _forward_log(engine):
    """The forwards of ``engine`` from here on: P or D (a prefill, a decode step) and the requests in it."""
    log, forward = [], engine.runner.forward
    engine.runner.forward = lambda fb, *a, **k: (log.append(("D" if fb.forward_mode.name == "DECODE" else "P") + str(len(fb.req_pool_indices))),
                                                 forward(fb, *a, **k))[1]
    return log


@pytest.mark.parametrize("clients, prompt, steps, least", [(40, 12, 340, 136), (60, 200, 200, 40)],
                         ids=["short prompts", "prompts that fill the forwards"])
def test_long_answers_go_on_beside_requests_of_one_token_near_the_bound(clients, prompt, steps, least):
    """120 of 128 slots hold long answers. Requests of one token leave their slots free: the gate, open as long as slots were free, or as
    long as the forwards were full, admitted them without end (B200, Nanbeige, 248 answers: 1.1 tokens/s each instead of 80). They are
    served too, a refill at a time, also past as many as the bound (they count towards a decode step that is due only until the next one)."""
    engine, sch, held = _bound_of_128(120, lambda i: 400)
    rng, live = random.Random(1), []

    def ask():
        q, = _requests(engine, (_random_ids(rng, prompt, prompt), 1))
        sch.add_request(q)
        q.backlog = True
        live.append(q)

    engine.args.chunked_prefill_size = 512
    for _ in range(clients):
        ask()
    before, answered = len(held[0].output_ids), 0
    for _ in range(steps):
        sch.step()
        for q in [q for q in live if q.finished]:
            live.remove(q)
            answered += 1
            ask()
    assert len(held[0].output_ids) - before >= 120 and answered >= least, (len(held[0].output_ids) - before, answered)
    sch.abort([*held, *live])


@pytest.mark.parametrize("cached", [0, 1440])
def test_refills_of_long_prompts_take_about_as_much_time_as_decoding(cached):
    """120 long answers at a bound of 128 and 40 clients of one token with prompts of 1,500 tokens: the refills compute about as many prompt
    tokens as the decode steps between them make up for. What the prefix cache holds is not computed: such clients are served sooner."""
    from simpleloop.managers.scheduler import REFILL_STEP_TOKENS

    engine = strong_engine("ouro", max_loops=3, max_running_requests=128, max_total_tokens=200000, max_context_len=2048, chunked_prefill_size=2048)
    sch, rng, live = engine.scheduler, random.Random(1), []
    held = _requests(engine, *((_numbers(8, i), 400) for i in range(120)))
    for q in held:
        sch.add_request(q)
    while not all(q.output_ids for q in held):
        sch.step()
    shared, computed, forward = _random_ids(rng, cached, cached), [0], engine.runner.forward

    def counted(fb, *a, **k):
        computed[0] += len(fb.input_ids) if fb.forward_mode.name == "EXTEND" else 0
        return forward(fb, *a, **k)

    def ask():
        q, = _requests(engine, (shared + _random_ids(rng, 1500 - cached, 1500 - cached), 1))
        sch.add_request(q)
        q.backlog = True
        live.append(q)

    engine.runner.forward = counted
    for _ in range(40):
        ask()
    for steps in (30, 156):  # (the slots that are free at first are filled at once)
        before, answered, computed[0] = len(held[0].output_ids), 0, 0
        while len(held[0].output_ids) - before < steps:
            sch.step()
            for q in [q for q in live if q.finished]:
                live.remove(q)
                answered += 1
                ask()
    if cached:
        assert answered >= 45, answered
    else:
        assert answered >= 16 and computed[0] <= 1.3 * steps * REFILL_STEP_TOKENS * 128, (answered, computed[0] / steps)
    sch.abort([*held, *live])


@pytest.mark.parametrize("bound", [4, 32, 128])
def test_the_rest_of_a_refills_last_prompt_is_not_put_off(bound):
    """One request ends a step before the others, whose slots are refilled then; the last prompt of the refill is cut by its forward's end.
    A decode step was "due" there after as many admissions as the bound, before the rest of that prompt: other batches than on main."""
    engine = strong_engine("ouro", max_loops=3, max_running_requests=bound, max_total_tokens=60000, max_context_len=2200, chunked_prefill_size=16 * bound)
    log, rng = _forward_log(engine), random.Random(1)
    prompts = [*(_random_ids(rng, 12, 12) for _ in range(2 * bound - 1)), _random_ids(rng, 16 * bound, 16 * bound)]
    engine.generate(input_ids=prompts, sampling_params=[dict(max_new_tokens=n, temperature=0.0, ignore_eos=True) for n in [9] + [10] * (bound - 1) + [8] * bound])
    refill = log[log.index(f"D{bound - 1}") + 1:]
    assert next(x for x in refill if x[0] == "D") == f"D{bound}", log


def test_requests_that_never_decoded_leave_nothing_behind():
    """Two batches of one token each, then a batch that fills the engine: its fill was cut by a decode step, which was "due" after the
    admissions of the batches before (P5 P5 D8 P5 P4 instead of P5 P5 P5 P4: other batches than on main, also below a bound of 128)."""
    prompts = [_random_ids(random.Random(i), 30, 30) for i in range(16)]

    def fill(before):
        engine = strong_engine("ouro", max_loops=3, max_running_requests=16, max_total_tokens=8192, max_context_len=512, chunked_prefill_size=128,
                               disable_radix_cache=True)
        for _ in range(before):
            engine.generate(input_ids=prompts, sampling_params=dict(max_new_tokens=1, temperature=0.0))
        log = _forward_log(engine)
        engine.generate(input_ids=prompts, sampling_params=dict(max_new_tokens=12, temperature=0.0, ignore_eos=True))
        return log

    assert fill(2) == fill(0)


def test_a_request_that_cannot_draft_goes_on_beside_requests_of_one_token(tmp_path):
    """LFlash folds the prompts into its verification rounds. A decoding request at its last token drafts nothing: the prompts then ran in a
    prefill forward, counted as a decode step, and the request ended at 29 of 30 tokens as long as one-token requests came."""
    from conftest import ouro_config
    from test_lflash import make_drafter

    engine = strong_engine("ouro", ouro_config(), max_running_requests=32, max_total_tokens=16384, max_context_len=256, chunked_prefill_size=2048,
                           speculative_algorithm="lflash_single", speculative_draft_model_path=make_drafter(tmp_path, ouro_config(), block=8))
    loops = engine.runner.default_loops
    _, tokens = _beside_clients_that_never_stop(engine, (_random_ids(random.Random(1), 20, 20), loops, 30),
                                                lambda rng: (_random_ids(rng, 8, 30), loops, 1), 40, 300, backlog=8, before=True)
    assert tokens == 30


def test_a_decoding_request_goes_on_beside_automatic_requests_of_one_token(tmp_path):
    from test_depth_auto import head_file

    engine = strong_engine("ouro", max_loops=3, depth_head=head_file(tmp_path, 3), max_running_requests=32, max_total_tokens=16384, max_context_len=512,
                           chunked_prefill_size=512)
    _, tokens = _beside_clients_that_never_stop(engine, (_numbers(20), 2, 40), lambda rng: (_random_ids(rng, 32, 96), "auto", 1), 40, 400, backlog=0, before=True)
    assert tokens >= 20, tokens


@pytest.mark.parametrize("kind", ["decided before", "larger than a forward"])
def test_a_refill_of_automatic_depths_goes_on(kind, tmp_path):
    """Automatic requests take the slots that are free as others do: prompts decided before go on in ``waiting``, which closed the gate for
    slots that had been free all along; and a refill of several forwards stopped after the last one that was full."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from test_depth_auto import head_file

    engine, sch, held = _bound_of_128(113 if kind == "decided before" else 88, lambda i: 300, depth_head=head_file(tmp_path, 3))
    r, prompts = engine.runner, [_random_ids(random.Random(i), 16, 16) for i in range(60)]
    prompts = prompts[:16] if kind == "decided before" else prompts

    def ask(new):
        reqs = [Req(rid=f"new{i}", origin_input_ids=list(p), num_loops=r.max_loops, auto_depth=True, kv_policy=r.runtime.kv_policy,
                    sampling_params=SamplingParams(max_new_tokens=new, temperature=0.0, ignore_eos=True)) for i, p in enumerate(prompts)]
        for q in reqs:
            sch.add_request(q)
            q.backlog = True
        return reqs

    if kind == "decided before":
        first = ask(1)
        while not all(q.finished for q in first):
            sch.step()
    else:
        engine.args.chunked_prefill_size = 128  # (eight prompts a forward)
        sch._gate.close()
    new = ask(200)
    if kind != "decided before":
        sch._gate.close()  # (the 40 free slots count as freed while these waited)
    free = 128 - len(held)
    steps = _steps_to_first_tokens(sch, new, limit=60)
    assert len(steps) == min(free, len(new)) and steps[-1] <= 8, steps
    sch.abort([*held, *new])


@pytest.mark.skipif(os.environ.get("SIMPLELOOP_TEST_DEVICE") != "cuda", reason="CUDA kernels")
def test_timing_gemm_kernels_leaves_no_memory_behind():
    """Each timing was captured on a stream of its own, and FlashInfer keeps a workspace per stream: 1.2 GiB after a first start."""
    from simpleloop.kernels import gemm

    if not gemm._candidates(0):
        pytest.skip("no kernels to time beside cuBLAS here")
    weight = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
    gemm._tune(torch.randn(3, 2048, device="cuda", dtype=torch.bfloat16), weight)  # (what the library allocates once)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for m in (2, 5):
        times = {}
        gemm._tune(torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16), weight, times)
        assert any(isinstance(t, float) for b, t in times.items() if b not in ("cublas", "cublaslt")), times
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() - before < 1 << 20
