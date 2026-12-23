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
