"""Tensor parallelism (``tp_size``): attention heads and MLP columns shared out to ranks in one
process, the partial projections all-reduced.

* CPU: two or four *logical* ranks (all of them on the CPU) against the one-device engine in
  float32: the same tokens, logits within float32 summation error, with every scheduler
  feature; the ranks' shards put together are the checkpoint.
* CPU + MPS, where there is an MPS device: ranks on two real devices.
* CUDA: the all-reduce kernels by themselves (ranks on one GPU, a stream each); ranks on one GPU
  in an engine (eager, the host's sum); on two GPUs a graph per rank with the all-reduce kernel
  inside: graphs against eager forwards, the engine's bf16 envelope against fp32 and against the
  uncached oracle, the fused all-reduce + residual + RMSNorm, the overlapped all-reduce of eager
  prefill, a failing rank.
"""

import pytest
import torch

from conftest import CONFIGS, checkpoint_for, full_logits, random_prompts, strong_engine

from simpleloop.kernels import gemm
from test_layer_split import BACKENDS, BF16, _trtllm, KERNEL_SHAPES, _greedy, _ids_and_logprobs, _serve, _tables_mirrored, cuda, two_gpus

ARCHS = ["iquest", "nanbeige", "ouro"]  # (Dory's layers do not share out their heads)
CPU = dict(device="cpu")


def _cfg(arch, layers=4, **kw):
    return CONFIGS[arch](num_hidden_layers=layers, **kw)


def _close(a, b, tol):
    """Same tokens, log-probabilities within ``tol``."""
    return all(x["output_ids"] == y["output_ids"] for x, y in zip(a, b)) and max(
        abs(p - q) for x, y in zip(a, b)
        for p, q in zip(x["meta_info"]["output_token_logprobs"], y["meta_info"]["output_token_logprobs"])) < tol


def _one_batch(engine, prompt):
    """A prefill batch of one request, as ``full_logits`` builds it (the request stays allocated)."""
    from conftest import build_forward_batch
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.model_executor.forward_batch import ForwardMode

    r = engine.runner
    req = Req(rid="probe", origin_input_ids=list(prompt), sampling_params=SamplingParams(), num_loops=r.default_loops,
              kv_policy=r.runtime.kv_policy)
    req.req_pool_idx = r.req_to_token_pool.alloc()
    fb = build_forward_batch(r, ForwardMode.EXTEND, [req], [list(prompt)], logits_mode="all")
    r.attn_backend.init_forward_metadata(fb)
    return fb


# ------------------------------------------------------------ CPU, logical ranks
@pytest.mark.parametrize("ranks", [2, 4])
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_matches_one_device(arch, ranks):
    cfg = _cfg(arch)
    prompts = random_prompts(6, 5, 40, seed=3)
    kw = dict(chunked_prefill_size=16)
    one = strong_engine(arch, cfg, **kw, **CPU)
    engine = strong_engine(arch, cfg, tp_size=ranks, **kw, **CPU)
    tp = engine.runner.tp
    assert tp.size == ranks and len(tp.models) == ranks and engine.runner.model is tp.models[0]
    assert _close(engine.generate(input_ids=prompts, sampling_params=_greedy(12)),
                  one.generate(input_ids=prompts, sampling_params=_greedy(12)), 1e-4)
    assert (full_logits(engine, prompts[0]) - full_logits(one, prompts[0])).abs().max() < 1e-4
    assert _tables_mirrored(engine) and tp.eager_runs > 0
    # a rank holds the K/V of its heads: the KV heads shared out (4 ranks over 2 KV heads: a head on two ranks)
    heads = one.runner.kv_pool.k_buffers[0].shape[1]
    assert [p.k_buffers[0].shape[1] for p in tp.kv_pools] == [max(1, heads // ranks)] * ranks
    assert all(len(p.k_buffers) == len(one.runner.kv_pool.k_buffers) for p in tp.kv_pools)


@pytest.mark.parametrize("arch", ARCHS)
def test_rank_shards_put_together_are_the_checkpoint(arch):
    cfg = _cfg(arch, layers=2)
    one = strong_engine(arch, cfg, **CPU).runner.model
    ranks = strong_engine(arch, cfg, tp_size=2, **CPU).runner.tp.models
    half = cfg["intermediate_size"] // 2
    for name, full in one.named_parameters():
        parts = [dict(m.named_parameters())[name] for m in ranks]
        if parts[0].shape == full.shape:  # replicated: embeddings, norms, the LM head
            assert all(torch.equal(p, full) for p in parts), name
        elif name.endswith(("o_proj.weight", "down_proj.weight")):  # row-parallel: the inputs
            assert torch.equal(torch.cat(parts, 1), full), name
        elif name.endswith("gate_up_proj.weight"):  # two column-parallel outputs in one
            assert torch.equal(torch.cat([p[:half] for p in parts] + [p[half:] for p in parts]), full), name
        elif name.endswith("qkv_proj.weight"):
            qkv = one.get_submodule(name.rsplit(".", 1)[0])
            rq, rkv = qkv.q_size // 2, qkv.kv_size // 2
            want = torch.cat([p[:rq] for p in parts] + [p[rq:rq + rkv] for p in parts] + [p[rq + rkv:] for p in parts])
            assert torch.equal(want, full), name
        else:  # per-head parameters (IQuest's gates), biases of sharded outputs
            assert torch.equal(torch.cat(parts), full), name


def test_tp_keeps_depths_prefix_cache_samples_and_retraction():
    cfg = _cfg("ouro")
    kw = dict(max_loops=3, num_loops=3)
    one, two = strong_engine("ouro", cfg, **kw, **CPU), strong_engine("ouro", cfg, tp_size=2, **kw, **CPU)
    # requests of different depths in one batch
    prompts, depths = random_prompts(6, 4, 10, seed=2), [1, 3, 2, 3, 1, 2]
    sp = [_greedy(6, num_loops=d) for d in depths]
    assert _close(two.generate(input_ids=prompts, sampling_params=sp), one.generate(input_ids=prompts, sampling_params=sp), 1e-4)
    # the prefix cache: the second run of a prompt reuses its KV, on every rank
    prompt = random_prompts(1, 24, 24, seed=3)[0]
    first = two.generate(input_ids=prompt, sampling_params=_greedy(4))
    again = two.generate(input_ids=prompt, sampling_params=_greedy(4))
    assert again["meta_info"]["cached_tokens"] >= len(prompt) - 1 and again["output_ids"] == first["output_ids"]
    assert first["output_ids"] == one.generate(input_ids=prompt, sampling_params=_greedy(4))["output_ids"]
    # n samples share the prompt
    outs = two.generate(input_ids=random_prompts(1, 40, 40, seed=21)[0], sampling_params={**_greedy(6), "n": 4})
    assert len({tuple(o["output_ids"]) for o in outs}) == 1 and sorted(o["meta_info"]["cached_tokens"] for o in outs)[1] > 0
    assert _tables_mirrored(two)
    # a small KV pool: retraction and re-prefill give the same tokens
    prompts = random_prompts(8, 6, 12, seed=4)
    ref = strong_engine("ouro", cfg, max_total_tokens=4096, **CPU).generate(input_ids=prompts, sampling_params=_greedy(16))
    small = strong_engine("ouro", cfg, tp_size=2, max_total_tokens=160, chunked_prefill_size=16,
                          schedule_conservativeness=0.0, **CPU)
    out = small.generate(input_ids=prompts, sampling_params=_greedy(16))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref] and small.scheduler.num_retractions > 0
    assert _tables_mirrored(small)


@pytest.mark.parametrize("arch,kw", [("ouro", dict(kv_policy="last_loop")), ("iquest", {}), ("nanbeige", dict(page_size=4)),
                                     ("iquest", dict(disable_windowed_kv=True))])
def test_tp_keeps_kv_policies_windowed_families_and_pages(arch, kw):
    cfg = _cfg(arch)
    prompts = random_prompts(5, 6, 30, seed=7)
    ref = strong_engine(arch, cfg, **kw, **CPU).generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine(arch, cfg, tp_size=2, **kw, **CPU)
    assert _close(engine.generate(input_ids=prompts, sampling_params=_greedy(10)), ref, 1e-4)
    assert _tables_mirrored(engine)


@pytest.mark.parametrize("arch", ARCHS)
def test_tp_mixed_steps_match_one_device(arch):
    """Mixed steps with tensor parallelism (eager on the CPU): the arrivals ride in decode steps as
    on one device, with the same tokens and log-probabilities within float32 summation error."""
    from test_layer_split import _arrivals

    cfg = _cfg(arch)
    prompts, late = random_prompts(2, 5, 20, seed=21), random_prompts(4, 5, 30, seed=22)
    kw = dict(prefill_mixed_step=True, prefill_mixed_share=1e9)
    ref, sch_ref = _arrivals(strong_engine(arch, cfg, **kw, **CPU), prompts, _greedy(10), late)
    out, sch = _arrivals(strong_engine(arch, cfg, tp_size=2, **kw, **CPU), prompts, _greedy(10), late)
    assert sch.num_mixed_steps == sch_ref.num_mixed_steps > 0
    assert [ids for ids, _ in out] == [ids for ids, _ in ref]
    assert max(abs(p - q) for (_, a), (_, b) in zip(out, ref) for p, q in zip(a, b)) < 1e-4


def test_tp_refuses_what_it_does_not_cover():
    with pytest.raises(NotImplementedError, match="does not support tensor parallelism"):
        strong_engine("dory", CONFIGS["dory"](), tp_size=2, **CPU)
    with pytest.raises(NotImplementedError, match="layer split"):
        strong_engine("ouro", _cfg("ouro"), tp_size=2, device_map="cpu,cpu")
    with pytest.raises(NotImplementedError, match="speculative"):
        strong_engine("ouro", _cfg("ouro"), tp_size=2, speculative_algorithm="lflash",
                      speculative_draft_model_path="/nowhere", **CPU)
    with pytest.raises(ValueError, match="cannot be shared out"):
        strong_engine("ouro", _cfg("ouro"), tp_size=3, **CPU)  # 4 heads
    with pytest.raises(ValueError, match="names 3 devices"):
        strong_engine("ouro", _cfg("ouro"), tp_size=2, tp_devices="cpu,cpu,cpu")
    with pytest.raises(ValueError, match="tp_size"):
        strong_engine("ouro", _cfg("ouro"), tp_size=0, **CPU)
    # every rank reads the weights: an iterator that can be read once is named, not half-loaded
    engine = strong_engine("ouro", _cfg("ouro"), tp_size=2, **CPU)
    with pytest.raises(TypeError, match="iterated again"):
        engine.runner.model.load_weights(iter(checkpoint_for("ouro", _cfg("ouro")).items()))


def test_tp_loop_runner_runs_whole_forwards_only():
    """With tensor parallelism the engine's loop runner runs whole forwards on every rank; the entry points that would
    run on rank 0 alone (a forward a loop at a time, resuming after the first loops, loop ranges, depth graphs' masked
    loops) raise, and a refill forward is not cut into pieces."""
    from conftest import build_forward_batch
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = strong_engine("ouro", _cfg("ouro"), tp_size=2, **CPU)
    r = engine.runner
    prompt = random_prompts(1, 8, 9, seed=6)[0]
    req = Req(rid="probe", origin_input_ids=list(prompt), sampling_params=SamplingParams(), num_loops=r.default_loops,
              kv_policy=r.runtime.kv_policy)
    req.req_pool_idx = r.req_to_token_pool.alloc()
    fb = build_forward_batch(r, ForwardMode.EXTEND, [req], [list(prompt)])
    assert r.default_loops >= 2 and r.prefill_pieces(fb) is None
    lr, m = r.loop_runner, r.model
    for call, what in ((lambda: lr.run_range(m, fb, {}, 0, 1), "a loop at a time"),
                       (lambda: lr.run_from(m, fb, {}, 1), "automatic depth"),
                       (lambda: lr.run_loops(m, fb, 0, 1), "speculative"),
                       (lambda: lr.run_masked(m, fb, [fb], None), "depth graphs")):
        with pytest.raises(NotImplementedError, match=what):
            call()


def test_one_and_several_ranks_share_a_process():
    """Sharded layers remember their rank and group: nothing global is left behind."""
    from simpleloop.distributed import parallel_state

    cfg = _cfg("nanbeige")
    prompts = random_prompts(3, 5, 20, seed=5)
    before = strong_engine("nanbeige", cfg, **CPU).generate(input_ids=prompts, sampling_params=_greedy(6))
    two = strong_engine("nanbeige", cfg, tp_size=2, **CPU)
    assert (parallel_state.get_tp_rank(), parallel_state.get_tp_size(), parallel_state.get_tp_group()) == (0, 1, None)
    after = strong_engine("nanbeige", cfg, **CPU)
    assert after.runner.tp is None and _ids_and_logprobs(after.generate(input_ids=prompts, sampling_params=_greedy(6))) == \
        _ids_and_logprobs(before)
    assert _close(two.generate(input_ids=prompts, sampling_params=_greedy(6)), before, 1e-4)


def test_a_failing_rank_raises_and_the_engine_goes_on():
    cfg = _cfg("nanbeige")
    engine = strong_engine("nanbeige", cfg, tp_size=2, disable_radix_cache=True, **CPU)
    runner = engine.runner
    prompts = random_prompts(2, 8, 20, seed=4)
    ref = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
    for rank in (1, 0):
        layer = runner.tp.models[rank].model.layers[1]

        def bad(*args, **kwargs):
            raise RuntimeError(f"rank {rank} fails")

        layer.forward = bad
        with pytest.raises(RuntimeError, match=f"rank {rank} fails"):
            engine.generate(input_ids=prompts[0], sampling_params=_greedy(2))
        del layer.forward
    # a rank that runs another program than its peers (one all-reduce fewer) is named
    mlp = runner.tp.models[1].model.layers[3].mlp.down_proj
    mlp.tp_group = None
    with pytest.raises(RuntimeError, match="different programs"):
        runner.loop_runner.run(runner.model, _one_batch(engine, prompts[0]))
    mlp.tp_group = runner.tp
    assert _ids_and_logprobs(strong_engine("nanbeige", cfg, tp_size=2, disable_radix_cache=True, **CPU).generate(
        input_ids=prompts, sampling_params=_greedy(6))) == _ids_and_logprobs(ref)


# ------------------------------------------------------------ two real devices
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device beside the CPU")
@pytest.mark.parametrize("devices", ["cpu,mps", "mps,cpu"])
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_across_cpu_and_mps(arch, devices):
    cfg = _cfg(arch)
    prompts = random_prompts(5, 5, 30, seed=3)
    one = strong_engine(arch, cfg, **CPU)
    ref = one.generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine(arch, cfg, tp_size=2, tp_devices=devices)
    assert [str(p.k_buffers[0].device.type) for p in engine.runner.tp.kv_pools] == devices.split(",")
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(10))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert (full_logits(engine, prompts[0]) - full_logits(one, prompts[0])).abs().max() < 5e-4
    assert _tables_mirrored(engine)


# ------------------------------------------------------------------------ CUDA
def _kcfg(arch):
    return CONFIGS[arch](num_hidden_layers=4, **KERNEL_SHAPES[arch])


@cuda
@pytest.mark.parametrize("protocol", ["push", "lamport", "lamport-pdl"])
@pytest.mark.parametrize("ranks", [2, 3, 4])
def test_allreduce_kernel_adds_in_rank_order_and_rounds_once(ranks, protocol):
    """The kernels by themselves, the ranks on one GPU with a stream each: every rank ends with
    the fp32 sum in rank order rounded once, for 16-byte packets and for odd sizes (which the
    Lamport protocol leaves to the push kernel); a rank whose peers never come is let go by
    ``release``."""
    from simpleloop.kernels.tp_allreduce import AllReduce

    dev = torch.device("cuda:0")
    ar = AllReduce([dev] * ranks, 64 * 1024, lamport_elements=0 if protocol == "push" else None,
                   pdl=protocol == "lamport-pdl")
    assert bool(ar.lcap) == (protocol != "push")
    streams = [torch.cuda.Stream(device=dev) for _ in range(ranks)]

    def run(xs):
        outs = []
        for r, x in enumerate(xs):
            with torch.cuda.stream(streams[r]):
                outs.append(ar.reduce(r, x.clone()))
        torch.cuda.synchronize()
        return outs

    calls = 0
    for shape in ((1, 256), (3, 7), (64, 1024), (5, 2048)):
        for _ in range(3):  # consecutive calls alternate the inbox buffers
            xs = [(torch.randn(shape, device=dev) * 10 ** r).to(torch.bfloat16) for r in range(ranks)]
            acc = xs[0].float()
            for x in xs[1:]:
                acc = acc + x.float()
            want = acc.to(torch.bfloat16)
            assert all(torch.equal(o, want) for o in run(xs)), shape
            calls += 1
    assert ar.calls() == [calls] * ranks
    with torch.cuda.stream(streams[0]):
        ar.reduce(0, torch.ones(1, 16, dtype=torch.bfloat16, device=dev))  # no peer launches this call
    ar.release()
    assert ar.calls() == [0] * ranks
    xs = [torch.full((2, 64), float(r + 1), dtype=torch.bfloat16, device=dev) for r in range(ranks)]
    assert all(torch.equal(o, torch.full_like(o, sum(range(1, ranks + 1)))) for o in run(xs))


@cuda
@pytest.mark.parametrize("protocol", ["push", "lamport", "lamport-cluster"])
@pytest.mark.parametrize("ranks", [2, 4])
def test_allreduce_add_norm_kernel(ranks, protocol, monkeypatch):
    """The all-reduce fused with the residual add and RMSNorm: residual_out is the bf16 all-reduce
    output plus the residual, rounded once (exact); norm_out is FlashInfer's fused_add_rmsnorm of
    those inputs up to the order of the row's sum (one rounding step). Interleaved with plain
    all-reduces: the two share the call sequence (the Lamport kernels split a row over several
    CTAs: every one of them computes the row's norm alike; with ``lamport-cluster`` they form a
    thread-block cluster and add their shares' sums of squares over distributed shared memory)."""
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels import tp_allreduce
    from simpleloop.kernels.tp_allreduce import AllReduce

    monkeypatch.setattr(tp_allreduce, "CLUSTER_MIN_RANKS", 2 if protocol == "lamport-cluster" else 0)
    dev = torch.device("cuda:0")
    ar = AllReduce([dev] * ranks, 256 * 5120, lamport_elements=0 if protocol == "push" else None)
    assert ar.cluster == (protocol == "lamport-cluster")
    if ar.cluster:
        assert all(ar.cluster_split(rows) > 0 for rows in (1, 3, 7, min(256, ar.max_fused_rows)))
    streams = [torch.cuda.Stream(device=dev) for _ in range(ranks)]
    assert ar.max_fused_rows >= 256 // ranks  # (every rank's CTAs of a call resident on the one GPU)
    with pytest.raises(ValueError, match="rows"):
        ar.reduce_add_norm(0, torch.zeros(ar.max_fused_rows + 1, 64, dtype=torch.bfloat16, device=dev),
                           torch.zeros(ar.max_fused_rows + 1, 64, dtype=torch.bfloat16, device=dev),
                           torch.ones(64, dtype=torch.bfloat16, device=dev), 1e-6)
    for rows, hidden in ((1, 5120), (7, 2048), (min(256, ar.max_fused_rows), 5120), (3, 3072)):
        g = torch.Generator().manual_seed(rows * hidden)
        xs = [torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev) for _ in range(ranks)]
        res = torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev)
        w = (1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).to(dev)
        acc = xs[0].float()
        for x in xs[1:]:
            acc = acc + x.float()
        a = acc.to(torch.bfloat16)
        want_norm, want_res = a.clone(), res.clone()
        fused_add_rmsnorm(want_norm, want_res, w, 1e-6)
        outs = []
        for r in range(ranks):
            with torch.cuda.stream(streams[r]):
                outs.append(ar.reduce_add_norm(r, xs[r], res, w, 1e-6))
        plain = []
        for r in range(ranks):  # a plain all-reduce right after: the shared call sequence
            with torch.cuda.stream(streams[r]):
                plain.append(ar.reduce(r, xs[r].clone()))
        torch.cuda.synchronize()
        for n, ro in outs:
            assert torch.equal(ro, want_res)
            assert (n.float() - want_norm.float()).abs().max() <= 2 ** -7 * want_norm.float().abs().max()
            assert torch.equal(n, outs[0][0])  # every rank the same bits
        assert all(torch.equal(p, a) for p in plain)


@cuda
@pytest.mark.parametrize("ranks", [2, 4])
def test_allreduce_sandwich_norm_kernel(ranks):
    """The all-reduce fused with a sandwich norm (Ouro: the inner RMSNorm, the residual add, the next RMSNorm):
    against the all-reduce followed by ``triton_ops.rms_add_rms`` (the unfused path), within one bf16 rounding
    step (the row sums are taken in another order); every rank the same bits."""
    from simpleloop.kernels.tp_allreduce import AllReduce
    from simpleloop.kernels.triton_ops import rms_add_rms

    dev = torch.device("cuda:0")
    ar = AllReduce([dev] * ranks, 64 * 5120)
    streams = [torch.cuda.Stream(device=dev) for _ in range(ranks)]
    for rows, hidden in ((1, 2048), (16, 2048), (7, 5120), (min(64, ar.max_fused_rows), 2048)):
        g = torch.Generator().manual_seed(rows * hidden + 1)
        xs = [torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev) for _ in range(ranks)]
        res = torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev)
        w1, w2 = ((1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).to(dev) for _ in range(2))
        acc = xs[0].float()
        for x in xs[1:]:
            acc = acc + x.float()
        want_norm, want_res = rms_add_rms(acc.to(torch.bfloat16), res.clone(), w1, 1e-6, w2, 1e-5)
        assert ar.fuses_sandwich(xs[0])
        torch.cuda.synchronize()
        outs = []
        for r in range(ranks):
            with torch.cuda.stream(streams[r]):
                outs.append(ar.reduce_add_norm2(r, xs[r], res, w1, 1e-6, w2, 1e-5))
        torch.cuda.synchronize()
        for n, ro in outs:
            assert (ro.float() - want_res.float()).abs().max() <= 2 ** -7 * want_res.float().abs().max()
            assert (n.float() - want_norm.float()).abs().max() <= 2 ** -7 * want_norm.float().abs().max()
            assert torch.equal(n, outs[0][0]) and torch.equal(ro, outs[0][1])


@cuda
@pytest.mark.parametrize("ranks", [2, 3])
def test_lamport_allreduce_negative_zero_and_stage_reuse(ranks):
    """The Lamport protocol marks an empty slot with bf16 -0.0: partials holding -0.0 (alone or on
    every rank) still sum right (sent as +0.0: equal values), and the three stages of a slot are
    emptied and reused across calls of changing sizes, plain and fused, without a stale element
    passing for a new one."""
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels.tp_allreduce import AllReduce

    dev = torch.device("cuda:0")
    hidden = 1024
    ar = AllReduce([dev] * ranks, 64 * hidden)
    assert ar.lcap >= 64 * hidden
    streams = [torch.cuda.Stream(device=dev) for _ in range(ranks)]
    g = torch.Generator().manual_seed(7)
    for call, rows in enumerate((1, 64, 3, 2, 64, 1, 17, 64, 5, 1, 2, 3)):
        xs = [torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev) for _ in range(ranks)]
        for r, x in enumerate(xs):
            x.view(-1)[r::5] = -0.0
            x.view(-1)[::7] = -0.0  # -0.0 on every rank at these places
        acc = xs[0].float()
        for x in xs[1:]:
            acc = acc + x.float()
        want = acc.to(torch.bfloat16)
        if call % 2:
            res = torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev)
            w = (1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).to(dev)
            want_norm, want_res = want.clone(), res.clone()
            fused_add_rmsnorm(want_norm, want_res, w, 1e-6)
            torch.cuda.synchronize()
            outs = []
            for r in range(ranks):
                with torch.cuda.stream(streams[r]):
                    outs.append(ar.reduce_add_norm(r, xs[r], res, w, 1e-6))
            torch.cuda.synchronize()
            for n, ro in outs:
                assert torch.equal(ro, want_res), (call, rows)
                assert (n.float() - want_norm.float()).abs().max() <= 2 ** -7 * want_norm.float().abs().max()
                assert torch.equal(n, outs[0][0])
        else:
            torch.cuda.synchronize()
            outs = []
            for r in range(ranks):
                with torch.cuda.stream(streams[r]):
                    outs.append(ar.reduce(r, xs[r].clone()))
            torch.cuda.synchronize()
            assert all(torch.equal(o, want) for o in outs), (call, rows)
    assert ar.calls() == [12] * ranks


@cuda
@pytest.mark.parametrize("ranks", [3, 4])
def test_two_shot_allreduce(ranks, monkeypatch):
    """More than two ranks, larger partials: the two-shot kernel (chunk q of every partial summed by
    rank q, the sums sent to every peer) gives every rank the fp32 sum in rank order rounded once,
    the same bits everywhere; sizes that do not divide by the ranks, -0.0 in the data, stages reused
    with changing sizes, interleaved with one-shot calls below the threshold; a waiting rank is let
    go by ``release``."""
    from simpleloop.kernels import tp_allreduce
    from simpleloop.kernels.tp_allreduce import AllReduce

    monkeypatch.setattr(tp_allreduce, "TWO_SHOT_MIN_ELEMENTS", 4096)
    dev = torch.device("cuda:0")
    ar = AllReduce([dev] * ranks, 256 * 1024, lamport_elements=4096)
    assert ar.tcap >= 256 * 1024 and ar.tchunk * ranks >= ar.tcap
    streams = [torch.cuda.Stream(device=dev) for _ in range(ranks)]
    g = torch.Generator().manual_seed(11)
    kinds = []
    for n in (8192, 1024, 256 * 1024, 4096, 24 * 1000, 8, 77 * 1024, 256 * 1024 - 8, 2048):
        xs = [torch.randn(n, generator=g).to(torch.bfloat16).to(dev) for _ in range(ranks)]
        for r, x in enumerate(xs):
            x[r::9] = -0.0
            x[::13] = -0.0
        acc = xs[0].float()
        for x in xs[1:]:
            acc = acc + x.float()
        want = acc.to(torch.bfloat16)
        kinds.append(ar.protocol(n))
        torch.cuda.synchronize()
        outs = []
        for r in range(ranks):
            with torch.cuda.stream(streams[r]):
                outs.append(ar.reduce(r, xs[r].clone()))
        torch.cuda.synchronize()
        assert all(torch.equal(o, want) for o in outs), n
        assert all(torch.equal(o.view(torch.int16), outs[0].view(torch.int16)) for o in outs), n  # same bits
    assert kinds.count("two-shot") == 6 and kinds.count("lamport") == 3
    assert ar.calls() == [9] * ranks
    with torch.cuda.stream(streams[0]):
        ar.reduce(0, torch.ones(8192, dtype=torch.bfloat16, device=dev))  # no peer launches this call
    ar.release()
    assert ar.calls() == [0] * ranks
    xs = [torch.full((8192,), float(r + 1), dtype=torch.bfloat16, device=dev) for r in range(ranks)]
    outs = []
    for r in range(ranks):
        with torch.cuda.stream(streams[r]):
            outs.append(ar.reduce(r, xs[r]))
    torch.cuda.synchronize()
    assert all(torch.equal(o, torch.full_like(o, sum(range(1, ranks + 1)))) for o in outs)


@two_gpus
@pytest.mark.parametrize("by_row", [False, True])
def test_multicast_allreduce_kernel(by_row, monkeypatch):
    """The multicast two-shot all-reduce between two GPUs that share a multicast object (NVSwitch): plain, the fp32
    rank-order sum rounded once, on every rank; fused, the residual bit for bit and the norm within one rounding step of
    FlashInfer's fused_add_rmsnorm, the same bits on every rank. Over calls of changing shapes, kinds and stages (what
    a call empties is the previous call's), with one-shot calls between them (buffers and states of their own); each
    rank owning a segment of every row, or (``by_row``) whole rows."""
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels import tp_allreduce
    from simpleloop.kernels.tp_allreduce import AllReduce, Multicast

    devs = [torch.device("cuda:0"), torch.device("cuda:1")]
    if not Multicast.available(devs):
        pytest.skip("these devices share no multicast object")
    monkeypatch.setattr(tp_allreduce, "MC_MIN_RANKS", 2)
    monkeypatch.setattr(tp_allreduce, "MC_MIN_ROWS", 1)
    monkeypatch.setattr(tp_allreduce, "MC_BY_ROW_MIN_RANKS", 2 if by_row else 99)
    ar = AllReduce(devs, 256 * 5120, lamport_elements=256 * 5120)
    assert ar.mcap and ar.mcast is not None
    g = torch.Generator().manual_seed(7)

    def sync():
        for d in devs:
            torch.cuda.synchronize(d)

    for k, (rows, hidden, fused) in enumerate(((64, 5120, True), (1, 5120, True), (256, 5120, False), (3, 2048, True),
                                               (64, 5120, False), (33, 5120, True), (2, 5120, True), (128, 3072, True),
                                               (1, 5120, False), (64, 5120, True))):
        xs = [(torch.randn(rows, hidden, generator=g) * (r + 1)).to(torch.bfloat16) for r in range(2)]
        for r, x in enumerate(xs):
            x.view(-1)[r::97] = -0.0
        want = (xs[0].float() + xs[1].float()).to(torch.bfloat16)
        xd = [x.to(d) for x, d in zip(xs, devs)]
        assert ar.mc_ok(xd[0])
        if fused:
            res = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
            w = (1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16)
            want_norm, want_res = want.clone().to(devs[0]), res.clone().to(devs[0])
            fused_add_rmsnorm(want_norm, want_res, w.to(devs[0]), 1e-6)
            outs = [ar.reduce_add_norm(r, xd[r], res.to(d), w.to(d), 1e-6) for r, d in enumerate(devs)]
            sync()
            for n, ro in outs:
                assert torch.equal(ro.cpu(), want_res.cpu()), k
                assert (n.cpu().float() - want_norm.cpu().float()).abs().max() <= 2 ** -7 * want_norm.float().abs().max().cpu()
                assert torch.equal(n.cpu(), outs[0][0].cpu()), k  # every rank the same bits
        else:
            outs = [ar.reduce(r, xd[r].clone()) for r in range(2)]
            sync()
            assert all(torch.equal(o.cpu(), want) for o in outs), k
        if k % 3 == 0:  # a one-shot call between them
            ys = [x[:1, :64].contiguous() for x in xd]
            outs = [ar._reduce(r, ys[r].clone(), None, "lamport") for r in range(2)]
            sync()
            assert all(torch.equal(o.cpu(), (ys[0].float().cpu() + ys[1].float().cpu()).to(torch.bfloat16)) for o in outs)
    calls = ar.calls()
    assert calls[0] == calls[1] > 0


@cuda
def test_add_add_norm_kernel():
    """The overlapped all-reduce's sum taken by the norm: own + inbox in rank order (fp32, rounded),
    + residual (exact), RMSNorm up to the order of the row's sum."""
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels.tp_allreduce import AllReduce

    dev = torch.device("cuda:0")
    ar = AllReduce([dev, dev], 64)
    for rows, hidden in ((1, 5120), (300, 2048), (2049, 5120)):
        g = torch.Generator().manual_seed(rows)
        a, b, res = (torch.randn(rows, hidden, generator=g).to(torch.bfloat16).to(dev) for _ in range(3))
        w = (1 + 0.1 * torch.randn(hidden, generator=g)).to(torch.bfloat16).to(dev)
        s = (a.float() + b.float()).to(torch.bfloat16)
        want_norm, want_res = s.clone(), res.clone()
        fused_add_rmsnorm(want_norm, want_res, w, 1e-6)
        for own, inbox, own_first in ((a, b, True), (b, a, False)):
            n, r = ar.add_add_norm(own, inbox, own_first, res, w, 1e-6)
            torch.cuda.synchronize()
            assert torch.equal(r, want_res)
            assert (n.float() - want_norm.float()).abs().max() <= 2 ** -7 * want_norm.float().abs().max()


def _oracle(engine, prompts, out):
    """(mean |log-probability - the uncached oracle's|, argmax agreement) of served outputs."""
    from test_cuda import _oracle_error

    return _oracle_error(engine, prompts, [{"output_ids": ids, "meta_info": {"output_token_logprobs": lp}} for ids, lp in out])


def _tp_graph_case(arch, backend, devices):
    """A tensor-parallel engine with CUDA graphs serving an offline batch and requests that
    arrive while others decode (padded decode graphs, prefill graphs, interleaving): what the
    graphs hold, and the served outputs as close to the engine's own uncached oracle as the
    one-device engine's are to its own. (These models amplify bf16 rounding: the workload's
    tokens differ between any two numeric paths, so each path is held to its own oracle.)"""
    cfg = _kcfg(arch)
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    kw = dict(attention_backend=backend, **BF16)
    gemm.base_choices_only()  # (the reference makes the GEMM choice the tensor-parallel engine makes)
    one = strong_engine(arch, cfg, **kw)
    err_one, agree_one = _oracle(one, prompts + late, _serve(one, prompts, late, _greedy(12)))
    engine = strong_engine(arch, cfg, tp_size=2, tp_devices=devices, **kw)
    gr, tp = engine.runner.graph_runner, engine.runner.tp
    # (no side stream, and no mixed graphs instead of it: those are single-device)
    assert gr is not None and gr.side_stream is None and not gr.mixed_ok and tp.kernel is not None
    out = _serve(engine, prompts, late, _greedy(12))
    graph = next(iter(gr.graphs.values()))[0]
    assert len(graph.graphs) == 2 and graph.mirrors and gr.prefill_replays > 0
    calls = tp.kernel.calls()
    assert calls[0] == calls[1] > 0  # every all-reduce of a rank met its peer's
    assert _tables_mirrored(engine)
    err, agree = _oracle(engine, prompts + late, out)
    assert err <= 1.5 * err_one + 0.01 and agree >= agree_one - 0.1, (err, err_one, agree, agree_one)
    return engine, out


@two_gpus
@pytest.mark.parametrize("devices", ["cuda:0,cuda:1"])
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_graphs_match_eager_forwards(arch, devices):
    """The same shapes in both (a full graph batch, a prompt of a prefill bucket's length): what
    is left between graphs and eager forwards is what is left on one device. The all-reduce is
    the same arithmetic in both: the kernel, or on one GPU the host's sum in the kernel's order."""
    cfg = _kcfg(arch)
    kw = dict(tp_size=2, tp_devices=devices, **BF16)
    graphs, eager = strong_engine(arch, cfg, **kw), strong_engine(arch, cfg, disable_cuda_graph=True, **kw)
    prompts = random_prompts(4, 8, 20, seed=9)
    for p in (prompts, random_prompts(1, 64, 64, seed=12)[0]):
        a, b = graphs.generate(input_ids=p, sampling_params=_greedy(10)), eager.generate(input_ids=p, sampling_params=_greedy(10))
        a, b = (a, b) if isinstance(a, list) else ([a], [b])
        assert _close(a, b, 2e-2)
    assert graphs.runner.graph_runner.prefill_replays > 0 and eager.runner.tp.eager_runs > 0
    if devices == "cuda:0,cuda:1":  # eager forwards on two GPUs use the kernel too
        calls = eager.runner.tp.kernel.calls()
        assert calls[0] == calls[1] > 0


@two_gpus
@pytest.mark.parametrize("arch", ARCHS)
def test_overlapped_allreduce_of_eager_prefill(arch):
    """Large partials of eager forwards: the projection in pieces, each piece copied to the peer
    while the next is computed, the sums added by the last rank. Against the all-reduce kernel on
    the same engine: the same sum (rank 0 + rank 1 in fp32, rounded once); the pieces may round
    the projection differently from one GEMM (another kernel for fewer rows), so tokens are
    compared and log-probabilities within the graphs-against-eager tolerance."""
    cfg = CONFIGS[arch](num_hidden_layers=4, max_position_embeddings=8192, **KERNEL_SHAPES[arch])
    engine = strong_engine(arch, cfg, tp_size=2, tp_devices="cuda:0,cuda:1", disable_cuda_graph=True,
                           disable_radix_cache=True, chunked_prefill_size=4096, max_total_tokens=16384, **BF16)
    tp = engine.runner.tp
    tp.overlap_min_flop = 0  # (the tiny models' projections are short)
    prompts = random_prompts(6, 300, 700, seed=13)  # a prefill of a few thousand tokens: several pieces
    runs, errs = {}, {}
    for name, limit in (("kernel", 1 << 62), ("overlapped", 0), ("kernel again", 1 << 62), ("overlapped again", 0)):
        tp.overlap_min_bytes = limit
        before = tp.overlapped
        runs[name] = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
        assert (tp.overlapped > before) == (limit == 0)
    # each way as close to the engine's own uncached oracle as the other (the norm that takes the overlapped sum
    # reduces its rows in another order: these models amplify that until tokens part)
    for name in ("kernel", "overlapped"):
        out = [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in runs[name]]
        errs[name] = _oracle(engine, prompts, out)[0]
    assert errs["overlapped"] <= 1.5 * errs["kernel"] + 0.01, errs
    assert _ids_and_logprobs(runs["overlapped again"]) == _ids_and_logprobs(runs["overlapped"])
    assert _ids_and_logprobs(runs["kernel again"]) == _ids_and_logprobs(runs["kernel"])
    from simpleloop.distributed import tensor_parallel

    assert tensor_parallel.overlap_pieces(8192) == [4096, 2048, 1024, 512, 512]
    assert tensor_parallel.overlap_pieces(1000) == [1000] and sum(tensor_parallel.overlap_pieces(3001)) == 3001


@two_gpus
@pytest.mark.parametrize("arch", ARCHS)
def test_fused_allreduce_add_norm(arch, monkeypatch):
    """Decode-size partials go to the RMSNorm that takes them unsummed, and FlashInfer's
    all-reduce + residual add + RMSNorm runs as one kernel (Ouro's sandwich norms take the sum
    first). Against the same engine without the fusion: each within the bf16 envelope of its own
    uncached oracle, as close to it as the one-device engine is."""
    from simpleloop.distributed import tensor_parallel
    from simpleloop.kernels import tp_allreduce

    monkeypatch.setattr(tp_allreduce, "MC_MIN_RANKS", 99)  # (the one-shot kernels: the multicast one has a test of its own)
    cfg = _kcfg(arch)
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    kw = dict(attention_backend="trtllm" if _trtllm() else "flashinfer", tp_size=2, tp_devices="cuda:0,cuda:1", **BF16)
    gemm.base_choices_only()  # (the reference makes the GEMM choice the tensor-parallel engine makes)
    one = strong_engine(arch, cfg, attention_backend=kw["attention_backend"], **BF16)
    err_one, _ = _oracle(one, prompts + late, _serve(one, prompts, late, _greedy(12)))
    fused = strong_engine(arch, cfg, **kw)
    tp = fused.runner.tp
    assert tp.fuse_max_tokens > 0
    err_fused, agree = _oracle(fused, prompts + late, _serve(fused, prompts, late, _greedy(12)))
    calls = tp.kernel.calls()
    assert calls[0] == calls[1]
    # eager forwards: the last rank launches every rank's fused kernel (Ouro's sandwich norms: the kernel with
    # both norms)
    eager = strong_engine(arch, cfg, disable_cuda_graph=True, **kw)
    n0 = eager.runner.tp.fused
    eager.generate(input_ids=prompts[:2], sampling_params=_greedy(4))
    assert eager.runner.tp.fused > n0
    monkeypatch.setattr(tensor_parallel, "FUSE_MAX_TOKENS", 0)
    plain = strong_engine(arch, cfg, **kw)
    assert plain.runner.tp.fuse_max_tokens == 0
    err_plain, _ = _oracle(plain, prompts + late, _serve(plain, prompts, late, _greedy(12)))
    assert err_fused <= 1.5 * err_one + 0.01 and agree >= 0.8, (err_fused, err_one, err_plain)


@two_gpus
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_mixed_graphs(arch, backend):
    """Mixed steps on tensor-parallel CUDA graphs: a mixed graph per rank (the all-reduce kernels
    inside), every arrival rides in a decode step (the cost rule pinned), and the served outputs are
    as close to the engine's own uncached oracle as the one-device engine's with mixed steps."""
    from test_layer_split import _arrivals

    cfg = _kcfg(arch)
    prompts, late = random_prompts(2, 8, 40, seed=23), random_prompts(5, 20, 90, seed=24)
    kw = dict(attention_backend=backend, prefill_side_stream=False, prefill_mixed_step=True, prefill_mixed_share=1e9,
              max_running_requests=16, **BF16)
    one = strong_engine(arch, cfg, **kw)
    ref, _ = _arrivals(one, prompts, _greedy(12), late)
    err_one, agree_one = _oracle(one, prompts + late, ref)
    engine = strong_engine(arch, cfg, tp_size=2, tp_devices="cuda:0,cuda:1", **kw)
    gr, tp = engine.runner.graph_runner, engine.runner.tp
    assert gr.mixed_ok and engine.scheduler._mixed is gr and len(next(iter(gr.mixed_graphs.values())).graphs) == 2
    out, sch = _arrivals(engine, prompts, _greedy(12), late)
    assert gr.mixed_replays == sch.num_mixed_steps == len(late)
    calls = tp.kernel.calls()
    assert calls[0] == calls[1] > 0
    err, agree = _oracle(engine, prompts + late, out)
    assert err <= 1.5 * err_one + 0.01 and agree >= agree_one - 0.1, (err, err_one, agree, agree_one)


def _in_time(call, seconds=60):
    """``call`` on a thread of its own: its result or its exception, or "hangs" (the thread is left behind)."""
    import threading

    out = []

    def run():
        try:
            out.append(call())
        except BaseException as e:  # noqa: BLE001
            out.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    return out[0] if out else "hangs"


def test_an_interrupt_between_the_ranks_turns_leaves_an_engine_that_serves():
    """A KeyboardInterrupt wherever CPython runs signal handlers on the calling thread in ``tensor_parallel.py`` and in what it
    calls of the standard library (at a call, behind the call of a C function), once per place, during eager forwards (on the
    CPU, two ranks): the call ends, and the next one gives its tokens. (A rank's thread waited for a turn that never came, or
    for a lock that an interrupted method of ``threading.Condition`` or ``ThreadPoolExecutor`` had kept.)"""
    import sys

    engine = strong_engine("ouro", tp_size=2, disable_radix_cache=True)
    prompts, seen = random_prompts(3, 6, 12, seed=1), set()
    ref = _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy(4)))
    ours = lambda frame: frame is not None and frame.f_code.co_filename.endswith("tensor_parallel.py")  # noqa: E731

    def interrupted():
        hit = []

        def profile(frame, event, arg):
            key = (frame.f_code.co_filename, frame.f_code.co_name, frame.f_lineno, event)
            if not hit and event in ("call", "c_return") and key not in seen and (ours(frame) or ours(frame.f_back)):
                seen.add(key)
                hit.append(key)
                raise KeyboardInterrupt

        sys.setprofile(profile)
        try:
            engine.generate(input_ids=prompts, sampling_params=_greedy(4))
        except KeyboardInterrupt:
            pass
        finally:
            sys.setprofile(None)
        return hit

    while hit := _in_time(interrupted):
        assert isinstance(hit, list), (hit, sorted(seen, key=str)[-3:])
        out = _in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(4)))
        assert isinstance(out, list) and _ids_and_logprobs(out) == ref, (hit, out)
    assert len(seen) >= 15, seen


@two_gpus
@pytest.mark.parametrize("requests,wide", [(2, {}), (100, dict(hidden_size=5120, num_attention_heads=8, num_key_value_heads=2,
                                                               head_dim=64, intermediate_size=512, num_hidden_layers=2))],
                         ids=["narrow", "wide"])
def test_an_interrupt_between_the_ranks_graphs_leaves_an_engine_that_serves(requests, wide):
    """Rank 0's decode graph is launched and rank 1's is not (an interrupt in between): the many all-reduces of the graph
    are let go one after the other, the call ends, and the next one gives its tokens. Also where the kernels that wait hold
    every SM (100 rows of IQuest-40B's width)."""
    cfg = CONFIGS["iquest"](**wide) if wide else _kcfg("nanbeige")
    engine = strong_engine("iquest" if wide else "nanbeige", cfg, tp_size=2, tp_devices="cuda:0,cuda:1", max_running_requests=128,
                           disable_radix_cache=True, max_total_tokens=8192, max_context_len=256, **BF16)
    prompts, tp = random_prompts(requests, 8, 20, seed=4), engine.runner.tp
    ref = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
    replayed = tp.replayed
    for nth in (1, 3):
        left = [nth]

        def stopped(rank):
            if rank == 0:
                left[0] -= 1
                if left[0] == 0:
                    raise KeyboardInterrupt
            replayed(rank)

        tp.replayed = stopped
        assert isinstance(_in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(6))), KeyboardInterrupt)
        tp.replayed = replayed
        out = _in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(6)))
        assert isinstance(out, list) and _close(out, ref, 1e-6), out


def test_a_second_interrupt_in_the_release_loses_no_ranks_turn(monkeypatch):
    """A Ctrl-C between the starts of two ranks' threads, and another where the first is cleaned up: the thread that waits for
    the other rank is still found and stopped (the call before forgot it, and every later one waited for it)."""
    import time

    from simpleloop.distributed import tensor_parallel

    engine = strong_engine("ouro", tp_size=2, disable_radix_cache=True)
    prompts = random_prompts(3, 6, 12, seed=1)
    ref = _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy(4)))
    start, fail, hits = tensor_parallel._Worker.start, tensor_parallel._Turns.fail, []

    def second_rank_not_started(self, call):
        if self is engine.runner.tp._workers[1] and not hits:
            turns, end = engine.runner.tp._turns, time.time() + 30
            while not (turns.calls[0] and turns.go[0].locked()) and time.time() < end:  # (rank 0 waits for its next turn)
                time.sleep(1e-3)
            hits.append("start")
            raise KeyboardInterrupt
        return start(self, call)

    def interrupted(self):
        if hits == ["start"]:
            hits.append("fail")
            raise KeyboardInterrupt
        fail(self)

    monkeypatch.setattr(tensor_parallel._Worker, "start", second_rank_not_started)
    monkeypatch.setattr(tensor_parallel._Turns, "fail", interrupted)
    assert isinstance(_in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(4))), KeyboardInterrupt)
    assert hits == ["start", "fail"]
    out = _in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(4)))
    assert isinstance(out, list) and _ids_and_logprobs(out) == ref, out


@pytest.mark.parametrize("failed", [False, True], ids=["served", "failed"])
def test_a_dropped_engine_leaves_no_rank_threads_or_replicas(failed):
    """An engine that nobody holds any more goes, with the other ranks' weights, and its ranks' threads end: an idle thread keeps
    nothing of its last forward, one that failed included."""
    import gc
    import threading
    import weakref

    def ranks():
        return {t for t in threading.enumerate() if t.name.startswith("tp-rank")}

    def served():
        engine = strong_engine("ouro", tp_size=2, disable_radix_cache=True)
        prompts, tp = random_prompts(3, 6, 12, seed=1), engine.runner.tp
        engine.generate(input_ids=prompts, sampling_params=_greedy(4))
        if failed:
            tp.models[1].model.layers[1].forward = lambda *args, **kw: 1 / 0
            with pytest.raises(ZeroDivisionError):
                engine.generate(input_ids=prompts, sampling_params=_greedy(4))
        return weakref.ref(tp), weakref.ref(tp.models[1])

    before = ranks()
    refs = served()
    mine = ranks() - before
    assert len(mine) == 2
    gc.collect()
    assert [r() for r in refs] == [None, None]
    for thread in mine:
        thread.join(10)
        assert not thread.is_alive()


@two_gpus
def test_a_start_up_interrupted_between_the_ranks_launches_leaves_no_kernel_waiting(monkeypatch):
    """A Ctrl-C at start-up behind rank 0's launch of a kernel that waits for rank 1's: it is let go, and the next engine on the
    devices starts and serves (it waited for the device to be idle, for ever)."""
    from simpleloop.kernels.tp_allreduce import AllReduce

    cfg, prompts = _kcfg("nanbeige"), random_prompts(2, 8, 20, seed=4)
    build = lambda: strong_engine("nanbeige", cfg, tp_size=2, tp_devices="cuda:0,cuda:1", disable_cuda_graph=True, **BF16)  # noqa: E731
    ref = build().generate(input_ids=prompts, sampling_params=_greedy(6))
    for name in ("_reduce", "reduce", "reduce_add_norm"):  # (``_preload``'s, ``create_kernel``'s, ``create_fusion``'s)
        method = getattr(AllReduce, name)

        def stopped(self, r, *args, **kw):
            method(self, r, *args, **kw)
            raise KeyboardInterrupt

        with monkeypatch.context() as m:
            m.setattr(AllReduce, name, stopped)
            assert isinstance(_in_time(build), KeyboardInterrupt), name
        engine = _in_time(build)
        out = _in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(6)))
        assert isinstance(out, list) and _close(out, ref, 1e-6), (name, engine, out)


@two_gpus
def test_a_second_interrupt_while_waiting_kernels_are_let_go(monkeypatch):
    """A Ctrl-C between the ranks' launches at start-up, and one more in the release that lets the first rank's kernel go: it is let
    go all the same (nothing else ever would: the next engine on these devices waited for it)."""
    import threading

    from simpleloop.kernels.tp_allreduce import AllReduce

    cfg, prompts = _kcfg("nanbeige"), random_prompts(2, 8, 20, seed=4)
    build = lambda: strong_engine("nanbeige", cfg, tp_size=2, tp_devices="cuda:0,cuda:1", disable_cuda_graph=True, **BF16)  # noqa: E731
    ref = build().generate(input_ids=prompts, sampling_params=_greedy(6))
    reduce, join, hits = AllReduce.reduce, threading.Thread.join, []

    def launched(self, r, *args, **kw):
        out = reduce(self, r, *args, **kw)
        if not hits:
            hits.append("launch")
            raise KeyboardInterrupt
        return out

    def joined(self, timeout=None):
        if self.name == "tp-release" and hits == ["launch"]:
            hits.append("release")
            raise KeyboardInterrupt
        return join(self, timeout)

    monkeypatch.setattr(AllReduce, "reduce", launched)
    monkeypatch.setattr(threading.Thread, "join", joined)
    assert isinstance(_in_time(build), KeyboardInterrupt) and hits == ["launch", "release"]
    engine = _in_time(build)
    out = _in_time(lambda: engine.generate(input_ids=prompts, sampling_params=_greedy(6)))
    assert isinstance(out, list) and _close(out, ref, 1e-6), (engine, out)


@two_gpus
def test_a_failing_rank_does_not_leave_its_peer_waiting():
    """A rank that raises in an eager forward leaves its peer's all-reduce kernel waiting on the
    device: the error comes back, the kernel is let go, and the engine serves again."""
    cfg = _kcfg("nanbeige")
    engine = strong_engine("nanbeige", cfg, tp_size=2, tp_devices="cuda:0,cuda:1", disable_cuda_graph=True,
                           disable_radix_cache=True, **BF16)
    runner = engine.runner
    prompts = random_prompts(2, 8, 20, seed=4)
    ref = engine.generate(input_ids=prompts, sampling_params=_greedy(6))
    assert runner.tp.kernel.calls()[0] > 0
    layer = runner.tp.models[1].model.layers[1]  # rank 1 fails after both ranks have launched layer 0's all-reduces

    def bad(*args, **kwargs):
        raise RuntimeError("rank 1 fails")

    layer.forward = bad
    with pytest.raises(RuntimeError, match="rank 1 fails"):
        runner.loop_runner.run(runner.model, _one_batch(engine, prompts[0]))
    del layer.forward
    assert runner.tp.kernel.calls() == [0, 0]  # released and started again
    assert _close(engine.generate(input_ids=prompts, sampling_params=_greedy(6)), ref, 1e-6)


@cuda
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_ranks_on_one_gpu_run_eagerly(arch, backend, monkeypatch):
    """Ranks that share a GPU (tests): no CUDA graphs and no all-reduce kernel (two ranks'
    spinning kernels on one GPU beside the step's other kernels), the host's sum instead; the
    served outputs as close to the engine's own oracle as the one-device engine's are to its own.
    (cuBLAS for every GEMM: the small-M kernels are chosen by timing in each process, and Ouro's
    error crossed the bound with that choice once: 0.160 against 0.154.)"""
    from simpleloop.kernels import gemm

    monkeypatch.setattr(gemm, "_ENABLED", False)
    cfg = _kcfg(arch)
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    kw = dict(attention_backend=backend, **BF16)
    gemm.base_choices_only()  # (the reference makes the GEMM choice the tensor-parallel engine makes)
    one = strong_engine(arch, cfg, disable_cuda_graph=True, **kw)  # the same eager path on one device
    err_one, agree_one = _oracle(one, prompts + late, _serve(one, prompts, late, _greedy(12)))
    engine = strong_engine(arch, cfg, tp_size=2, tp_devices="cuda:0,cuda:0", **kw)
    assert engine.runner.graph_runner is None and engine.runner.tp.kernel is None
    err, agree = _oracle(engine, prompts + late, _serve(engine, prompts, late, _greedy(12)))
    assert err <= 1.5 * err_one + 0.01 and agree >= agree_one - 0.1, (err, err_one, agree, agree_one)
    assert _tables_mirrored(engine) and engine.runner.tp.eager_runs > 0


@two_gpus
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_error_within_bf16_envelope(arch):
    """Tensor parallelism adds the partial projections in another order than one GEMM does:
    the result must stay within the bf16 error envelope of the one-device engine (both against
    fp32), in a prefill and on the serving path (graphs, against the uncached oracle)."""
    from test_cuda import _serving_envelope, _vs_fp32

    cfg, prompt = _kcfg(arch), random_prompts(1, 40, 40, seed=5)[0]
    tp = dict(tp_size=2, tp_devices="cuda:0,cuda:1")
    kl_one, mean_one = _vs_fp32(arch, cfg, prompt, attention_backend="flashinfer")
    kl_tp, mean_tp = _vs_fp32(arch, cfg, prompt, attention_backend="flashinfer", **tp)
    assert kl_tp <= 1.5 * kl_one + 1e-4 and mean_tp <= 1.5 * mean_one + 1e-3, (kl_tp, kl_one, mean_tp, mean_one)
    prompts = random_prompts(3, 5, 30, seed=3)
    _serving_envelope(arch, cfg, prompts, _greedy(12), chunked_prefill_size=16, max_running_requests=8, **tp)


@two_gpus
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_graphs_across_two_gpus(arch, backend):
    engine, out = _tp_graph_case(arch, backend, "cuda:0,cuda:1")
    assert [p.k_buffers[0].device for p in engine.runner.tp.kv_pools] == engine.runner.tp.devices
    # the engine again: the same outputs, bit for bit (every choice is made the same way)
    cfg = _kcfg(arch)
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    again = strong_engine(arch, cfg, attention_backend=backend, tp_size=2, tp_devices="cuda:0,cuda:1", **BF16)
    assert _serve(again, prompts, late, _greedy(12)) == out


def _decode_arrivals(engine, prompts, sp, late, every=4):
    """``prompts`` at once, then each of ``late`` once ``every`` decode steps have been launched since the one before
    it arrived, with no prefill in flight and nothing waiting (the same moments whatever a slot's forwards are):
    outputs in order, every decode step's requests, and the scheduler. ``sp``: one request's sampling parameters, or a
    list of every one's."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    r, sch = engine.runner, engine.scheduler
    texts = list(prompts) + list(late)
    sps = sp if isinstance(sp, list) else [sp] * len(texts)
    reqs = [Req(rid=f"a{i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(c),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, (p, c) in enumerate(zip(texts, sps))]
    log, launch = [], sch._launch_decode

    def logged(batch, *a):
        log.append(tuple(q.rid for q in batch))
        return launch(batch, *a)

    sch._launch_decode = logged
    for q in reqs[: len(prompts)]:
        sch.add_request(q)
    pending, due = list(reqs[len(prompts):]), 0
    while pending or sch.has_work():
        # (or at once when nothing is left to do: stop tokens can end every request before the next one is due)
        if pending and (not sch.has_work() or (len(log) >= due and sch._inflight_prefill is None and not sch.waiting
                                               and sch.running)):
            sch.add_request(pending.pop(0))
            due = len(log) + every
        sch.step()
    sch.flush()
    return _ids_and_logprobs([engine._output(q) for q in reqs]), log, sch


@two_gpus
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("arch", ARCHS)
def test_split_slots_form_the_same_forwards(arch, tp, monkeypatch):
    """Loop-split slots (``prefill_split_loops``): prompts that arrive one by one while requests decode run as the two
    halves of their prefill graph with the owed decode step between them, on one GPU (side stream off) and on two
    tensor-parallel ranks (a graph per rank and piece, the loop state in a buffer per rank). Against the same engine
    without them: every decode step holds the same requests, and the outputs and log-probabilities are the same, bit
    for bit; also with stop tokens that fire: one that ends a request in the decode step between a slot's halves (it
    rides the next decode step, its token dropped, as without the split) and a split prompt's first token."""
    from simpleloop.model_executor import cuda_graph_runner

    monkeypatch.setattr(cuda_graph_runner, "SPLIT_MIN_TOKENS", 64)  # (the test's prompts: 64-128-token buckets)
    cfg = _kcfg(arch)
    prompts, late = random_prompts(3, 8, 40, seed=31), random_prompts(5, 64, 120, seed=32)
    kw = dict(prefill_side_stream=False, prefill_mixed_step=False, max_running_requests=16, **BF16)
    if tp > 1:
        kw.update(tp_size=tp, tp_devices="cuda:0,cuda:1")
    got, marks = {}, []
    for split in (False, True):
        engine = strong_engine(arch, cfg, prefill_split_loops=split, **kw)
        sch = engine.scheduler
        if split:  # (the decode steps launched before each first half: the next one runs between the halves)
            n, launch_dec, launch_split = [0], sch._launch_decode, sch._launch_split
            sch._launch_decode = lambda *a: (n.__setitem__(0, n[0] + 1), launch_dec(*a))[1]
            sch._launch_split = lambda *a: (marks.append((n[0], a[0][0].rid)), launch_split(*a))[1]
        out, log, sch = _decode_arrivals(engine, prompts, _greedy(12), late)
        gr = engine.runner.graph_runner
        got[split] = (out, log)
        if split:
            assert gr.split_graphs and sch.num_split_prefills == len(late) and gr.split_replays == len(late)
            if tp > 1:
                assert len(next(iter(gr.split_graphs.values()))[0].graphs) == 2
                calls = engine.runner.tp.kernel.calls()
                assert calls[0] == calls[1] > 0
        else:
            assert not gr.split_graphs and gr.prefill_replays >= len(late)
    assert got[True] == got[False]
    (out, log), first = got[True], len(prompts) + 1
    sps = [_greedy(12) for _ in out]
    sps[first]["stop_token_ids"] = [out[first][0][0]]  # (a late prompt: split, its first token a stop token)
    m, _rid = marks[0]
    for q in log[m]:  # a request whose token of the decode step between the first slot's halves stops it
        i = int(q[1:])
        at = 1 + sum(q in b for b in log[:m])
        ids = out[i][0]
        if i != first and at < len(ids) and ids[at] not in ids[:at]:
            sps[i]["stop_token_ids"] = [ids[at]]
            break
    else:
        pytest.fail("no request to stop between the halves")
    got, rode, splits = {}, [0], []
    for split in (False, True):
        engine = strong_engine(arch, cfg, prefill_split_loops=split, **kw)
        sch = engine.scheduler
        if split:
            end, launch_split = sch._end_riding, sch._launch_split
            sch._end_riding = lambda nxt: (rode.__setitem__(0, rode[0] + sum(
                1 for x in sch._riding.values() if nxt is not None and any(x is y for y in nxt.reqs))), end(nxt))[1]
            sch._launch_split = lambda *a: (splits.append(a[0][0].rid), launch_split(*a))[1]
        out, log, sch = _decode_arrivals(engine, prompts, sps, late)
        got[split] = (out, log)
        assert sch._riding is None and not sch.running
    assert got[True] == got[False]
    assert rode[0] >= 1 and len(got[True][0][first][0]) == 1 and f"a{first}" in splits
    # sampled requests: the engine's one generator is drawn from at each launch, the prompt's draw kept where a slot of
    # one graph takes it (``_launch_split``, ``_sampled``): the same samples and log-probabilities
    hot = [dict(_greedy(12), temperature=1.0, ignore_eos=True) for _ in got[True][0]]
    got = {}
    for split in (False, True):
        engine = strong_engine(arch, cfg, prefill_split_loops=split, **kw)
        out, log, sch = _decode_arrivals(engine, prompts, hot, late)
        got[split] = (out, log)
        assert (sch.num_split_prefills > 0) == split
    assert got[True] == got[False]


# ------------------------------------------------------- chunk graphs (multi-request prefill graphs)
def test_chunk_graph_rule():
    """``prefill_chunk_graph``: by the rule on with more than two tensor-parallel ranks, and on one device for a
    model whose eager prefill is launch-bound (``prefill_launch_bound``: Inkling 2 Mini); as asked otherwise, unless
    the engine cannot have them (another attention backend, a layer split, speculation). State slots (Inkling's conv
    windows) are no reason against them."""
    from types import SimpleNamespace

    from simpleloop.config.settings import Settings
    from simpleloop.model_executor.chunk_graph import resolve_chunk_graphs

    def runner(tp_size=1, want=None, split=None, state=None, spec=None, bound=False):
        return SimpleNamespace(args=SimpleNamespace(prefill_chunk_graph=want, speculative_algorithm=spec),
                               tp=SimpleNamespace(size=tp_size) if tp_size > 1 else None, split=split,
                               state_family=state or {}, settings=Settings(), attn_backend_name="x",
                               model=SimpleNamespace(prefill_launch_bound=bound))

    ok, other = SimpleNamespace(supports_chunk_graph=True), SimpleNamespace()
    assert not resolve_chunk_graphs(runner(), ok) and not resolve_chunk_graphs(runner(2), ok)
    for size in (3, 4, 8):
        r = runner(size)
        assert resolve_chunk_graphs(r, ok) and r.settings["prefill_chunk_graph"].source == "rule"
    for r in (runner(bound=True), runner(bound=True, state={3: 1})):
        assert resolve_chunk_graphs(r, ok) and r.settings["prefill_chunk_graph"].source == "rule"
        assert "launching its kernels" in r.settings["prefill_chunk_graph"].reason
    assert not resolve_chunk_graphs(runner(2, bound=True), ok)  # (two ranks: the tensor-parallel rule decides)
    r = runner(1, want=True)
    assert resolve_chunk_graphs(r, ok) and r.settings["prefill_chunk_graph"].source == "argument"
    assert resolve_chunk_graphs(runner(8, state={3: 1}), ok)
    assert not resolve_chunk_graphs(runner(8, want=False), ok) and not resolve_chunk_graphs(runner(want=False, bound=True), ok)
    for r, backend in ((runner(8), other), (runner(bound=True), other), (runner(4, spec="ngram"), ok),
                       (runner(1, want=True, split=object()), ok)):
        assert not resolve_chunk_graphs(r, backend) and r.settings["prefill_chunk_graph"].source == "fixed"


def _chunk_workload(engine):
    """Prefill forwards whose shapes are chunk-graph buckets exactly (chunked_prefill_size 64): two prompts of 32
    tokens, four of 16, a prompt of 128 (its second chunk behind the first), then a prefix-cache hit (its first 64
    tokens cached, 64 new). Served outputs of both rounds."""
    long = random_prompts(1, 128, 128, seed=41)[0]
    first = random_prompts(2, 32, 32, seed=42) + random_prompts(4, 16, 16, seed=43) + [long]
    hit = [long[:64] + random_prompts(1, 64, 64, seed=44)[0]]
    return [_ids_and_logprobs(engine.generate(input_ids=p, sampling_params=_greedy(8))) for p in (first, hit)]


def _chunk_engines(arch, **kw):
    cfg = _kcfg(arch)
    kw = dict(attention_backend="trtllm", chunked_prefill_size=64, prefill_side_stream=False, prefill_mixed_step=False,
              **BF16, **kw)
    return strong_engine(arch, cfg, prefill_chunk_graph=True, **kw), strong_engine(arch, cfg, prefill_chunk_graph=False, **kw)


@cuda
@pytest.mark.skipif(not _trtllm(), reason="chunk graphs: the trtllm-gen context kernel (sm100)")
@pytest.mark.parametrize("arch", ARCHS)
def test_chunk_graphs_are_eager_prefill_bit_for_bit(arch):
    """One GPU, chunk graphs asked for: prefill batches of several requests, the later chunk of a long prompt and a
    prefix-cache hit replay chunk graphs. Where a batch fills its token bucket exactly (the GEMMs see the same rows; the
    context kernel's larger grid and the empty requests only add CTAs without work) the outputs are the eager engine's,
    bit for bit."""
    graphs, eager = _chunk_engines(arch)
    chunk = graphs.runner.graph_runner.chunk
    assert chunk is not None and eager.runner.graph_runner.chunk is None
    assert chunk.tokens == [64] and chunk.reqs == [1, 4, 16] and len(chunk.graphs) == 3
    assert _chunk_workload(graphs) == _chunk_workload(eager)
    assert chunk.replays == 4  # 2 x 32, 4 x 16, the long prompt's second chunk, the cache hit
    assert graphs.runner.settings["prefill_chunk_graph"].source == "argument"


@two_gpus
@pytest.mark.skipif(not _trtllm(), reason="chunk graphs: the trtllm-gen context kernel (sm100)")
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_chunk_graphs_are_eager_prefill_bit_for_bit(arch):
    """Chunk graphs on two tensor-parallel ranks (a graph per rank, the all-reduce kernels inside): bit for bit the
    engine whose prefill forwards the rank threads launch eagerly (the same all-reduce kernels by size), where the
    batches fill their buckets; every rank's all-reduces met their peers'."""
    graphs, eager = _chunk_engines(arch, tp_size=2, tp_devices="cuda:0,cuda:1")
    gr, tp = graphs.runner.graph_runner, graphs.runner.tp
    assert gr.chunk is not None and len(next(iter(gr.chunk.graphs.values())).graphs) == 2
    eager_runs = eager.runner.tp.eager_runs
    assert _chunk_workload(graphs) == _chunk_workload(eager)
    assert gr.chunk.replays == 4 and eager.runner.tp.eager_runs - eager_runs >= 4
    calls = tp.kernel.calls()
    assert calls[0] == calls[1] > 0
    # padded batches (tokens and requests short of their buckets) stay within the serving envelope
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    gemm.base_choices_only()
    one = strong_engine(arch, _kcfg(arch), attention_backend="trtllm", **BF16)
    err_one, agree_one = _oracle(one, prompts + late, _serve(one, prompts, late, _greedy(12)))
    before = gr.chunk.replays
    out = _serve(graphs, prompts, late, _greedy(12))
    assert gr.chunk.replays > before
    err, agree = _oracle(graphs, prompts + late, out)
    assert err <= 1.5 * err_one + 0.01 and agree >= agree_one - 0.1, (err, err_one, agree, agree_one)


@two_gpus
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_cluster_kernel_in_the_engine(arch, monkeypatch):
    """The cluster variant of the fused all-reduce + residual add + RMSNorm (by default from three ranks on) in a
    two-rank engine, in its graphs and its eager forwards: the served outputs as close to the engine's own uncached
    oracle as the one-device engine's are to its own, every rank's calls met (Ouro's sandwich norms keep their kernel)."""
    from simpleloop.kernels import tp_allreduce

    monkeypatch.setattr(tp_allreduce, "CLUSTER_MIN_RANKS", 2)
    monkeypatch.setattr(tp_allreduce, "MC_MIN_RANKS", 99)  # (else decode partials take the multicast kernel)
    engine, _ = _tp_graph_case(arch, "trtllm" if _trtllm() else "flashinfer", "cuda:0,cuda:1")
    assert engine.runner.tp.kernel.cluster and engine.runner.tp.kernel._cluster_cap and not engine.runner.tp.kernel.mcap


def test_fusion_rule_by_rank_count():
    """Decode partials go to the norm unsummed (the fused all-reduce + add + norm) up to ``fuse_max_tokens`` rows: those
    the multicast kernel takes always; otherwise below the two-shot sizes with more than two ranks, and with more than
    four ranks only from ``FUSE_MIN_ROWS_MANY_RANKS`` rows on (fewer take the plain one-shot kernel and then the norm)."""
    from simpleloop.distributed import tensor_parallel as tpm

    class _Kernel:  # a multicast kernel that takes partials of 32 rows or more
        def mc_takes(self, rows, width):
            return rows >= 32 and width == 5120

    tp = object.__new__(tpm.TensorParallel)
    tp.fuse_max_tokens, tp.hidden = 256, 5120
    tp.size, tp.kernel = 8, _Kernel()
    assert tp.defers(torch.zeros(32, 5120, dtype=torch.bfloat16)) and tp.defers(torch.zeros(128, 5120, dtype=torch.bfloat16))
    assert not tp.defers(torch.zeros(16, 5120, dtype=torch.bfloat16))
    assert not tp.defers(torch.zeros(300, 5120, dtype=torch.bfloat16))  # (beyond fuse_max_tokens)
    tp.kernel = None
    m = tpm.FUSE_MIN_ROWS_MANY_RANKS
    for size, rows, want in ((2, 1, True), (2, 256, True), (4, 1, True), (4, 64, True), (4, 128, False), (8, 1, False),
                             (8, m - 1, False), (8, m, True), (8, 128, False)):
        tp.size = size
        assert tp.defers(torch.zeros(rows, 5120, dtype=torch.bfloat16)) is want, (size, rows)
    tp.size, tp.fuse_max_tokens = 8, 0
    assert not tp.defers(torch.zeros(64, 5120, dtype=torch.bfloat16))


@two_gpus
@pytest.mark.parametrize("arch", ARCHS)
def test_tp_multicast_kernel_in_the_engine(arch, monkeypatch):
    """The multicast two-shot all-reduce (by default from ``MC_MIN_RANKS`` ranks on, where the devices share a multicast
    object) in a two-rank engine, plain and fused with the residual add and RMSNorm, in its graphs and its eager forwards:
    the served outputs as close to the engine's own uncached oracle as the one-device engine's are to its own, every
    rank's calls met (Ouro's sandwich norms keep the one-shot kernel)."""
    from simpleloop.kernels import tp_allreduce
    from simpleloop.kernels.tp_allreduce import Multicast

    if not Multicast.available([torch.device("cuda:0"), torch.device("cuda:1")]):
        pytest.skip("these devices share no multicast object")
    monkeypatch.setattr(tp_allreduce, "MC_MIN_RANKS", 2)
    monkeypatch.setattr(tp_allreduce, "MC_MIN_ROWS", 1)
    engine, _ = _tp_graph_case(arch, "trtllm" if _trtllm() else "flashinfer", "cuda:0,cuda:1")
    kernel = engine.runner.tp.kernel
    assert kernel.mcap and int(kernel.mstate[0][0]) > 0 and int(kernel.mstate[0][0]) == int(kernel.mstate[1][0])
