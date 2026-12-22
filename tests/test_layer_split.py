"""Layer split (``device_map``): one model over several devices in one process.

* CPU: two or three *logical* devices (all of them the CPU) exercise everything but the
  copies: per-device tables, views, backends, norm weights and KV buffers. The split
  engine must reproduce the one-device engine bit for bit, with every scheduler feature.
* CPU + MPS, where there is an MPS device: two real devices (float32 kernels differ between
  them, so tokens are compared and logits within a tolerance).
* CUDA: decode and prefill graphs as chains of segments, on one GPU split in two (always)
  and on two GPUs (where there are two): bit for bit the one-device engine.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from conftest import CONFIGS, full_logits, random_prompts, strong_engine
from simpleloop.distributed.layer_split import (
    MirroredTable,
    balance_layers,
    first_fit,
    parse_device_map,
    plan_capacity,
)
from simpleloop.utils.hf_config import HFConfig

ROOT = Path(__file__).resolve().parents[1]
ARCHS = sorted(CONFIGS)  # ouro, nanbeige, iquest, dory
CPU = dict(device="cpu")  # the one-device reference of the CPU tests (the suite may run with a CUDA default)


def _greedy(n=8, **kw):
    return {"max_new_tokens": n, "temperature": 0.0, "return_logprob": True, **kw}


def _cfg(arch, layers=4, **kw):
    return CONFIGS[arch](**kw) if arch == "dory" else CONFIGS[arch](num_hidden_layers=layers, **kw)


def _ids_and_logprobs(outs):
    return [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in outs]


def _tables_mirrored(engine) -> bool:
    return all(torch.equal(t.as_subclass(torch.Tensor).cpu(), r.cpu())
               for t in engine.runner.req_to_token_pool.tables for r in t.__dict__["_replicas"])


# ------------------------------------------------------------------ the map
def test_device_map_specs():
    devs, ranges = parse_device_map("cpu,cpu")
    assert [str(d) for d in devs] == ["cpu", "cpu"] and ranges is None
    devs, ranges = parse_device_map("cuda:0=0-23, cuda:1=24-47")
    assert [str(d) for d in devs] == ["cuda:0", "cuda:1"] and ranges == [(0, 23), (24, 47)]
    for bad in ("cpu", "cpu=0-1,cpu"):
        with pytest.raises(ValueError):
            parse_device_map(bad)


def test_first_fit_fills_in_order_and_leaves_a_layer_for_every_device():
    assert first_fit([1, 1, 1, 1], [2.5, 10]) == [2, 2]
    assert first_fit([1, 1, 1, 1], [10, 10]) == [3, 1]  # the last device still gets one
    assert first_fit([3, 1], [2, 10]) is None  # the first layer does not fit the first device
    assert first_fit([1, 1, 1], [1, 1]) is None  # the last device overflows


def test_balance_maximizes_the_smallest_kv_pool():
    # 8 layers of 10 bytes and 1 byte of K/V per token; the home device holds 5 bytes more
    counts, tokens = balance_layers([10] * 8, [1.0] * 8, [0] * 8, 5, [100.0, 100.0], 2)
    assert counts == [4, 4] and tokens == pytest.approx(13.75)  # 5 + 40 + 4 x 13.75 = 100
    # a smaller second device takes fewer layers
    counts, tokens = balance_layers([10] * 8, [1.0] * 8, [0] * 8, 5, [100.0, 60.0, 80.0], 3)
    assert counts == [3, 2, 3] and all(c * 10 + c * tokens <= b + 1e-6 for c, b in zip(counts, [95, 60, 80]))
    # mem_fraction: K/V may take that share of what the weights leave
    _, half = balance_layers([10] * 8, [1.0] * 8, [0] * 8, 5, [100.0, 100.0], 2, frac=0.5)
    assert half == pytest.approx(13.75 / 2)
    # without budgets (CPU): the most even load at the given pool size
    counts, _ = balance_layers([10, 10, 10, 30], [1.0] * 4, [0] * 4, 0, None, 2, tokens=1)
    assert counts == [3, 1]
    with pytest.raises(RuntimeError, match="weights do not fit"):
        balance_layers([60] * 4, [1.0] * 4, [0] * 4, 0, [100.0, 100.0], 2)
    with pytest.raises(RuntimeError, match="max_total_tokens"):
        balance_layers([10] * 8, [1.0] * 8, [0] * 8, 5, [100.0, 100.0], 2, tokens=20)


def test_mirrored_table_writes_through_and_reads_plain():
    plain = torch.zeros(4, 8, dtype=torch.int64)
    rep = torch.zeros(4, 8, dtype=torch.int64)
    table = plain.as_subclass(MirroredTable)
    table.__dict__["_plain"], table.__dict__["_replicas"] = plain, [rep]
    rows, pos = torch.tensor([1, 1, 2]), torch.tensor([0, 1, 5])
    table[rows, pos] = torch.tensor([7, 8, 9])
    table[3, 2:5] = 4
    assert torch.equal(plain, rep) and plain[1, 1] == 8 and plain[3, 3] == 4
    got = table[rows, pos]
    assert type(got) is torch.Tensor and got.tolist() == [7, 8, 9]
    got[0] = 1  # a tensor read from a table is not a table
    assert plain[1, 0] == 7 and rep[1, 0] == 7


# ------------------------------------------------------- CPU, logical devices
@pytest.mark.parametrize("device_map", ["cpu,cpu", "cpu,cpu,cpu"])
@pytest.mark.parametrize("page_size", [1, 4])
def test_split_matches_one_device(arch, device_map, page_size):
    cfg = _cfg(arch)
    prompts = random_prompts(6, 5, 40, seed=3)
    kw = dict(chunked_prefill_size=16, page_size=page_size)
    ref = strong_engine(arch, cfg, **kw, **CPU).generate(input_ids=prompts, sampling_params=_greedy(12))
    engine = strong_engine(arch, cfg, device_map=device_map, **kw)
    split = engine.runner.split
    assert len(split.counts) == len(split.devices) and all(split.counts) and sum(split.counts) == len(split.layer_device)
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(12))
    assert _ids_and_logprobs(out) == _ids_and_logprobs(ref)
    assert torch.equal(full_logits(engine, prompts[0]), full_logits(strong_engine(arch, cfg, **kw, **CPU), prompts[0]))
    assert _tables_mirrored(engine)
    # every KV slot lives with its layer, and a norm has a weight per device
    kv_dev, _ = split.slot_devices(engine.runner.cache_layout)
    assert all(b.device == d for b, d in zip(engine.runner.kv_pool.k_buffers, kv_dev))
    assert all(len(m._split_weights) == len(split.devices) for m in split._norms)


def test_explicit_ranges_and_their_errors():
    cfg = _cfg("ouro", layers=4)
    prompts = random_prompts(3, 5, 20, seed=5)
    ref = strong_engine("ouro", cfg, **CPU).generate(input_ids=prompts, sampling_params=_greedy(6))
    engine = strong_engine("ouro", cfg, device_map="cpu=0-0,cpu=1-3")
    assert engine.runner.split.counts == [1, 3]
    assert _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy(6))) == _ids_and_logprobs(ref)
    with pytest.raises(ValueError, match="do not cover"):
        strong_engine("ouro", cfg, device_map="cpu=0-1,cpu=3-3")
    with pytest.raises(ValueError, match="cannot be split"):
        strong_engine("ouro", CONFIGS["ouro"](num_hidden_layers=2), device_map="cpu,cpu,cpu")


def test_split_keeps_depths_prefix_cache_samples_and_retraction():
    cfg = _cfg("ouro", layers=4)
    kw = dict(max_loops=3, num_loops=3)
    one, two = strong_engine("ouro", cfg, **kw, **CPU), strong_engine("ouro", cfg, device_map="cpu,cpu", **kw)
    # requests of different depths in one batch
    prompts, depths = random_prompts(6, 4, 10, seed=2), [1, 3, 2, 3, 1, 2]
    sp = [_greedy(6, num_loops=d) for d in depths]
    assert _ids_and_logprobs(two.generate(input_ids=prompts, sampling_params=sp)) == \
        _ids_and_logprobs(one.generate(input_ids=prompts, sampling_params=sp))
    # the prefix cache: the second run of a prompt reuses its KV, on every device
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
    small = strong_engine("ouro", cfg, device_map="cpu,cpu", max_total_tokens=160, chunked_prefill_size=16,
                          schedule_conservativeness=0.0)
    out = small.generate(input_ids=prompts, sampling_params=_greedy(16))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref] and small.scheduler.num_retractions > 0
    assert _tables_mirrored(small)


@pytest.mark.parametrize("arch,kw", [("ouro", dict(kv_policy="last_loop")), ("iquest", {}), ("dory", {}),
                                     ("iquest", dict(disable_windowed_kv=True))])
def test_split_keeps_kv_policies_and_windowed_families(arch, kw):
    cfg = _cfg(arch)
    prompts = random_prompts(5, 6, 30, seed=7)
    ref = strong_engine(arch, cfg, **kw, **CPU).generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine(arch, cfg, device_map="cpu,cpu", **kw)
    assert _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy(10))) == _ids_and_logprobs(ref)
    assert _tables_mirrored(engine)


def _arrivals(engine, prompts, sp, late):
    """``prompts`` at once, then each of ``late`` one step after the one before it, while requests
    decode: outputs in order, and the scheduler."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    r, sch = engine.runner, engine.scheduler
    reqs = [Req(rid=f"a{i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(sp), num_loops=r.default_loops,
                kv_policy=r.runtime.kv_policy) for i, p in enumerate(list(prompts) + list(late))]
    for q in reqs[: len(prompts)]:
        sch.add_request(q)
    sch.step()
    for q in reqs[len(prompts):]:
        sch.step()
        sch.add_request(q)
        while sch.waiting or sch._inflight_prefill is not None or sch._ride is not None:
            sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    return _ids_and_logprobs([engine._output(q) for q in reqs]), sch


def test_split_mixed_steps_match_one_device(arch):
    """Mixed steps (``prefill_mixed_step``) on a split: prompts that arrive while requests decode
    ride in decode steps, run eagerly here (no CUDA graphs on the CPU) through the split's hooks;
    the same tokens and log-probabilities as the one-device engine scheduled alike."""
    cfg = _cfg(arch)
    prompts, late = random_prompts(2, 5, 20, seed=21), random_prompts(4, 5, 30, seed=22)
    kw = dict(prefill_mixed_step=True, prefill_mixed_share=1e9)
    ref, sch_ref = _arrivals(strong_engine(arch, cfg, **kw, **CPU), prompts, _greedy(10), late)
    out, sch = _arrivals(strong_engine(arch, cfg, device_map="cpu,cpu", **kw), prompts, _greedy(10), late)
    assert sch.num_mixed_steps == sch_ref.num_mixed_steps > 0
    assert out == ref


def test_split_refuses_what_it_does_not_cover(monkeypatch):
    with pytest.raises(NotImplementedError, match="layer split"):
        strong_engine("ouro", _cfg("ouro"), device_map="cpu,cpu", speculative_algorithm="lflash",
                      speculative_draft_model_path="/nowhere")
    # a model outside the contract (its layers do more than the hooks cover) is named, not run
    from simpleloop.distributed import layer_split

    monkeypatch.setattr(layer_split, "SPLIT_MODELS", ("NanbeigeForCausalLM",))
    with pytest.raises(NotImplementedError, match="does not support a layer split"):
        strong_engine("ouro", _cfg("ouro"), device_map="cpu,cpu")
    assert strong_engine("nanbeige", _cfg("nanbeige"), device_map="cpu,cpu").runner.split is not None


def test_split_kv_budgets_pay_for_long_request_tables(monkeypatch):
    """Every device of a split holds a replica of the request tables: what a context past ``TABLE_MARGIN_CONTEXT``
    adds to them comes out of every device's KV budget, as it does on one device (``ModelRunner._kv_capacity``)."""
    from simpleloop.model_executor.model_runner import TABLE_MARGIN_CONTEXT

    engine = strong_engine("ouro", _cfg("ouro"), device_map="cpu,cpu", max_total_tokens=None)
    r, split = engine.runner, engine.runner.split
    free = 1 << 30
    monkeypatch.setattr(split, "_cuda", True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (free, 2 * free))
    frac, fams = r.args.mem_fraction_static, len(r.families)
    rows = {}
    for extra in (0, 4096):
        monkeypatch.setattr(r, "max_context_len", TABLE_MARGIN_CONTEXT + extra)
        rows[extra] = split.kv_capacity(r)[0]
        paid = (r.args.max_running_requests + 1) * extra * 8 * fams
        assert rows[extra] == int(min((free * frac - paid) // p for p in split.kv_bytes_per_token if p))
    assert rows[4096] < rows[0]



def test_split_kv_capacity_shares_the_budget_with_a_long_window(monkeypatch):
    """A layer split sizes its pools with the one-device rule on every device (``share_kv_budget``): with a window
    whose share is more rows than family 0 gets (here: a large running bound on a small budget), the windowed family
    and family 0 hold the same rows and the tightest device's budget is used up, instead of the window's clipped
    bytes staying unused."""
    from simpleloop.model_executor.model_runner import share_kv_budget

    engine = strong_engine("iquest", _cfg("iquest"), device_map="cpu,cpu", max_total_tokens=None, max_running_requests=4096)
    r, split = engine.runner, engine.runner.split
    free = 64 << 20
    monkeypatch.setattr(split, "_cuda", True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (free, 2 * free))
    n0, n1 = split.kv_capacity(r)
    assert len(r.families) == 2 and n1 == n0 > 1024
    budget = free * r.args.mem_fraction_static
    size = torch.empty((), dtype=r.dtype).element_size()
    kv_dev, _ = split.slot_devices(r.cache_layout)
    per = [[sum(r.cache_layout.slots[s].bytes_per_token(size) for s in f.kv_slots if kv_dev[s] == dev)
            for dev in split.devices] for f in r.families]
    used = [n0 * per[0][d] + n1 * per[1][d] for d in range(len(split.devices))]
    assert max(used) <= budget < max(used) + max(per[0][d] + per[1][d] for d in range(len(split.devices)))
    assert share_kv_budget([10 ** 9], per, [budget] * len(split.devices)) == n0


def test_balance_counts_a_window_at_most_at_the_pools_size():
    """``balance_layers(windowed=...)``: a windowed family's rows count at most at the pool's size (the engine never
    gives it more rows than family 0 has tokens), so a long window's full share (IQuest-Coder-V1-40B-Loop-Thinking:
    8192 tokens x 256 running requests) does not read as weights that do not fit."""
    weights, kv, win = [10] * 8, [1.0] * 8, [(10 ** 6, [1.0] * 8)]
    with pytest.raises(RuntimeError, match="weights do not fit"):
        balance_layers(weights, kv, [10 ** 6] * 8, 0, [100.0, 100.0], 2)  # the full share as fixed bytes
    counts, tokens = balance_layers(weights, kv, [0] * 8, 0, [100.0, 100.0], 2, windowed=win)
    assert counts == [4, 4] and tokens == pytest.approx(7.5)  # 40 of weights + 4 x 2 x 7.5 = 100 per device
    # a short window below the pool's size counts in full, as before
    _, short = balance_layers(weights, kv, [0] * 8, 0, [100.0, 100.0], 2, windowed=[(2, [1.0] * 8)])
    _, fixed = balance_layers(weights, kv, [2.0] * 8, 0, [100.0, 100.0], 2)
    assert short == pytest.approx(fixed)


# ------------------------------------------------------------ two real devices
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device beside the CPU")
@pytest.mark.parametrize("device_map", ["cpu,mps", "mps,cpu", "cpu,mps,cpu"])
def test_split_across_cpu_and_mps(arch, device_map):
    cfg = _cfg(arch)
    prompts = random_prompts(5, 5, 30, seed=3)
    one = strong_engine(arch, cfg, **CPU)
    ref = one.generate(input_ids=prompts, sampling_params=_greedy(10))
    engine = strong_engine(arch, cfg, device_map=device_map)
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(10))
    assert [o["output_ids"] for o in out] == [o["output_ids"] for o in ref]
    assert (full_logits(engine, prompts[0]) - full_logits(one, prompts[0])).abs().max() < 2e-4
    assert _tables_mirrored(engine) and engine.runner.split.hops > 0


# ----------------------------------------------------------- capacity planning
def test_plan_capacity_adds_devices_until_the_requests_fit():
    cfg = HFConfig(CONFIGS["iquest"](num_hidden_layers=6))
    plan = plan_capacity(cfg, requests=8, length=256, device_bytes=2.2e6, dtype=torch.float32, chunked_prefill_size=64)
    assert plan["layers"] == 6 and plan["loops"] == 2 and plan["windowed"][0]["window"] == 4
    assert plan["tokens_needed"] == 2048 and plan["devices"] == 3
    rows = {r["devices"]: r for r in plan["tried"]}
    assert rows[1]["tokens"] < rows[2]["tokens"] < 2048 <= rows[3]["tokens"] and rows[3]["layers"] == [2, 2, 2]
    # a device smaller than the weights' share: no pool at all
    tiny = plan_capacity(cfg, requests=1, length=16, device_bytes=1e5, dtype=torch.float32, max_devices=2)
    assert tiny["devices"] is None and tiny["tried"][0]["layers"] is None
    # per_loop K/V grows with the loops, the weights do not
    ouro = HFConfig(CONFIGS["ouro"](num_hidden_layers=6))
    deep = plan_capacity(ouro, requests=1, length=16, device_bytes=1e9, dtype=torch.float32, num_loops=3)
    shallow = plan_capacity(ouro, requests=1, length=16, device_bytes=1e9, dtype=torch.float32, num_loops=1)
    assert deep["weight_bytes"] == shallow["weight_bytes"] and deep["kv_bytes_per_token"] == 3 * shallow["kv_bytes_per_token"]


def test_plan_capacity_sizes_windows_by_the_engines_chunk_and_shows_tensor_parallelism(monkeypatch):
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.distributed import layer_split

    cfg = HFConfig(CONFIGS["iquest"](num_hidden_layers=4))
    kw = dict(requests=8, length=256, device_bytes=4e6, dtype=torch.float32, page_size=1)
    # the windowed rows hold two prefill chunks: the engine's default, or the chunk given
    default = ServerArgs.__dataclass_fields__["chunked_prefill_size"].default
    plan = plan_capacity(cfg, **kw)
    assert plan["chunked_prefill_size"] == layer_split.engine_chunk_size(None, True) == (default or 8192)
    small = plan_capacity(cfg, chunked_prefill_size=64, tp_sizes=(2, 3, 4), **kw)
    assert small["chunked_prefill_size"] == 64
    assert plan["windowed"][0]["rows"] - small["windowed"][0]["rows"] == 2 * (plan["chunked_prefill_size"] - 64)
    # a default the engine resolves per layout (None): the rule for layouts with windowed families
    monkeypatch.setattr(ServerArgs.__dataclass_fields__["chunked_prefill_size"], "default", None)
    assert layer_split.engine_chunk_size(None, True) == 8192 and layer_split.engine_chunk_size(4096, True) == 4096
    monkeypatch.undo()
    # without windowed families the chunk does not enter the plan
    assert plan_capacity(HFConfig(CONFIGS["ouro"](num_hidden_layers=4)), **kw)["chunked_prefill_size"] is None
    # tensor parallelism: a card holds its share of the layers' weights and of the K/V heads, and all of the rest
    tp = {r["tp_size"]: r for r in small["tensor_parallel"]}
    assert "cannot be shared out" in tp[3]["error"]  # 4 heads
    assert small["home_bytes"] < tp[4]["weight_bytes"] < tp[2]["weight_bytes"] < small["weight_bytes"]
    assert tp[2]["kv_bytes_per_token"] * 2 == small["kv_bytes_per_token"] and tp[2]["tokens"] > small["tried"][0]["tokens"]
    # 2 KV heads over 4 ranks: each KV head is on two of them, so a card's K/V per token stops shrinking
    assert tp[4]["kv_bytes_per_token"] == tp[2]["kv_bytes_per_token"]
    assert "does not support" in plan_capacity(HFConfig(CONFIGS["dory"]()), **kw)["tensor_parallel"][0]["error"]


def _pool_bytes(cfg, tokens: int, **kw) -> float:
    """Device bytes whose one-device KV pool holds about ``tokens`` tokens (page size 1), from the planner's own
    footprint: the weights plus the K/V the pool's share of the rest pays for."""
    p = plan_capacity(cfg, requests=1, length=1, device_bytes=1e12, page_size=1, tp_sizes=(), max_devices=1, **kw)
    return p["weight_bytes"] + (tokens + 0.5) * p["kv_bytes_per_token"] / 0.85


def test_plan_capacity_counts_whole_pages():
    """A request holds whole pages of its own, and the pool is whole pages: two 66-token requests need 2 pages of 64
    each (256 rows), which a pool of 200 rows (3 pages) does not hold, although 132 tokens are fewer than 200."""
    from simpleloop.mem_cache.memory_pool import PagedTokenToKVPoolAllocator

    cfg = HFConfig(CONFIGS["ouro"](num_hidden_layers=4))
    kw = dict(device_bytes=_pool_bytes(cfg, 200, dtype=torch.float32), dtype=torch.float32, page_size=64, tp_sizes=(2,),
              max_devices=1)
    plan = plan_capacity(cfg, requests=2, length=66, **kw)
    assert plan["tokens_needed"] == 132 and plan["rows_needed"] == 256
    assert plan["tried"][0]["tokens"] == 192 and plan["devices"] is None  # 200 rows: 3 whole pages
    tp = plan["tensor_parallel"][0]
    assert tp["tokens"] % 64 == 0 and tp["enough"] == (tp["tokens"] >= 256)
    # the allocator agrees: 3 pages, and two requests of 66 rows need 4
    alloc = PagedTokenToKVPoolAllocator(200, 64, torch.device("cpu"))
    assert alloc.available_size() == 192 and alloc.alloc_pages(2) and alloc.alloc_pages(2) is None
    # one page each: enough; page size 1: tokens are rows
    assert plan_capacity(cfg, requests=2, length=64, **kw)["devices"] == 1
    flat = plan_capacity(cfg, requests=2, length=66, **{**kw, "page_size": 1})
    assert flat["rows_needed"] == 132 and flat["devices"] == 1 and flat["tried"][0]["tokens"] == 200


QWEN3 = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 512, "hidden_size": 64,
         "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "num_hidden_layers": 6, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 512,
         "tie_word_embeddings": True, "eos_token_id": 513}


def test_plan_capacity_splits_only_what_the_engine_splits():
    """Qwen3 (``Qwen3LoopForCausalLM``) is not split over devices by the engine: when one device cannot hold it, the
    planner says so instead of recommending a split the engine refuses. A model the engine splits keeps its rows."""
    from simpleloop.distributed.layer_split import supports_layer_split
    from simpleloop.models.registry import get_model_class

    kw = dict(requests=1, length=16, dtype=torch.float32, page_size=1, tp_sizes=(2,), max_devices=4)
    for cfg, split in ((HFConfig(QWEN3), False), (HFConfig(CONFIGS["ouro"](num_hidden_layers=6)), True)):
        assert supports_layer_split(get_model_class(cfg.architectures)) == split
        whole = plan_capacity(cfg, device_bytes=1e12, **kw)
        half = whole["weight_bytes"] * 0.6  # (a device holds about half the model)
        plan = plan_capacity(cfg, device_bytes=half, **kw)
        assert plan["layer_split"] == split and plan["layers"] == 6
        if split:
            assert plan["devices"] in (2, 3) and plan["tried"][-1]["layers"] is not None
        else:
            assert plan["devices"] is None and [r["devices"] for r in plan["tried"]] == [1]
            assert not plan["tried"][0]["fits"]
            assert plan_capacity(cfg, device_bytes=1e12, **kw)["devices"] == 1


def _inkling_text_config(**kw) -> dict:
    pytest.importorskip("transformers.models.inkling2_loop")
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    from test_inkling import TINY

    return {**Inkling2LoopTextConfig(**{**TINY, **kw}).to_dict(), "architectures": ["Inkling2LoopForCausalLM"]}


def _inkling_dir(path, cfg: dict, text: dict | None = None, extra: dict | None = None) -> dict:
    """A tiny Inkling 2 checkpoint (test_inkling's, the release's tensor formats) in ``path``."""
    from safetensors.torch import save_file

    from test_inkling import random_checkpoint

    sd = {**random_checkpoint(HFConfig(text or cfg)), **(extra or {})}
    path.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    return sd


def test_plan_capacity_counts_inkling_experts(tmp_path):
    """Inkling 2's experts are set at load (no parameters in the empty model): the planner counts them as the
    checkpoint stores them, read from its tensor headers; their bytes follow the expert width; without the
    checkpoint it gives no plan."""
    kw = dict(requests=4, length=64, device_bytes=1e9, dtype=torch.float32, page_size=1, tp_sizes=())
    plans, experts = {}, {}
    for inter in (32, 64):
        cfg = _inkling_text_config(moe_intermediate_size=inter)
        sd = _inkling_dir(tmp_path / str(inter), cfg)
        experts[inter] = sum(t.numel() * t.element_size() for k, t in sd.items() if ".mlp.experts." in k)
        plans[inter] = plan_capacity(HFConfig(cfg), model_dir=str(tmp_path / str(inter)), **kw)
        assert plans[inter]["extra_weight_bytes"] == experts[inter] > 0
        assert plans[inter]["layer_split"] is False and plans[inter]["devices"] == 1
        with pytest.raises(ValueError, match="model directory"):
            plan_capacity(HFConfig(cfg), **kw)
    # 8 experts x (w13 [2I, H] + w2 [H, I]): 6 layers NVFP4 (codes 1/2, scales 1/16 byte per weight) and 2 MXFP8
    # (1 + 1/32), hidden size 64: each 32 more of the experts' width adds these bytes
    e, h = 8, 64
    per_width = e * 3 * h * (6 * (1 / 2 + 1 / 16) + 2 * (1 + 1 / 32))
    assert experts[64] - experts[32] == 32 * per_width
    grew = plans[64]["weight_bytes"] - plans[32]["weight_bytes"]
    assert grew == experts[64] - experts[32]  # (the experts are no parameters: nothing else changes)


def test_plan_capacity_takes_inkling_with_its_vision_tower(tmp_path):
    """With a vision tower (whose own ``layers`` once made the planner give up), one device's plan, the tower's
    weights counted."""
    pytest.importorskip("transformers.models.inkling2_loop")
    from test_inkling_vision import TINY_VISION, random_vision

    text = _inkling_text_config()
    text.pop("architectures")
    cfg = {"architectures": ["Inkling2LoopForConditionalGeneration"], "text_config": text,
           "vision_config": dict(TINY_VISION)}
    sd = _inkling_dir(tmp_path, cfg, text=text, extra=random_vision(TINY_VISION))
    kw = dict(requests=4, length=64, device_bytes=1e9, dtype=torch.float32, page_size=1, tp_sizes=())
    plan = plan_capacity(HFConfig(cfg), model_dir=str(tmp_path), **kw)
    text_only = plan_capacity(HFConfig({**text, "architectures": ["Inkling2LoopForCausalLM"]}), model_dir=str(tmp_path),
                              **kw)
    vision = sum(t.numel() * 4 for k, t in sd.items() if k.startswith("model.visual."))
    assert plan["devices"] == 1 and plan["weight_bytes"] - text_only["weight_bytes"] == vision > 0


def test_plan_capacity_script_for_inkling(tmp_path):
    cfg = _inkling_text_config()
    _inkling_dir(tmp_path, cfg)
    run = [sys.executable, str(ROOT / "scripts" / "plan_capacity.py"), "--gpu-gb", "1", "--dtype", "float32",
           "--requests", "2", "--length", "66"]
    text = subprocess.run(run + [str(tmp_path)], capture_output=True, text=True, check=True).stdout
    assert "set at load" in text and "<-- enough" in text and "does not split" in text
    assert "132 tokens, 256 KV rows in whole pages of 64" in text
    # its config alone: no plan (the experts' size is the checkpoint's)
    out = subprocess.run(run + [str(tmp_path / "config.json")], capture_output=True, text=True)
    assert out.returncode != 0 and "model directory" in out.stderr


def test_plan_capacity_script(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CONFIGS["ouro"](num_hidden_layers=6)))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "plan_capacity.py"), str(path), "--requests", "4",
                          "--length", "128", "--gpu-gb", "0.002", "--dtype", "float32", "--page-size", "1", "--json"],
                         capture_output=True, text=True, check=True)
    plan = json.loads(out.stdout.strip().splitlines()[-1])
    assert plan["model"] == "OuroForCausalLM" and plan["tokens_needed"] == 512 and plan["devices"] >= 2
    text = subprocess.run([sys.executable, str(ROOT / "scripts" / "plan_capacity.py"), str(path), "--gpu-gb", "0.002",
                           "--dtype", "float32", "--requests", "4", "--length", "128"], capture_output=True, text=True, check=True)
    assert "<-- enough" in text.stdout and "K/V per token" in text.stdout and "tp 2:" in text.stdout


# ------------------------------------------------------------------------ CUDA
def _cuda_ready() -> bool:
    from simpleloop.kernels import has_flashinfer, has_triton

    return torch.cuda.is_available() and has_flashinfer() and has_triton()


cuda = pytest.mark.skipif(not _cuda_ready(), reason="needs CUDA, FlashInfer and Triton")
two_gpus = pytest.mark.skipif(not (_cuda_ready() and torch.cuda.device_count() >= 2), reason="needs two GPUs")
KERNEL_SHAPES = {
    "ouro": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
    "nanbeige": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "iquest": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "dory": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
}
BF16 = dict(dtype="bfloat16")


def _trtllm() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache  # noqa: F401
    except Exception:
        return False
    return True


BACKENDS = ["flashinfer", pytest.param("trtllm", marks=pytest.mark.skipif(not _trtllm(), reason="trtllm-gen needs sm100"))]


def _serve(engine, prompts, late, sp):
    """Offline batch, then requests that arrive while others decode (overlap scheduling,
    interleaved prefill, prefill graphs): the outputs in submission order."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    outs = engine.generate(input_ids=prompts, sampling_params=sp)
    r, sch = engine.runner, engine.scheduler
    reqs = [Req(rid=f"late{i}", origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(sp),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(late)]
    sch.add_request(reqs[0])
    step = 0
    while not all(q.finished for q in reqs):
        sch.step()
        step += 1
        if step % 3 == 0 and step // 3 < len(reqs):
            sch.add_request(reqs[step // 3])
    sch.flush()
    return _ids_and_logprobs(outs) + _ids_and_logprobs([engine._output(q) for q in reqs])


def _graph_case(arch, backend, device_map):
    cfg = _cfg(arch, **KERNEL_SHAPES[arch])
    prompts, late = random_prompts(6, 8, 60, seed=9), random_prompts(5, 20, 90, seed=10)
    sp = _greedy(12)
    kw = dict(attention_backend=backend, **BF16)
    # the one-device engine scheduled as the split is: without the side stream (whose join and gate follow measured
    # step times, so its batches vary from run to run) and without mixed steps; the split has neither
    one = dict(prefill_side_stream=False, prefill_mixed_step=False)
    ref = _serve(strong_engine(arch, cfg, device="cuda", **one, **kw), prompts, late, sp)
    engine = strong_engine(arch, cfg, device_map=device_map, **kw)
    gr = engine.runner.graph_runner
    # (no side stream, and no mixed graphs instead of it: those are single-device)
    assert gr is not None and gr.side_stream is None and not gr.mixed_ok and engine.scheduler._mixed is None
    out = _serve(engine, prompts, late, sp)
    assert out == ref  # the same kernels on the same inputs: bit for bit
    graph = next(iter(gr.graphs.values()))[0]
    return engine, graph


@cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_graphs_on_one_gpu_in_two(arch, backend):
    """Two logical devices on one GPU: every graph is a chain of segments (their own pools
    and capture streams), nothing is copied between them."""
    engine, graph = _graph_case(arch, backend, "cuda:0,cuda:0")
    loops = engine.runner.default_loops
    assert len(graph.segments) >= 2 * loops and not any(copies for _d, _g, copies in graph.segments)
    assert graph.mirrors and engine.runner.graph_runner.prefill_replays > 0
    assert _tables_mirrored(engine)


@two_gpus
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_graphs_across_two_gpus(arch, backend):
    engine, graph = _graph_case(arch, backend, "cuda:0,cuda:1")
    split = engine.runner.split
    assert {b.device for b in engine.runner.kv_pool.k_buffers} == set(split.devices)
    crossings = sum(1 for _d, _g, copies in graph.segments if copies)
    assert crossings >= 2 * engine.runner.default_loops - 1  # out and back, every loop
    assert _tables_mirrored(engine)
    eager = strong_engine(arch, _cfg(arch, **KERNEL_SHAPES[arch]), device_map="cuda:0,cuda:1", disable_cuda_graph=True,
                          attention_backend=backend, **BF16)
    prompts = random_prompts(4, 8, 40, seed=11)
    assert [o["output_ids"] for o in eager.generate(input_ids=prompts, sampling_params=_greedy(8))] == \
        [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=_greedy(8))]


@pytest.mark.parametrize("device_map", [pytest.param("cuda:0,cuda:0", marks=cuda), pytest.param("cuda:0,cuda:1", marks=two_gpus)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_split_mixed_graphs(arch, backend, device_map):
    """Mixed steps on a split's CUDA graphs: a mixed graph is a chain of segments as the others (the
    prompt's last row picked at home), and the outputs equal the one-device engine's with mixed
    steps, bit for bit. (The cost rule is pinned, as in the one-device mixed-graph tests: every
    arrival rides.)"""
    cfg = _cfg(arch, **KERNEL_SHAPES[arch])
    prompts, late = random_prompts(2, 8, 40, seed=23), random_prompts(5, 20, 90, seed=24)
    kw = dict(attention_backend=backend, prefill_side_stream=False, prefill_mixed_step=True, prefill_mixed_share=1e9,
              max_running_requests=16, **BF16)
    ref, sch_ref = _arrivals(strong_engine(arch, cfg, device="cuda", **kw), prompts, _greedy(12), late)
    engine = strong_engine(arch, cfg, device_map=device_map, **kw)
    gr = engine.runner.graph_runner
    assert gr.mixed_ok and engine.scheduler._mixed is gr and gr.mixed_graphs
    graph = next(iter(gr.mixed_graphs.values()))
    assert len(graph.segments) >= 2 * engine.runner.default_loops
    out, sch = _arrivals(engine, prompts, _greedy(12), late)
    assert gr.mixed_replays == sch.num_mixed_steps == sch_ref.num_mixed_steps == len(late)
    assert out == ref
    assert _tables_mirrored(engine)


@pytest.mark.skipif(not _trtllm(), reason="trtllm-gen needs sm100")
@pytest.mark.parametrize("kw", [pytest.param(dict(device_map="cuda:0,cuda:0"), marks=cuda),
                                pytest.param(dict(device_map="cuda:0,cuda:1"), marks=two_gpus),
                                pytest.param(dict(tp_size=2, tp_devices="cuda:0,cuda:1"), marks=two_gpus)])
def test_long_context_decode_graphs_on_every_device(kw, monkeypatch):
    """trtllm's long-context decode graphs (past ``GRAPH_MAX_SEQ_LEN``, here 128 of 512) on a layer split and with
    tensor parallelism: every device's kernels are captured bound by the context length. (Round 8's merge gave the
    devices after the first the short bound: they make their metadata when a layer on them first sees the batch, in
    the warm-ups and the capture, after the flag was reset.) Their outputs are the one-device engine's."""
    from simpleloop.attention import trtllm_backend

    monkeypatch.setattr(trtllm_backend, "GRAPH_MAX_SEQ_LEN", 128)
    capture = trtllm_backend.TrtllmAttnBackend.init_forward_metadata_capture_cuda_graph
    seen = []

    def spy(self, fb):
        capture(self, fb)
        seen.append((id(self), fb.attn_metadata.max_kv, max(fb.seq_lens)))

    monkeypatch.setattr(trtllm_backend.TrtllmAttnBackend, "init_forward_metadata_capture_cuda_graph", spy)
    cfg = _cfg("nanbeige", **KERNEL_SHAPES["nanbeige"])
    prompts = random_prompts(3, 60, 160, seed=29)
    common = dict(attention_backend="trtllm", disable_radix_cache=True, max_running_requests=4, **BF16)
    engine = strong_engine("nanbeige", cfg, **common, **kw)
    out = engine.generate(input_ids=prompts, sampling_params=_greedy(40))
    gr, ctx = engine.runner.graph_runner, engine.runner.max_context_len
    assert any(key[2] for key in gr.graphs) and ctx > 128
    backends = {id(b) for b in engine.runner.attn_backend.backends}
    assert len(backends) == 2 and {b for b, bound, _ in seen if bound == ctx} == backends
    if "device_map" in kw:  # (a layer split runs the one-device engine's kernels: bit for bit)
        one = strong_engine("nanbeige", cfg, device="cuda", prefill_side_stream=False, prefill_mixed_step=False, **common)
        ref = one.generate(input_ids=prompts, sampling_params=_greedy(40))
        assert _ids_and_logprobs(out) == _ids_and_logprobs(ref)


@two_gpus
def test_auto_map_balances_by_free_memory():
    cfg = _cfg("ouro", layers=8, **KERNEL_SHAPES["ouro"])
    engine = strong_engine("ouro", cfg, device_map="auto:2", max_total_tokens=None, **BF16)
    split = engine.runner.split
    assert [str(d) for d in split.devices] == ["cuda:0", "cuda:1"] and all(split.counts)
    assert engine.runner.max_total_tokens >= 1024
    out = engine.generate(input_ids=random_prompts(2, 8, 20, seed=1), sampling_params=_greedy(4))
    assert all(len(o["output_ids"]) == 4 for o in out)


_SERVED_FROM_ANOTHER_THREAD = r"""
import json, sys, threading
sys.path.insert(0, "tests")
from conftest import random_prompts, strong_engine
from test_layer_split import BF16, KERNEL_SHAPES, _cfg, _greedy

eng = strong_engine("ouro", _cfg("ouro", **KERNEL_SHAPES["ouro"]), prefill_side_stream=False, prefill_mixed_step=False,
                    cuda_graph_other_depths=False, **BF16, **json.loads(sys.argv[1]))
graphs, prompts, got = eng.runner.graph_runner.prefill_graphs, random_prompts(3, 40, 60, seed=3), {}
before = set(graphs)


def serve(key, depth):  # (a depth the start-up captured no graph of: its first prompt captures one)
    got[key] = [eng.generate(input_ids=p, sampling_params=_greedy(6, num_loops=depth))["output_ids"] for p in prompts]


t = threading.Thread(target=serve, args=("other", 2))
t.start()
t.join()
assert "other" in got and set(graphs) > before, sorted(graphs)
serve("same", 2)
assert got["same"] == got["other"]
print("ok")
"""


@two_gpus
@pytest.mark.parametrize("kw", [dict(device_map="cuda:0,cuda:1"), dict(tp_size=2, tp_devices="cuda:0,cuda:1")],
                         ids=["layer_split", "tensor_parallel"])
def test_an_engine_on_two_devices_is_served_from_another_thread(kw):
    """An engine built on one thread whose first request at a depth without start-up graphs comes from another: its
    prefill graph is captured on that thread, on both devices, where the thread has no cuBLAS handle yet
    (``utils.device.make_blas_handles``: CUBLAS_STATUS_NOT_INITIALIZED without it). In a fresh process (a thread that ends
    hands its handles to later ones)."""
    res = subprocess.run([sys.executable, "-c", _SERVED_FROM_ANOTHER_THREAD, json.dumps(kw)], capture_output=True,
                         text=True, timeout=900, cwd=ROOT)
    assert res.returncode == 0 and res.stdout.strip().endswith("ok"), res.stderr[-3000:]


@two_gpus
def test_a_recovery_keeps_each_devices_stream():
    """After an interrupted call the thread is on the first device's default stream and on the split's own stream of the
    later one (``LayerSplit``: what is captured there runs on it), and the next call gives the same tokens and bits."""
    from conftest import interrupts

    engine = strong_engine("nanbeige", _cfg("nanbeige", **KERNEL_SHAPES["nanbeige"]), device_map="cuda:0,cuda:1",
                           disable_radix_cache=True, max_running_requests=8, **BF16)
    prompts = random_prompts(5, 6, 20, seed=4)
    want = _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy()))
    for line in (900, 4000, 9000):
        with interrupts(line) as hit, pytest.raises(KeyboardInterrupt):
            engine.generate(input_ids=prompts, sampling_params=_greedy())
        assert hit and torch.cuda.current_stream("cuda:1") == engine.runner.split.streams[1]
        assert torch.cuda.current_stream("cuda:0") == torch.cuda.default_stream("cuda:0")
        assert _ids_and_logprobs(engine.generate(input_ids=prompts, sampling_params=_greedy())) == want, hit
