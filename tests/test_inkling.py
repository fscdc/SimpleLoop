"""Inkling 2 (loop) against HF transformers' native ``inkling2_loop`` (CPU, float32).

A tiny random checkpoint is written in the *original* release format (``model.llm.*``,
NVFP4 experts in some layers and MXFP8 in others, interleaved gate/up rows, split
message queries, padded unembedding). HF loads it through its own conversion
mapping and our engine loads the same files, so names, dequantisation and layout
are checked independently of our loader.

HF dequantises the experts and keeps activations unquantized, so these comparisons run
with ``expert_precision="dequantized"``; the checkpoint-precision path (quantized
activations, the release's numerics) is checked against its own oracle
(``layers/block_quant.py``) at the end of this file and in test_block_quant.py.
"""

import json
import os

import pytest
import torch
from safetensors.torch import save_file

from conftest import VOCAB, random_prompts
from simpleloop import Engine

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.inkling2_loop")

TINY = dict(
    vocab_size=VOCAB, unpadded_vocab_size=VOCAB - 6, hidden_size=64, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
    sliding_window_size=6, d_rel=4, rel_extent=8, log_scaling_n_floor=4, log_scaling_alpha=0.1,
    layer_types=["hybrid_sliding", "hybrid"] * 4,
    n_layers_per_attn_res_block=2, conv_kernel_size=4, moe_intermediate_size=32, n_routed_experts=8,
    num_experts_per_tok=2, loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3,
    loop_gate_rank=8, max_position_embeddings=512, eos_token_id=VOCAB + 1,
)
# fp32 noise floor of the tiny model (see _fp32_noise_floor; ~6e-4 on its logits), so
# incremental-vs-recompute logprobs get 1e-3
ATOL = 1e-3
MXFP8_LAYERS = {6, 7}  # the rest NVFP4, as in the release (layers 20-23 MXFP8)
# blocks of 2 layers, loop over layers 2..5: like the release (6..17, blocks of 6) the
# loop spans two blocks, so cross-pass messages read two states and their queries matter


def _nvfp4(g, experts, rows, cols):
    return {
        "": torch.randint(0, 256, (experts, rows, cols // 2), generator=g, dtype=torch.uint8),
        "_scale": (torch.rand(experts, rows, cols // 16, generator=g) * 0.06 + 0.02).to(torch.float8_e4m3fn),
        "_amax": torch.rand(experts, generator=g) * 2 + 1,
        "_outer_scale_denominator": torch.tensor([2.5]),
    }


def _mxfp8(g, experts, rows, cols):
    return {
        "": (torch.randn(experts, rows, cols, generator=g) * 0.3).to(torch.float8_e4m3fn),
        "_scale": torch.randint(126, 129, (experts, rows, cols // 32), generator=g, dtype=torch.uint8),
    }


def random_checkpoint(cfg, seed=0, bf16_taps=False) -> dict[str, torch.Tensor]:
    """``bf16_taps``: the hidden-stream conv taps hold bf16 values, as the released checkpoint's do."""
    g = torch.Generator().manual_seed(seed)
    hid, kk, e, inter = cfg.hidden_size, cfg.conv_kernel_size, cfg.n_routed_experts, cfg.moe_intermediate_size
    lin = lambda o, i, s=0.2: torch.randn(o, i, generator=g) * s  # noqa: E731
    near1 = lambda *shape: 1 + 0.3 * torch.randn(*shape, generator=g)  # noqa: E731
    sd = {
        "model.llm.embed.weight": torch.randn(cfg.vocab_size, hid, generator=g),
        "model.llm.embed_norm.weight": near1(hid),
        "model.llm.norm.weight": near1(hid),
        "model.llm.unembed.weight": lin(cfg.vocab_size, hid),
        "model.llm.attn_res.output_query": torch.randn(hid, generator=g),
    }
    n_loop = cfg.loop_layer_index_end - cfg.loop_layer_index_start
    sd["model.llm.middle_cycle_cross_pass_queries"] = torch.randn(2 * n_loop, hid, generator=g)
    sd["model.llm.middle_cycle_cross_pass_kv_queries"] = torch.randn(2 * n_loop, hid, generator=g)
    for i in range(cfg.num_hidden_layers):
        p = f"model.llm.layers.{i}."
        sliding = cfg.layer_types[i] == "hybrid_sliding"
        h, hkv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        extent = cfg.sliding_window_size if sliding else cfg.rel_extent
        sd.update({
            p + "attn.wq_du.weight": lin(h * d, hid), p + "attn.wk_dv.weight": lin(hkv * d, hid),
            p + "attn.wv_dv.weight": lin(hkv * d, hid), p + "attn.wo_ud.weight": lin(hid, h * d),
            p + "attn.gate_attn.weight": lin(h * d, hid), p + "attn.attn_sink_proj.weight": lin(h, hid, 0.5),
            p + "attn.wr_du.weight": lin(h * cfg.d_rel, hid), p + "attn.q_l2_clip.scale": near1(h, d),
            p + "attn.rel_l2_clip.scale": near1(h, cfg.d_rel), p + "attn.rel_logits_proj.proj": lin(cfg.d_rel, extent, 1.0),
            p + "mlp_norm.weight": near1(hid), p + "attn_sconv.weight": torch.randn(hid, 1, kk, generator=g) * 0.4,
            p + "mlp_sconv.weight": torch.randn(hid, 1, kk, generator=g) * 0.4,
            p + "mlp.gate.weight": lin(e, hid, 0.5), p + "mlp.gate.bias": torch.randn(e, generator=g) * 0.1,
        })
        if sliding:
            sd[p + "attn_norm.weight"] = near1(hid)
            for kv in "kv":
                sd[p + f"attn.{kv}_sconv.weight"] = torch.randn(hkv * d, 1, kk, generator=g) * 0.4
        else:
            for n in ("q_input_norm", "k_input_norm", "v_input_norm"):
                sd[p + f"{n}.weight"] = near1(hid)
            for kv in "kv":
                sd[p + f"attn.{kv}_sconv.static_w"] = torch.randn(kk, hkv * d, generator=g) * 0.4
                sd[p + f"attn.{kv}_sconv.weight_proj"] = lin(hkv * kk, hid, 0.1)
        quant = _mxfp8 if i in MXFP8_LAYERS else _nvfp4
        for name, (rows, cols) in {"w13_weight": (2 * inter, hid), "w2_weight": (hid, inter)}.items():
            for suffix, t in quant(g, e, rows, cols).items():
                sd[p + f"mlp.experts.{name}{suffix}"] = t
        if cfg.loop_layer_index_start <= i < cfg.loop_layer_index_end:
            for c in ("attn", "k", "v", "mlp"):
                sd[p + f"controllers.{c}.down_weight"] = lin(cfg.loop_gate_rank, 2 * hid, 0.3)
                sd[p + f"controllers.{c}.forget_weight"] = lin(hid, cfg.loop_gate_rank, 0.3)
                sd[p + f"controllers.{c}.gain_weight"] = lin(hid, cfg.loop_gate_rank, 0.3)
        if i > 0:
            shape = (hid,) if sliding else (3, hid)
            sd[f"model.llm.attn_res.attn_queries.{i - 1}"] = torch.randn(*shape, generator=g)
        sd[f"model.llm.attn_res.mlp_queries.{i}"] = torch.randn(hid, generator=g)
    if bf16_taps:
        for k in sd:
            if k.endswith(("attn_sconv.weight", "mlp_sconv.weight")):
                sd[k] = sd[k].to(torch.bfloat16).float()
    return {k: v.contiguous() for k, v in sd.items()}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(**TINY)
    path = tmp_path_factory.mktemp("inkling")
    save_file(random_checkpoint(cfg), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"]}))
    # eager experts: the same per-expert algorithm as ours (HF's default grouped_mm
    # reorders the fp32 sums, which this deep random model amplifies to ~1e-3)
    hf, info = Inkling2LoopForCausalLM.from_pretrained(
        str(path), dtype=torch.float32, experts_implementation="eager", output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    return path, hf.eval()


@pytest.fixture(scope="module")
def tiny_bf16_taps(tmp_path_factory):
    """The tiny checkpoint with bf16-valued hidden-stream conv taps (the fused conv + AttnRes
    kernel keeps them as bf16 tables, so it needs them exact)."""
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(**TINY)
    path = tmp_path_factory.mktemp("inkling_bf16_taps")
    save_file(random_checkpoint(cfg, bf16_taps=True), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"]}))
    return path


def _fp32_noise_floor(hf, prompt) -> float:
    import copy

    g = torch.Generator().manual_seed(0)
    bumped = copy.deepcopy(hf)
    with torch.no_grad():
        for p in bumped.parameters():
            p.mul_(1 + torch.randn(p.shape, generator=g) * 2**-23)
        a = hf(torch.tensor([prompt]), use_cache=False).logits[0]
        b = bumped(torch.tensor([prompt]), use_cache=False).logits[0]
    return float((a - b).abs().max())


def _engine(path, **kw):
    # swiglu_math="exact": these tests hold the fused kernels to the reference's values (the approximate
    # instructions have their own tests below)
    args = dict(model_path=str(path), device="cpu", dtype="float32", skip_tokenizer_init=True,
                max_total_tokens=4096, max_running_requests=16, expert_precision="dequantized", swiglu_math="exact",
                prefill_interleave_waiting=4, prefill_drain_tokens=4096, prefill_mixed_burst=0,
                prefill_mixed_tokens=0)  # (as conftest)
    return Engine(**{**args, **kw})


def test_expert_dequantization_matches_hf():
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    from simpleloop.models.inkling2 import dequantize_experts

    g = torch.Generator().manual_seed(1)
    pats = ["w", "s", "a", "d"]
    for quant in (_nvfp4, _mxfp8):
        parts = quant(g, 3, 8, 64)
        names = {"": "weight", "_scale": "scale", "_amax": "amax", "_outer_scale_denominator": "outer_scale_denominator"}
        ours = dequantize_experts({names[k]: v for k, v in parts.items()}, "cpu", torch.bfloat16)
        src = dict(zip(pats, parts.values()))
        # without a model, HF dequantises to bfloat16
        ref = Inkling2LoopDequantizeExperts().convert(src, pats[: len(src)] + [None] * (4 - len(src)), ["t"])["t"]
        assert ref.dtype == torch.bfloat16 and torch.equal(ours, ref)


def test_prefill_matches_hf(tiny):
    from conftest import full_logits

    path, hf = tiny
    engine = _engine(path)
    assert engine.runner.cache_layout.state_slots, "conv states must live in state slots"
    prompt = random_prompts(1, 20, 20, seed=4)[0]  # longer than the window (6) and extents
    with torch.no_grad():
        ref = hf(torch.tensor([prompt]), use_cache=False).logits[0].float()
    got = full_logits(engine, prompt)
    assert got.shape == ref.shape
    # fp32 noise floor of this model: HF's own output change when every weight moves by
    # one fp32 rounding step (relative 2^-23); reordered sums do about that much
    noise = _fp32_noise_floor(hf, prompt)
    err = float((got - ref).abs().max())
    assert err < 4 * noise, (err, noise)
    # the loop must matter: one pass gives different logits
    from transformers.models.inkling2_loop import Inkling2LoopForCausalLM

    one = Inkling2LoopForCausalLM.from_pretrained(
        str(path), dtype=torch.float32, loop_num_passes=1, experts_implementation="eager"
    ).eval()
    with torch.no_grad():
        assert (one(torch.tensor([prompt]), use_cache=False).logits[0] - ref).abs().max() > 0.1


@pytest.mark.parametrize("chunk", [5, 4096])
def test_generation_matches_full_recompute_and_hf(tiny, chunk):
    """Paged KV + per-token conv states under continuous batching and chunked prefill
    reproduce an uncached full prefill; greedy tokens also match HF generate."""
    from conftest import full_logits

    path, hf = tiny
    engine = _engine(path, chunked_prefill_size=chunk)
    prompts = random_prompts(3, 4, 15, seed=8)
    outs = engine.generate(input_ids=prompts, sampling_params={
        "max_new_tokens": 8, "temperature": 0.0, "return_logprob": True})
    for prompt, out in zip(prompts, outs):
        gen = out["output_ids"]
        logp = torch.log_softmax(full_logits(engine, prompt + gen), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logp[row].argmax()) == tok
            assert abs(float(logp[row, tok]) - out["meta_info"]["output_token_logprobs"][t]) < ATOL
        with torch.no_grad():
            ref = hf.generate(torch.tensor([prompt]), max_new_tokens=8, do_sample=False, use_cache=False)
        assert ref[0, len(prompt):].tolist() == gen


def test_prefix_cache_reuses_conv_states(tiny):
    """A second request sharing a prefix hits the radix cache; its continuation needs
    the cached tokens' conv inputs and must still match the recompute oracle."""
    from conftest import full_logits

    path, _ = tiny
    engine = _engine(path)
    base = random_prompts(1, 12, 12, seed=2)[0]
    engine.generate(input_ids=base, sampling_params={"max_new_tokens": 2, "temperature": 0.0})
    prompt = base + [7, 8, 9]
    out = engine.generate(input_ids=prompt, sampling_params={
        "max_new_tokens": 6, "temperature": 0.0, "return_logprob": True})
    assert out["meta_info"]["cached_tokens"] > 0
    logp = torch.log_softmax(full_logits(engine, prompt + out["output_ids"]), -1)
    for t, tok in enumerate(out["output_ids"]):
        assert abs(float(logp[len(prompt) - 1 + t, tok]) - out["meta_info"]["output_token_logprobs"][t]) < ATOL


# ------------------------------------------------- checkpointed state rows (mem_cache/state_rows.py)
# chunks of 40 tokens; forwards of more than 16 tokens keep conv-state rows only at each request's last 4 positions
# and at the last 4 of every 8-token block (positions 4-7 mod 8: the prefix cache resumes at multiples of 8)
SPARSE = dict(chunked_prefill_size=40, state_checkpoint_stride=8, state_dense_tokens=16)
DENSE = dict(chunked_prefill_size=40, state_checkpoint_stride=0)


def _conv_family(engine) -> int:
    return next(g for g, f in enumerate(engine.runner.families) if f.state_slots)


def _tree_rows(tree, g: int) -> list[int]:
    """The rows of family ``g`` the prefix cache holds (of a sparse node, its checkpoints')."""
    from simpleloop.mem_cache import state_rows

    out = []
    for n in tree._iter_nodes() if hasattr(tree, "_iter_nodes") else ():
        if g == 0:
            out.append(n.value)
        elif n.win[g] is not None:
            rows = n.win[g]
            if n.win_stride[g]:
                keep = state_rows.body_positions(n.win_stride[g], tree.windows[g], n.pos, n.pos + len(n.key)) - n.pos
                rows = rows[keep.to(rows.device)]
            out.append(rows)
    return torch.cat(out).tolist() if out else []


def _no_leak(engine) -> None:
    """Every row of every family is free or held by the prefix cache, exactly once: the free lists and the cache's
    rows together are rows 1..size (row 0 is the dummy row: in neither), so a row freed twice shows even where a leak
    elsewhere would balance the counts."""
    sch, runner = engine.scheduler, engine.runner
    pool = runner.req_to_token_pool
    assert not sch.running and sorted(pool.all_free()) == list(range(pool.size))
    cached = sch.tree_cache.total_size() if hasattr(sch.tree_cache, "total_size") else 0
    assert runner.token_allocator.available_size() + cached == runner.max_total_tokens
    for g in range(1, len(runner.allocators)):
        assert runner.allocators[g].available_size() + sch.tree_cache.window_size(g) == runner.family_capacity[g], g
    for g, alloc in enumerate(runner.allocators):
        assert alloc.page_size == 1  # (Inkling refuses pages)
        rows = alloc.all_free().tolist() + _tree_rows(sch.tree_cache, g)
        assert sorted(rows) == list(range(1, alloc.size + 1)), g


def _count_sparse(monkeypatch) -> list:
    """The sparse forwards the scheduler builds (their families)."""
    from simpleloop.managers import scheduler as S

    seen, build = [], S.build_forward_batch

    def counting(*a, **kw):
        fb = build(*a, **kw)
        if fb is not None and fb.sparse_rows:
            seen.append(sorted(fb.sparse_rows))
        return fb

    monkeypatch.setattr(S, "build_forward_batch", counting)
    return seen


def _same_outputs(out, ref) -> None:
    for a, b in zip(out, ref):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


def _engine_on(path, device, **kw):
    if device == "cuda":
        return _engine(path, device="cuda", dtype="bfloat16", **kw)
    return _engine(path, **kw)


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("radix", [False, True])
def test_checkpointed_state_rows_give_the_outputs_of_every_row(tiny, tiny_bf16_taps, monkeypatch, radix, device):
    """Prompts of 30-90 tokens in 40-token chunks, prefill forwards past 16 tokens writing conv-state rows only at
    checkpoints and at each request's last tokens: tokens and log-probabilities bit for bit those of the engine that
    writes every row (same forwards; the kernels read a forward's own tokens from its inputs either way, the next
    chunk and the decode steps read the rows that were written). No row leaks. On CUDA (bf16): the Triton conv
    kernels and the fused conv + AttnRes kernel, whose stores skip the dummy row."""
    path = tiny[0] if device == "cpu" else tiny_bf16_taps
    prompts = random_prompts(5, 30, 90, seed=41)
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    ref = _engine_on(path, device, disable_radix_cache=not radix, **DENSE).generate(input_ids=prompts, sampling_params=sp)
    seen = _count_sparse(monkeypatch)
    engine = _engine_on(path, device, disable_radix_cache=not radix, **SPARSE)
    g = _conv_family(engine)
    assert engine.runner.state_ckpt is not None and engine.runner.state_ckpt.families == (g,)
    out = engine.generate(input_ids=prompts, sampling_params=sp)
    assert seen and all(fams == [g] for fams in seen)
    _same_outputs(out, ref)
    _no_leak(engine)


def _drop_rows_from(engine, prompt: list[int], at: int) -> None:
    """Free the cached conv-state rows of ``prompt``'s positions from ``at`` on (a dense engine's tree then holds what
    the sparse one keeps before a checkpoint at ``at``)."""
    tree, g = engine.scheduler.tree_cache, _conv_family(engine)
    root, path = tree._walk(next(iter(tree.roots)), prompt)
    for a, b, node in tree._spans(path):
        if b <= at:
            continue
        if a < at:
            lower = tree._split(node, at - a)  # (``lower`` holds [a, at); ``node`` now holds [at, b))
            assert lower.pos == a and node.pos == at
        tree._drop_window(node, g)


@pytest.mark.parametrize("device", _devices())
def test_prefix_cache_resumes_at_a_checkpoint(tiny, tiny_bf16_taps, device):
    """A request that shares the first 53 tokens of an earlier 70-token prompt (computed in forwards of 40 and 30
    tokens, both sparse) resumes at the checkpoint before them, 48, not at 53; its tokens and log-probabilities are
    bit for bit those of an engine that wrote every row and holds the earlier prompt's rows up to 48 only. A request
    sending the same prompt again resumes at its last token (the forward's last rows exist)."""
    path = tiny[0] if device == "cpu" else tiny_bf16_taps
    a = random_prompts(1, 70, 70, seed=43)[0]
    b = a[:53] + random_prompts(1, 12, 12, seed=44)[0]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    engine = _engine_on(path, device, **SPARSE)
    first = engine.generate(input_ids=a, sampling_params=sp)
    again = engine.generate(input_ids=a, sampling_params=sp)
    assert again["meta_info"]["cached_tokens"] == len(a) - 1
    assert again["output_ids"] == first["output_ids"]
    out = engine.generate(input_ids=b, sampling_params=sp)
    assert out["meta_info"]["cached_tokens"] == 48
    ref_engine = _engine_on(path, device, **DENSE)
    ref_engine.generate(input_ids=a, sampling_params=sp)
    _drop_rows_from(ref_engine, a, 48)
    ref = ref_engine.generate(input_ids=b, sampling_params=sp)
    assert ref["meta_info"]["cached_tokens"] == 48
    _same_outputs([out], [ref])
    _no_leak(engine)
    _no_leak(ref_engine)


@pytest.mark.parametrize("device", _devices())
def test_a_dense_request_gives_a_sparse_node_every_row(tiny, tiny_bf16_taps, device):
    """A short prefix of an earlier sparse prompt (13 of 70 tokens, inside the 8-token block [8, 16) whose
    checkpoints are 12-15) resumes at the block start, 8; the request computes the rest in a dense forward, and the
    tree's sparse node over [8, 13) takes its rows. The next request with that prefix resumes at 13 (the chat
    template's opening after a long prompt cached it sparsely). Tokens and log-probabilities bit for bit those of
    an engine that wrote every row and holds the first prompt's rows up to 8 only."""
    path = tiny[0] if device == "cpu" else tiny_bf16_taps
    a = random_prompts(1, 70, 70, seed=43)[0]
    c = a[:13] + random_prompts(1, 3, 3, seed=45)[0]
    d = a[:13] + random_prompts(1, 5, 5, seed=46)[0]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    engine = _engine_on(path, device, **SPARSE)
    engine.generate(input_ids=a, sampling_params=sp)
    out_c = engine.generate(input_ids=c, sampling_params=sp)
    assert out_c["meta_info"]["cached_tokens"] == 8
    out_d = engine.generate(input_ids=d, sampling_params=sp)
    assert out_d["meta_info"]["cached_tokens"] == 13
    ref_engine = _engine_on(path, device, **DENSE)
    ref_engine.generate(input_ids=a, sampling_params=sp)
    _drop_rows_from(ref_engine, a, 8)
    ref_c = ref_engine.generate(input_ids=c, sampling_params=sp)
    ref_d = ref_engine.generate(input_ids=d, sampling_params=sp)
    assert ref_c["meta_info"]["cached_tokens"] == 8 and ref_d["meta_info"]["cached_tokens"] == 13
    _same_outputs([out_c, out_d], [ref_c, ref_d])
    _no_leak(engine)
    _no_leak(ref_engine)


def test_a_sparse_forward_never_reaches_the_automatic_depth_path(tiny):
    """The automatic-depth path (``Scheduler._run_auto``) builds dense forwards. A sparse one (checkpointed state rows)
    is refused where it would go wrong: the depth decision, the sub-batch of the requests that go on (it would drop
    ``sparse_rows``) and a probe's release (it would free the dummy row 0 for every token without a row). Released
    request by request, each one's sparse rows go back once."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    engine = _engine(tiny[0], **SPARSE)
    runner = engine.runner
    toks = random_prompts(2, 30, 30, seed=54)
    reqs = []
    for i, t in enumerate(toks):
        req = Req(rid=f"r{i}", origin_input_ids=t, sampling_params=SamplingParams(), num_loops=runner.default_loops,
                  kv_policy=runner.runtime.kv_policy)
        req.req_pool_idx = runner.req_to_token_pool.alloc()
        reqs.append(req)
    fb = build_forward_batch(runner, ForwardMode.EXTEND, reqs, toks, sparse=True)
    assert fb.sparse_rows
    with pytest.raises(NotImplementedError, match="sparse"):
        runner.forward_decide(fb)
    with pytest.raises(NotImplementedError, match="sparse"):
        fb.select([1], [runner.default_loops])
    with pytest.raises(NotImplementedError, match="sparse"):
        engine.scheduler._release_probe(reqs[0], fb, 0, 30)
    for i, req in enumerate(reqs):
        release_req_kv(runner, req, fb.out_cache_loc[30 * i : 30 * (i + 1)], fb)
        runner.req_to_token_pool.free(req.req_pool_idx)
    _no_leak(engine)


def test_admission_counts_the_rows_a_decoding_request_owns_of_a_sparse_span(tiny):
    """Admission reads one request's state rows in one place (``Scheduler._read``) for the bound, the layout of one
    request and a round's columns: a decoding request with a sparse span (``Req.state_sparse``: rows at checkpoints only)
    counts none held toward the bound (``_rises``: it may hold fewer than a row per position) and the rows it owns
    (``state_rows.owned_count``, of a family without checkpoints a row per position) where its steps are laid out
    (``_growth``, ``_columns``). (Its forward's commit gives the
    span back before the request decodes, by the trim or the prefix cache's insert; read here with one kept.)"""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req
    from simpleloop.mem_cache import state_rows

    engine = _engine(tiny[0], disable_radix_cache=True, **SPARSE)
    sch, runner = engine.scheduler, engine.runner
    req = Req("s", random_prompts(1, 60, 60, seed=55)[0], SamplingParams(max_new_tokens=40, temperature=0.0, ignore_eos=True),
              runner.default_loops, runner.runtime.kv_policy)
    sch.add_request(req)
    while req.kv_committed_len <= len(req.origin_input_ids):
        sch.step()
    ckpt, committed = runner.state_ckpt, req.kv_committed_len
    sparse = [j for j, (g, _, pg) in enumerate(sch._windows) if g in ckpt.windows and pg == 1]
    assert sparse and not req.state_sparse
    starts, req.win_start = req.win_start, list(req.win_start)
    req.state_sparse = [(0, committed)]
    for j in sparse:  # (the span's rows from its start: checkpoints only, but its last window)
        req.win_start[sch._windows[j][0]] = 0
    owned = [state_rows.owned_count(ckpt, req, g, req.win_start[g], committed) for g, _, _ in sch._windows]
    assert all(owned[j] < committed for j in sparse)
    take = sch._expected(req)
    rises = sch._rises([req], [take], 0)
    assert rises[1:] == [min(w, take) for _, w, _ in sch._windows]  # (with a span: none held counted in any family)
    wins = sch._growth(req, take, None)[4]
    cols = sch._columns([req])
    assert [int(o[0]) for o in cols.own] == [o for _, o, _ in wins] == [max(0, x) for x in owned]
    req.win_start, req.state_sparse = starts, []
    while sch.has_work():
        sch.step()
    sch.flush()
    _no_leak(engine)


def _scorer(engine):
    """scripts/eval_loop_lm.py's Scorer over ``engine``."""
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("eval_loop_lm", os.path.join(root, "scripts", "eval_loop_lm.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Scorer(engine)


def test_eval_scorer_gives_back_each_row_once(tiny):
    """The eval script's Scorer runs several sequences in one forward and releases them one by one: each one's
    windowed and conv-state rows go back once (each release gave back the whole batch's before), and its scores are
    the sequence's own."""
    from conftest import full_logits

    engine = _engine(tiny[0])
    seqs = random_prompts(3, 5, 12, seed=51)
    logp, starts = _scorer(engine)._forward(seqs, engine.runner.default_loops, [[len(s) - 1] for s in seqs])
    _no_leak(engine)
    for s, st in zip(seqs, starts):
        assert float((logp[st] - torch.log_softmax(full_logits(engine, s)[-1], -1)).abs().max()) < ATOL
    _no_leak(engine)


def test_eval_scorer_makes_room_in_every_family(tiny):
    """A scoring batch for which a windowed family is short (the prefix cache holds the rows; family 0 has room)
    evicts what it needs and runs; one that cannot fit even so raises and holds nothing (it kept family 0's rows
    and its request rows before)."""
    engine = _engine(tiny[0])
    tree, g = engine.scheduler.tree_cache, _conv_family(engine)
    engine.generate(input_ids=random_prompts(4, 30, 40, seed=52), sampling_params={"max_new_tokens": 2, "temperature": 0.0})
    held = tree.window_size(g)
    assert held >= 8
    alloc, sc, depth = engine.runner.allocators[g], _scorer(engine), engine.runner.default_loops
    seqs = random_prompts(2, 10, 10, seed=53)  # 20 rows of each windowed family
    taken = alloc.alloc(alloc.available_size() - 12)  # 8 short
    sc._forward(seqs, depth, [[9], [9]])
    assert held - 8 >= tree.window_size(g)
    alloc.free(taken)
    _no_leak(engine)
    tree.evict_window(g, tree.window_size(g))
    taken = alloc.alloc(alloc.available_size() - 19)
    with pytest.raises(RuntimeError, match="no KV room"):
        sc._forward(seqs, depth, [[9], [9]])
    alloc.free(taken)
    _no_leak(engine)


def test_pages_are_refused(tiny):
    """Conv-state rows stay per token, so the prefix cache cannot cut them where family 0's pages end: page_size > 1
    is refused at start-up (it failed an assert in the prefix cache later)."""
    with pytest.raises(ValueError, match="page_size 1"):
        _engine(tiny[0], page_size=4)


def test_state_rows_rule():
    """The positions a sparse span keeps, their counts, and where a sparse body resumes."""
    from types import SimpleNamespace

    from simpleloop.mem_cache import state_rows as SR

    ck = SR.StateCheckpoints(8, 16, (2,), {2: 4})
    assert SR.body_positions(8, 4, 0, 20).tolist() == [4, 5, 6, 7, 12, 13, 14, 15]
    for a in range(0, 20):
        for b in range(a, 40):
            assert SR.body_rows(8, 4, a, b) == SR.body_positions(8, 4, a, b).numel()
    # a request's 30 tokens from position 10 in a sparse forward: the body [10, 36) keeps 12-15, 20-23, 28-31, the
    # last 4 positions 36-39 all
    assert ck.segment_rows(2, 10, 30) == 12 + 4
    keep = ck.keep_mask(2, torch.arange(10, 40), torch.full((30,), 40))
    assert (torch.arange(10, 40)[keep]).tolist() == [12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31, 36, 37, 38, 39]
    req = SimpleNamespace(state_sparse=[(10, 40)], win_start=[0, 0, 10])
    assert SR.owned_positions(ck, req, 2, 8, 42).tolist() == [8, 9, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31,
                                                              36, 37, 38, 39, 40, 41]
    assert SR.owned_count(ck, req, 2, 8, 42) == 20 and SR.owned_count(ck, req, 2, 0, 5) == 5
    assert SR.owned_positions(ck, req, 1, 8, 42) is None  # (another family: every row)
    assert SR.resume_point(8, 4, 10, 26) == 24 and SR.resume_point(8, 4, 10, 11) == 10
    assert ck.forward_rows(2, 16, 4) == 16 and ck.forward_rows(2, 64, 2) == 32 + 16
    req.win_start[2] = 36
    SR.prune(ck, req)
    assert req.state_sparse == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_triton_path_matches_hf(tiny):
    """Same checkpoint on CUDA (fp32): the fused path (Triton attention, conv, AttnRes,
    gate and MoE kernels) against HF on CPU, within the model's fp32 noise floor (see
    test_prefill_matches_hf)."""
    from conftest import full_logits

    path, hf = tiny
    prompt = random_prompts(1, 20, 20, seed=4)[0]
    with torch.no_grad():
        ref = hf(torch.tensor([prompt]), use_cache=False).logits[0].float()
    got = full_logits(_engine(path, device="cuda"), prompt)
    noise = _fp32_noise_floor(hf, prompt)
    assert float((got - ref).abs().max()) < 4 * noise, noise


def _conv_mix_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from simpleloop.kernels import conv_mix as CM

    return CM.available()


@pytest.mark.skipif(not _conv_mix_ok(), reason="fused conv + AttnRes: CUDA sm_90 / sm_100 with FlashInfer JIT")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_fused_conv_mix_engine_matches_two_kernels(tiny_bf16_taps, monkeypatch, precision):
    """bf16 on CUDA: the fused conv + AttnRes kernel at every sublayer boundary (forced past
    CM.wins), in an uncached prefill and in decode graphs, stays as close to the fp32 logits as
    the two Triton kernels do (the model is deliberately sensitive: bf16 alone moves its
    log-probabilities by tenths). After attention it always runs; the MLP-output conv deferred
    to the next layer (PendingConv) needs bf16 expert outputs, i.e. checkpoint precision."""
    from conftest import full_logits

    from simpleloop.kernels import conv_mix as CM

    path = tiny_bf16_taps
    prompt = random_prompts(1, 40, 40, seed=14)[0]
    ref = full_logits(_engine(path, device="cuda", expert_precision=precision), prompt).float()  # fp32: Triton
    calls = {"attn": 0, "moe": 0}
    fused = CM.conv_mix

    def counted(*a, **kw):
        calls["moe" if kw.get("topk") else "attn"] += 1
        return fused(*a, **kw)

    monkeypatch.setattr(CM, "conv_mix", counted)
    errs, outs = [], []
    for on in (False, True):  # fused: never, at every boundary and size (past CM.wins)
        monkeypatch.setattr(CM, "wins", lambda *a, on=on: on)
        engine = _engine(path, device="cuda", dtype="bfloat16", expert_precision=precision)
        errs.append(float((full_logits(engine, prompt).float() - ref).abs().max()))
        prompts = random_prompts(3, 20, 60, seed=12)
        outs.append(engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 6, "temperature": 0.0}))
        if not on:
            assert calls == {"attn": 0, "moe": 0}
    assert calls["attn"] > 0 and (calls["moe"] > 0) == (precision == "checkpoint"), calls
    two, fused_err = errs
    assert fused_err <= 1.5 * two + 1e-2, (two, fused_err)
    assert all(len(o["output_ids"]) == 6 for o in outs[1])


@pytest.mark.skipif(not _conv_mix_ok(), reason="fused conv + AttnRes: CUDA sm_90 / sm_100 with FlashInfer JIT")
def test_fused_conv_mix_needs_bf16_taps(tiny, tiny_bf16_taps):
    """The kernel's tap tables are bf16: only a checkpoint whose hidden-stream conv taps are bf16
    values (the released one) enables it; other taps keep the Triton kernels."""
    for path, want in ((tiny[0], False), (tiny_bf16_taps, True)):
        engine = _engine(path, device="cuda", dtype="bfloat16", expert_precision="checkpoint")
        layers = engine.runner.model.model.llm.layers
        assert {layer.prepare_fused().conv_mix for layer in layers} == {want}
        if want:
            for layer in layers:
                f = layer.prepare_fused()
                for taps, conv in ((f.attn_taps, layer.attn_sconv), (f.mlp_taps, layer.mlp_sconv)):
                    assert taps.dtype == torch.bfloat16 and torch.equal(taps.float(), conv.weight.view(taps.shape))
            # an in-place update to taps that are not bf16 values: graphs may hold the kernel, so it fails loudly
            with torch.no_grad():
                layers[0].mlp_sconv.weight.view(-1)[0] = 1.0 / 3.0  # no bf16 holds it
            with pytest.raises(ValueError, match="SIMPLELOOP_CONV_MIX=0"):
                engine.runner.model.refresh_derived()


@pytest.fixture(scope="module")
def tiny_varloop(tiny, tmp_path_factory):
    """The tiny checkpoint declared variable-depth, as TML-d24-varloop-research is (1..5 passes, default 3)."""
    path, _ = tiny
    out = tmp_path_factory.mktemp("inkling_varloop")
    cfg = json.loads((path / "config.json").read_text())
    (out / "config.json").write_text(json.dumps({**cfg, "loop_config": {"is_varloop": True}}))
    (out / "model.safetensors").symlink_to(path / "model.safetensors")
    return out


@pytest.fixture(scope="module")
def tiny_routed(tmp_path_factory):
    """A small variable-depth model whose experts at checkpoint precision run on sm_100 as the released checkpoints' do
    (``kernels/trtllm_moe.py``): 128 experts, top-8, stacks of 128-row blocks. The other tiny models' are too narrow."""
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(**{**TINY, "hidden_size": 256, "moe_intermediate_size": 128, "n_routed_experts": 128,
                                    "num_experts_per_tok": 8})
    path = tmp_path_factory.mktemp("inkling_routed")
    save_file(random_checkpoint(cfg, bf16_taps=True), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"],
                                                  "loop_config": {"is_varloop": True}}))
    return path


@pytest.fixture(scope="module")
def tiny_dense(tiny, tmp_path_factory):
    """``tiny_varloop`` with every expert routed (``num_experts_per_tok = n_routed_experts``): no top-k choice for
    fp32 rounding to flip, so decode can be held to the recompute oracle far into a sequence."""
    path, _ = tiny
    out = tmp_path_factory.mktemp("inkling_dense")
    cfg = json.loads((path / "config.json").read_text())
    (out / "config.json").write_text(json.dumps({**cfg, "num_experts_per_tok": cfg["n_routed_experts"],
                                                 "loop_config": {"is_varloop": True}}))
    (out / "model.safetensors").symlink_to(path / "model.safetensors")
    return out


# |decode - recompute| log-probability bound per depth on ``tiny_dense``: the loop amplifies the fp32 noise floor
# (ATOL) with each pass, to a few 1e-3 at depth 3; an off-by-one in the window, the rel extent or the windowed rows'
# trim moves them by about 0.3 (or to NaN)
DENSE_DECODE_ATOL = {1: 1e-3, 2: 1e-3, 3: 1e-2}


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_decode_far_past_the_window_matches_full_recompute(tiny_dense, depth, monkeypatch):
    """Prompts of 3-12 tokens and 40 decoded ones: far past the sliding window (6), the rel-bias extent (8) and the
    log-scaling floor (4), every token's log-probability is the uncached full prefill's, with every row poisoned once
    given back (the windowed rows that left the window among them). Guards the window, extent and trim rules."""
    from conftest import full_logits, poison

    prompts = random_prompts(6, 3, 12, seed=123)
    engine = _engine(tiny_dense, max_loops=3, disable_radix_cache=True)
    poison(engine, monkeypatch)
    sp = {"max_new_tokens": 40, "temperature": 0.0, "return_logprob": True, "num_loops": depth, "ignore_eos": True}
    outs = engine.generate(input_ids=prompts, sampling_params=sp)
    for prompt, out in zip(prompts, outs):
        logp = torch.log_softmax(full_logits(engine, prompt + out["output_ids"], depth), -1)
        for k, tok in enumerate(out["output_ids"]):
            err = abs(float(logp[len(prompt) - 1 + k, tok]) - out["meta_info"]["output_token_logprobs"][k])
            assert err < DENSE_DECODE_ATOL[depth], (depth, len(prompt) + k, err)  # (NaN fails too)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                                                          reason="needs CUDA"))])
@pytest.mark.parametrize("schedule", ["sync", "carry"])
def test_the_message_queries_are_ready_at_start_up_at_a_default_depth_of_one(tiny_varloop, schedule, device):
    """No forward of a depth-1 engine's start-up needs the pass messages' queries but those of its depth graphs: the
    fused path's copy holds the weights' values before any request (made inside a graph's capture, it held garbage until
    that graph had run), and after ``refresh_derived``."""
    engine = _engine(tiny_varloop, device=device, dtype="bfloat16" if device == "cuda" else "float32", num_loops=1,
                     max_loops=3, max_running_requests=16, max_context_len=512, depth_schedule=schedule)
    model = engine.runner.model
    want = lambda: torch.stack([model._message_queries(k) for k in range(model.loop_end - model.loop_start)])  # noqa: E731
    copy = model._fused_msg_queries
    assert torch.equal(copy, want())
    with torch.no_grad():
        model.model.llm.middle_cycle_cross_pass_queries.mul_(2)
    assert not torch.equal(copy, want())
    model.refresh_derived()
    assert model._fused_msg_queries is copy and torch.equal(copy, want())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_depth_graph_matches_eager_mixed_depths(tiny_varloop):
    """A decode batch of mixed depths replays a depth graph (model_executor/depth_graph.py): a stopped request's rows
    return at once in later loops' kernels (``SIMPLELOOP_SKIP_UNUSED_ROWS``); their conv states and KV go nowhere. The
    eager prefix views' tokens."""
    prompts = random_prompts(4, 4, 15, seed=9)
    sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in (3, 1, 2, 1)]
    runs = []
    for disable in (True, False):
        engine = _engine(tiny_varloop, device="cuda", disable_cuda_graph=disable, prefill_chunk_graph=False, max_loops=3)
        runs.append((engine, engine.generate(input_ids=prompts, sampling_params=sp)))
    dg = runs[1][0].runner.graph_runner.depth
    assert dg is not None and dg.replays > 0
    for eager, graph in zip(runs[0][1], runs[1][1]):
        assert eager["output_ids"] == graph["output_ids"]
        lp = zip(eager["meta_info"]["output_token_logprobs"], graph["meta_info"]["output_token_logprobs"])
        assert max(abs(a - b) for a, b in lp) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_cuda_depth_graph_skipping_unused_rows_keeps_every_output(tiny_varloop, temperature, monkeypatch):
    """``SIMPLELOOP_SKIP_UNUSED_ROWS``: in a depth graph's later loops the programs of a stopped request's rows return at
    once (and padding rows' in every loop; ``ForwardBatch.active_rows``): every request's tokens and log-probabilities
    are the plain depth graph's bit for bit, greedy and sampled, for a batch on the decode GEMVs (6 requests) and one
    past them (20: the gate and router GEMMs' row tiles)."""
    for n in (6, 20):
        prompts = random_prompts(n, 4, 15, seed=10 + n)
        sp = [{"max_new_tokens": 8, "temperature": temperature, "return_logprob": True, "num_loops": (3, 1, 2)[i % 3]}
              for i in range(n)]
        runs = []
        for skip in (False, True):
            monkeypatch.setenv("SIMPLELOOP_SKIP_UNUSED_ROWS", str(int(skip)))
            engine = _engine(tiny_varloop, device="cuda", prefill_chunk_graph=False, max_loops=3, max_running_requests=32)
            runs.append(engine.generate(input_ids=prompts, sampling_params=sp))
            assert engine.runner.graph_runner.depth.replays > 0
        for plain, skip in zip(*runs):
            assert plain["output_ids"] == skip["output_ids"]
            assert plain["meta_info"]["output_token_logprobs"] == skip["meta_info"]["output_token_logprobs"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_cuda_batches_without_their_graph_stand_in_a_deeper_one(tiny_varloop, temperature, monkeypatch):
    """A decode batch whose graph is missing (Inkling's start-up captures depth graphs of its default depth only, here 3
    of 1-3) replays the deeper depth graph of its size, its later loops masked (``depth_graph.STAND_IN``): mixed batches
    whose deepest request runs 2 loops, and uniform ones of depth 2, capture nothing; uniform ones of depth 1 capture
    their own at once (the depth-3 graph would triple their steps: ``STAND_IN_MAX_RATIO``); every request's tokens and
    log-probabilities are bit for bit those of the graphs captured for them on first use, greedy and sampled."""
    from simpleloop.model_executor import depth_graph

    prompts = random_prompts(5, 4, 15, seed=21)
    plans = [(2, 1, 2, 1, 1), (1,) * 5, (2,) * 5, (3, 1, 2, 1, 2)]
    outs = []
    for stand_in in (True, False):
        monkeypatch.setattr(depth_graph, "STAND_IN", stand_in)
        engine = _engine(tiny_varloop, device="cuda", prefill_chunk_graph=False, max_loops=3)
        gr = engine.runner.graph_runner
        assert {d for _, d in gr.depth.graphs} == {3} and {d for _, d, _ in gr.graphs} == {3}
        res = []
        for depths in plans:
            sp = [{"max_new_tokens": 8, "temperature": temperature, "return_logprob": True, "num_loops": d}
                  for d in depths]
            res += engine.generate(input_ids=prompts, sampling_params=sp)
        captured = {d for _, d in gr.depth.graphs} | {d for _, d, _ in gr.graphs}
        stood = sum(n for (_, d, _), n in gr.depth.stand_ins.items() if d == 2)
        assert (captured, stood > 0) == (({1, 3}, True) if stand_in else ({1, 2, 3}, False)), (captured, gr.depth.stand_ins)
        outs.append(res)
        del engine
    for a, b in zip(*outs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_cuda_graph_decode_matches_eager(tiny, precision):
    """Decode-step CUDA graphs (rel-bias tables in static buffers, static token rows
    for conv windows, fused MoE inside the graph) reproduce eager decoding. (Chunk graphs
    off: the batch's prefill runs eagerly in both engines, test_cuda_chunk_graphs_* check them.)"""
    path, _ = tiny
    prompts = random_prompts(3, 4, 15, seed=8)
    sp = {"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True}
    runs = []
    for disable in (True, False):
        engine = _engine(path, device="cuda", disable_cuda_graph=disable, expert_precision=precision,
                         prefill_chunk_graph=False)
        assert (engine.runner.graph_runner is None) == disable
        runs.append(engine.generate(input_ids=prompts, sampling_params=sp))
    for eager, graph in zip(*runs):
        assert eager["output_ids"] == graph["output_ids"]
        lp = zip(eager["meta_info"]["output_token_logprobs"], graph["meta_info"]["output_token_logprobs"])
        assert max(abs(a - b) for a, b in lp) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_start_up_product_warm_up_keeps_every_output(tiny, monkeypatch):
    """An engine that ran its eager prefill visit's cuBLAS products at start-up (``prefill_products`` through
    ``gemm.warm_up_rows``) gives the tokens and log-probabilities of one that did not; every product runs at the first
    and the last row count of its range."""
    from simpleloop.kernels import gemm

    path, _ = tiny
    prompts = random_prompts(6, 20, 300, seed=21)
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    outs = []
    for step in (0, 64):
        monkeypatch.setattr(gemm, "WARM_ROWS_STEP", step)
        engine = _engine(path, device="cuda", dtype="bfloat16", expert_precision="checkpoint")
        assert (engine.runner.startup.get("prefill_products", 0) > 0) == (step > 0)
        outs.append(engine.generate(input_ids=prompts, sampling_params=sp))
    _same_outputs(outs[1], outs[0])
    products = engine.runner.model.prefill_products(600)
    # sliding layers' packed projection, q / k / v of both layouts, the output projection, two message gates, two
    # bias-table extents
    assert len(products) >= 7
    with torch.no_grad():
        for run, rows in products:
            for m in (rows[0], rows[-1]):
                assert torch.isfinite(run(m).float()).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_prefill_graph_matches_eager(tiny, precision):
    """Single-request prefills replayed from padded prefill graphs (rel-bias tables in
    static buffers, conv offsets on the device, the whole MoE inside the graph) give the
    eager prefill's first tokens and log-probabilities. At checkpoint precision the
    prompts fill their buckets exactly: with padding the graph runs some kernels at the
    bucket's size (the token-tiled AttnRes from 256 tokens), whose other summation order
    the quantized activations amplify in this deliberately sensitive model (0.07 in a
    log-probability at 142 tokens)."""
    path, _ = tiny
    if precision == "dequantized":
        prompts = random_prompts(4, 5, 150, seed=11)  # several buckets, padded
    else:
        prompts = [random_prompts(1, n, n, seed=11 + n)[0] for n in (64, 128, 256)]
    one = {"max_new_tokens": 2, "temperature": 0.0, "return_logprob": True}
    graph = _engine(path, device="cuda", expert_precision=precision, disable_radix_cache=True)
    eager = _engine(path, device="cuda", expert_precision=precision, disable_radix_cache=True,
                    disable_prefill_graph=True)
    for p in prompts:
        a, b = graph.generate(input_ids=p, sampling_params=one), eager.generate(input_ids=p, sampling_params=one)
        la, lb = a["meta_info"]["output_token_logprobs"], b["meta_info"]["output_token_logprobs"]
        assert a["output_ids"] == b["output_ids"], (len(p), a["output_ids"], b["output_ids"])
        assert max(abs(x - y) for x, y in zip(la, lb)) < 1e-3, (len(p), la, lb)
    assert graph.runner.graph_runner.prefill_replays >= len(prompts), "prefill graphs were not used"


def _chunk_workload(eng):
    """Prefill forwards whose shapes are chunk-graph buckets exactly (chunked_prefill_size 128, the one token
    bucket): two prompts of 64 tokens (in a graph of 4 requests, two of them empty), four of 32, a prompt of 256
    (its first chunk a prefill graph, its second behind it), then a prefix-cache hit (128 tokens cached, 128 new).
    Generated tokens and log-probabilities of both rounds."""
    long = random_prompts(1, 256, 256, seed=41)[0]
    first = random_prompts(2, 64, 64, seed=42) + random_prompts(4, 32, 32, seed=43) + [long]
    hit = [long[:128] + random_prompts(1, 128, 128, seed=44)[0]]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    return [[(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in eng.generate(input_ids=p, sampling_params=sp)]
            for p in (first, hit)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_cuda_chunk_graphs_are_eager_prefill_bit_for_bit(tiny, precision):
    """Chunk graphs on one GPU (on by default: Inkling's eager prefill is launch-bound): prefill forwards of
    several requests, the later chunk of a long prompt and a prefix-cache hit replay them, with the conv windows'
    extend offsets in a static buffer and the rel-bias tables at the graph's request count and query bound. Where a
    batch fills its token bucket, the outputs are the eager prefill's bit for bit (the empty requests only add
    programs without work). (No mixed graphs: they would take the single prompts behind cached KV,
    ``CudaGraphRunner.can_run_prefix``.)"""
    path, _ = tiny
    kw = dict(device="cuda", expert_precision=precision, chunked_prefill_size=128, prefill_mixed_step=False)
    graphs, eager = _engine(path, **kw), _engine(path, prefill_chunk_graph=False, **kw)
    chunk = graphs.runner.graph_runner.chunk
    assert chunk is not None and eager.runner.graph_runner.chunk is None
    assert graphs.runner.settings["prefill_chunk_graph"].source == "rule"
    assert chunk.tokens == [128] and chunk.reqs == [1, 4, 16] and len(chunk.graphs) == 3
    assert _chunk_workload(graphs) == _chunk_workload(eager)
    assert chunk.replays == 4  # 2 x 64, 4 x 32, the long prompt's second chunk, the cache hit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_chunk_graphs_with_padding_match_eager(tiny):
    """Prefill batches short of their buckets: the padding tokens form a request of their own on the reserved row,
    and requests without tokens fill the request bucket. The eager prefill's tokens and close log-probabilities
    (the graph's GEMMs see more rows)."""
    path, _ = tiny
    sp = {"max_new_tokens": 3, "temperature": 0.0, "return_logprob": True}
    graph = _engine(path, device="cuda", disable_radix_cache=True)
    eager = _engine(path, device="cuda", disable_radix_cache=True, prefill_chunk_graph=False)
    chunk = graph.runner.graph_runner.chunk
    assert chunk.tokens == [256, 512]  # (the context length, 512, bounds the buckets)
    for seed, n, hi in ((12, 5, 90), (13, 2, 90), (14, 9, 50)):  # (at most 512 tokens: one forward, one graph)
        prompts = random_prompts(n, 17, hi, seed=seed)
        before = chunk.replays
        a, b = graph.generate(input_ids=prompts, sampling_params=sp), eager.generate(input_ids=prompts, sampling_params=sp)
        assert chunk.replays == before + 1, "the prefill forward did not replay a chunk graph"
        for x, y in zip(a, b):
            lx, ly = x["meta_info"]["output_token_logprobs"], y["meta_info"]["output_token_logprobs"]
            assert x["output_ids"] == y["output_ids"], (x["output_ids"], y["output_ids"])
            assert max(abs(p - q) for p, q in zip(lx, ly)) < 1e-3, (lx, ly)


def _arrive_while_decoding(eng, prompts, sp):
    """Two prompts start decoding, the others arrive one at a time while requests decode.
    Returns the requests in prompt order."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r = eng.scheduler, eng.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), sampling_params=SamplingParams.from_dict(sp),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]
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
    return reqs


@pytest.mark.parametrize("tokens", [None, 6])
def test_mixed_steps_match_full_recompute(tiny, tokens):
    """Prompts that ride in the decode steps (whole, or in chunks of at most 6 tokens, each
    behind the chunks before it): the conv states and KV of the prompt's rows and of the
    decoding requests' rows are written by the same forward. Every request matches the
    uncached recompute."""
    from conftest import full_logits

    path, _ = tiny
    prompts = random_prompts(2, 4, 9, seed=5) + random_prompts(4, 7, 20, seed=6)
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True}
    # (no prefix cache: a prompt that shares its first tokens with an earlier one takes a slot)
    engine = _engine(path, prefill_mixed_step=True, prefill_mixed_tokens=tokens, disable_radix_cache=True)
    reqs = _arrive_while_decoding(engine, prompts, sp)
    sch = engine.scheduler
    chunks = sum(-(-len(p) // (tokens or len(p))) for p in prompts[2:])
    assert sch.num_mixed_prompts == len(prompts) - 2 and sch.num_mixed_steps == chunks
    for prompt, q in zip(prompts, reqs):
        gen = q.output_ids
        logp = torch.log_softmax(full_logits(engine, prompt + gen), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logp[row].argmax()) == tok
            assert abs(float(logp[row, tok]) - q.output_logprobs[t]) < ATOL


def test_prompts_behind_hits_ride_beside_more_decoding_requests(tiny):
    """Inkling's prompts behind a prefix-cache hit ride in decode steps beside as many decoding requests as the mixed
    steps take, not only ``prefill_mixed_max_running`` (``Scheduler._mixed_pays``, ``wide``: their slot would be a
    forward of its own); a fresh text prompt keeps the bound. Every request matches the uncached recompute."""
    from conftest import full_logits

    path, _ = tiny
    # (prompts whose served tokens no near-tie of the experts' routing moves: with seed 70 instead, one decoding request
    # of this deliberately sensitive model reads 0.04 from its recompute under some schedules, with mixed steps or without)
    head = random_prompts(1, 10, 10, seed=90)[0]
    prompts = [head + random_prompts(1, 12, 12, seed=91)[0], random_prompts(1, 9, 9, seed=92)[0]] + [
        head + random_prompts(1, n, n, seed=93 + n)[0] for n in (5, 8)] + [random_prompts(1, 11, 11, seed=110)[0]]
    sp = {"max_new_tokens": 16, "temperature": 0.0, "return_logprob": True}
    engine = _engine(path, prefill_mixed_step=True, prefill_mixed_max_running=1)
    reqs = _arrive_while_decoding(engine, prompts, sp)
    sch = engine.scheduler
    assert sch._hits_ride and all(q.cached_prefix_len >= len(head) for q in reqs[2:4])
    assert sch.num_mixed_prompts == 2  # the two behind the hit; the fresh one, beside 2+ decoding requests, took a slot
    for prompt, q in zip(prompts, reqs):
        gen = q.output_ids
        logp = torch.log_softmax(full_logits(engine, prompt + gen), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logp[row].argmax()) == tok
            assert abs(float(logp[row, tok]) - q.output_logprobs[t]) < ATOL


def ride_whose_decoding_requests_end(path, short: bool = False, **kw):
    """A prompt rides in mixed steps in chunks of 2 tokens (``prefill_mixed_tokens``) while three requests decode; they
    all end during the ride, their rows go to the prefix cache, and the decode rows have used up the slack an
    optimistic admission left (``schedule_conservativeness`` 0). Nothing can carry the rest of the prompt: it is a
    prefill forward (``Scheduler._run_decode_overlap``). ``short``: even after the prefix cache is evicted the pool
    does not hold the rest (the first room check fails), so it goes on as a prompt being chunked. Returns the
    requests (the three, then the prompt's) and the engine."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    engine = _engine(path, max_loops=3, max_total_tokens=50, prefill_mixed_step=True, prefill_mixed_tokens=2,
                     chunked_prefill_size=64, schedule_conservativeness=0.0, **kw)
    sch, r = engine.scheduler, engine.runner

    def mk(i, prompt, n):
        return Req(rid=str(i), origin_input_ids=prompt, num_loops=2, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict(dict(max_new_tokens=n, temperature=0.0, ignore_eos=True,
                                                                 return_logprob=True)))

    dec = [mk(i, [1 + i, 2, 3, 4], 8) for i in range(3)]
    for q in dec:
        sch.add_request(q)
    for _ in range(3):
        sch.step()
    new = mk(9, list(range(10, 30)), 4)
    if short:  # (the room check of the rest of a prompt that nothing carries fails once)
        ensure, failed = sch._ensure, []

        def once_short(needs):
            if not failed and sch._ride is None and sch.chunked_req is None and new.kv_committed_len and not (
                    new.output_ids or any(q is new for q in sch.running)):
                failed.append(needs)
                return False
            return ensure(needs)

        sch._ensure = once_short
    sch.add_request(new)
    while sch.has_work():
        sch.step()
    sch.flush()
    assert sch.num_mixed_steps > 0 and (not short or failed)
    return dec + [new], engine


@pytest.mark.parametrize("short", [False, True])
def test_a_riding_prompt_whose_decoding_requests_end_gets_room_for_its_rest(tiny_varloop, short):
    """``ride_whose_decoding_requests_end``: the rest of the prompt gets room before its prefill forward (it was
    launched without, and the engine stopped: "admission already reserved the tokens"), or goes on in chunks; every
    request gets all its tokens, the prompt's the same either way, and every row comes back."""
    reqs, engine = ride_whose_decoding_requests_end(tiny_varloop, short)
    assert [len(q.output_ids) for q in reqs] == [8, 8, 8, 4]
    _no_leak(engine)
    if short:
        ref, _ = ride_whose_decoding_requests_end(tiny_varloop)
        assert [(q.output_ids, q.output_logprobs) for q in reqs] == [(q.output_ids, q.output_logprobs) for q in ref]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("tokens", [None, 64])
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_mixed_graph_matches_separate_steps(tiny, precision, tokens):
    """Fresh prompts arriving while requests decode: mixed graphs (the prefill attention
    kernel on the prompt's rows and the decode kernel on the decoding requests' rows; the
    prompt whole, or in chunks of 64 tokens behind one another) against a prefill forward
    followed by a decode step. Same first tokens, close log-probabilities (this model
    amplifies the kernels' different summation orders, see the prefill graphs; the prompts
    fill their buckets for the same reason)."""
    path, _ = tiny
    prompts = [random_prompts(1, n, n, seed=31 + n)[0] for n in (20, 30, 64, 128, 64, 128)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}

    def run(**kw):
        eng = _engine(path, device="cuda", expert_precision=precision, disable_radix_cache=True, **kw)
        return eng, _arrive_while_decoding(eng, prompts, sp)

    mixed, a = run(prefill_mixed_step=True, prefill_mixed_tokens=tokens)
    gr, sch = mixed.runner.graph_runner, mixed.scheduler
    chunks = sum(-(-len(p) // (tokens or len(p))) for p in prompts[2:])
    assert gr.mixed_ok and gr.mixed_replays == sch.num_mixed_steps == chunks, "mixed graphs were not used"
    sep, b = run(prefill_mixed_step=False)
    assert not sep.runner.graph_runner.mixed_ok and sep.scheduler.num_mixed_steps == 0
    for x, y in zip(a, b):
        assert x.output_ids[:2] == y.output_ids[:2], (len(x.origin_input_ids), x.output_ids, y.output_ids)
        n = next((i for i, (p, q) in enumerate(zip(x.output_ids, y.output_ids)) if p != q), len(x.output_ids))
        assert max(abs(p - q) for p, q in zip(x.output_logprobs[:n], y.output_logprobs[:n])) < 0.05


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10)
                    or os.environ.get("SIMPLELOOP_TMA_PREFILL", "1") == "0",
                    reason="needs the TMA prefill kernel (sm_90 / sm_100), the one that gathers")
def test_extend_batch_behind_a_shared_prefix_runs_in_groups(tiny, monkeypatch):
    """Requests behind one cached prefix in one extend batch: the prefill kernels' gathered K / V hold every
    request's keys, the shared prefix once per request (round 8: 128 requests behind a 32k-token prefix, 8 GiB per
    copy, out of memory). Past ``gather_limit`` the attention runs per group of requests: the same tokens and
    log-probabilities, bit for bit (bf16 on the TMA prefill kernel, which gathers)."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    path, _ = tiny
    head = random_prompts(1, 300, 300, seed=51)[0]
    tails = random_prompts(12, 64, 90, seed=52)
    sp = {"max_new_tokens": 4, "temperature": 0.0, "return_logprob": True}
    groups = []
    split = RB.kv_groups
    monkeypatch.setattr(RB, "kv_groups", lambda *a: groups.append(split(*a)) or groups[-1])

    def run(limit):
        monkeypatch.setattr(RB, "gather_limit", lambda ctx: limit)
        eng = _engine(path, device="cuda", dtype="bfloat16", prefill_chunk_graph=False, prefill_mixed_step=False,
                      chunked_prefill_size=4096)
        eng.generate(input_ids=head, sampling_params={"max_new_tokens": 1, "temperature": 0.0})
        groups.clear()
        out = eng.generate(input_ids=[head + t for t in tails], sampling_params=sp)
        assert all(o["meta_info"]["cached_tokens"] >= 256 for o in out)
        return [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in out]

    whole = run(1 << 30)
    assert groups and all(g is None for g in groups)
    grouped = run(1000)
    assert any(g is not None and len(g) >= 4 for g in groups)
    assert grouped == whole


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pointer_kernel_batch_behind_a_shared_prefix_runs_whole(tiny, monkeypatch):
    """Requests of fewer than 64 new tokens behind one cached prefix take the pointer prefill kernel, which reads the
    keys in place and gathers nothing: past ``gather_limit`` their batch still runs in one call per layer, not in
    groups (which would only add launches), with the tokens and log-probabilities of a limit it fits, bit for bit."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    path, _ = tiny
    head = random_prompts(1, 300, 300, seed=51)[0]
    tails = random_prompts(12, 8, 40, seed=53)
    sp = {"max_new_tokens": 4, "temperature": 0.0, "return_logprob": True}
    groups, calls = [], []
    split, pointer = RB.kv_groups, RB.rel_bias_attention_fwd
    monkeypatch.setattr(RB, "kv_groups", lambda *a: groups.append(split(*a)) or groups[-1])
    # the requests of each pointer-kernel call (host side: also called inside graph captures)
    monkeypatch.setattr(RB, "rel_bias_attention_fwd",
                        lambda *a, **kw: calls.append(kw["kv_pos0"].numel()) or pointer(*a, **kw))

    def run(limit):
        monkeypatch.setattr(RB, "gather_limit", lambda ctx: limit)
        eng = _engine(path, device="cuda", dtype="bfloat16", prefill_chunk_graph=False, prefill_mixed_step=False,
                      chunked_prefill_size=4096)
        eng.generate(input_ids=head, sampling_params={"max_new_tokens": 1, "temperature": 0.0})
        groups.clear()
        calls.clear()
        out = eng.generate(input_ids=[head + t for t in tails], sampling_params=sp)
        assert all(o["meta_info"]["cached_tokens"] >= 256 for o in out)
        return [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in out]

    whole = run(1 << 30)
    grouped = run(1000)
    # a call of 4+ requests behind the 300-token prefix reads 1200+ keys, past the limit: run whole, never grouped
    assert calls and max(calls) >= 4 and not groups
    assert grouped == whole


def _close_to(a_ids, a_lp, b_ids, b_lp, tol=0.05):
    """Same first two tokens; log-probabilities within ``tol`` up to the first token that differs."""
    assert a_ids[:2] == b_ids[:2], (a_ids, b_ids)
    n = next((i for i, (p, q) in enumerate(zip(a_ids, b_ids)) if p != q), len(a_ids))
    assert max(abs(p - q) for p, q in zip(a_lp[:n], b_lp[:n])) < tol, (a_lp, b_lp)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_text_prompt_behind_a_cached_prefix_replays_a_mixed_graph(tiny):
    """Chat prompts share the template's opening, so a text prompt usually starts behind a radix-cache hit. Inkling's
    eager prefill is launch-bound: such a prompt in a forward of its own replays the mixed graph of its tokens with
    no decode rows, not an eager forward (``CudaGraphRunner.can_run_prefix``); the uncached eager prefill's first
    tokens and close log-probabilities."""
    path, _ = tiny
    eng = _engine(path, device="cuda", prefill_mixed_step=True)
    gr = eng.runner.graph_runner
    assert gr.mixed_ok and gr.prefix_text
    head = random_prompts(1, 12, 12, seed=50)[0]
    sp = {"max_new_tokens": 4, "temperature": 0.0, "return_logprob": True}
    eng.generate(input_ids=head + [1, 2], sampling_params=sp)
    before, prefills, chunks = gr.mixed_replays, gr.prefill_replays, gr.chunk.replays
    prompt = head + random_prompts(1, 40, 40, seed=51)[0]
    out = eng.generate(input_ids=prompt, sampling_params=sp)
    assert out["meta_info"]["cached_tokens"] >= len(head)
    assert gr.mixed_replays == before + 1 and gr.prefill_replays == prefills and gr.chunk.replays == chunks
    ref = _engine(path, device="cuda", disable_cuda_graph=True, disable_radix_cache=True).generate(
        input_ids=prompt, sampling_params=sp)
    _close_to(out["output_ids"], out["meta_info"]["output_token_logprobs"], ref["output_ids"],
              ref["meta_info"]["output_token_logprobs"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_text_prompts_behind_cache_hits_ride_in_mixed_steps(tiny):
    """Text prompts that share an opening with an earlier prompt (radix-cache hits, as chat prompts do) ride in the
    decode steps behind their hits, as fresh prompts do (Inkling's eager prefill is launch-bound; ``Scheduler.
    _mixed_candidate``); first tokens and log-probabilities as eager prefill slots without the cache."""
    path, _ = tiny
    head = random_prompts(1, 10, 10, seed=60)[0]
    prompts = [head + random_prompts(1, 20, 20, seed=61)[0], random_prompts(1, 30, 30, seed=62)[0]] + [
        head + random_prompts(1, n, n, seed=63 + n)[0] for n in (8, 17, 30)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}
    eng = _engine(path, device="cuda", prefill_mixed_share=1e9, prefill_mixed_step=True)
    a = _arrive_while_decoding(eng, prompts, sp)
    gr, sch = eng.runner.graph_runner, eng.scheduler
    assert all(q.cached_prefix_len >= len(head) for q in a[2:])
    assert sch.num_mixed_prompts == 3 and gr.mixed_replays == sch.num_mixed_steps, (sch.num_mixed_prompts, gr.mixed_replays)
    ref = _engine(path, device="cuda", disable_cuda_graph=True, disable_radix_cache=True)
    b = _arrive_while_decoding(ref, prompts, sp)
    for x, y in zip(a, b):
        _close_to(x.output_ids, x.output_logprobs, y.output_ids, y.output_logprobs)


# ------------------------------------------------- checkpoint precision (release numerics)
def _kl(a: torch.Tensor, b: torch.Tensor) -> float:
    la, lb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
    return float((la.exp() * (la - lb)).sum(-1).mean())


def test_checkpoint_precision_quantizes_expert_activations(tiny):
    """The release declares NVFP4 / MXFP8 activations for its expert GEMMs: the
    checkpoint-precision engine differs from the dequantized one by far more than the
    fp32 noise floor (how far is a property of the weights: this random deep model
    amplifies it, the release's numbers are in docs/user_guide/supported_models.md)."""
    from conftest import full_logits

    path, hf = tiny
    prompt = random_prompts(1, 20, 20, seed=4)[0]
    q = full_logits(_engine(path, expert_precision="checkpoint"), prompt)
    d = full_logits(_engine(path), prompt)
    assert float((q - d).abs().max()) > 20 * _fp32_noise_floor(hf, prompt)
    engine = _engine(path, expert_precision="checkpoint")
    w13 = engine.runner.model.model.llm.layers[0].mlp.experts.w13
    assert w13.kind == "nvfp4" and w13.data.dtype == torch.uint8  # kept packed


@pytest.mark.parametrize("chunk", [5, 4096])
def test_checkpoint_precision_generation_matches_full_recompute(tiny, chunk):
    """Incremental decoding (paged KV, conv states, chunked prefill) at checkpoint
    precision reproduces an uncached full prefill: every row is quantized on its own,
    so only float reassociation separates the two (rarely moving a value across a
    rounding boundary, hence the looser tolerance)."""
    from conftest import full_logits

    path, _ = tiny
    engine = _engine(path, chunked_prefill_size=chunk, expert_precision="checkpoint")
    prompts = random_prompts(3, 4, 15, seed=8)
    outs = engine.generate(input_ids=prompts, sampling_params={
        "max_new_tokens": 8, "temperature": 0.0, "return_logprob": True})
    worst = 0.0
    for prompt, out in zip(prompts, outs):
        gen = out["output_ids"]
        logp = torch.log_softmax(full_logits(engine, prompt + gen), -1)
        for t, tok in enumerate(gen):
            row = len(prompt) - 1 + t
            assert int(logp[row].argmax()) == tok
            worst = max(worst, abs(float(logp[row, tok]) - out["meta_info"]["output_token_logprobs"][t]))
    assert worst < 1e-2, worst


@pytest.fixture(scope="module")
def tiny64(tmp_path_factory):
    """The tiny model with both expert stacks' K in whole 64-code stages (intermediate size 64): on
    Hopper its NVFP4 layers run on the 4-bit GEMMs of kernels/hopper_moe.py."""
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    cfg = Inkling2LoopTextConfig(**{**TINY, "moe_intermediate_size": 64})
    path = tmp_path_factory.mktemp("inkling64")
    save_file(random_checkpoint(cfg), str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"]}))
    return path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_two_engines_of_one_gpu_serve_at_once(tiny_routed):
    """Two MoE engines on one GPU, each generating from a thread of its own at the same time (``utils/device.device_turns``):
    the routing's counters and the expert GEMMs' metadata are the device's, and read across engines they were addresses
    of nothing (an illegal memory access)."""
    from test_engine import _two_at_once

    kw = dict(device="cuda", dtype="bfloat16", expert_precision="checkpoint", disable_radix_cache=True, max_loops=5,
              max_total_tokens=30000, max_context_len=2048)
    # (enough launches that the two threads' interleave: mixed depths and lengths, several calls)
    sp = [{"max_new_tokens": 8 + 7 * i % 33, "temperature": 0.0, "ignore_eos": True, "num_loops": 1 + i % 5} for i in range(24)]
    got, want = _two_at_once(_engine(tiny_routed, **kw), _engine(tiny_routed, **kw), random_prompts(24, 3, 200, seed=8), sp,
                             rounds=12)
    assert got == want


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_trtllm_gemms_run_in_bf16_engines_only(tiny_routed):
    """The TRT-LLM-gen expert GEMMs read a row's activations as pairs of bf16 values: a ``dtype="float32"`` engine keeps the
    Triton kernels (it ran them, on garbage), and float16 / float64, which this model's fused kernels do not take, are
    refused."""
    def on_trtllm(dtype):
        engine = _engine(tiny_routed, device="cuda", dtype=dtype, expert_precision="checkpoint")
        out = engine.generate(input_ids=[3, 4, 5, 6, 7], sampling_params={"max_new_tokens": 4, "temperature": 0.0,
                                                                          "return_logprob": True})
        assert all(-30 < lp <= 0 for lp in out["meta_info"]["output_token_logprobs"])
        return {m.w13.bmm_data is not None for m in engine.runner.model.modules() if type(m).__name__ == "Experts"}

    assert on_trtllm("bfloat16") == {torch.cuda.get_device_capability()[0] == 10} and on_trtllm("float32") == {False}
    for dtype in ("float16", "float64"):
        with pytest.raises(ValueError, match=dtype):
            _engine(tiny_routed, device="cuda", dtype=dtype, expert_precision="checkpoint")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_checkpoint_precision_64_cuda_matches_cpu_reference(tiny64):
    """As test_checkpoint_precision_cuda_matches_cpu_reference, with expert shapes the Hopper 4-bit
    GEMMs take: on H200 the NVFP4 layers' experts are kept only as the 4-bit stream (the
    default) and every MoE call of the prefill runs on them."""
    from conftest import full_logits

    from simpleloop.kernels import hopper_moe

    prompt = random_prompts(1, 20, 20, seed=4)[0]
    ref = full_logits(_engine(tiny64, expert_precision="checkpoint"), prompt)
    eng = _engine(tiny64, device="cuda", expert_precision="checkpoint")
    if torch.cuda.get_device_capability()[0] == 9 and hopper_moe.available():
        stacks = [w for m in eng.runner.model.modules() if type(m).__name__ == "Experts" for w in (m.w13, m.w2)]
        nv = [w for w in stacks if w.kind == "nvfp4"]
        assert nv and all(w.nib4 is not None and (w.data is None) == hopper_moe.only() for w in nv)
    got = full_logits(eng, prompt)
    assert int((got.argmax(-1) != ref.argmax(-1)).sum()) == 0
    assert _kl(ref, got) < 1e-4, _kl(ref, got)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_checkpoint_precision_cuda_matches_cpu_reference(tiny):
    """Fused CUDA path at checkpoint precision (Triton quantizers and block-scaled GEMMs)
    against the CPU reference path (layers/block_quant.py), both fp32."""
    from conftest import full_logits

    path, _ = tiny
    prompt = random_prompts(1, 20, 20, seed=4)[0]
    ref = full_logits(_engine(path, expert_precision="checkpoint"), prompt)
    got = full_logits(_engine(path, device="cuda", expert_precision="checkpoint"), prompt)
    assert int((got.argmax(-1) != ref.argmax(-1)).sum()) == 0
    assert _kl(ref, got) < 1e-4, _kl(ref, got)


def test_swiglu_math_argument(monkeypatch):
    """swiglu_math: "exact" / "approx" as asked (the CPU reference ops are always exact), "auto" by the GPU's
    compute capability, or by SIMPLELOOP_SWIGLU_MATH for A/B checks."""
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.models import inkling2

    with pytest.raises(ValueError, match="swiglu_math"):
        ServerArgs(model_path="x", swiglu_math="fast")
    cpu, gpu = torch.device("cpu"), torch.device("cuda", 0)
    monkeypatch.delenv("SIMPLELOOP_SWIGLU_MATH", raising=False)
    for cap, want in (((10, 0), True), ((9, 0), True), ((8, 9), False), ((12, 0), False)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, cap=cap: cap)
        assert inkling2.resolve_swiglu_approx("auto", gpu) is want
        assert inkling2.resolve_swiglu_approx("approx", gpu) is True
        assert inkling2.resolve_swiglu_approx("exact", gpu) is False
        assert inkling2.resolve_swiglu_approx("approx", cpu) is False and inkling2.resolve_swiglu_approx("auto", cpu) is False
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setenv("SIMPLELOOP_SWIGLU_MATH", "exact")
    assert inkling2.resolve_swiglu_approx("auto", gpu) is False and inkling2.resolve_swiglu_approx("approx", gpu) is True
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setenv("SIMPLELOOP_SWIGLU_MATH", "approx")
    assert inkling2.resolve_swiglu_approx("auto", gpu) is True and inkling2.resolve_swiglu_approx("exact", gpu) is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_swiglu_math_reaches_the_expert_kernels(tiny_bf16_taps, monkeypatch):
    """Checkpoint precision in bf16 on the GPU: every MoE takes the resolved math; the approximate instructions
    change the logits (last bits of a few activations, which this deliberately sensitive model amplifies: how close
    the kernels stay is tests/test_block_quant.py's matter) and "auto" equals the math it resolves to, bit for bit."""
    from conftest import full_logits

    from simpleloop.models.inkling2 import InklingMoE, resolve_swiglu_approx

    monkeypatch.delenv("SIMPLELOOP_SWIGLU_MATH", raising=False)
    prompt = random_prompts(1, 40, 40, seed=14)[0]
    logits = {}
    for math in ("exact", "approx", "auto"):
        eng = _engine(tiny_bf16_taps, device="cuda", dtype="bfloat16", expert_precision="checkpoint", swiglu_math=math)
        flags = {m.swiglu_approx for m in eng.runner.model.modules() if isinstance(m, InklingMoE)}
        assert flags == {resolve_swiglu_approx(math, eng.runner.device)}, (math, flags)
        logits[math] = full_logits(eng, prompt).float()
        out = eng.generate(input_ids=[prompt], sampling_params={"max_new_tokens": 4, "temperature": 0.0})
        assert len(out[0]["output_ids"]) == 4
    assert torch.equal(logits["auto"], logits["approx" if resolve_swiglu_approx("auto", torch.device("cuda", 0)) else "exact"])
    assert not torch.equal(logits["exact"], logits["approx"])
    assert torch.isfinite(logits["approx"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_split_gemms_take_one_term_only_for_bf16_valued_weights(tiny_bf16_taps, monkeypatch):
    """The router and message-gate weights are fp32 parameters. A checkpoint that stores them in bf16 (the released
    one) runs their split GEMMs with one bf16 term, bit for bit as with three; a weight with fp32-only values keeps
    three terms."""
    from conftest import full_logits

    from simpleloop.kernels import split3 as S3

    prompt = random_prompts(1, 40, 40, seed=5)[0]  # beyond 8 tokens: the split GEMMs, not the decode GEMVs

    def run(round_weights: bool, one_term: bool):
        monkeypatch.setattr(S3, "ONE_TERM", one_term)
        eng = _engine(tiny_bf16_taps, device="cuda", dtype="bfloat16", expert_precision="checkpoint", disable_cuda_graph=True)
        model = eng.runner.model
        if round_weights:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.endswith(("mlp.gate.weight", "forget_weight", "gain_weight")):
                        p.copy_(p.to(torch.bfloat16).to(p.dtype))
            model.prepare_fused()  # the derived stacks anew
        layers = model.model.llm.layers
        terms = {s.shape[0] for layer in layers for s in (layer._fused.router_w3, layer._fused.up3) if s is not None}
        return full_logits(eng, prompt), terms

    _, terms = run(False, True)
    assert terms == {3}, terms  # the random checkpoint's weights are not bf16 values
    one, terms = run(True, True)
    assert terms == {1}, terms
    three, terms = run(True, False)
    assert terms == {3}, terms
    assert torch.equal(one, three)


# ------------------------------------------------------------------ malformed expert tensors
def _model_for_loading(precision: str):
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    from simpleloop.loop.spec import PER_LOOP, LoopRuntime
    from simpleloop.models.inkling2 import Inkling2LoopForConditionalGeneration
    from simpleloop.utils.hf_config import HFConfig

    cfg = Inkling2LoopTextConfig(**TINY)
    hf = HFConfig({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"]})
    with torch.device("cpu"):
        model = Inkling2LoopForConditionalGeneration(hf, LoopRuntime(
            max_loops=3, kv_policy=PER_LOOP, expert_precision=precision, vision=False, cuda_graph=False))
    return cfg, model


E0 = "model.llm.layers.0.mlp.experts."  # NVFP4 in the tiny checkpoint (MXFP8: layers 6 and 7)
E6 = "model.llm.layers.6.mlp.experts."


@pytest.mark.parametrize("precision", ["checkpoint", "dequantized"])
@pytest.mark.parametrize("name, change, error", [
    (E0 + "w13_weight_scale", lambda t: t[..., :-1].contiguous(), "w13_scale: shape"),  # a block short
    (E0 + "w2_weight_scale", lambda t: t.view(torch.uint8), "w2_scale: dtype"),  # MXFP8's exponent bytes
    (E0 + "w2_weight_amax", lambda t: t[:-1].contiguous(), "w2_amax: shape"),  # an expert short
    (E0 + "w13_weight_outer_scale_denominator", lambda t: t.repeat(2), "w13_outer_scale_denominator"),
    (E6 + "w13_weight_scale", lambda t: t.view(torch.float8_e4m3fn), "w13_scale: dtype"),  # NVFP4's scale type
    (E6 + "w2_weight_scale", lambda t: torch.cat([t, t], dim=0), "w2_scale: shape"),  # twice the experts
])
def test_malformed_expert_tensors_are_refused_at_load(precision, name, change, error):
    cfg, model = _model_for_loading(precision)
    sd = random_checkpoint(cfg)
    sd[name] = change(sd[name])
    with pytest.raises(ValueError, match=error), torch.no_grad():
        model.load_weights(sd.items())


def test_an_expert_tensor_twice_is_refused():
    cfg, model = _model_for_loading("checkpoint")
    sd = random_checkpoint(cfg)
    with pytest.raises(KeyError, match="twice"), torch.no_grad():
        model.load_weights([*sd.items(), (E0 + "w2_weight_amax", sd[E0 + "w2_weight_amax"])])


@pytest.mark.parametrize("precision", ["checkpoint", "dequantized"])
def test_a_layer_needs_one_expert_format_at_checkpoint_precision(precision):
    """The expert kernels run a layer's w13 and w2 in one format: an NVFP4 w13 beside an MXFP8 w2 is refused at load
    at checkpoint precision; dequantized, both become model-dtype stacks and load."""
    cfg, model = _model_for_loading(precision)
    sd = {k: v for k, v in random_checkpoint(cfg).items() if not k.startswith(E0 + "w2_weight")}
    for suffix, t in _mxfp8(torch.Generator().manual_seed(3), cfg.n_routed_experts, cfg.hidden_size,
                            cfg.moe_intermediate_size).items():
        sd[E0 + "w2_weight" + suffix] = t
    with torch.no_grad():
        if precision == "checkpoint":
            with pytest.raises(ValueError, match="one format"):
                model.load_weights(sd.items())
        else:
            model.load_weights(sd.items())
            assert model.model.llm.layers[0].mlp.experts.w2.kind == "dense"


def _side_engine(path, monkeypatch, precision, side=True, **kw):
    """A CUDA engine of the tiny model whose fresh prompts prefill on the side stream (asked for: state slots keep it
    off by default), or not (the default: the same prefill graphs, in slots on the main stream)."""
    return _engine(path, device="cuda", dtype="bfloat16", expert_precision=precision, disable_radix_cache=True,
                   prefill_side_stream=True if side else None, **kw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_cuda_state_slot_prefill_graph_beside_decode_graphs_is_bit_identical(tiny_bf16_taps, monkeypatch, precision):
    """A prefill graph of the model with state slots (conv states) replayed on the side stream while decode graphs
    replay on the main one gives the logits it gives alone, and so do the decode graphs: besides their pools and
    capture streams the two kinds of graph keep the kernels' scratch apart (``PREFILL_LANE``: the MoE routing's
    counters, which a decode graph and a prefill graph counting at once would spoil), and each writes the conv-state
    rows of its own requests only."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, sort_by_depth
    from simpleloop.model_executor.forward_batch import ForwardMode

    from simpleloop import kernels as K
    from simpleloop.model_executor.cuda_graph_runner import PREFILL_LANE

    # (the tiny model's kernels are too short to collide reliably: TML on B200 gave 240 of 300 replays with other bits when its
    # prefill graphs took lane 0's counters; so the lanes are checked too, those the captures read their scratch from)
    captured, key_of = [], K.lane_scratch_key

    def key(*a):
        k = key_of(*a)
        if torch.cuda.is_current_stream_capturing():
            captured.append((torch.cuda.current_stream().cuda_stream, k[4]))
        return k

    monkeypatch.setattr(K, "lane_scratch_key", key)
    eng = _side_engine(tiny_bf16_taps, monkeypatch, precision)
    sch, r = eng.scheduler, eng.runner
    gr = r.graph_runner
    assert sch._side is gr.side_stream is not None and r.state_family
    side = {lane for stream, lane in captured if stream == gr.side_stream.cuda_stream}  # (the prefill graphs' captures)
    main = {lane for stream, lane in captured if stream == gr.stream.cuda_stream}
    assert PREFILL_LANE not in (0, 1) and side == {PREFILL_LANE} and main == {0}, (side, main)

    def req(rid, prompt):
        return Req(rid=rid, origin_input_ids=list(prompt), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict({"max_new_tokens": 64, "temperature": 0.0}))

    prompts = random_prompts(9, 60, 160, seed=23)
    for i, p in enumerate(prompts[:8]):
        sch.add_request(req(f"d{i}", p))
    while sch.waiting or sch._side_prefills or len(sch.running) < 8:
        sch.step()
    for _ in range(3):
        sch.step()
    sch.flush()
    running = sort_by_depth([q for q in sch.running if not q.finished])
    assert len(running) == 8
    fb_d = build_forward_batch(r, ForwardMode.DECODE, running, [[q.output_ids[-1]] for q in running])
    new = req("p", prompts[8])
    assert sch._init_req_memory(new)
    fb_p = build_forward_batch(r, ForwardMode.EXTEND, [new], [new.fill_ids])
    assert gr.can_run(fb_d) and gr.can_run_prefill(fb_p)
    ref_d, ref_p = r.forward(fb_d).clone(), r.forward(fb_p).clone()
    assert torch.equal(r.forward(fb_d), ref_d) and torch.equal(r.forward(fb_p), ref_p)  # (replays repeat exactly)
    for first in ("prefill", "decode"):
        for _ in range(4):
            torch.cuda.synchronize()
            outs = [r.forward(fb_d).clone()] if first == "decode" else []
            with torch.cuda.stream(gr.side_stream):
                got_p = r.forward(fb_p).clone()
            outs += [r.forward(fb_d).clone() for _ in range(4)]
            torch.cuda.synchronize()
            assert torch.equal(got_p, ref_p), first
            assert all(torch.equal(o, ref_d) for o in outs), first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("precision", ["dequantized", "checkpoint"])
def test_cuda_state_slot_prompts_prefill_on_the_side_stream(tiny_bf16_taps, monkeypatch, precision):
    """Prompts that arrive while requests decode prefill on the side stream, beside the decode graphs, for a model with
    state slots too; requests end and free their rows (KV and conv states) while others prefill. Each request's first
    token and its log-probability are those of the engine that prefills every prompt in a slot of its own on the main
    stream (the same prefill graph alone), nothing is lost or held: every row and slot comes back."""
    prompts = random_prompts(14, 20, 120, seed=31)
    sp = [{"max_new_tokens": 2 + i % 7, "temperature": 0.0, "return_logprob": True} for i in range(len(prompts))]
    outs = []
    for side in (True, False):
        eng = _side_engine(tiny_bf16_taps, monkeypatch, precision, side=side, prefill_mixed_step=False,
                           max_running_requests=6)
        sch, r = eng.scheduler, eng.runner
        assert (sch._side is not None) is side
        reqs = _arrive_while_decoding_each(eng, prompts, sp)
        assert all(q.finished and 1 <= len(q.output_ids) <= sp[i]["max_new_tokens"] for i, q in enumerate(reqs))
        if side:
            assert sch.num_side_prefills >= len(prompts) - 2 and not sch._side_prefills
        assert r.req_to_token_pool.available_size() == r.req_to_token_pool.size
        for a in r.allocators:
            assert a.available_size() == a.size
        outs.append([(q.output_ids[0], q.output_logprobs[0]) for q in reqs])
    assert outs[0] == outs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_a_side_stream_prompt_starts_beside_the_step_in_flight(tiny_bf16_taps, monkeypatch):
    """A prompt launched on the side stream runs beside the decode step in flight, although the launch of the step behind
    it gave back conv-state rows that the step in flight still reads (they wait for it): the pools hand the prompt rows
    given back earlier. (With one event for the last release the prompt waited for every release: TML's waited for the
    decode step in flight in 9 of 10 launches, 5-6 ms of a 15-20 ms first token.) Every row comes back."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    eng = _side_engine(tiny_bf16_taps, monkeypatch, "dequantized")
    sch, r = eng.scheduler, eng.runner
    prompts = random_prompts(3, 40, 40, seed=43)

    def req(rid, prompt, n):
        return Req(rid=rid, origin_input_ids=list(prompt), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict({"max_new_tokens": n, "temperature": 0.0}))

    eng.generate(input_ids=[prompts[2]], sampling_params={"max_new_tokens": 2, "temperature": 0.0})  # (its graph captured)
    for i in range(2):
        sch.add_request(req(f"d{i}", prompts[i], 40))
    while sch.waiting or sch._side_prefills or len(sch.running) < 2:
        sch.step()
    for _ in range(3):
        sch.step()
    torch.cuda._sleep(400_000_000)  # the decode step in flight takes long ...
    sch.step()  # ... and the launch of the one behind it gives back the conv-state rows that it no longer reads
    busy = torch.cuda.current_stream().record_event()
    assert any(not e.query() for a in r.allocators for _, e, _ in a.behind), "nothing given back behind the step"
    new = req("p", prompts[2], 4)
    sch.add_request(new)
    assert sch._feed_side() is None and sch._side_prefills
    sch._side_prefills[-1].done.synchronize()
    assert not busy.query(), "the prompt waited for the step in flight"
    while sch.has_work():
        sch.step()
    sch.flush()
    assert len(new.output_ids) == 4 and not sch.running
    torch.cuda.synchronize()
    pool = r.req_to_token_pool
    assert sorted(pool.all_free()) == list(range(pool.size))
    for a in r.allocators:
        assert sorted(a.all_free().tolist()) == list(range(1, a.size + 1))


def _arrive_while_decoding_each(eng, prompts, sps):
    """As ``_arrive_while_decoding``, each request with its own sampling parameters, one arrival per step."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sch, r = eng.scheduler, eng.runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p),
                sampling_params=SamplingParams.from_dict({k: v for k, v in sp.items() if k != "num_loops"}),
                num_loops=sp.get("num_loops", r.default_loops), kv_policy=r.runtime.kv_policy)
            for i, (p, sp) in enumerate(zip(prompts, sps))]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    for q in reqs[2:]:
        sch.add_request(q)
        sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    return reqs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("stage_side", [False, True])
def test_cuda_side_stream_prefills_beside_stage_steps(tiny_varloop, stage_side):
    """Stage steps (``depth_schedule="carry"``, requests of depths 1-3) run beside side-stream prefills: a stage step waits
    on the device for the prefills ``_decode_gate`` picks and takes none of their requests, which join once their
    prefills are committed. Each request's first token and its log-probability are those of the carry engine that
    prefills every prompt in a slot (the same prefill graph alone); every request ends, every row comes back."""
    prompts = random_prompts(14, 20, 120, seed=37)
    sp = [{"max_new_tokens": 3 + i % 6, "temperature": 0.0, "return_logprob": True, "num_loops": 1 + i % 3}
          for i in range(len(prompts))]
    outs = []
    for side in (True, False):
        eng = _engine(tiny_varloop, device="cuda", dtype="bfloat16", max_loops=3, disable_radix_cache=True,
                      depth_schedule="carry", stage_side_stream=stage_side, prefill_side_stream=True if side else None,
                      prefill_mixed_step=False, max_running_requests=6)
        sch, r = eng.scheduler, eng.runner
        assert (sch._side is not None) is side and sch.stage is not None
        beside, launch = [0], sch._launch_stage

        def counted(*a, **kw):
            beside[0] += bool(sch._side_prefills)
            return launch(*a, **kw)

        sch._launch_stage = counted
        reqs = _arrive_while_decoding_each(eng, prompts, sp)
        assert all(q.finished and 1 <= len(q.output_ids) <= sp[i]["max_new_tokens"] for i, q in enumerate(reqs))
        if side:  # (an arrival that finds every running slot taken waits for a refill: a slot on the main stream)
            assert sch.num_side_prefills >= len(prompts) // 2 and not sch._side_prefills and beside[0] > 0, beside
        assert r.req_to_token_pool.available_size() == r.req_to_token_pool.size
        for a in r.allocators:
            assert a.available_size() == a.size
        outs.append([(q.output_ids[0], q.output_logprobs[0]) for q in reqs])
    assert outs[0] == outs[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_a_prompt_for_the_side_stream_ends_the_stage_step_being_launched(tiny_varloop):
    """Stage steps of a whole cycle (``stage_side_stream``): a prompt that arrives while one is launched ends it at its next
    token boundary (``Scheduler._cut_stage``, ``_slot_waits``), as one for a slot does, and starts on the side stream
    right behind that boundary instead of beside the rest of the cycle (TML, B200: first tokens 10-45% later than with
    slots). Its first token and log-probability are those of the engine that prefills every prompt in a slot; every row
    comes back."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    prompts = random_prompts(12, 20, 120, seed=41)
    outs = []
    for side in (True, False):
        eng = _engine(tiny_varloop, device="cuda", dtype="bfloat16", max_loops=3, disable_radix_cache=True,
                      depth_schedule="carry", stage_side_stream=True, prefill_side_stream=True if side else None,
                      prefill_mixed_step=False, max_running_requests=6)
        sch, r = eng.scheduler, eng.runner
        assert (sch._side is not None) is side and sch._late
        reqs = [Req(rid=str(i), origin_input_ids=list(p), num_loops=1 + i % 3, kv_policy=r.runtime.kv_policy,
                    sampling_params=SamplingParams.from_dict({"max_new_tokens": 6 + i % 4, "temperature": 0.0,
                                                              "return_logprob": True}))
                for i, p in enumerate(prompts)]
        late, calls, seq = reqs[3:], [0], []
        stage_step, launch = r.stage.step, sch._launch_prefill

        def hook():  # (a prompt arrives at every second hand-over while requests decode: during stage launches too)
            calls[0] += 1
            if late and sch.running and calls[0] % 2 == 0:
                sch.add_request(late.pop(0))
                return 1
            return 0

        def step(plan, *a, **kw):
            out = stage_step(plan, *a, **kw)
            seq.append("cut" if out[2] is not plan else "stage")
            return out

        def prefill(*a, **kw):
            seq.append("side" if sch._side is not None and torch.cuda.current_stream() == sch._side else "slot")
            return launch(*a, **kw)

        r.stage.step, sch._launch_prefill = step, prefill
        for q in reqs[:3]:
            sch.add_request(q)
        sch.arrival_hook = hook
        while sch.has_work() or late:
            if not sch.has_work():
                sch.add_request(late.pop(0))
            sch.step()
        sch.flush()
        sch.arrival_hook = None
        assert all(q.finished and len(q.output_ids) == 6 + i % 4 for i, q in enumerate(reqs))
        assert sch.num_stage_cuts == seq.count("cut") >= 2, seq
        assert ("cut", "stage") not in set(zip(seq, seq[1:])), seq  # (the prompt's forward right behind the cut)
        if side:
            assert ("cut", "side") in set(zip(seq, seq[1:])) and not sch._side_prefills, seq
        assert r.req_to_token_pool.available_size() == r.req_to_token_pool.size
        for a in r.allocators:
            assert a.available_size() == a.size
        outs.append([(q.output_ids[0], q.output_logprobs[0]) for q in reqs])
    assert outs[0] == outs[1]
