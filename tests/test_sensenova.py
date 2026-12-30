"""SenseNova-Loop (``models/sensenova_loop.py``) against an oracle (CPU, float32).

The oracle runs HF transformers' native ``qwen3_5`` decoder layers (Gated DeltaNet on HF's PyTorch chunked rule,
gated attention through SDPA, yarn rope from HF's rope utilities) through the release's execution plan, with the
mHC routing written here from the vendor's description (``modeling_sensenova_loop.py``, which the engine never
runs): layers before the loop once, the loop's layers ``eval_count`` times (each pass widening into the streams at
its first layer and taking their mean after its last), the rest once. A tiny random checkpoint in the release's
format (``model.language_model.*``, float32 routers and A_log / dt_bias, the unused ``loop_gate``, an ``mtp.*``
file) is loaded by both.
"""

import copy
import json
import math

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from conftest import VOCAB, full_logits, random_prompts
from simpleloop import Engine

transformers = pytest.importorskip("transformers")
hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

TEXT = dict(
    model_type="qwen3_5_text", vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=8,
    num_attention_heads=4, num_key_value_heads=2, head_dim=64, attn_output_gate=True,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, full_attention_interval=4, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
    max_position_embeddings=1024, tie_word_embeddings=False, eos_token_id=VOCAB + 1, pad_token_id=0,
    rope_parameters=dict(rope_type="yarn", rope_theta=10000.0, factor=2.0, original_max_position_embeddings=64,
                         partial_rotary_factor=0.25, mrope_interleaved=True, mrope_section=[2, 1, 1]),
)
LOOP = dict(start=1, end=6, counts=[2], eval_count=2)  # layers 1-5 (linear x2, full, linear x2) twice
MHC = dict(start=1, end=6, streams=2, iterations=20, pre_scale=1.0, fixed_identity=False)
ATOL = 1e-3


def full_config(**over) -> dict:
    return {"architectures": ["SenseNovaLoopForConditionalGeneration"], "model_type": "sensenova_loop",
            "text_config": dict(TEXT), "loop_settings": dict(LOOP), "mhc": dict(MHC), "eos_token_id": VOCAB + 1,
            "tie_word_embeddings": False, **over}


def random_checkpoint(seed: int = 0, gain: float = 1.0) -> tuple[dict, dict]:
    """(model tensors, mtp tensors) in the release's names. ``gain`` scales the projections' weights: the default
    (strong) weights make the model sensitive, so that the fp32 tests see small errors; bf16 tests use weaker ones,
    under which bf16 rounding does not dominate (``gentle``)."""
    g = torch.Generator().manual_seed(seed)
    t = TEXT
    hid, inter = t["hidden_size"], t["intermediate_size"]
    h, hkv, d = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    hk, hv, dk, dv = (t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"],
                      t["linear_value_head_dim"])
    conv = 2 * hk * dk + hv * dv
    lin = lambda o, i, s=0.15: torch.randn(o, i, generator=g) * s * gain  # noqa: E731
    small = lambda *shape: 0.2 * torch.randn(*shape, generator=g)  # noqa: E731  (zero-centred norm weights)
    pre = "model.language_model."
    sd = {pre + "embed_tokens.weight": torch.randn(VOCAB, hid, generator=g), pre + "norm.weight": small(hid),
          "lm_head.weight": lin(VOCAB, hid), pre + "loop_gate.logits": torch.randn(hid, generator=g)}
    for i in range(t["num_hidden_layers"]):
        p = f"{pre}layers.{i}."
        sd.update({p + "input_layernorm.weight": small(hid), p + "post_attention_layernorm.weight": small(hid),
                   p + "mlp.gate_proj.weight": lin(inter, hid), p + "mlp.up_proj.weight": lin(inter, hid),
                   p + "mlp.down_proj.weight": lin(hid, inter)})
        if t["layer_types"][i] == "linear_attention":
            a = p + "linear_attn."
            sd.update({
                a + "in_proj_qkv.weight": lin(conv, hid), a + "in_proj_z.weight": lin(hv * dv, hid),
                a + "in_proj_b.weight": lin(hv, hid, 0.3), a + "in_proj_a.weight": lin(hv, hid, 0.3),
                a + "conv1d.weight": torch.randn(conv, 1, 4, generator=g) * 0.4,
                a + "A_log": torch.log(torch.rand(hv, generator=g) * 4 + 0.5),
                a + "dt_bias": torch.randn(hv, generator=g) * 0.5,
                a + "norm.weight": 1 + 0.2 * torch.randn(dv, generator=g),
                a + "out_proj.weight": lin(hid, hv * dv),
            })
        else:
            a = p + "self_attn."
            sd.update({a + "q_proj.weight": lin(2 * h * d, hid), a + "k_proj.weight": lin(hkv * d, hid),
                       a + "v_proj.weight": lin(hkv * d, hid), a + "o_proj.weight": lin(hid, h * d),
                       a + "q_norm.weight": small(d), a + "k_norm.weight": small(d)})
        if LOOP["start"] <= i < LOOP["end"]:
            for r in ("mhc_attn", "mhc_ffn"):
                sd[p + f"{r}.weight"] = lin(8, 2 * hid, 0.3)
                sd[p + f"{r}.bias"] = torch.randn(8, generator=g)
    mtp = {"mtp.fc.weight": lin(hid, 2 * hid), "mtp.norm.weight": small(hid)}
    return {k: v.contiguous() for k, v in sd.items()}, mtp


# ------------------------------------------------------------------------------------------------ oracle
def _sinkhorn(logits, iterations):
    for _ in range(iterations):
        logits = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
        logits = logits - torch.logsumexp(logits, dim=-2, keepdim=True)
    return logits.exp()


class Oracle(torch.nn.Module):
    """HF ``Qwen3_5DecoderLayer``s run through the release's plan, with mHC routing."""

    def __init__(self, cfg: dict, sd: dict):
        super().__init__()
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

        tc = Qwen3_5TextConfig(**{k: v for k, v in cfg["text_config"].items() if k != "model_type"})
        tc._attn_implementation = "sdpa"
        self.tc, self.loop, self.mhc = tc, cfg["loop_settings"], cfg["mhc"]
        n = tc.num_hidden_layers
        self.layers = torch.nn.ModuleList([hf.Qwen3_5DecoderLayer(tc, i) for i in range(n)])
        self.rotary = hf.Qwen3_5TextRotaryEmbedding(tc)
        self.norm = hf.Qwen3_5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps)
        self.embed = torch.nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.lm_head = torch.nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)
        self.routers = {}
        pre = "model.language_model."
        with torch.no_grad():
            for i, layer in enumerate(self.layers):
                for name, p in layer.named_parameters():
                    p.copy_(sd[f"{pre}layers.{i}.{name}"].view(p.shape))
                if self.loop["start"] <= i < self.loop["end"]:
                    self.routers[i] = {r: (sd[f"{pre}layers.{i}.{r}.weight"], sd[f"{pre}layers.{i}.{r}.bias"])
                                       for r in ("mhc_attn", "mhc_ffn")}
            self.norm.weight.copy_(sd[pre + "norm.weight"])
            self.embed.weight.copy_(sd[pre + "embed_tokens.weight"])
            self.lm_head.weight.copy_(sd["lm_head.weight"])

    def plan(self, passes=None):
        a, b = self.loop["start"], self.loop["end"]
        return [*range(a), *[i for _ in range(passes or self.loop["eval_count"]) for i in range(a, b)],
                *range(b, self.tc.num_hidden_layers)]

    def _route(self, i, which, r):
        w, b = self.routers[i][which]
        s = self.mhc["streams"]
        flat = r.flatten(-2).float()
        logits = F.linear(flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-6), w, b)
        pre, post = logits[..., :s].sigmoid(), 2 * logits[..., s : 2 * s].sigmoid()
        mix = _sinkhorn(logits[..., 2 * s :].unflatten(-1, (s, s)), self.mhc["iterations"])
        branch = (pre.to(r.dtype).unsqueeze(-2) @ r).squeeze(-2)
        return branch, post, mix

    @staticmethod
    def _merge(r, y, post, mix):
        return mix.to(r.dtype) @ r + post.to(y.dtype).unsqueeze(-1) * y.unsqueeze(-2)

    @torch.no_grad()
    def forward(self, ids, passes=None):
        h = self.embed(torch.tensor([ids]))
        pos = torch.arange(len(ids))[None]
        pe = self.rotary(h, pos)
        a, b, s = self.loop["start"], self.loop["end"], self.mhc["streams"]
        for i in self.plan(passes):
            layer = self.layers[i]
            if not a <= i < b:
                h = layer(h, position_embeddings=pe, attention_mask=None, position_ids=pos)
                continue
            r = h.unsqueeze(-2).expand(*h.shape[:-1], s, h.shape[-1]).contiguous() if i == a else h
            branch, post, mix = self._route(i, "mhc_attn", r)
            x = layer.input_layernorm(branch)
            if layer.block_type == "linear_attention":
                y = layer.linear_attn(hidden_states=x, attention_mask=None)
            else:
                y, _ = layer.self_attn(hidden_states=x, position_embeddings=pe, attention_mask=None, position_ids=pos)
            r = self._merge(r, y, post, mix)
            branch, post, mix = self._route(i, "mhc_ffn", r)
            r = self._merge(r, layer.mlp(layer.post_attention_layernorm(branch)), post, mix)
            h = r.mean(-2) if i == b - 1 else r
        return self.lm_head(self.norm(h))[0]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    cfg = full_config()
    path = tmp_path_factory.mktemp("sensenova")
    sd, mtp = random_checkpoint()
    save_file(sd, str(path / "model.safetensors"))
    save_file(mtp, str(path / "mtp.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    return path, Oracle(cfg, sd).eval()


@pytest.fixture(scope="module")
def gentle(tmp_path_factory):
    """The tiny model with weaker projections (gain 0.5) for the bf16 tests: bf16 rounding then moves its greedy
    log-probabilities by about 0.015 on average (the default weights: 0.37, argmax agreement with fp32 0.6)."""
    path = tmp_path_factory.mktemp("sensenova_gentle")
    sd, mtp = random_checkpoint(gain=0.5)
    save_file(sd, str(path / "model.safetensors"))
    save_file(mtp, str(path / "mtp.safetensors"))
    (path / "config.json").write_text(json.dumps(full_config()))
    return path


def _engine(path, **kw):
    args = dict(model_path=str(path), device="cpu", dtype="float32", skip_tokenizer_init=True,
                max_total_tokens=4096, max_running_requests=16,
                prefill_interleave_waiting=4, prefill_drain_tokens=4096, prefill_mixed_burst=0,
                prefill_mixed_tokens=0)  # (as conftest)
    return Engine(**{**args, **kw})


def _noise_floor(oracle, prompt) -> float:
    """The oracle's own output change when every weight moves by one fp32 rounding step."""
    g = torch.Generator().manual_seed(0)
    bumped = copy.deepcopy(oracle)
    with torch.no_grad():
        for p in bumped.parameters():
            p.mul_(1 + torch.randn(p.shape, generator=g) * 2**-23)
        for i, rs in bumped.routers.items():
            bumped.routers[i] = {k: tuple(t * (1 + torch.randn(t.shape, generator=g) * 2**-23) for t in v)
                                 for k, v in rs.items()}
    return float((oracle(prompt) - bumped(prompt)).abs().max())


# ----------------------------------------------------------------------- helpers (as test_inkling's)
def _tree_rows(tree, g: int) -> list[int]:
    """The rows of family ``g`` the prefix cache holds (of a sparse node, the rows its rule keeps)."""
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
    """Every row of every family is free or held by the prefix cache, exactly once."""
    sch, runner = engine.scheduler, engine.runner
    pool = runner.req_to_token_pool
    assert not sch.running and sorted(pool.all_free()) == list(range(pool.size))
    cached = sch.tree_cache.total_size() if hasattr(sch.tree_cache, "total_size") else 0
    assert runner.token_allocator.available_size() + cached == runner.max_total_tokens
    for g in range(1, len(runner.allocators)):
        assert runner.allocators[g].available_size() + sch.tree_cache.window_size(g) == runner.family_capacity[g], g
    for g, alloc in enumerate(runner.allocators):
        rows = alloc.all_free().tolist() + _tree_rows(sch.tree_cache, g)
        assert sorted(rows) == list(range(1, alloc.size + 1)), g


def _arrive_while_decoding(eng, prompts, sp):
    """Two prompts start decoding, the others arrive one at a time while requests decode (requests in prompt
    order)."""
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


# ------------------------------------------------------------------------------------------------- tests
def test_reference_rule_matches_hf_chunked_and_recurrent():
    """``layers/gated_delta.chunk_rule`` is HF's chunked rule (and so its recurrent one) on one sequence, for any
    split of the sequence carried through the state."""
    from simpleloop.layers.gated_delta import chunk_rule

    g = torch.Generator().manual_seed(3)
    n, h, dk, dv = 150, 3, 16, 8
    q, k = torch.randn(n, h, dk, generator=g), torch.randn(n, h, dk, generator=g)
    v = torch.randn(n, h, dv, generator=g)
    gg = -torch.rand(n, h, generator=g) * 2
    beta = torch.rand(n, h, generator=g)
    s0 = torch.randn(h, dk, dv, generator=g) * 0.1
    ref, ref_s = hf.torch_chunk_gated_delta_rule(q[None], k[None], v[None], gg[None], beta[None],
                                                 initial_state=s0[None], output_final_state=True,
                                                 use_qk_l2norm_in_kernel=True)
    rec, rec_s = hf.torch_recurrent_gated_delta_rule(q[None], k[None], v[None], gg[None], beta[None],
                                                     initial_state=s0[None], output_final_state=True,
                                                     use_qk_l2norm_in_kernel=True)
    o, s = chunk_rule(q, k, v, gg, beta, s0)
    assert torch.equal(o, ref[0]) and torch.equal(s, ref_s[0])
    assert (o - rec[0]).abs().max() < 1e-4 and (s - rec_s[0]).abs().max() < 1e-4
    outs, st = [], s0
    for a, b in ((0, 1), (1, 70), (70, 149), (149, 150)):
        o2, st = chunk_rule(q[a:b], k[a:b], v[a:b], gg[a:b], beta[a:b], st)
        outs.append(o2)
    assert (torch.cat(outs) - o).abs().max() < 1e-4 and (st - s).abs().max() < 1e-4


def test_yarn_matches_hf():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from simpleloop.models.sensenova_loop import rope_from_text_config
    from simpleloop.utils.hf_config import HFConfig

    tc = Qwen3_5TextConfig(**{k: v for k, v in TEXT.items() if k != "model_type"})
    ref = hf.Qwen3_5TextRotaryEmbedding(tc)
    ours = rope_from_text_config(HFConfig(dict(TEXT)), TEXT["head_dim"])
    assert torch.equal(ours.inv_freq, ref.inv_freq) and ours.mscale == ref.attention_scaling
    pos = torch.arange(300)
    cos, sin = ref(torch.zeros(1, dtype=torch.float32), pos[None])
    c, s = ours._cos_sin(pos, None)
    assert torch.equal(torch.cat([c, c], -1), cos[0]) and torch.equal(torch.cat([s, s], -1), sin[0])


def test_layout_has_a_state_row_per_visit(tiny):
    path, _ = tiny
    engine = _engine(path)
    layout = engine.runner.cache_layout
    # 2 full-attention layers outside the loop (7) or inside (3: twice) -> 3 KV slots; 6 linear layers, 4 of them
    # in the loop -> (2 + 4 x 2) visits x {conv, rec}
    assert len(layout.slots) == 3
    assert len(layout.state_slots) == 2 * 10
    rec = [s for s in layout.state_slots if s.dtype is torch.float32]
    assert len(rec) == 10 and all(s.dim == 4 * 16 * 16 and s.window == 2 for s in rec)
    ckpt = engine.runner.state_ckpt
    assert ckpt is not None and ckpt.always and ckpt.dense_tokens == 0


def test_prefill_matches_oracle(tiny):
    path, oracle = tiny
    engine = _engine(path)
    for prompt in (random_prompts(1, 20, 20, seed=4)[0], random_prompts(1, 150, 150, seed=5)[0]):
        ref = oracle(prompt)
        got = full_logits(engine, prompt)
        assert got.shape == ref.shape
        noise = _noise_floor(oracle, prompt)
        err = float((got - ref).abs().max())
        assert err < 4 * noise + 1e-5, (len(prompt), err, noise)
    # the loop matters: one pass differs
    assert (oracle(prompt, passes=1) - ref).abs().max() > 0.1


@pytest.mark.parametrize("chunk", [5, 4096])
def test_generation_matches_full_recompute_and_oracle(tiny, chunk):
    """State rows under continuous batching and chunked prefill reproduce an uncached prefill; greedy tokens match
    the oracle's."""
    path, oracle = tiny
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
        ids = list(prompt)
        for _ in range(8):
            ids.append(int(oracle(ids)[-1].argmax()))
        assert ids[len(prompt):] == gen


def test_prefix_cache_resumes_at_a_previous_end(tiny):
    """A request extending a finished one resumes from the state rows its end left (the sparse rule keeps rows at
    each forward's last two positions only) and still matches the recompute oracle."""
    path, _ = tiny
    engine = _engine(path)
    base = random_prompts(1, 12, 12, seed=2)[0]
    first = engine.generate(input_ids=base, sampling_params={"max_new_tokens": 3, "temperature": 0.0})
    prompt = base + first["output_ids"] + [7, 8, 9]
    out = engine.generate(input_ids=prompt, sampling_params={
        "max_new_tokens": 6, "temperature": 0.0, "return_logprob": True})
    assert out["meta_info"]["cached_tokens"] > 0
    logp = torch.log_softmax(full_logits(engine, prompt + out["output_ids"]), -1)
    for t, tok in enumerate(out["output_ids"]):
        assert abs(float(logp[len(prompt) - 1 + t, tok]) - out["meta_info"]["output_token_logprobs"][t]) < ATOL
    # a prompt that only shares a prefix inside an earlier prompt (no row there) recomputes from the start
    other = base[:6] + [1, 2, 3]
    out = engine.generate(input_ids=other, sampling_params={"max_new_tokens": 2, "temperature": 0.0})
    assert out["meta_info"]["cached_tokens"] == 0


def test_repeated_prompt_hits_and_matches(tiny):
    path, _ = tiny
    engine = _engine(path)
    prompt = random_prompts(1, 30, 30, seed=11)[0]
    sp = {"max_new_tokens": 5, "temperature": 0.0, "return_logprob": True}
    a = engine.generate(input_ids=prompt, sampling_params=sp)
    b = engine.generate(input_ids=prompt, sampling_params=sp)
    assert b["meta_info"]["cached_tokens"] > 0 and a["output_ids"] == b["output_ids"]
    for x, y in zip(a["meta_info"]["output_token_logprobs"], b["meta_info"]["output_token_logprobs"]):
        assert abs(x - y) < ATOL


@pytest.mark.parametrize("radix", [False, True])
def test_rows_are_freed(tiny, radix):
    """Every row of every family ends free or held by the prefix cache, exactly once (test_inkling's check)."""
    path, _ = tiny
    engine = _engine(path, chunked_prefill_size=7, disable_radix_cache=not radix)
    prompts = random_prompts(4, 5, 25, seed=21)
    engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 6, "temperature": 0.0})
    engine.generate(input_ids=[p + [3, 4] for p in prompts], sampling_params={"max_new_tokens": 3, "temperature": 0.0})
    _no_leak(engine)


def test_skips_mtp_vision_and_loop_gate(tiny):
    path, _ = tiny
    engine = _engine(path)
    names = {n for n, _ in engine.runner.model.named_parameters()}
    assert not any(n.startswith(("mtp.", "model.visual.")) or "loop_gate" in n for n in names)
    mhc = engine.runner.model.model.language_model.layers[1].mhc_attn
    assert mhc.weight.dtype == torch.float32  # the routers stay float32 in any model dtype


def test_config_checks():
    from simpleloop.models.sensenova_loop import loop_settings
    from simpleloop.utils.hf_config import HFConfig

    assert loop_settings(HFConfig(full_config())) == (1, 6, 2)
    with pytest.raises(ValueError):
        loop_settings(HFConfig(full_config(loop_settings=dict(LOOP, counts=[1, 2]))))
    with pytest.raises(ValueError):
        loop_settings(HFConfig(full_config(loop_settings=dict(LOOP, end=9))))


def test_bf16_cpu_close_to_bf16_oracle(tiny):
    """The bf16 path (the release's dtype; A_log / dt_bias rounded to bf16 as HF loads them, routers float32) is
    nearer the oracle run in bf16 than bf16 rounding moves the oracle itself."""
    path, oracle = tiny
    engine = _engine(path, dtype="bfloat16")
    half = copy.deepcopy(oracle).to(torch.bfloat16)
    kl = lambda p, q: float((p.exp() * (p - q)).sum(-1).mean())  # noqa: E731
    for seed in (6, 7):
        prompt = random_prompts(1, 40, 40, seed=seed)[0]
        ref = torch.log_softmax(oracle(prompt).float(), -1)
        ref16 = torch.log_softmax(half(prompt).float(), -1)
        got = torch.log_softmax(full_logits(engine, prompt).float(), -1)
        assert math.isfinite(kl(ref16, got)) and kl(ref16, got) < kl(ref, ref16), (kl(ref16, got), kl(ref, ref16))


# ------------------------------------------------------------------------------------------------- CUDA
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _gen(engine, prompts, n=8):
    sp = {"max_new_tokens": n, "temperature": 0.0, "return_logprob": True}
    return [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in engine.generate(input_ids=prompts, sampling_params=sp)]


def _close(a, b, tol):
    """Same tokens up to the first difference, which only a near-tie may cause, and close log-probabilities there."""
    for (ia, la), (ib, lb) in zip(a, b):
        n = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), len(ia))
        assert n >= min(2, len(ia)), (ia, ib)
        assert max([abs(x - y) for x, y in zip(la[:n], lb[:n])] or [0]) < tol, (la, lb)


@cuda
def test_cuda_fp32_kernels_match_oracle(tiny):
    """float32 on CUDA (the Triton Gated DeltaNet kernels: conv with state rows, the chunked rule for extends, the
    recurrent rule for decode steps) against the oracle; generation in chunks of 5 against an uncached prefill."""
    path, oracle = tiny
    engine = _engine(path, device="cuda")
    for n, seed in ((20, 4), (150, 5)):
        prompt = random_prompts(1, n, n, seed=seed)[0]
        noise = _noise_floor(oracle, prompt)
        err = float((full_logits(engine, prompt) - oracle(prompt)).abs().max())
        assert err < 8 * noise + 1e-4, (n, err, noise)
    engine = _engine(path, device="cuda", chunked_prefill_size=5)
    prompts = random_prompts(3, 4, 15, seed=8)
    for prompt, (gen, lp) in zip(prompts, _gen(engine, prompts)):
        logp = torch.log_softmax(full_logits(engine, prompt + gen), -1)
        for t, tok in enumerate(gen):
            assert int(logp[len(prompt) - 1 + t].argmax()) == tok
            assert abs(float(logp[len(prompt) - 1 + t, tok]) - lp[t]) < ATOL


def _fp32_envelope(path, prompts, *runs):
    """Every run's generated tokens against an uncached fp32 recompute of the same sequence (the CPU reference path,
    which the oracle tests check): (mean |logprob error| of each run, the bf16 reference path's own mean error on
    those tokens, argmax agreement of each run). Two bf16 runs whose kernels sum in other orders differ by about
    bf16's own error, so each is held to the envelope of bf16 against fp32, as in test_cuda."""
    ref, bf = _engine(path), _engine(path, dtype="bfloat16")
    errs, agrees, noise = [], [], []
    for run in runs:
        e, g = [], []
        for prompt, (ids, lps) in zip(prompts, run):
            seq = prompt + list(ids)
            l32 = torch.log_softmax(full_logits(ref, seq).double(), -1)
            l16 = torch.log_softmax(full_logits(bf, seq).double(), -1)
            for t, tok in enumerate(ids):
                row = len(prompt) - 1 + t
                e.append(abs(float(l32[row, tok]) - lps[t]))
                g.append(int(l32[row].argmax()) == tok)
                noise.append(abs(float(l32[row, tok] - l16[row, tok])))
        errs.append(sum(e) / len(e))
        agrees.append(sum(g) / len(g))
    return errs, sum(noise) / len(noise), agrees


@cuda
def test_cuda_bf16_within_the_fp32_envelope(gentle):
    """The bf16 CUDA engine (FlashInfer attention, the Triton kernels, CUDA graphs) stays within the error envelope
    of the bf16 CPU reference path, both measured against fp32."""
    path = gentle
    prompts = random_prompts(4, 5, 90, seed=12)
    cuda_run = _gen(_engine(path, device="cuda", dtype="bfloat16"), prompts)
    (err,), noise, (agree,) = _fp32_envelope(path, prompts, cuda_run)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@cuda
def test_cuda_graph_decode_matches_eager(tiny):
    path, _ = tiny
    prompts = random_prompts(3, 4, 15, seed=8)
    graph = _engine(path, device="cuda", dtype="bfloat16", prefill_chunk_graph=False)
    eager = _engine(path, device="cuda", dtype="bfloat16", disable_cuda_graph=True)
    assert graph.runner.graph_runner is not None and eager.runner.graph_runner is None
    _close(_gen(graph, prompts), _gen(eager, prompts), 0.05)


@cuda
def test_prefill_graph_matches_eager(gentle):
    """Single prompts replayed from padded prefill graphs (padding tokens continue the request: the chunked rule runs
    over them after its real tokens, which are causal, and their rows are the dummy row) against eager forwards."""
    path = gentle
    one = {"max_new_tokens": 2, "temperature": 0.0, "return_logprob": True}
    graph = _engine(path, device="cuda", dtype="bfloat16", disable_radix_cache=True)
    eager = _engine(path, device="cuda", dtype="bfloat16", disable_radix_cache=True, disable_prefill_graph=True)
    prompts = random_prompts(4, 5, 150, seed=11)
    for p in prompts:
        a, b = graph.generate(input_ids=p, sampling_params=one), eager.generate(input_ids=p, sampling_params=one)
        la, lb = a["meta_info"]["output_token_logprobs"], b["meta_info"]["output_token_logprobs"]
        assert a["output_ids"] == b["output_ids"], (len(p), a["output_ids"], b["output_ids"])
        assert max(abs(x - y) for x, y in zip(la, lb)) < 1e-3, (len(p), la, lb)
    assert graph.runner.graph_runner.prefill_replays >= len(prompts), "prefill graphs were not used"


@cuda
@pytest.mark.parametrize("tokens", [None, 64])
def test_mixed_graph_matches_separate_steps(gentle, tokens):
    """Prompts arriving while requests decode ride in mixed graphs (the prompt's tokens as one request, every decoding
    request a request of one token, all through the chunked rule) and through separate prefill and decode steps
    (the recurrent rule): the same first tokens, and both within the bf16 envelope (the two rules' summation orders
    differ, which this model amplifies)."""
    path = gentle
    prompts = [random_prompts(1, n, n, seed=31 + n)[0] for n in (20, 30, 64, 128, 64, 128)]
    sp = {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}

    def run(**kw):
        eng = _engine(path, device="cuda", dtype="bfloat16", disable_radix_cache=True, **kw)
        reqs = _arrive_while_decoding(eng, prompts, sp)
        return eng, [(q.output_ids, q.output_logprobs) for q in reqs]

    mixed, a = run(prefill_mixed_step=True, prefill_mixed_tokens=tokens)
    assert mixed.runner.graph_runner.mixed_ok and mixed.runner.graph_runner.mixed_replays > 0
    _, b = run(prefill_mixed_step=False)
    for (ia, _), (ib, _) in zip(a, b):
        assert ia[:1] == ib[:1], (ia, ib)
    (ea, eb), noise, (ga, gb) = _fp32_envelope(path, prompts, a, b)
    assert max(ea, eb) <= noise + 0.01 and min(ga, gb) >= 0.85, (ea, eb, noise, ga, gb)


@cuda
def test_cuda_multi_request_extends(gentle):
    """bf16 prefill forwards of several requests (each request its own chunks in the Triton kernels; FlashInfer has no
    chunk graphs, so they run eagerly), a long prompt in chunks among them, and a later prompt behind its cached
    prefix: within the bf16 envelope. (Exactness of several requests per forward: the fp32 test above.)"""
    path = gentle
    engine = _engine(path, device="cuda", dtype="bfloat16", chunked_prefill_size=128, prefill_mixed_step=False)
    long = random_prompts(1, 256, 256, seed=41)[0]
    prompts = random_prompts(2, 64, 64, seed=42) + random_prompts(3, 20, 50, seed=43) + [long]
    behind = [long[:128] + random_prompts(1, 100, 100, seed=44)[0]]
    runs = _gen(engine, prompts, 4) + _gen(engine, behind, 4)
    (err,), noise, (agree,) = _fp32_envelope(path, prompts + behind, runs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@cuda
def test_cuda_prefix_cache_and_rows(gentle):
    """On CUDA (bf16): a request extending a finished one resumes from its rows, within the bf16 envelope and with
    the cold run's first token; every row ends free or cached. (Exactness of rows carried across forwards: the fp32
    test above, in chunks of 5.)"""
    path = gentle
    engine = _engine(path, device="cuda", dtype="bfloat16", chunked_prefill_size=16)
    base = random_prompts(1, 40, 40, seed=2)[0]
    first = engine.generate(input_ids=base, sampling_params={"max_new_tokens": 3, "temperature": 0.0})
    prompt = base + first["output_ids"] + [7, 8, 9]
    sp = {"max_new_tokens": 5, "temperature": 0.0, "return_logprob": True}
    hit = engine.generate(input_ids=prompt, sampling_params=sp)
    assert hit["meta_info"]["cached_tokens"] > 0
    cold = _engine(path, device="cuda", dtype="bfloat16", chunked_prefill_size=16, disable_radix_cache=True)
    ref = cold.generate(input_ids=prompt, sampling_params=sp)
    assert hit["output_ids"][:1] == ref["output_ids"][:1], (hit["output_ids"], ref["output_ids"])
    runs = [[(r["output_ids"], r["meta_info"]["output_token_logprobs"])] for r in (hit, ref)]
    (eh, ec), noise, (gh, gc) = _fp32_envelope(path, [prompt], *runs)
    assert max(eh, ec) <= noise + 0.01 and min(gh, gc) >= 0.8, (eh, ec, noise, gh, gc)
    _no_leak(engine)


def test_prompts_sharing_a_system_prompt_prefill_together(tiny, monkeypatch):
    """A computed prompt keeps state rows only at its last two positions, so a prompt sharing only its beginning gets
    no hit from it: such prompts are not held back for one (one extend forward for six, not six); identical
    prompts may still wait for their whole-prompt hit."""
    import simpleloop.managers.scheduler as S

    path, _ = tiny
    calls = []
    orig = S.build_forward_batch

    def counted(runner, mode, reqs, new_tokens, *a, **k):
        if mode.name == "EXTEND":
            calls.append(len(new_tokens))
        return orig(runner, mode, reqs, new_tokens, *a, **k)

    monkeypatch.setattr(S, "build_forward_batch", counted)
    system = random_prompts(1, 70, 70, seed=1)[0]
    prompts = [system + u for u in random_prompts(6, 5, 20, seed=2)]
    engine = _engine(path, max_running_requests=32)
    outs = engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 2, "temperature": 0.0})
    assert calls == [6], calls
    solo = _engine(path, disable_radix_cache=True)
    assert [o["output_ids"] for o in outs] == [solo.generate(input_ids=p, sampling_params={
        "max_new_tokens": 2, "temperature": 0.0})["output_ids"] for p in prompts]


@pytest.mark.parametrize("kw", [dict(speculative_algorithm="ngram"), dict(disable_windowed_kv=True)])
def test_refuses_what_its_sparse_rows_cannot_serve(tiny, kw):
    path, _ = tiny
    with pytest.raises(ValueError, match="SenseNova"):
        _engine(path, **kw)
