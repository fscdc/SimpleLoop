"""The retrofit's source architectures beyond dense Qwen3 (models/qwen3_loop.py ``ArchSpec``, train/retrofit.py
``ARCHS``): Llama (biases, llama3 rope scaling), Qwen2 (q/k/v bias), Mistral (a sliding window on every layer), Qwen3
with sliding layers, and Qwen3-MoE (sparse-MoE MLPs beside dense ones). For each family: the dense model against HF
transformers' own class, the converted checkpoint equal to the dense model at every depth (bit for bit), the gated
passes against an independent unrolled reference, gradients against HF transformers (dense) and against the
reference (converted, moved gates), the router load-balancing loss against HF's, and train -> export -> serve.
CPU, float32 (bf16 kernels: test_train_gpu.py)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import VOCAB, full_logits, random_prompts
from reference_models import attend, rms
from simpleloop import Engine, ServerArgs
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.train.retrofit import ARCHS, retrofit
from simpleloop.train.trainer import LoopTrainer, TrainConfig

L = 6
_BASE = dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
             head_dim=16, num_hidden_layers=L, rms_norm_eps=1e-6, max_position_embeddings=512,
             eos_token_id=VOCAB + 1, torch_dtype="float32", hidden_act="silu")


def family_config(family: str, **kw) -> dict:
    """Tiny configs that exercise what each family differs in."""
    if family == "llama":  # attention and MLP biases, llama3 rope scaling, untied head
        c = dict(architectures=["LlamaForCausalLM"], model_type="llama", attention_bias=True, mlp_bias=True,
                 rope_theta=10000.0, tie_word_embeddings=False,
                 rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                               "original_max_position_embeddings": 64})
    elif family == "qwen2":  # q/k/v bias (no o bias), tied, no q/k norm
        c = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", rope_theta=1000000.0, tie_word_embeddings=True,
                 use_sliding_window=False, sliding_window=131072, max_window_layers=L)
    elif family == "mistral":  # a 6-token sliding window on every layer
        c = dict(architectures=["MistralForCausalLM"], model_type="mistral", rope_theta=10000.0, sliding_window=6,
                 tie_word_embeddings=False)
    elif family == "qwen3_swa":  # Qwen3 with sliding layers from max_window_layers on
        c = dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", rope_theta=10000.0, tie_word_embeddings=True,
                 use_sliding_window=True, sliding_window=5, max_window_layers=3)
    elif family == "qwen3_moe":  # 8 experts, top-2, layer 1 dense (mlp_only_layers)
        c = dict(architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe", rope_theta=10000.0,
                 tie_word_embeddings=False, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32,
                 norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[1], router_aux_loss_coef=0.01)
    else:
        raise KeyError(family)
    return {**_BASE, **c, **kw}


FAMILIES = ["llama", "qwen2", "mistral", "qwen3_swa", "qwen3_moe"]
_HF = {"llama": ("LlamaConfig", "LlamaForCausalLM"), "qwen2": ("Qwen2Config", "Qwen2ForCausalLM"),
       "mistral": ("MistralConfig", "MistralForCausalLM"), "qwen3_swa": ("Qwen3Config", "Qwen3ForCausalLM"),
       "qwen3_moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM")}


def hf_model(family: str, cfg: dict, seed: int = 0):
    """HF transformers' own class for the family (float32, eager attention), weights perturbed so that every
    tensor matters (biases and norms away from their initial values, routers decisive)."""
    import transformers

    conf_cls, model_cls = (getattr(transformers, n) for n in _HF[family])
    torch.manual_seed(seed)
    hcfg = conf_cls.from_dict({k: v for k, v in cfg.items() if k != "architectures"})
    hcfg._attn_implementation = "eager"
    model = model_cls(hcfg).eval().float()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, w in model.named_parameters():
            if "norm" in name:
                w.copy_(1 + 0.1 * torch.randn(w.shape, generator=g))
            elif name.endswith("bias"):
                w.copy_(0.1 * torch.randn(w.shape, generator=g))
            elif "mlp.gate.weight" in name:  # router
                w.copy_(torch.randn(w.shape, generator=g))
            elif "embed" in name or "lm_head" in name:
                w.copy_(torch.randn(w.shape, generator=g))
            else:
                w.copy_(0.15 * torch.randn(w.shape, generator=g))
    return model


def hf_to_checkpoint(sd: dict) -> dict:
    """HF v5 parameter names -> the checkpoint's (Qwen3-MoE's stacked experts back into per-expert tensors; the
    inverse of HF's conversion mapping: gate rows then up rows)."""
    out = {}
    for name, t in sd.items():
        if name.endswith("mlp.experts.gate_up_proj"):
            p = name[: -len("gate_up_proj")]
            gate, up = t.chunk(2, dim=1)
            for e in range(t.shape[0]):
                out[f"{p}{e}.gate_proj.weight"], out[f"{p}{e}.up_proj.weight"] = gate[e], up[e]
        elif name.endswith("mlp.experts.down_proj"):
            p = name[: -len("down_proj")]
            for e in range(t.shape[0]):
                out[f"{p}{e}.down_proj.weight"] = t[e]
        else:
            out[name] = t
    return out


def _write(path, cfg, sd):
    from safetensors.torch import save_file
    from test_retrofit import write_tokenizer

    os.makedirs(path, exist_ok=True)
    save_file({k: v.detach().contiguous() for k, v in sd.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg, f)
    write_tokenizer(path)  # (the teacher check of distillation compares tokenizer files)
    return str(path)


def _engine(path, **kw):
    return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cpu", dtype="float32",
                             max_total_tokens=4096, max_running_requests=8, **kw))


def _dense(tmp_path, family):
    cfg = family_config(family)
    hf = hf_model(family, cfg)
    sd = hf_to_checkpoint(hf.state_dict())
    if cfg.get("tie_word_embeddings"):
        sd.pop("lm_head.weight", None)
    return cfg, hf, sd, _write(tmp_path / f"dense-{family}", cfg, sd)


# ------------------------------------------------------------------------------------------- the family spec
def test_arch_spec_reads_each_family():
    from simpleloop.models.qwen3_loop import arch_spec
    from simpleloop.utils.hf_config import HFConfig

    s = arch_spec(HFConfig(family_config("llama")))
    assert (s.qk_norm, s.qkv_bias, s.o_bias, s.mlp_bias, s.windows, s.moe_layers) == \
        (False, True, True, True, (None,) * L, frozenset())
    s = arch_spec(HFConfig(family_config("qwen2")))
    assert (s.qk_norm, s.qkv_bias, s.o_bias, s.windows) == (False, True, False, (None,) * L)
    assert arch_spec(HFConfig(family_config("qwen2", use_sliding_window=True, sliding_window=7,
                                            max_window_layers=4))).windows == (None,) * 4 + (7, 7)
    s = arch_spec(HFConfig(family_config("mistral")))
    assert (s.qk_norm, s.qkv_bias, s.windows) == (False, False, (6,) * L)
    nowin = {k: v for k, v in family_config("mistral").items() if k != "sliding_window"}
    assert arch_spec(HFConfig(nowin)).windows == (4096,) * L  # (HF MistralConfig's default)
    assert arch_spec(HFConfig(family_config("mistral", sliding_window=None))).windows == (None,) * L
    s = arch_spec(HFConfig(family_config("qwen3_swa")))
    assert s.qk_norm and s.windows == (None,) * 3 + (5,) * 3
    s = arch_spec(HFConfig(family_config("qwen3_moe")))
    assert s.qk_norm and s.moe_layers == frozenset({0, 2, 3, 4, 5})
    assert arch_spec(HFConfig(family_config("qwen3_moe", decoder_sparse_step=2, mlp_only_layers=[]))).moe_layers == \
        frozenset({1, 3, 5})
    with pytest.raises(NotImplementedError, match="hidden_act"):
        arch_spec(HFConfig(family_config("llama", hidden_act="gelu")))


# ----------------------------------------------------------------------------------- dense vs HF transformers
@pytest.mark.parametrize("family", FAMILIES)
def test_dense_model_matches_hf_transformers(tmp_path, family):
    """The dense checkpoint in the engine (prefill logits, and greedy decode through the KV cache) against HF
    transformers' class of the family; prompts longer than the sliding windows."""
    cfg, hf, _, path = _dense(tmp_path, family)
    eng = _engine(path)
    prompts = random_prompts(3, 9, 24, seed=1)
    for ids in prompts:
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0]
        got = full_logits(eng, ids)
        assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max()), family
    with torch.no_grad():
        want = [hf.generate(torch.tensor([p]), max_new_tokens=6, do_sample=False)[0, len(p):].tolist() for p in prompts]
    got = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=dict(max_new_tokens=6,
                                                                                         temperature=0.0))]
    assert got == want, family


# ------------------------------------------------------------------------------- an independent reference
def _windows(cfg: dict, family: str) -> list:
    """Each layer's sliding window as HF transformers' classes apply it (read here from the config, not through
    the model file's ArchSpec)."""
    n = cfg["num_hidden_layers"]
    if family == "mistral":
        return [cfg.get("sliding_window")] * n
    if family in ("qwen2", "qwen3_swa") and cfg.get("use_sliding_window"):
        return [cfg["sliding_window"] if i >= cfg["max_window_layers"] else None for i in range(n)]
    return [None] * n


def family_reference(sd, cfg, ids, family, inv_freq, loop=None, loops=1, lora_scale=1.0, routers=None):
    """Logits of the family's model unrolled on the hidden state (no delta / residual pair). ``loop=(a, b)``:
    layers [a, b) run ``loops`` times, pass p >= 2 adding ``loop_gate_*[p - 2] * f`` to the hidden state, ``f``
    with that pass's LoRA deltas and norms where ``sd`` has them. Biases where ``sd`` has them; q/k norms for the
    Qwen3 families; the sparse MoE (softmax top-k, renormalised) where ``sd`` has experts. ``routers``: a list that
    gets every MoE visit's router logits. ``inv_freq``: the rope frequencies (HF's, so llama3 scaling is HF's)."""
    sd = {k: v.float() for k, v in sd.items()}
    eps, T = cfg["rms_norm_eps"], len(ids)
    nh, nkv, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    windows = _windows(cfg, family)
    qk_norm = family in ("qwen3_swa", "qwen3_moe")
    f = torch.arange(T).double()[:, None] * inv_freq.double()[None]
    cos, sin = f.cos().float()[:, None, :], f.sin().float()[:, None, :]

    def rope(x):
        x1, x2 = x.chunk(2, -1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)

    h = sd["model.embed_tokens.weight"][torch.tensor(ids)]

    def lin(x, p, mod, name, weights, r):
        y = x @ torch.cat([sd[f"{p}.{mod}.{w}.weight"] for w in weights]).T
        if f"{p}.{mod}.{weights[0]}.bias" in sd:
            y = y + torch.cat([sd[f"{p}.{mod}.{w}.bias"] for w in weights])
        a = sd.get(f"{p}.{mod}.loop_lora_{name}_a")
        if r is not None and a is not None:
            y = y + lora_scale * (x @ a[r].T) @ sd[f"{p}.{mod}.loop_lora_{name}_b"][r].T
        return y

    def norm_w(p, base, own, r):
        return sd.get(f"{p}.{own}.{r}.weight", sd[f"{p}.{base}.weight"]) if r is not None else sd[f"{p}.{base}.weight"]

    def moe(x, p):
        logits = x @ sd[f"{p}.mlp.gate.weight"].T
        if routers is not None:
            routers.append(logits)
        probs = logits.softmax(-1)
        w, sel = probs.topk(cfg["num_experts_per_tok"], -1)
        if cfg.get("norm_topk_prob"):
            w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(sel.shape[1]):
                e = int(sel[t, j])
                q = f"{p}.mlp.experts.{e}"
                y = F.silu(x[t] @ sd[f"{q}.gate_proj.weight"].T) * (x[t] @ sd[f"{q}.up_proj.weight"].T)
                out[t] = out[t] + w[t, j] * (y @ sd[f"{q}.down_proj.weight"].T)
        return out

    def layer(h, i, r=None):
        p = f"model.layers.{i}"
        x = rms(h, norm_w(p, "input_layernorm", "loop_input_layernorm", r), eps)
        q, k, v = lin(x, p, "self_attn", "qkv", ["q_proj", "k_proj", "v_proj"], r).split([nh * d, nkv * d, nkv * d], -1)
        q, k = q.reshape(T, nh, d), k.reshape(T, nkv, d)
        if qk_norm:
            q = rms(q, norm_w(p, "self_attn.q_norm", "self_attn.loop_q_norm", r), eps)
            k = rms(k, norm_w(p, "self_attn.k_norm", "self_attn.loop_k_norm", r), eps)
        a = attend(rope(q), rope(k), v.reshape(T, nkv, d), windows[i]).reshape(T, -1)
        a = lin(a, p, "self_attn", "o", ["o_proj"], r)
        h = h + (a if r is None else sd[f"{p}.loop_gate_attn"][r] * a)
        x = rms(h, norm_w(p, "post_attention_layernorm", "loop_post_attention_layernorm", r), eps)
        if f"{p}.mlp.gate.weight" in sd:
            m = moe(x, p)
        else:
            g, u = lin(x, p, "mlp", "gate_up", ["gate_proj", "up_proj"], r).chunk(2, -1)
            m = lin(F.silu(g) * u, p, "mlp", "down", ["down_proj"], r)
        return h + (m if r is None else sd[f"{p}.loop_gate_mlp"][r] * m)

    n = cfg["num_hidden_layers"]
    a, b = loop or (n, n)
    for i in range(a):
        h = layer(h, i)
    for r in range(loops if loop else 0):
        for i in range(a, b):
            h = layer(h, i, None if r == 0 else r - 1)
    for i in range(b, n):
        h = layer(h, i)
    head = sd["model.embed_tokens.weight"] if cfg.get("tie_word_embeddings") else sd["lm_head.weight"]
    return rms(h, sd["model.norm.weight"], eps) @ head.T


def _inv_freq(hf):
    return hf.model.rotary_emb.inv_freq.detach().float()


def test_the_reference_is_hf_transformers(tmp_path):
    """(The reference's own check: on the dense model it gives HF's logits for every family.)"""
    for family in FAMILIES:
        cfg, hf, sd, _ = _dense(tmp_path, family)
        ids = random_prompts(1, 14, 14, seed=2)[0]
        with torch.no_grad():
            ref = hf(torch.tensor([ids])).logits[0]
        got = family_reference(sd, cfg, ids, family, _inv_freq(hf))
        assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max()), family


# --------------------------------------------------------------------------------- converted checkpoints
def _converted(tmp_path, family, loop=(2, 4), **kw):
    cfg, hf, sd, dense = _dense(tmp_path, family)
    out = tmp_path / f"loop-{family}"
    rep = retrofit(dense, str(out), loop, loops=2, max_loops=3, **kw)
    return cfg, hf, sd, dense, str(out), rep


def _perturb(out, seed, gates=0.5, lora=0.3, norms=0.2):
    """Random gates, LoRA B factors and per-pass norms (a trained-looking checkpoint). Returns its tensors."""
    from safetensors.torch import load_file, save_file

    sd = load_file(os.path.join(out, "model.safetensors"))
    g = torch.Generator().manual_seed(seed)
    for k in sd:
        if "loop_gate" in k:
            sd[k] = gates * torch.randn(sd[k].shape, generator=g)
        elif k.endswith("_b") and "loop_lora" in k:
            sd[k] = lora * torch.randn(sd[k].shape, generator=g)
        elif "loop_" in k and k.endswith(".weight"):
            sd[k] = 1 + norms * torch.randn(sd[k].shape, generator=g)
    save_file(sd, os.path.join(out, "model.safetensors"))
    return sd


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("pass_params", [False, True])
def test_converted_model_is_the_dense_model_at_every_depth(tmp_path, family, pass_params):
    """Gates at 0 (and per-pass LoRA B = 0, norm copies): prefill logits and greedy generations at depth 1, 2 and
    3 equal the dense model's bit for bit, through sliding windows and sparse-MoE layers."""
    kw = dict(pass_lora_rank=4, pass_norms=True) if pass_params else {}
    cfg, _, _, dense, out, rep = _converted(tmp_path, family, **kw)
    conv = json.load(open(os.path.join(out, "config.json")))
    assert conv["architectures"] == [ARCHS[cfg["architectures"][0]]]
    assert conv["loop_config"]["base_architecture"] == cfg["architectures"][0]
    assert conv["model_type"] == cfg["model_type"] + "_loop"
    if pass_params:
        qk = 2 if family.startswith("qwen3") else 0
        moe = family == "qwen3_moe"  # (layers 2, 3 are MoE: LoRA on qkv, o only)
        assert conv["loop_config"]["pass_lora_targets"] == (["qkv", "o"] if moe else ["qkv", "o", "gate_up", "down"])
        assert rep["pass_tensors"] == 2 * ((2 if moe else 4) * 2 + (2 + qk) * 2)
    d_eng, c_eng = _engine(dense), _engine(out, max_loops=3)
    prompts = random_prompts(3, 8, 20, seed=3)
    for ids in prompts:
        ref = full_logits(d_eng, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c_eng, ids, depth), ref), (family, depth)
    sp = dict(max_new_tokens=8, temperature=0.0)
    want = [o["output_ids"] for o in d_eng.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = c_eng.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})
        assert [o["output_ids"] for o in got] == want, (family, depth)


@pytest.mark.parametrize("family", FAMILIES)
def test_gated_passes_match_the_reference(tmp_path, family):
    """Trained-looking gates, per-pass LoRA and norms: the engine's prefill at depths 2 and 3 equals the unrolled
    reference (each pass with its own parameters), and per-request depths in one batch equal each alone."""
    cfg, hf, _, _, out, _ = _converted(tmp_path, family, loop=(1, 4), pass_lora_rank=4, pass_norms=True,
                                       pass_lora_scale=0.5)
    sd = _perturb(out, seed=5)
    eng = _engine(out, max_loops=3)
    for ids in random_prompts(2, 9, 16, seed=4):
        base = full_logits(eng, ids, 1)
        assert torch.allclose(base, family_reference(sd, cfg, ids, family, _inv_freq(hf)), atol=1e-4, rtol=1e-4)
        for depth in (2, 3):
            ref = family_reference(sd, cfg, ids, family, _inv_freq(hf), loop=(1, 4), loops=depth, lora_scale=0.5)
            got = full_logits(eng, ids, depth)
            assert float((got - ref).abs().max()) < 1e-4 * float(ref.abs().max()), (family, depth)
            assert not torch.allclose(got, base)
    prompts = random_prompts(3, 7, 12, seed=6)
    sps = [SamplingParams(max_new_tokens=6, temperature=0.0, num_loops=d) for d in (1, 2, 3)]
    mixed = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sps)]
    solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(prompts, sps)]
    assert mixed == solo, family


# ------------------------------------------------------------------------------------------------ gradients
def _train_forward_loss(model, ids, loops, coef=0.0):
    """Sum CE over the next tokens / (T - 1) (HF's mean), + coef x the router load-balancing loss over every MoE
    visit of the forward (the coda's too, as the trainer keeps the routers' sink through the loss)."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_train import _forward

    from simpleloop.train.losses import router_load_balancing_loss

    routers = [m for m in model.modules() if hasattr(m, "router_sink")]
    sink = [] if routers else None
    for m in routers:
        m.router_sink = sink
    try:
        b, states = _forward(model, [ids], loops)
        logits = model.compute_logits(model.coda(states[-1], b)).float()
    finally:
        for m in routers:
            m.router_sink = None
    loss = F.cross_entropy(logits, b.labels, ignore_index=-100, reduction="sum") / (len(ids) - 1)
    if coef and sink:
        loss = loss + coef * router_load_balancing_loss(sink, routers[0].num_experts, routers[0].top_k)
    return loss


def _model_grads(model):
    from simpleloop.train.model_io import export_hf_state_dict

    return export_hf_state_dict(model, {n: p.grad for n, p in model.named_parameters() if p.grad is not None})


def _close(a, b, tol=2e-4):
    return float((a - b).abs().max()) <= tol * max(float(b.abs().max()), 1e-6)


@pytest.mark.parametrize("family", FAMILIES)
def test_dense_gradients_match_hf_transformers(tmp_path, family):
    """d(loss)/d(checkpoint tensor) of the model file's training forward (fused projections and stacked experts
    split back) = HF transformers' autograd, with HF's router load-balancing loss for Qwen3-MoE
    (``output_router_logits``, ``router_aux_loss_coef``)."""
    from simpleloop.train.model_io import build_model

    cfg, hf, sd, _ = _dense(tmp_path, family)
    ids = random_prompts(1, 13, 13, seed=7)[0]
    t = torch.tensor([ids])
    moe = family == "qwen3_moe"
    out = hf(t, labels=t, output_router_logits=moe) if moe else hf(t, labels=t)
    out.loss.backward()
    ref = hf_to_checkpoint({n: p.grad for n, p in hf.named_parameters() if p.grad is not None})
    if cfg.get("tie_word_embeddings"):
        ref.pop("lm_head.weight", None)
    model, _, _ = build_model(config=cfg, load=False)
    model.load_weights(sd.items())
    _train_forward_loss(model, ids, 1, cfg.get("router_aux_loss_coef", 0.0) if moe else 0.0).backward()
    got = _model_grads(model)
    assert set(got) == set(ref), sorted(set(got) ^ set(ref))[:6]
    for k, g in got.items():
        assert _close(g, ref[k]), (family, k, float((g - ref[k]).abs().max()), float(ref[k].abs().max()))


@pytest.mark.parametrize("family", FAMILIES)
def test_converted_gradients_match_the_reference(tmp_path, family):
    """The converted model at depth 3 with trained-looking gates, LoRA and norms: every checkpoint tensor's gradient
    (shared layers summed over the passes, per-pass parameters of passes 2 and 3) equals autograd through the
    unrolled reference; with the load-balancing loss over every MoE visit for Qwen3-MoE."""
    from safetensors.torch import load_file

    from simpleloop.train.losses import router_load_balancing_loss
    from simpleloop.train.model_io import build_model

    cfg, hf, _, _, out, _ = _converted(tmp_path, family, loop=(1, 4), pass_lora_rank=4, pass_norms=True)
    _perturb(out, seed=8)
    ck = {k: v.clone().requires_grad_(True) for k, v in load_file(os.path.join(out, "model.safetensors")).items()}
    ccfg = json.load(open(os.path.join(out, "config.json")))
    ids = random_prompts(1, 12, 12, seed=9)[0]
    coef = 0.05 if family == "qwen3_moe" else 0.0
    routers = []
    logits = family_reference(ck, ccfg, ids, family, _inv_freq(hf), loop=(1, 4), loops=3, routers=routers)
    loss = F.cross_entropy(logits[:-1], torch.tensor(ids[1:]), reduction="mean")
    if coef:
        loss = loss + coef * router_load_balancing_loss(routers, cfg["num_experts"], cfg["num_experts_per_tok"])
    loss.backward()
    model, _, _ = build_model(out)
    _train_forward_loss(model, ids, 3, coef).backward()
    got = _model_grads(model)
    for k, g in got.items():
        want = ck[k].grad if ck[k].grad is not None else torch.zeros_like(g)  # (an expert no token chose)
        assert _close(g, want), (family, k, float((g - want).abs().max()), float(want.abs().max()))
    moved = {k for k, v in ck.items() if v.grad is not None and float(v.grad.abs().max()) > 0}
    assert moved <= set(got) and any("loop_lora" in k for k in moved) and any("loop_gate" in k for k in moved)


# ------------------------------------------------------------------------------------------------- trainer
def _data(path, n=4000):
    g = np.random.default_rng(0)
    toks = g.integers(1, VOCAB, n).astype(np.uint32)
    toks[g.random(n) < 0.06] = 0
    toks.tofile(path)
    return str(path)


@pytest.mark.parametrize("family", FAMILIES)
def test_train_export_and_serve(tmp_path, family):
    """Retrofit -> two training steps (retrofit loss, the dense model as teacher; the router load-balancing loss on
    Qwen3-MoE) -> HF export with the source's tensor names (stacked experts written per expert) -> the engine serves
    it with prefill logits equal to the trained model's training forward at every depth; mixed depths in one batch
    equal each request alone. At step 0 the pass-1 exit is the teacher and the final exit equals it."""
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_train import _close as close, _forward

    cfg, _, sd, dense, out, _ = _converted(tmp_path, family, pass_lora_rank=4, pass_norms=True)
    moe = family == "qwen3_moe"
    tr = LoopTrainer(TrainConfig(model_path=out, out_dir=str(tmp_path / "run"), data=_data(tmp_path / "t.bin"), eos_id=0,
                                 tokens_per_micro=96, max_seq_len=48, steps=2, lr=1e-3, warmup_steps=1, dtype="float32",
                                 loss="retrofit", teacher=dense, depth="fixed:2", device="cpu",
                                 router_aux_loss_coef=0.01 if moe else 0.0,
                                 lr_mults={"loop_gate": 10.0}, no_decay=("loop_gate", "loop_lora")))
    m = tr.train_step()
    assert m["kl_exit1"] < 1e-9 and abs(m["ce_final"] - m["ce_exit1"]) < 1e-6, m
    assert ("router_aux" in m) == moe
    tr.train()
    from safetensors import safe_open

    hf = tmp_path / "run" / "hf"
    with safe_open(str(hf / "model.safetensors"), "pt") as f, safe_open(os.path.join(out, "model.safetensors"), "pt") as g:
        assert set(f.keys()) == set(g.keys())  # (the converted checkpoint's names: per-expert tensors, not stacked)
    eng = _engine(hf, max_loops=3)
    prompts = random_prompts(3, 8, 14, seed=3)
    for d in (1, 2, 3):
        with torch.no_grad():
            b, states = _forward(tr.model, prompts, d)
            ours = tr.model.compute_logits(tr.model.coda(states[-1], b)).float().split(b.seq_lens)
        for p, o in zip(prompts, ours):
            assert close(full_logits(eng, p, d), o, 1e-5), (family, d)
    sps = [SamplingParams(max_new_tokens=5, temperature=0.0, num_loops=d) for d in (1, 2, 3)]
    mixed = [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sps)]
    solo = [eng.generate(input_ids=p, sampling_params=s)["output_ids"] for p, s in zip(prompts, sps)]
    assert mixed == solo, family


def test_router_balance_loss_in_the_trainer(tmp_path):
    """The trainer's load-balancing term: per-layer recomputation gives the gradients of no recomputation (the
    routers' logits are kept from the forward, not appended again when a layer is recomputed in backward); a
    frozen router (``--freeze 'mlp\\.gate\\.'``) stays as it is while the experts train; a model without
    routers refuses the option."""
    cfg, _, _, dense, out, _ = _converted(tmp_path, "qwen3_moe")
    common = dict(model_path=out, data=_data(tmp_path / "t.bin"), eos_id=0, tokens_per_micro=96, max_seq_len=48,
                  steps=1, lr=1e-3, warmup_steps=1, dtype="float32", loss="final", depth="fixed:3", device="cpu",
                  router_aux_loss_coef=0.5)
    grads = {}
    for rc in ("layer", "none"):
        tr = LoopTrainer(TrainConfig(out_dir=str(tmp_path / rc), recompute=rc, **common))
        mb = tr.data.micro_batch(0)
        m = tr.forward_backward(tr.make_batch(mb), 3)
        assert float(m["router_aux"]) > 0
        assert all(mod.router_sink is None for mod in tr.module.routers)
        grads[rc] = {n: p.grad.clone() for n, p in tr.model.named_parameters() if p.grad is not None}
    assert set(grads["layer"]) == set(grads["none"])
    for n, g in grads["layer"].items():
        assert _close(g, grads["none"][n], 1e-5), n
    tr = LoopTrainer(TrainConfig(out_dir=str(tmp_path / "frozen"), freeze=[r"mlp\.gate\."], **common))
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    tr.train_step()
    for n, p in tr.model.named_parameters():
        if ".mlp.gate." in n:
            assert torch.equal(p.detach(), before[n]), n
        elif ".mlp.experts." in n:
            assert not torch.equal(p.detach(), before[n]), n
    _, _, _, _, dense_out, _ = _converted(tmp_path, "llama")
    with pytest.raises(ValueError, match="router"):
        LoopTrainer(TrainConfig(out_dir=str(tmp_path / "x"), **{**common, "model_path": dense_out}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_sparse_moe_on_its_reference_ops_runs_without_graphs(tmp_path):
    """``disable_fused_kernels``: the reference loop over the experts syncs the host, which no CUDA graph can capture
    (the engine died at its first capture)."""
    from simpleloop.kernels import set_fused_kernels

    path = _dense(tmp_path, "qwen3_moe")[-1]
    try:
        engine = Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cuda", dtype="bfloat16",
                                   max_total_tokens=4096, max_running_requests=8, disable_fused_kernels=True))
        assert engine.runner.graph_runner is None
        out = engine.generate(input_ids=[3, 4, 5, 6], sampling_params={"max_new_tokens": 4, "temperature": 0.0})
        assert len(out["output_ids"]) == 4
    finally:
        set_fused_kernels(True)


def test_moe_blocks_refuse_expert_lora(tmp_path):
    cfg, _, _, dense = _dense(tmp_path, "qwen3_moe")
    with pytest.raises(ValueError, match="sparse-MoE"):
        retrofit(dense, str(tmp_path / "x"), (2, 4), pass_lora_rank=4, pass_lora_targets=("qkv", "gate_up"))
    assert not os.path.exists(tmp_path / "x")
    # a block of dense layers only (mlp_only_layers) takes every target
    cfg = family_config("qwen3_moe", mlp_only_layers=[2, 3])
    hf = hf_model("qwen3_moe", cfg)
    path = _write(tmp_path / "d2", cfg, hf_to_checkpoint(hf.state_dict()))
    rep = retrofit(path, str(tmp_path / "y"), (2, 4), pass_lora_rank=4)
    assert json.load(open(tmp_path / "y" / "config.json"))["loop_config"]["pass_lora_targets"] == \
        ["qkv", "o", "gate_up", "down"] and rep["pass_tensors"] == 2 * 4 * 2


def test_retrofit_refuses_other_architectures(tmp_path):
    cfg = family_config("llama", architectures=["GemmaForCausalLM"])
    path = _write(tmp_path / "g", cfg, {"model.embed_tokens.weight": torch.zeros(VOCAB, 64)})
    with pytest.raises(ValueError, match="converts"):
        retrofit(path, str(tmp_path / "x"), (2, 4))


def test_auto_attention_avoids_flashinfer_for_head_sizes_it_lacks(monkeypatch):
    """h2o-danube-1.8B's 80-wide heads have no trtllm-gen or FlashInfer kernel: ``auto`` takes FlashAttention 4 there
    where it runs, else the PyTorch reference; 64 / 128 / 256 take trtllm-gen / FlashInfer as before."""
    import simpleloop.attention.base as AB
    import simpleloop.kernels as K

    monkeypatch.setattr(K, "has_flashinfer", lambda: True)
    for trtllm in (True, False):
        monkeypatch.setattr(K, "has_trtllm_gen", lambda: trtllm)
        for fa4 in (True, False):
            monkeypatch.setattr(AB, "_fa4_runs", lambda device, dims: fa4)
            cuda, fast = torch.device("cuda"), "trtllm" if trtllm else "flashinfer"
            assert AB.resolve_attention_backend("auto", cuda, torch.bfloat16, None, {128}) == fast
            assert AB.resolve_attention_backend("auto", cuda, torch.bfloat16, None, {64, 256}) == fast
            assert AB.resolve_attention_backend("auto", cuda, torch.bfloat16) == fast
            want = "fa4" if fa4 else "torch_native"
            assert AB.resolve_attention_backend("auto", cuda, torch.bfloat16, None, {80}) == want
            assert AB.resolve_attention_backend("trtllm", cuda, torch.bfloat16, None, {80}) == "trtllm"  # (asked for)
            assert AB.resolve_attention_backend("auto", torch.device("cpu"), torch.float32, None, {80}) == "torch_native"
