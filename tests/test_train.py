"""The trainer (simpleloop/train): training forwards on the engine's model files, gradients against
unrolled references, shared-weight gradients, truncated backprop, recomputation, depth policies,
packed data, checkpoint / resume (bit-exact, optimizer step counts of shared parameters: Megatron
#8800) and the HF export the engine serves. CPU, float32 (the GPU / FSDP2 checks: test_train_gpu.py)."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from conftest import CONFIGS, VOCAB, checkpoint_for, full_logits, hf_dory, hf_dory_to_checkpoint, random_prompts, strong_engine
from reference_models import REFERENCES, _F32, attend, mlp, qkv, rms
from simpleloop.loop.runner import LoopRunner
from simpleloop.train.batch import TrainAttention, TrainBatch
from simpleloop.train.data import PackedTokens, split_sequences
from simpleloop.train.depth import DepthSampler
from simpleloop.train.model_io import build_model, export_hf_state_dict, save_hf_checkpoint
from simpleloop.train.trainer import LoopTrainer, TrainConfig, install_recompute, lr_at


DEVICE = os.environ.get("SIMPLELOOP_TEST_DEVICE", "cpu")  # (the device conftest's engines use)


def _model(arch, cfg, max_loops=None, device="cpu"):
    model, _, spec = build_model(config=cfg, load=False, max_loops=max_loops, device=device)
    model.load_weights(checkpoint_for(arch, cfg).items())
    return model, spec


def _forward(model, seqs, loops, bptt=None):
    dev = next(model.parameters()).device
    b = TrainBatch.from_sequences(seqs, model.cache_layout, TrainAttention("sdpa"), device=dev)
    states = LoopRunner().run_train(model, b, loops, bptt)
    return b, states


def _loss(model, seqs, loops, bptt=None):
    b, states = _forward(model, seqs, loops, bptt)
    logits = model.compute_logits(model.coda(states[-1], b)).float()
    return F.cross_entropy(logits, b.labels, ignore_index=-100, reduction="sum")


def _grads(model):
    return export_hf_state_dict(model, {n: p.grad for n, p in model.named_parameters() if p.grad is not None})


def _close(a, b, tol=1e-4):
    return float((a - b).abs().max()) <= tol * max(float(b.abs().max()), 1e-6)


# ------------------------------------------------------------------- forward parity
@pytest.mark.parametrize("which", ["min", "max"])
def test_training_forward_matches_engine_prefill(arch, which):
    """Packed sequences through LoopRunner.run_train + the training attention = the engine's uncached
    prefill of each sequence (float32, reference ops on both sides), at the shallowest and deepest
    trained depth."""
    cfg = CONFIGS[arch]()
    from simpleloop.models.registry import get_model_class

    spec = get_model_class(cfg["architectures"]).get_loop_spec(type("C", (), {"get": staticmethod(cfg.get)})())
    eng = strong_engine(arch, cfg, max_loops=spec.max_loops)
    depth = spec.min_loops if which == "min" else spec.max_loops
    prompts = random_prompts(3, 5, 14, seed=1)
    ref = [full_logits(eng, p, depth) for p in prompts]
    model, _ = _model(arch, cfg, eng.runner.max_loops, DEVICE)  # (on the engine's device: the same kernels)
    with torch.no_grad():
        b, states = _forward(model, prompts, depth)
        got = model.compute_logits(model.coda(states[-1], b)).float().cpu().split(b.seq_lens)
    # (on CUDA the engine's prefill fuses Dory's q/k norms into the rope + KV-write kernel, which a training
    # batch never takes: float32 roundings differ by ~1e-5)
    tol = 1e-5 if DEVICE == "cpu" else 1e-4
    for g, r in zip(got, ref):
        assert _close(g, r, tol), float((g - r).abs().max())


# ------------------------------------------------------------------------ gradients
@pytest.mark.parametrize("name", ["ouro", "nanbeige", "iquest"])
def test_gradients_match_unrolled_reference(name):
    """d(loss)/d(checkpoint tensor) of the model file (fused q/k/v and gate/up split back) = autograd
    through the independent unrolled reference (reference_models.py)."""
    cfg = CONFIGS[name]()
    ck = {k: v.clone().requires_grad_(True) for k, v in checkpoint_for(name, cfg).items()}
    loops = {"ouro": 3, "nanbeige": 2, "iquest": 2}[name]
    ids = random_prompts(1, 12, 12, seed=7)[0]
    ref_logits = REFERENCES[name].__wrapped__(ck, cfg, ids, loops)
    labels = torch.tensor(ids[1:] + [-100])
    F.cross_entropy(ref_logits, labels, ignore_index=-100, reduction="sum").backward()
    model, _ = _model(name, cfg)
    _loss(model, [ids], loops).backward()
    got = _grads(model)
    assert set(got) <= set(ck)
    for k, g in got.items():
        assert _close(g, ck[k].grad), (k, float((g - ck[k].grad).abs().max()), float(ck[k].grad.abs().max()))


def test_dory_gradients_match_hf_transformers():
    cfg = CONFIGS["dory"]()
    hf = hf_dory(cfg)
    ids = random_prompts(1, 10, 10, seed=8)[0]
    t = torch.tensor([ids])
    out = hf(t, labels=t)  # HF shifts the labels itself (mean over T-1 tokens)
    out.loss.backward()
    ref = hf_dory_to_checkpoint({n: p.grad for n, p in hf.named_parameters()})
    model, _, _ = build_model(config=cfg, load=False)
    model.load_weights(hf_dory_to_checkpoint(hf.state_dict()).items())
    (_loss(model, [ids], cfg["n_recurrent_loops"]) / (len(ids) - 1)).backward()
    got = _grads(model)
    for k, g in got.items():
        assert _close(g, ref[k], 2e-4), (k, float((g - ref[k]).abs().max()))


def _ouro_per_loop_copies(sds, shared, cfg, ids):
    """Ouro unrolled with loop r reading its own copy ``sds[r]`` of every layer tensor."""
    eps, T = cfg["rms_norm_eps"], len(ids)
    pos = torch.arange(T)
    h = shared["model.embed_tokens.weight"][torch.tensor(ids)]
    for sd in sds:
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            q, k, v = qkv(sd, f"{p}.self_attn", rms(h, sd[f"{p}.input_layernorm.weight"], eps), cfg, pos)
            a = attend(q, k, v).reshape(T, -1) @ sd[f"{p}.self_attn.o_proj.weight"].T
            h = h + rms(a, sd[f"{p}.input_layernorm_2.weight"], eps)
            m = mlp(sd, f"{p}.mlp", rms(h, sd[f"{p}.post_attention_layernorm.weight"], eps))
            h = h + rms(m, sd[f"{p}.post_attention_layernorm_2.weight"], eps)
        h = rms(h, shared["model.norm.weight"], eps)
    return h @ shared["lm_head.weight"].T


def test_shared_weights_get_the_summed_gradient_of_every_loop():
    cfg = CONFIGS["ouro"]()
    ck = checkpoint_for("ouro", cfg)
    layer = [k for k in ck if k.startswith("model.layers.")]
    copies = [{k: ck[k].clone().requires_grad_(True) for k in layer} for _ in range(3)]
    shared = {k: v for k, v in ck.items() if k not in layer}
    ids = random_prompts(1, 11, 11, seed=9)[0]
    logits = _ouro_per_loop_copies(copies, shared, cfg, ids)
    F.cross_entropy(logits, torch.tensor(ids[1:] + [-100]), ignore_index=-100, reduction="sum").backward()
    model, _ = _model("ouro", cfg)
    _loss(model, [ids], 3).backward()
    got = _grads(model)
    for k in layer:
        per_loop = [c[k].grad for c in copies]
        assert all(float(g.abs().max()) > 0 for g in per_loop), k  # every loop contributes
        assert _close(got[k], sum(per_loop)), k


def test_truncated_backprop_detaches_the_early_loops():
    """bptt_last_k=1 at depth 3 = full backprop with the state after loop 2 detached."""
    cfg = CONFIGS["dory"]()
    ids = random_prompts(2, 8, 12, seed=4)
    model, _ = _model("dory", cfg, 4)
    _loss(model, ids, 3, bptt=1).backward()
    got = _grads(model)
    ref_model, _ = _model("dory", cfg, 4)
    b = TrainBatch.from_sequences(ids, ref_model.cache_layout, TrainAttention("sdpa"))
    runner = LoopRunner()
    state = ref_model.prelude(ref_model.embed(b.input_ids, b), b)
    for r in range(3):
        if r == 2:
            state = {"x": state["x"], "s": state["s"].detach()}
        state = ref_model.loop_step(state, r, b)
    logits = ref_model.compute_logits(ref_model.coda(state, b)).float()
    F.cross_entropy(logits, b.labels, ignore_index=-100, reduction="sum").backward()
    ref = _grads(ref_model)
    assert set(got) == set(ref)
    for k in got:
        assert _close(got[k], ref[k], 1e-4), k
    del runner


def test_recompute_per_layer_visit_gives_the_same_gradients():
    cfg = CONFIGS["ouro"]()
    ids = random_prompts(2, 7, 13, seed=5)
    grads = []
    for recompute in (False, True):
        model, _ = _model("ouro", cfg)
        if recompute:
            install_recompute(list(model.model.layers))
        _loss(model, ids, 3).backward()
        grads.append(_grads(model))
    for k in grads[0]:
        assert torch.equal(grads[0][k], grads[1][k]), k


# --------------------------------------------------------------------- depth, data
def test_depth_policies_are_seeded_by_step():
    pol = DepthSampler.parse("categorical:1=0.1,2=0.6,3=0.3", seed=3)
    a = [pol.sample(s, m) for s in range(200) for m in range(2)]
    b = [DepthSampler.parse("categorical:1=0.1,2=0.6,3=0.3", seed=3).sample(s, m) for s in range(200) for m in range(2)]
    assert a == b and set(a) == {1, 2, 3}
    freq = np.bincount(a, minlength=4)[1:] / len(a)
    assert abs(freq[1] - 0.6) < 0.08
    cur = DepthSampler.parse("curriculum:ramp=100,then=2=1", seed=0)
    assert cur.sample(0, 0) == 1 and cur.loop_probability(50) == 0.5 and cur.sample(100, 0) == 2
    early = [cur.sample(s, 0) for s in range(0, 20)]
    assert early.count(2) <= 6
    assert DepthSampler.parse("uniform:1-4").max_depth == 4 and DepthSampler.parse("fixed:2").sample(9, 9) == 2
    sch = DepthSampler.parse("schedule:fixed:2@10;uniform:2-3", seed=1)
    assert [sch.sample(s, 0) for s in range(10)] == [2] * 10 and {sch.sample(s, 0) for s in range(10, 60)} == {2, 3}
    assert sch.max_depth == 3 and sch.min_depth == 2
    huginn = DepthSampler.parse("poisson_lognormal:mean=4,max=12")
    draws = [huginn.sample(s, 0) for s in range(400)]
    assert 1 <= min(draws) and max(draws) <= 12 and 3.5 < np.mean(draws) < 5.5


@pytest.mark.parametrize("f", [0.125, 0.1, 0.5])
@pytest.mark.parametrize("world,accum", [(1, 1), (1, 2), (2, 1), (2, 2), (4, 1), (8, 1), (8, 2), (3, 1)])
def test_depth_override_fraction_holds_for_any_world_and_accumulation(world, accum, f):
    """ELR's elastic-depth override: depth 1 on exactly a fraction f of all micro-batches whatever the number
    of ranks and micro-batches (it was f only at 8 units), every rank taking turns, the others drawing the
    synchronized base depth."""
    base = DepthSampler.parse("uniform:2-3", seed=0)
    pol = DepthSampler.rank_override(base, k=1, f=f)
    assert pol.min_depth == 1 and pol.max_depth == 3
    steps = 200 if world * accum > 1 else 400
    ones, ranks = 0, set()
    for step in range(steps):
        for a in range(accum):
            want = base.sample(step, a)
            for r in range(world):
                d = pol.sample(step, a, r, world, accum)
                if d == 1:
                    ones += 1
                    ranks.add(r)
                else:
                    assert d == want  # (synchronized)
    assert ones == round(f * steps * world * accum)
    assert ranks == set(range(world))


def test_packed_micro_batches(tmp_path):
    eos = 0
    seq = np.array([5, 6, 7, 0, 8, 9, 0, 1, 2, 3, 4, 5, 6, 0, 7, 7], dtype=np.uint32)
    p = tmp_path / "t.bin"
    seq.tofile(p)
    pt = PackedTokens(str(p), eos, 8, 4)
    mb = pt.micro_batch(0)
    assert mb.seq_lens == [4, 3, 1]
    assert mb.positions.tolist() == [0, 1, 2, 3, 0, 1, 2, 0]
    assert mb.labels.tolist() == [6, 7, 0, -100, 9, 0, -100, 2]
    assert split_sequences(np.array([1, 2, 3, 4, 5, 0]), 0, 2) == [2, 2, 2]
    assert pt.micro_batch(len(pt)).input_ids.tolist() == mb.input_ids.tolist()  # wraps around


# --------------------------------------------------------- trainer, resume, export
def _write_checkpoint(path, arch, cfg):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    save_file({k: v.contiguous() for k, v in checkpoint_for(arch, cfg).items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({**cfg, "torch_dtype": "float32"}, f)
    return str(path)


def _write_data(path, n=6000, seed=0):
    g = np.random.default_rng(seed)
    toks = g.integers(1, VOCAB, n).astype(np.uint32)
    toks[g.random(n) < 0.06] = 0  # documents of ~16 tokens, end token 0
    toks.tofile(path)
    return str(path)


def _trainer(tmp_path, ckpt, data, out, **kw):
    cfg = dict(model_path=ckpt, out_dir=str(tmp_path / out), data=data, eos_id=0, tokens_per_micro=96, max_seq_len=48,
               grad_accum=2, steps=4, lr=3e-3, warmup_steps=1, depth="uniform:1-3", dtype="float32", seed=1, device="cpu")
    cfg.update(kw)
    return LoopTrainer(TrainConfig(**cfg))


def test_resume_is_bit_exact_and_keeps_shared_step_counts(tmp_path):
    cfg = CONFIGS["ouro"](tie_word_embeddings=True)
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin")
    straight = _trainer(tmp_path, ckpt, data, "a")
    for _ in range(4):
        straight.train_step()
    first = _trainer(tmp_path, ckpt, data, "b")
    for _ in range(2):
        first.train_step()
    first.save_checkpoint()
    resumed = _trainer(tmp_path, ckpt, data, "b")
    assert resumed.step == 2
    for _ in range(2):
        resumed.train_step()
    for (n, p), (_, q) in zip(straight.model.named_parameters(), resumed.model.named_parameters()):
        assert torch.equal(p, q), n
    # one AdamW state per parameter, shared ones included (the tied embedding, every looped layer):
    # its step count is the number of optimizer steps (Megatron #8800 doubled / reset it on resume)
    for st in (straight, resumed):
        steps = {float(s["step"]) for s in st.optimizer.state.values()}
        assert steps == {4.0}, steps
        # (every parameter but the exit gate, which a fixed-depth loss never reaches)
        assert len(st.optimizer.state) == sum(1 for n, _ in st.model.named_parameters() if "early_exit_gate" not in n)
    for (n, p), (_, q) in zip(straight.optimizer.state.items(), resumed.optimizer.state.items()):
        assert torch.equal(p["exp_avg"], q["exp_avg"]) and torch.equal(p["exp_avg_sq"], q["exp_avg_sq"])


@pytest.mark.parametrize("arch", ["ouro", "dory", "nanbeige"])
def test_trained_checkpoint_serves_in_the_engine(tmp_path, arch):
    """train() writes hf/ with the source checkpoint's names; the engine loads it strictly and its
    prefill logits equal the trained model's training forward."""
    from simpleloop import Engine, ServerArgs

    cfg = CONFIGS[arch]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", arch, cfg)
    data = _write_data(tmp_path / "train.bin")
    depth = {"ouro": "uniform:1-3", "dory": "uniform:1-4", "nanbeige": "fixed:2"}[arch]
    tr = _trainer(tmp_path, ckpt, data, "out", depth=depth, steps=3, save_every=2)
    before = {n: p.detach().clone() for n, p in tr.model.named_parameters()}
    tr.train()
    assert any(not torch.equal(before[n], p) for n, p in tr.model.named_parameters())
    hf = tmp_path / "out" / "hf"
    assert (hf / "config.json").exists() and (hf / "training_info.json").exists()
    log = [json.loads(x) for x in open(tmp_path / "out" / "train_log.jsonl")]
    assert [x["step"] for x in log if "loss" in x] == [1, 2, 3]
    eng = Engine(ServerArgs(model_path=str(hf), skip_tokenizer_init=True, device="cpu", dtype="float32",
                            max_total_tokens=2048, max_running_requests=4))
    prompts = random_prompts(2, 6, 10, seed=2)
    d = eng.runner.default_loops
    with torch.no_grad():
        b, states = _forward(tr.model, prompts, d)
        ours = tr.model.compute_logits(tr.model.coda(states[-1], b)).float().split(b.seq_lens)
    for p, o in zip(prompts, ours):
        assert _close(full_logits(eng, p, d), o, 1e-5)


def test_training_lowers_the_loss(tmp_path):
    cfg = CONFIGS["nanbeige"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "nanbeige", cfg)
    data = _write_data(tmp_path / "train.bin", n=400)  # a few micro-batches, seen again and again
    tr = _trainer(tmp_path, ckpt, data, "out", steps=30, lr=1e-2, depth="fixed:2", grad_accum=1)
    losses = [tr.train_step()["loss"] for _ in range(30)]
    assert np.mean(losses[-5:]) < 0.7 * np.mean(losses[:3]), losses


def test_lr_schedule():
    cfg = TrainConfig(model_path="x", steps=100, lr=1.0, warmup_steps=10, min_lr_ratio=0.1)
    assert lr_at(cfg, 0) == pytest.approx(0.1) and lr_at(cfg, 9) == pytest.approx(1.0)
    assert lr_at(cfg, 10) == pytest.approx(1.0) and lr_at(cfg, 100) == pytest.approx(0.1)
    assert lr_at(TrainConfig(model_path="x", schedule="constant", warmup_steps=0, lr=2.0), 50) == 2.0


def test_export_refuses_names_the_source_does_not_have(tmp_path):
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    model, _ = _model("ouro", cfg)
    tensors = export_hf_state_dict(model)
    tensors["model.extra.weight"] = torch.zeros(2)
    with pytest.raises(KeyError):
        save_hf_checkpoint(str(tmp_path / "out"), tensors, cfg, ckpt)
    rep = save_hf_checkpoint(str(tmp_path / "out"), tensors, cfg, ckpt, allow_new=("model.extra",))
    assert rep["new"] == ["model.extra.weight"]
    # (T02) a save never deletes or replaces: a directory with files in it, the source itself, are refused
    before = sorted(os.listdir(tmp_path / "out"))
    for out in (tmp_path / "out", ckpt):
        with pytest.raises(ValueError):
            save_hf_checkpoint(str(out), tensors, cfg, ckpt, allow_new=("model.extra",))
    assert sorted(os.listdir(tmp_path / "out")) == before


def test_fused_ce_and_kl_equal_the_separate_terms():
    from simpleloop.train.losses import LossContext, TeacherOutput

    cfg = CONFIGS["ouro"]()
    prompts = random_prompts(2, 9, 14, seed=6)
    teacher, _ = _model("ouro", cfg)
    with torch.no_grad():
        tb, ts = _forward(teacher, prompts, 3)
        tout = TeacherOutput(teacher.coda(ts[-1], tb), teacher.compute_logits)
    vals, grads = [], []
    for fused in (True, False):
        model, _ = _model("ouro", cfg)
        with torch.no_grad():  # a different student
            for p in model.parameters():
                p.mul_(1.05)
        b, states = _forward(model, prompts, 2)
        ctx = LossContext(model, b, states, 2, 0, tout, chunk=7)
        ce, kl = ctx.ce_and_kl(1) if fused else (ctx.ce(1), ctx.kl_to_teacher(1))
        (ce + 0.1 * kl).backward()
        vals.append((float(ce), float(kl)))
        grads.append(_grads(model))
    assert vals[0] == pytest.approx(vals[1], rel=1e-5) and vals[0][1] > 0
    for k in grads[0]:
        assert _close(grads[0][k], grads[1][k], 1e-5), k


# ------------------------------------------------------------------- review fixes
from simpleloop.train.batch import resolve_kernel  # noqa: E402


def test_fsdp_and_unsharded_training_agree_on_iquest(tmp_path):
    """FSDP's input cast rebuilds dataclasses and dicts per unit call; IQuest's global visit reads the K/V
    its loop-0 visit kept in the batch, which must survive the copies (it raised "slot 0 is read before any
    visit of this forward wrote it" under FSDP). FSDP2 on a one-rank gloo group (CPU)."""
    cfg = CONFIGS["iquest"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "iquest", cfg)
    data = _write_data(tmp_path / "train.bin")
    losses = {}
    for fsdp in (False, True):
        tr = _trainer(tmp_path, ckpt, data, f"out{fsdp}", depth="fixed:2", fsdp=fsdp)
        try:
            assert tr.fsdp == fsdp
            losses[fsdp] = [tr.train_step()["loss"] for _ in range(2)]
        finally:
            tr.close()
    assert losses[True] == pytest.approx(losses[False], rel=1e-5)


def test_parameters_no_rank_reached_are_not_updated_with_or_without_fsdp(tmp_path):
    """bptt_last_k=1 at depth 3: the retrofit's prelude layers get no gradient. FSDP reduces zeros for them
    (ranks must agree); the trainer drops gradients no rank had, so AdamW leaves them alone in both paths
    (they drifted by momentum and weight decay under FSDP)."""
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config

    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config()
    dense = _write(tmp_path / "dense", cfg, qwen3_checkpoint(cfg))
    ckpt = str(tmp_path / "loop")
    retrofit(dense, ckpt, (2, 4), loops=2, max_loops=3, gate_init=0.1)
    data = _write_data(tmp_path / "train.bin")
    final, stats = {}, {}
    for fsdp in (False, True):
        tr = _trainer(tmp_path, ckpt, data, f"o{fsdp}", depth="fixed:3", fsdp=fsdp, grad_accum=1)
        try:
            m1 = tr.train_step()  # full backprop: every parameter moves
            prelude = {n: p.detach().clone() for n, p in tr.model.named_parameters() if n.startswith(("model.layers.0.", "model.layers.1."))}
            tr.cfg.bptt_last_k = 1
            m2 = tr.train_step()
            moved = [n for n, p in tr.model.named_parameters() if n in prelude and not torch.equal(_local(p), _local(prelude[n]))]
            assert not moved, (fsdp, moved[:3])
            final[fsdp] = {n: _local(p).clone() for n, p in tr.model.named_parameters()}
            stats[fsdp] = [m1["loss"], m1["grad_norm"], m2["loss"], m2["grad_norm"]]
        finally:
            tr.close()
    assert stats[True] == pytest.approx(stats[False], rel=1e-5)
    # (parameters: AdamW's first steps are ~lr x sign(g), so an entry whose near-zero gradient the summation
    # order flips may differ by up to 2 lr per step)
    for n in final[False]:
        assert float((final[True][n] - final[False][n]).abs().max()) <= 2 * 3e-3 * 2, n


def _local(p):
    t = p.detach()
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def test_check_parallel_refuses_unsynchronised_replicas_and_half_master_weights(tmp_path):
    from simpleloop.train.trainer import check_parallel

    check_parallel(1, True, torch.bfloat16)
    check_parallel(4, True, torch.bfloat16)
    check_parallel(1, False, torch.float32)
    with pytest.raises(ValueError, match="unsynchronised"):
        check_parallel(2, False, torch.float32)
    with pytest.raises(ValueError, match="master"):
        check_parallel(1, False, torch.bfloat16)
    cfg = CONFIGS["nanbeige"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "nanbeige", cfg)
    with pytest.raises(ValueError, match="master"):
        _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", dtype="float16", fsdp=False)


def test_packed_data_is_cut_at_document_ends_not_at_inner_eos_tokens(tmp_path):
    """A chat document carries the eos token at the end of every turn; only the recorded document ends
    (``*.docs.npy``) cut sequences and mask labels."""
    from simpleloop.train.data import docs_path

    eos = 0
    #       doc 1: user turn <eos> assistant turn <eos>          doc 2
    toks = np.array([5, 6, 0, 7, 8, 9, 0, 3, 4, 0, 1, 2, 0], dtype=np.uint32)
    p = str(tmp_path / "chat.bin")
    toks.tofile(p)
    np.save(docs_path(p), np.array([7, 10, 13], dtype=np.int64))
    mb = PackedTokens(p, eos, 11, 64).micro_batch(0)
    assert mb.seq_lens == [7, 3, 1]
    assert mb.positions.tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 0]
    # the token after the first turn's <eos> is a target; each document's last token is not
    assert mb.labels.tolist() == [6, 0, 7, 8, 9, 0, -100, 4, 0, -100, 2]


def test_mix_keeps_document_ends(tmp_path):
    from simpleloop.train.data import docs_path, mix

    rng = np.random.default_rng(0)
    manifest = {"eos_id": 0, "sources": {}}
    for name in ("a", "b"):
        docs = [np.append(rng.integers(1, 50, rng.integers(3, 30)), 0) for _ in range(60)]
        for d in docs[::5]:
            d[len(d) // 2] = 0  # an eos inside the document
        arr = np.concatenate(docs).astype(np.uint32)
        path = str(tmp_path / f"{name}.bin")
        arr.tofile(path)
        np.save(docs_path(path), np.cumsum([len(d) for d in docs]))
        manifest["sources"][name] = {"bin": path, "tokens": len(arr)}
    with open(tmp_path / "manifest.json", "w") as f:
        json.dump(manifest, f)
    mix(str(tmp_path), val_tokens=60, block=40)
    for fn in ("train.bin", "val_a.bin", "val_b.bin"):
        data = np.fromfile(tmp_path / fn, dtype=np.uint32)
        ends = np.load(docs_path(str(tmp_path / fn)))
        assert ends[-1] == len(data) and (data[ends - 1] == 0).all()  # every end follows a separator
        if fn == "train.bin":
            assert np.count_nonzero(data == 0) > len(ends)  # and inner eos tokens are not ends


def test_depths_outside_the_trained_range_are_refused(tmp_path):
    cfg = CONFIGS["nanbeige"]()  # trained at depth 2 only
    ckpt = _write_checkpoint(tmp_path / "ckpt", "nanbeige", cfg)
    data = _write_data(tmp_path / "t.bin")
    with pytest.raises(ValueError, match="outside the checkpoint's trained range"):
        _trainer(tmp_path, ckpt, data, "a", depth="uniform:1-2")
    with pytest.raises(ValueError, match="outside the checkpoint's trained range"):
        _trainer(tmp_path, ckpt, data, "b", depth="fixed:2", depth_override=(1, 0.25))
    tr = _trainer(tmp_path, ckpt, data, "c", depth="uniform:1-2", allow_untrained_loop_config=True)
    assert tr.untrained_depths == [1]
    tr.val = [tr.data]
    assert set(tr.evaluate()) == {"val_t_d1", "val_t_d2"}  # (the trained depths are evaluated)


def test_depth_override_applies_to_a_policy_object(tmp_path):
    from simpleloop.train.depth import RankOverride

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth=DepthSampler.uniform(2, 3),
                  depth_override=(1, 0.25))
    assert isinstance(tr.depth, RankOverride) and tr.depth.min_depth == 1


def test_an_explicit_flash_attention_kernel_must_exist():
    with pytest.raises(ValueError):
        resolve_kernel("fa4", torch.device("cpu"), torch.float32, 64)
    with pytest.raises(ValueError):
        resolve_kernel("fa3", torch.device("cpu"), torch.bfloat16, 128)
    assert resolve_kernel("sdpa", torch.device("cpu"), torch.float32, 16) == "sdpa"


def test_the_one_rank_group_cleans_up_its_store(tmp_path):
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", fsdp=True)
    store = tr._store_dir.name
    assert os.path.isdir(store)
    tr.close()
    assert not os.path.exists(store)


@pytest.mark.parametrize("fsdp", [False, True])
def test_forward_backward_then_optimizer_step_is_a_train_step(tmp_path, fsdp):
    """The documented manual loop (forward_backward per micro-batch, then optimizer_step, which reduces
    the gradients under FSDP) trains exactly what train_step trains."""
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "t.bin")
    params = []
    for manual in (False, True):
        tr = _trainer(tmp_path, ckpt, data, f"o{manual}", depth="fixed:2", fsdp=fsdp)
        try:
            for _ in range(2):
                if manual:
                    for a in range(tr.cfg.grad_accum):
                        mb = tr.data.micro_batch(tr.step * tr.cfg.grad_accum + a)
                        tr.forward_backward(tr.make_batch(mb), 2, 1.0 / tr.cfg.grad_accum)
                    tr.optimizer_step()
                else:
                    tr.train_step()
            assert tr.step == 2
            params.append({n: _local(p).clone() for n, p in tr.model.named_parameters()})
        finally:
            tr.close()
    for n in params[0]:
        assert torch.equal(params[0][n], params[1][n]), n


def test_tied_float32_checkpoint_exports(tmp_path):
    """A tied checkpoint that also stores lm_head.weight: the export writes a copy of the embeddings (one
    storage under two names is refused by safetensors). Of the source's other files the export carries the
    tokenizer-type files and the remote-code modules its auto_map names, nothing else (R04: notes, hidden files,
    an unreferenced module); training_info.json names the base and the data without this machine's paths."""
    from simpleloop import Engine, ServerArgs

    cfg = CONFIGS["ouro"](tie_word_embeddings=True, auto_map={"AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM"})
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    for fn, text in (("modeling_ouro.py", "# remote code: copied, never run by the engine\n"),
                     ("generation_config.json", "{}"), ("notes.txt", "local notes"), (".secret", "x"),
                     ("scratch_helper.py", "# not named by auto_map")):
        with open(os.path.join(ckpt, fn), "w") as f:
            f.write(text)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", steps=1)
    tr.train()
    hf = tmp_path / "o" / "hf"
    assert sorted(os.listdir(hf)) == ["config.json", "generation_config.json", "model.safetensors", "modeling_ouro.py",
                                      "training_info.json"]
    assert not [n for n in os.listdir(tmp_path / "o") if n.startswith("hf.")]
    info = (hf / "training_info.json").read_text()
    assert str(tmp_path) not in info and json.loads(info)["base"] == "ckpt"
    eng = Engine(ServerArgs(model_path=str(hf), skip_tokenizer_init=True, device="cpu", dtype="float32",
                            max_total_tokens=2048, max_running_requests=4))
    ids = random_prompts(1, 8, 8, seed=4)[0]
    with torch.no_grad():
        b, states = _forward(tr.model, [ids], 2)
        ours = tr.model.compute_logits(tr.model.coda(states[-1], b)).float()
    assert _close(full_logits(eng, ids, 2), ours, 1e-5)


def test_rerunning_a_finished_run_keeps_its_checkpoint(tmp_path):
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "t.bin")
    _trainer(tmp_path, ckpt, data, "o", steps=2).train()
    final = tmp_path / "o" / "ckpt-0000002"
    stamp = {f: os.stat(final / f).st_mtime_ns for f in os.listdir(final)}
    again = _trainer(tmp_path, ckpt, data, "o", steps=2)
    assert again.step == 2
    again.train()
    assert {f: os.stat(final / f).st_mtime_ns for f in os.listdir(final)} == stamp
    assert not [n for n in os.listdir(tmp_path / "o") if n.endswith(".tmp")]


def test_models_with_rope_convert_dtype_and_device():
    """RotaryEmbedding's rope helper no longer shadows nn.Module._apply: .to() / .double() work."""
    cfg = CONFIGS["ouro"]()
    model, _ = _model("ouro", cfg)
    ids = random_prompts(1, 9, 9, seed=1)[0]
    with torch.no_grad():
        b, st = _forward(model, [ids], 2)
        ref = model.compute_logits(model.coda(st[-1], b)).double()
        model.double()
        assert next(model.parameters()).dtype == torch.float64
        b, st = _forward(model, [ids], 2)
        got = model.compute_logits(model.coda(st[-1], b))
    assert got.dtype == torch.float64 and _close(got, ref, 1e-5)


def test_ranks_compile_into_their_own_caches():
    """Two ranks compiling the same kernels into one Triton / Inductor cache raced on its files (a rank's
    triton.compile read a file the other was still writing: "CUDA driver error: file not found")."""
    from simpleloop.train.trainer import per_rank_compile_caches

    env = {"TRITON_CACHE_DIR": "/c/triton", "TORCHINDUCTOR_CACHE_DIR": "/c/inductor"}
    assert per_rank_compile_caches(0, 1, env) == {} and env["TRITON_CACHE_DIR"] == "/c/triton"
    per_rank_compile_caches(1, 2, env)
    assert env == {"TRITON_CACHE_DIR": "/c/triton/rank1", "TORCHINDUCTOR_CACHE_DIR": "/c/inductor/rank1"}
    assert per_rank_compile_caches(1, 2, env) == {}  # (idempotent)
    unset = {}
    per_rank_compile_caches(0, 8, unset)
    assert unset["TRITON_CACHE_DIR"].endswith("/rank0") and unset["TORCHINDUCTOR_CACHE_DIR"].endswith("/rank0")


def test_source_names_that_mix_writes_over_are_refused(tmp_path):
    """prepare writes <name>.bin and mix writes train.bin and val_<name>.bin into the same directory: a
    source named train or val_<x> was overwritten while it was read (and leaked into both sides)."""
    from simpleloop.train.data import docs_path, mix, prepare

    for spec in ("train:*.jsonl:text", "val_a:*.jsonl:text", "../a:*.jsonl:text", "a/b:*.jsonl:text", "a:*.jsonl"):
        with pytest.raises(ValueError):
            prepare(str(tmp_path / "no-tokenizer"), str(tmp_path / "out"), [spec])  # (refused before loading it)
    # a manifest from an older prepare that took such a name: mix refuses it before writing anything
    arr = np.array([5, 6, 0, 7, 0], dtype=np.uint32)
    for name in ("a", "val_a"):
        arr.tofile(tmp_path / f"{name}.bin")
        np.save(docs_path(str(tmp_path / f"{name}.bin")), np.array([3, 5]))
    manifest = {"eos_id": 0, "sources": {n: {"bin": str(tmp_path / f"{n}.bin"), "tokens": 5} for n in ("a", "val_a")}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="val_a"):
        mix(str(tmp_path), val_tokens=2, block=4)
    assert not (tmp_path / "train.bin").exists() and np.fromfile(tmp_path / "val_a.bin", dtype=np.uint32).tolist() == arr.tolist()


def test_no_resume_refuses_an_out_dir_with_an_earlier_run(tmp_path):
    """Without resuming, an earlier run's checkpoints were taken for the new run's: a step it reached was not
    saved again, and pruning to keep_last deleted the new run's newest checkpoints."""
    from simpleloop.train.trainer import check_fresh_out_dir

    check_fresh_out_dir(str(tmp_path / "missing"))
    (tmp_path / "notes.txt").write_text("")
    check_fresh_out_dir(str(tmp_path))
    for leftover in ("ckpt-0000040", "hf", "hf-step20", "train_log.jsonl"):
        d = tmp_path / leftover
        d.mkdir() if "." not in leftover else d.write_text("")
        with pytest.raises(ValueError, match=leftover):
            check_fresh_out_dir(str(tmp_path))
        d.rmdir() if d.is_dir() else d.unlink()
    (tmp_path / "ckpt-0000040").mkdir()
    with pytest.raises(ValueError, match="earlier run"):  # (before the model is built)
        LoopTrainer(TrainConfig(model_path=str(tmp_path / "no-model"), out_dir=str(tmp_path), resume=False))



# --------------------------------------------- review batch 2: refused inputs, non-finite steps, owned files
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bounded_main(send, fn, args, gib):
    """``_in_bounded_child``'s child: its address space limited to what it holds now plus ``gib`` GiB."""
    import resource
    import traceback

    try:
        with open("/proc/self/statm") as f:
            size = int(f.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        hard = resource.getrlimit(resource.RLIMIT_AS)[1]
        soft = size + (gib << 30)
        resource.setrlimit(resource.RLIMIT_AS, (soft if hard == resource.RLIM_INFINITY else min(soft, hard), hard))
        fn(*args)
        send.send(None)
    except BaseException:  # noqa: BLE001 - the parent reports it
        send.send(traceback.format_exc())


def _in_bounded_child(fn, *args, gib: int = 4, seconds: float = 300.0) -> None:
    """Run ``fn(*args)`` (a module-level function) in a fresh child process whose memory may grow by ``gib`` GiB and
    that is stopped after ``seconds``: a test of a guard against a loop that never ends fails if the guard regresses,
    instead of growing until the machine runs out of memory. Where there is no /proc, ``fn`` runs here."""
    import multiprocessing as mp
    import sys

    if sys.platform != "linux":
        fn(*args)
        return
    ctx = mp.get_context("spawn")  # (not fork: the test process runs threads)
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_bounded_main, args=(send, fn, args, gib))
    p.start()
    send.close()  # (the child holds the only writer now: a child that dies without a word gives EOF at once)
    try:
        if not recv.poll(seconds):
            pytest.fail(f"still running after {seconds:.0f} s (a loop that does not end?)")
        try:
            err = recv.recv()
        except EOFError:
            p.join(10)
            err = f"the child ended without a result (exit code {p.exitcode})"
    finally:
        p.kill()
        p.join()
    if err:
        pytest.fail(err)


def test_zero_and_negative_lengths_are_refused_before_anything_runs(tmp_path):
    """T07: a max_seq_len of 0 never shortened a piece (the packing loop did not end) and mix's block 0 never moved
    past a document end (its block list grew without end); such values are refused at once, nothing written. The
    checks run in a child with bounded memory and time, so a regression fails here instead of filling the machine."""
    _in_bounded_child(_zero_and_negative_lengths, tmp_path)


def _zero_and_negative_lengths(tmp_path):
    from simpleloop.train.data import docs_path, mix

    for bad in (0, -3):
        with pytest.raises(ValueError, match="max_seq_len"):
            split_sequences(np.array([1, 2, 3, 0, 5, 6]), 0, bad)
    p = _write_data(tmp_path / "t.bin", n=400)
    for tokens, msl in ((0, 4), (32, 0), (-1, 4)):
        with pytest.raises(ValueError):
            PackedTokens(p, 0, tokens, msl)
    d = tmp_path / "mixdir"
    d.mkdir()
    arr = np.array([5, 6, 0, 7, 8, 9, 0, 1, 2, 0] * 20, dtype=np.uint32)
    arr.tofile(d / "a.bin")
    np.save(docs_path(str(d / "a.bin")), np.flatnonzero(arr == 0) + 1)
    (d / "manifest.json").write_text(json.dumps({"eos_id": 0, "sources": {"a": {"bin": str(d / "a.bin")}}}))
    for kw in (dict(block=0), dict(block=-5), dict(val_tokens=-1), dict(take={"a": -1})):
        with pytest.raises(ValueError):
            mix(str(d), **{"val_tokens": 20, "block": 8, **kw})
    np.save(docs_path(str(d / "a.bin")), np.array([3, 3, 7]))  # (a document end that does not advance)
    with pytest.raises(ValueError, match="increasing"):
        mix(str(d), val_tokens=20, block=8)
    assert sorted(os.listdir(d)) == ["a.bin", "a.docs.npy", "manifest.json"]
    for kw in (dict(max_seq_len=0), dict(tokens_per_micro=-1), dict(grad_accum=0), dict(log_every=0),
               dict(eval_micro_batches=0), dict(bptt_last_k=0)):
        with pytest.raises(ValueError, match="TrainConfig"):  # (before the model is built)
            LoopTrainer(TrainConfig(model_path=str(tmp_path / "no-model"), out_dir=str(tmp_path / "o"), **kw))


def _tokenizer_dir(path, swap=None):
    """A checkpoint directory holding only a word-level tokenizer over w0..w{VOCAB-1} (w0: the document end)."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    os.makedirs(path)
    vocab = {f"w{i}": i for i in range(VOCAB)}
    if swap:
        a, b = swap
        vocab[f"w{a}"], vocab[f"w{b}"] = b, a
    tok = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(os.path.join(path, "tokenizer.json"))
    with open(os.path.join(path, "tokenizer_config.json"), "w") as f:
        json.dump({"eos_token": "w0"}, f)
    return str(path)


def test_sources_of_another_tokenizer_are_not_mixed(tmp_path):
    """T06: prepare kept the sources already in a directory when another tokenizer (here: two ids swapped, the same
    vocabulary size) added one, and mix merged their ids. Now prepare refuses before writing anything, mix refuses
    sources whose fingerprints differ, and the trainer refuses data of another tokenizer than its checkpoint's.
    The same tokenizer in another place is accepted."""
    import shutil

    from simpleloop.train.data import mix, prepare

    a, b = _tokenizer_dir(tmp_path / "tok_a"), _tokenizer_dir(tmp_path / "tok_b", swap=(5, 6))
    a2 = _tokenizer_dir(tmp_path / "tok_a2")
    raw = tmp_path / "raw.jsonl"
    raw.write_text("".join(json.dumps({"text": " ".join(f"w{1 + (i * 7 + j) % 50}" for j in range(12))}) + "\n"
                           for i in range(40)))
    out = tmp_path / "data"
    prepare(a, str(out), [f"x:{raw}:text"])
    prepare(a2, str(out), [f"y:{raw}:text"])
    before = (out / "manifest.json").read_text()
    with pytest.raises(ValueError, match="another tokenizer"):
        prepare(b, str(out), [f"z:{raw}:text"])
    assert (out / "manifest.json").read_text() == before and not (out / "z.bin").exists()
    edited = json.loads(before)  # (a manifest holding sources of two tokenizers anyway: edited by hand)
    edited["sources"]["y"]["tokenizer_fingerprint"] = {"tokenizer.json": "0" * 64}
    (out / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="different tokenizers"):
        mix(str(out), val_tokens=20, block=16)
    assert not (out / "train.bin").exists()
    (out / "manifest.json").write_text(before)
    mix(str(out), val_tokens=20, block=16)
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", CONFIGS["ouro"]())
    shutil.copy(os.path.join(b, "tokenizer.json"), ckpt)
    with pytest.raises(ValueError, match="another tokenizer"):
        _trainer(tmp_path, ckpt, str(out / "train.bin"), "o")


def test_loss_specs_are_checked_field_by_field(tmp_path):
    """T17: a misspelt field (``finla``) was ignored, a repeated one took its last value, ``final:...`` dropped its
    parameters; each is refused now, as are weights that are negative or not finite."""
    from simpleloop.train.losses import PerLoopCE, RetrofitLoss, loss_from_spec

    for spec, match in (("retrofit:kd=0,finla=0", "unknown fields"), ("retrofit:kd=0.1,kd=0.5", "twice"),
                        ("retrofit:exit1=0.3,exit1=0", "twice"), ("final:exit1=0.3", "no parameters"),
                        ("retrofit:kd", "key=value"), ("retrofit:kd=-0.1", ">= 0"), ("retrofit:final=nan", "finite"),
                        ("retrofit:exit1=inf", "finite"), ("retrofit:kd_exit=0", "kd_exit"),
                        ("retrofit:exits1=0.3", "unknown fields"), ("per_loop:1,x", "not a number"),
                        ("per_loop:1,-1", ">= 0"), ("nope", "unknown loss")):
        with pytest.raises(ValueError, match=match):
            loss_from_spec(spec)
    got = loss_from_spec("retrofit:exit1=0.3,exit2=0.2,kd=0.05,kd_exit=2,final=0.9").describe()
    assert got == {"loss": "retrofit", "final": 0.9, "exits": {1: 0.3, 2: 0.2}, "kd": 0.05, "kd_exit": 2}
    assert loss_from_spec("retrofit").describe() == {"loss": "retrofit", "final": 1.0, "exits": {1: 0.3}, "kd": 0.1,
                                                     "kd_exit": 1}
    assert loss_from_spec("per_loop:0.5,1").describe()["weights"] == [0.5, 1.0]
    with pytest.raises(ValueError):
        RetrofitLoss(kd=float("nan"))
    with pytest.raises(ValueError):
        PerLoopCE([1.0, -2.0])
    with pytest.raises(ValueError, match="unknown fields"):  # (before the model is built)
        LoopTrainer(TrainConfig(model_path=str(tmp_path / "no-model"), loss="retrofit:finla=0"))


@pytest.mark.parametrize("fsdp", [False, True])
def test_a_non_finite_gradient_is_refused_before_adamw(tmp_path, fsdp):
    """T13: the gradient norm was only logged; an inf / nan gradient went into AdamW (every parameter nan after
    the clip) and on into the checkpoints. Now optimizer_step raises before AdamW: parameters, optimizer state
    and step stay the last good step's, and training goes on normally after it."""
    import math

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", fsdp=fsdp, grad_accum=1)
    try:
        tr.train_step()  # (a good step: AdamW holds state)
        params = {n: _local(p).clone() for n, p in tr.model.named_parameters()}
        state = [{k: _local(v).clone() for k, v in st.items()} for st in tr.optimizer.state.values()]
        tr.forward_backward(tr.make_batch(tr.data.micro_batch(1)), 2, float("inf"))  # every gradient inf / nan
        with pytest.raises(FloatingPointError, match="step 2"):
            tr.optimizer_step()
        assert tr.step == 1 and all(p.grad is None for p in tr.model.parameters())
        for n, p in tr.model.named_parameters():
            assert torch.equal(_local(p), params[n]), n
        for st, old in zip(tr.optimizer.state.values(), state):
            assert all(torch.equal(_local(v), old[k]) for k, v in st.items())
        m = tr.train_step()
        assert tr.step == 2 and math.isfinite(m["grad_norm"]) and math.isfinite(m["loss"])
    finally:
        tr.close()


def test_train_stops_at_a_non_finite_step_and_saves_nothing_of_it(tmp_path):
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", grad_accum=1, steps=3,
                  save_every=1)
    real = tr.forward_backward
    tr.forward_backward = lambda batch, depth, scale=1.0: real(batch, depth, float("inf") if tr.step == 1 else scale)
    with pytest.raises(FloatingPointError):
        tr.train()
    assert sorted(n for n in os.listdir(tmp_path / "o") if n.startswith(("ckpt", "hf"))) == ["ckpt-0000001"]


def test_close_leaves_a_process_group_the_caller_created(tmp_path):
    """T14: close() destroyed the default process group whoever had created it; a group the caller initialised
    stays usable now, a group the trainer created is still destroyed, and close() may be called twice."""
    import torch.distributed as dist

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "t.bin")
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
    try:
        tr = _trainer(tmp_path, ckpt, data, "o", fsdp=True)
        assert tr.fsdp and tr._store_dir is None
        tr.close()
        tr.close()
        assert dist.is_initialized()
        t = torch.ones(1)
        dist.all_reduce(t)
        assert t.item() == 1.0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    own = _trainer(tmp_path, ckpt, data, "o2", fsdp=True)
    own.close()
    own.close()
    assert not dist.is_initialized()


@pytest.mark.parametrize("fused", [True, None])
def test_local_adamw_takes_adamws_steps_on_sharded_parameters(tmp_path, fused):
    """FSDP's parameters are DTensors; ``LocalAdamW`` (the trainer's optimizer under FSDP) gives AdamW's update their
    local tensors instead (no DTensor dispatch on the host): the same parameters and states, bit for bit, after a few
    steps with weight decay, and the states still DTensors (what checkpoints save)."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    from simpleloop.train.trainer import LocalAdamW

    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        g = torch.Generator().manual_seed(0)
        init = [torch.randn(8, 4, generator=g), torch.randn(5, generator=g)]
        grads = [[torch.randn(t.shape, generator=g) for t in init] for _ in range(3)]

        def run(cls):
            ps = [torch.nn.Parameter(distribute_tensor(t.clone(), mesh, [Shard(0)])) for t in init]
            opt = cls([{"params": ps[:1], "weight_decay": 0.1}, {"params": ps[1:], "weight_decay": 0.0}], lr=1e-2,
                      fused=fused)
            for gs in grads:
                for p, gr in zip(ps, gs):
                    p.grad = distribute_tensor(gr, mesh, [Shard(0)])
                opt.step()
            return ps, opt

        ref_ps, ref_opt = run(torch.optim.AdamW)
        ps, opt = run(LocalAdamW)
        for p, q in zip(ps, ref_ps):
            assert isinstance(p, DTensor) and torch.equal(p.full_tensor(), q.full_tensor())
            for k in ("exp_avg", "exp_avg_sq"):
                assert isinstance(opt.state[p][k], DTensor)
                assert torch.equal(opt.state[p][k].full_tensor(), ref_opt.state[q][k].full_tensor())
            assert torch.equal(opt.state[p]["step"], ref_opt.state[q]["step"])
    finally:
        dist.destroy_process_group()


def test_export_replaces_only_its_own_directories(tmp_path, monkeypatch):
    """T12: an export deleted ``<out>.tmp`` and ``<out>.old`` whoever had made them, and replaced any directory.
    Now its temporary and backup directories are its own (unique names), a target that is not an export is
    refused, and a failed final rename puts the previous export back."""
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", steps=3)
    out = tmp_path / "o"
    for d in ("hf.tmp", "hf.old"):
        (out / d).mkdir(parents=True)
        (out / d / "mine.txt").write_text(d)
    tr.export_hf(str(out / "hf"))  # (no target yet)
    tr.train_step()
    tr.export_hf(str(out / "hf"))  # (an earlier export: replaced)
    assert all((out / d / "mine.txt").read_text() == d for d in ("hf.tmp", "hf.old"))
    assert json.loads((out / "hf" / "training_info.json").read_text())["step"] == 1
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "weights.bin").write_text("x")
    with pytest.raises(ValueError, match="not an export"):
        tr.export_hf(str(tmp_path / "models"))
    assert os.listdir(tmp_path / "models") == ["weights.bin"]
    real = os.replace

    def failing(src, dst):
        if os.path.basename(str(src)).startswith("hf.tmp-"):
            raise OSError("simulated rename failure")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    tr.train_step()
    with pytest.raises(OSError, match="simulated"):
        tr.export_hf(str(out / "hf"))
    monkeypatch.setattr(os, "replace", real)
    assert json.loads((out / "hf" / "training_info.json").read_text())["step"] == 1
    assert sorted(n for n in os.listdir(out) if n.startswith("hf")) == ["hf", "hf.old", "hf.tmp"]


def test_checkpoint_leftovers_are_replaced_only_when_they_hold_checkpoint_files(tmp_path):
    """T12: save_checkpoint deleted ``ckpt-N.tmp`` and a ``ckpt-N`` without its state file whatever they held."""
    from simpleloop.train.trainer import _CKPT_FILE

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", grad_accum=1)
    tr.train_step()
    out = tmp_path / "o"
    (out / "ckpt-0000001.tmp").mkdir(parents=True)
    (out / "ckpt-0000001.tmp" / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="did not write"):
        tr.save_checkpoint()
    assert (out / "ckpt-0000001.tmp" / "notes.txt").read_text() == "mine"
    os.remove(out / "ckpt-0000001.tmp" / "notes.txt")
    (out / "ckpt-0000001.tmp" / ".metadata").write_text("an interrupted save")
    (out / "ckpt-0000001").mkdir()  # (a checkpoint directory without its state file)
    path = tr.save_checkpoint()
    names = os.listdir(path)
    assert "trainer_state.json" in names and all(_CKPT_FILE.fullmatch(n) for n in names), names
    assert not (out / "ckpt-0000001.tmp").exists()


def test_a_failure_of_rank_0_reaches_the_other_ranks(tmp_path):
    """T12: rank 0 alone writes an export's files and a checkpoint's state; when that failed, the other ranks
    waited at the next barrier until a timeout. Two gloo ranks: rank 0 fails, rank 1 gets an error at once."""
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "outcome.py"
    script.write_text(textwrap.dedent("""
        import sys
        import torch
        import torch.distributed as dist
        from simpleloop.train.trainer import rank0_outcome
        rank = int(sys.argv[1])
        dist.init_process_group("gloo", store=dist.FileStore(sys.argv[2], 2), rank=rank, world_size=2)
        try:
            rank0_outcome(OSError("disk full") if rank == 0 else None, 2, torch.device("cpu"), "export_hf")
            print("no error")
        except Exception as e:
            print(type(e).__name__, e)
        dist.destroy_process_group()
    """))
    env = {**os.environ, "PYTHONPATH": REPO, "OMP_NUM_THREADS": "1"}
    procs = [subprocess.Popen([sys.executable, str(script), str(r), str(tmp_path / "store")], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env) for r in (0, 1)]
    outs = [p.communicate(timeout=300)[0] for p in procs]
    assert "OSError disk full" in outs[0] and "RuntimeError export_hf failed on rank 0" in outs[1], outs


def test_resume_refuses_settings_that_move_the_data_position(tmp_path, caplog):
    """T04: the micro-batch of a step is (step x grad_accum + a) x world + rank: resuming with another
    grad_accum x ranks, other micro-batch sizes or other data re-read or skipped data without a word. Those are
    refused; a changed seed applies from the resumed step on, with a warning."""
    import logging

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin")
    first = _trainer(tmp_path, ckpt, data, "b", depth="fixed:2")  # (grad_accum 2)
    for _ in range(2):
        first.train_step()
    first.save_checkpoint()
    other = _write_data(tmp_path / "other.bin", n=5000, seed=3)
    for d, kw, match in ((data, dict(grad_accum=1), "micro_batches_per_step 2 -> 1"),
                         (data, dict(tokens_per_micro=64), "tokens_per_micro 96 -> 64"),
                         (other, {}, "data_tokens 6000 -> 5000")):
        with pytest.raises(ValueError, match=match):
            _trainer(tmp_path, ckpt, d, "b", depth="fixed:2", **kw)
    with caplog.at_level(logging.WARNING, logger="simpleloop.train.trainer"):
        again = _trainer(tmp_path, ckpt, data, "b", depth="fixed:2", seed=7)
    assert again.step == 2 and "seed" in caplog.text


def test_an_external_teacher_must_share_the_token_ids(tmp_path):
    """T16: a teacher checkpoint reads the student's ids and the KL compares logits column by column; one whose
    tokenizer swaps two ids (same vocabulary size) trained a wrong target without a word. Refused before the
    first step, as are a teacher without tokenizer files and one of another vocabulary size; the same files in
    another place pass."""
    import shutil

    from test_retrofit import write_tokenizer

    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", CONFIGS["ouro"]())
    write_tokenizer(ckpt)
    data = _write_data(tmp_path / "t.bin")

    def teacher(name, swap=None, drop=False, vocab=None):
        d = tmp_path / name
        shutil.copytree(ckpt, d)
        if swap:
            write_tokenizer(d, swap=swap)
        if drop:
            os.remove(d / "tokenizer.json")
        if vocab:
            c = json.loads((d / "config.json").read_text())
            (d / "config.json").write_text(json.dumps({**c, "vocab_size": vocab}))
        return str(d)

    tr = _trainer(tmp_path, ckpt, data, "same", teacher=teacher("t_same"), loss="retrofit", depth="fixed:2")
    assert tr.teacher is not None
    for name, kw, match in (("t_swap", dict(swap=(5, 6)), "tokenizer.json differ"),
                            ("t_none", dict(drop=True), "no tokenizer file"),
                            ("t_vocab", dict(vocab=VOCAB + 8), "vocab_size")):
        with pytest.raises(ValueError, match=match):
            _trainer(tmp_path, ckpt, data, name + "_run", teacher=teacher(name, **kw), loss="retrofit", depth="fixed:2")


def test_every_evaluation_is_logged_under_distinct_names(tmp_path):
    """T18: with eval_every 3 and log_every 5 the evaluations of steps 3, 6 and 9 were dropped, and two held-out
    files named val.bin logged under one key. Now each evaluation is logged at its step, under one name per file."""
    from simpleloop.train.trainer import val_labels

    assert val_labels(["/d/a/val.bin", "/d/b/val.bin", "/d/x.bin"]) == ["a_val", "b_val", "x"]
    with pytest.raises(ValueError, match="twice"):
        val_labels(["/d/a/val.bin", "/d/a/../a/val.bin"])
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    vals = []
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        vals.append(_write_data(tmp_path / sub / "val.bin", n=600, seed=ord(sub)))
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", grad_accum=1, steps=10,
                  log_every=5, eval_every=3, val_data=vals, eval_micro_batches=1)
    tr.train()
    log = [json.loads(x) for x in open(tmp_path / "o" / "train_log.jsonl")]
    evals = {x["step"]: x for x in log if "val_a_val_d2" in x and "final_eval" not in x}
    assert sorted(evals) == [0, 3, 6, 9] and all("val_b_val_d2" in x for x in evals.values())
    assert evals[3]["val_a_val_d2"] != evals[3]["val_b_val_d2"]
    assert [x["step"] for x in log if "loss" in x] == [3, 5, 6, 9, 10]


def test_short_held_out_files_are_read_once_and_empty_ones_refused(tmp_path):
    """T19: a held-out file of 3 micro-batches was read round to 8 (micro-batches 0 and 1 weighed 3 times, 2 twice);
    each is read once now. A file without a labelled token is refused (it divided 0 by 0)."""
    from simpleloop.train.data import docs_path
    from simpleloop.train.losses import FinalCE

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    val = _write_data(tmp_path / "v.bin", n=3 * 96 + 1)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="fixed:2", val_data=[val],
                  eval_micro_batches=8)
    pt = tr.val[0]
    assert len(pt) == 3
    num = den = 0.0
    with torch.no_grad():
        for i in range(3):
            b = tr.make_batch(pt.micro_batch(i))
            loss, _ = tr.module(b, 2, None, FinalCE(), 0, None, 8192)
            n = int((b.labels != -100).sum())
            num, den = num + float(loss) * n, den + n
    assert tr.evaluate([2])["val_v_d2"] == pytest.approx(num / den, rel=1e-6)
    p = str(tmp_path / "ends.bin")
    np.ones(200, dtype=np.uint32).tofile(p)
    np.save(docs_path(p), np.arange(1, 201))  # (every token ends its document: no label anywhere)
    tr.val = [PackedTokens(p, 0, 96, 48)]
    with pytest.raises(ValueError, match="no labelled token"):
        tr.evaluate([2])


def test_flops_pair_each_micro_batch_with_its_visits(tmp_path):
    """T20: the attention FLOPs multiplied the step's visits by the micro-batches' mean squared lengths (two
    micro-batches with S = 4 and 8 at 1 and 3 visits: 24 for 4 x 1 + 8 x 3 = 28), and the loops before a
    bptt_last_k truncation (no autograd) were not counted. The count against a hand formula on the retrofit's
    layout (layers 0-1 once, the block 2-3 once per pass, the coda once per exit)."""
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config

    from simpleloop.train.retrofit import retrofit

    qc = qwen3_config()
    dense = _write(tmp_path / "dense", qc, qwen3_checkpoint(qc))
    ckpt = str(tmp_path / "loop")
    retrofit(dense, ckpt, (2, 4), loops=2, max_loops=3)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", depth="uniform:1-3")
    P, W = tr._param_count, tr._attn_width
    assert len(tr.layers) == qc["num_hidden_layers"] and all(W[i] == 4 * 16 for i in W)

    def expect(lens, depth, bptt=None):
        t, sq = sum(lens), sum(n * n for n in lens)
        g = depth if bptt is None else min(bptt, depth)
        visits = {i: (g, depth - g) if 2 <= i < 4 else (1, 0) for i in P}
        layers = sum((6 * vg + 2 * vn) * (P[i] * t + W[i] * sq) for i, (vg, vn) in visits.items())
        # (one exit, the final CE, its LM head on the labelled tokens: all but each sequence's last)
        return layers + 6 * qc["vocab_size"] * qc["hidden_size"] * (t - len(lens))

    seqs = ([[1, 2, 3], [4, 5, 6]], [list(range(1, 10)), [7, 8, 9]])
    batches = [TrainBatch.from_sequences(s, tr.model.cache_layout, tr.attn) for s in seqs]
    tr.forward_backward(batches[0], 1, 0.5)
    tr.forward_backward(batches[1], 3, 0.5)
    assert tr._step_flops == pytest.approx(expect([3, 3], 1) + expect([9, 3], 3), rel=1e-12)
    tr.optimizer_step()
    tr.cfg.bptt_last_k = 1
    tr.forward_backward(batches[1], 3, 1.0)
    assert tr._step_flops == pytest.approx(expect([9, 3], 3, bptt=1), rel=1e-12)
    tr.optimizer_step()


def test_source_names_leave_no_local_path(tmp_path):
    """R04: a checkpoint is named in exported files by its Hub id or its directory's own name."""
    from simpleloop.train.model_io import aux_files, source_name

    assert source_name("Qwen/Qwen3-1.7B-Base") == "Qwen/Qwen3-1.7B-Base"
    (tmp_path / "my-model").mkdir()
    assert source_name(str(tmp_path / "my-model") + "/") == "my-model"
    d = tmp_path / "my-model"
    (d / "config.json").write_text(json.dumps({"auto_map": {"AutoConfig": "configuration_x.XConfig",
                                                            "AutoModel": "other/repo--modeling_y.Y"}}))
    (d / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["tokenization_x.XTok", None]}}))
    for fn in ("configuration_x.py", "tokenization_x.py", "modeling_y.py", "tokenizer.json", "notes.txt", ".env"):
        (d / fn).write_text("")
    assert sorted(aux_files(str(d))) == ["configuration_x.py", "tokenization_x.py", "tokenizer.json",
                                         "tokenizer_config.json"]


@pytest.mark.parametrize("script,tag", [("check_retrofit_identity", "IDENTITY"), ("check_train_parity", "PARITY")])
def test_check_scripts_exit_non_zero_when_the_check_fails(script, tag, capsys):
    """R05: the two checks printed ``"pass": false`` and exited 0; the exit status follows the result now."""
    import importlib.util

    path = os.path.join(REPO, "scripts", f"{script}.py")
    spec = importlib.util.spec_from_file_location(f"_check_{script}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.report({"pass": True, "depths": {}}) == 0
    assert mod.report({"pass": False, "depths": {"2": {"pass": False}}}) == 1
    assert mod.report({"depths": {}}) == 1
    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(x[len(tag) + 1:]).get("pass") for x in lines if x.startswith(tag + " ")] == [True, False, None]
    assert "sys.exit(main())" in open(path).read()


# ---------------------------------------------------------------- recomputation plan
class _FakeMemory:
    """Allocator statistics driven by the test (``RecomputePlan``'s measurements): ``alloc`` / ``free`` bytes."""

    def __init__(self, total):
        self.total, self.now, self.top = total, 0, 0

    def alloc(self, n):
        self.now += n
        self.top = max(self.top, self.now)

    def free(self, n):
        self.now -= n

    def allocated(self):
        return self.now

    def peak(self):
        return self.top

    def limit(self, fraction):
        return int(fraction * self.total)


def _plan_step(plan, mem, visits, saved, out, calls, depth=4, max_depth=4, state=0, tokens=100):
    """One simulated optimizer step of ``visits`` layer visits, each allocating ``saved`` bytes of saved tensors and
    ``out`` of outputs: a kept visit holds both until backward, a recomputed one its output (its saved tensors are
    transient in the forward and allocated again when backward recomputes it); backward frees everything, AdamW
    leaves ``state`` bytes."""
    from simpleloop.train import recompute as rc

    def visit(x):
        mem.alloc(saved + out)
        return torch.empty(out // 4)

    again = []

    def ck(fn, *a, use_reentrant=None, preserve_rng_state=None, **k):
        calls.append("ck")
        r = fn(*a, **k)
        mem.free(saved)
        again.append((fn, a, k))
        return r

    plan.start_forward(tokens, depth)
    start = mem.now
    orig, rc.checkpoint = rc.checkpoint, ck
    try:
        for _ in range(visits):
            plan.visit_forward(visit, (torch.zeros(1),), {})
    finally:
        rc.checkpoint = orig
    plan._recomputing = lambda: True  # backward: the recomputed visits run again, last first
    for fn, a, k in reversed(again):
        fn(*a, **k)
        mem.free(saved + out)
    del plan._recomputing
    plan.before_optimizer()
    mem.free(mem.now - start)
    mem.alloc(state)
    plan.after_step(max_depth)


def test_auto_recompute_keeps_as_many_visits_as_fit_the_budget():
    from simpleloop.train.recompute import RecomputePlan

    saved, out = 1000, 100
    # the peak with k visits kept: parameters 2000 + the AdamW state 500 + 16 outputs x 100 + k x 1000, + 1100 while
    # the last recomputed visit runs again (the first step's peak holds that too)
    for total, want in ((10_000, 4), (100_000, 16), (500, 0)):
        mem = _FakeMemory(total)
        mem.alloc(2000)
        plan = RecomputePlan("auto", budget=1.0, memory=mem)
        calls = []
        _plan_step(plan, mem, 16, saved, out, calls, state=500)
        assert calls == ["ck"] * 16  # the first step: every visit recomputed (and measured)
        assert plan.keep == want, (total, plan.keep, plan.decision)
        calls.clear()
        mem.top = mem.now
        _plan_step(plan, mem, 16, saved, out, calls)
        assert calls == ["ck"] * (16 - want)
        assert plan.last_recomputed == 16 - want
        assert mem.top == 2500 + 16 * out + want * saved + (saved + out if want < 16 else 0)
        predicted = plan.decision["predicted_peak_gb"] * 2**30
        assert predicted == pytest.approx(mem.top + (saved + out if want == 16 else 0))  # (all kept: none recomputed)
        assert want in (0, 16) or predicted <= total < predicted + saved


def test_auto_recompute_plans_for_deeper_forwards_and_larger_micro_batches():
    from simpleloop.train.recompute import RecomputePlan

    mem = _FakeMemory(8000)
    plan = RecomputePlan("auto", budget=1.0, memory=mem)
    calls = []
    _plan_step(plan, mem, 4, 1000, 100, calls, depth=1, max_depth=4)  # the first step at depth 1: 4 visits
    # the depth policy reaches 4: 16 visits, 12 more outputs held; peak with k kept: 16 x 100 + k x 1000 + 1100
    assert plan.decision["visits"] == 16 and plan.keep == 5
    calls.clear()
    mem.top = mem.now
    _plan_step(plan, mem, 16, 1000, 100, calls)
    assert calls == ["ck"] * 11 and mem.top == 7700
    calls.clear()
    _plan_step(plan, mem, 16, 1000, 100, calls, tokens=200)  # twice the measured tokens: half as many kept
    assert calls == ["ck"] * 14


def test_auto_recompute_measures_every_visit():
    """Visits of different sizes (a model's first visit holds less: no residual yet): each visit's saved tensors are
    measured as backward recomputes it, and the plan keeps the visits whose sum fits."""
    from simpleloop.train import recompute as rc
    from simpleloop.train.recompute import RecomputePlan

    mem = _FakeMemory(10**6)
    plan = RecomputePlan("auto", budget=1.0, memory=mem)
    sizes = [300, 1000, 1000, 1000]
    plan.start_forward(10, 1)
    again = []
    orig, rc.checkpoint = rc.checkpoint, lambda fn, *a, **k: (again.append((fn, a)), fn(*a))[1]
    try:
        for n in sizes:
            def visit(x, n=n):
                mem.alloc(n)
                return x  # (the input itself: no new output)
            plan.visit_forward(visit, (torch.zeros(1),), {})
    finally:
        rc.checkpoint = orig
    mem.free(sum(sizes))
    plan._recomputing = lambda: True
    for fn, a in reversed(again):
        fn(*a)
        mem.free(mem.now)
    assert plan._saved == dict(enumerate(sizes))


def test_recompute_modes_and_budget_are_checked(tmp_path):
    from simpleloop.train.recompute import RecomputePlan

    for bad in ("all", "per_loop"):
        with pytest.raises(ValueError, match="recompute"):
            RecomputePlan(bad)
    for budget in (0.0, 1.5, True):
        with pytest.raises(ValueError, match="budget"):
            RecomputePlan("auto", budget=budget)
    assert RecomputePlan("auto").mode == "layer" and RecomputePlan("auto").keep == 0  # (no memory statistics)
    with pytest.raises(ValueError, match="recompute"):
        _trainer(tmp_path, "unused", None, "o", recompute="selective")
    with pytest.raises(ValueError, match="recompute_budget"):
        _trainer(tmp_path, "unused", None, "o", recompute_budget=0)


@pytest.mark.parametrize("fsdp", [False, True])
def test_kept_and_recomputed_visits_train_the_same_parameters(tmp_path, monkeypatch, fsdp):
    """recompute none / layer / auto (here with 5 of the visits kept per forward) train bit-identical parameters."""
    import simpleloop.train.trainer as trainer_mod

    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "t.bin")
    monkeypatch.setattr(trainer_mod, "memory_stats", lambda device: _FakeMemory(10**12))
    params, recomputed = {}, {}
    for mode in ("none", "layer", "auto"):
        tr = _trainer(tmp_path, ckpt, data, f"o{mode}", depth="uniform:1-3", fsdp=fsdp, recompute=mode)
        try:
            assert tr.recompute.mode == mode
            seen = [tr.train_step()["recomputed_visits"]]
            if mode == "auto":
                assert tr.recompute.keep is not None  # (decided after the first step: everything fits)
                tr.recompute.keep = 5
            seen += [tr.train_step()["recomputed_visits"] for _ in range(2)]
            recomputed[mode] = seen
            params[mode] = {n: _local(p).clone() for n, p in tr.model.named_parameters()}
        finally:
            tr.close()
    assert recomputed["none"] == [0, 0, 0]
    assert recomputed["layer"][0] > 0 and recomputed["auto"][0] == recomputed["layer"][0]  # (the first step: all)
    assert 0 < recomputed["auto"][1] < recomputed["layer"][1]
    for mode in ("layer", "auto"):
        for n in params["none"]:
            assert torch.equal(params[mode][n], params["none"][n]), (mode, n)


def test_the_trainer_replays_lora_dropout_in_recomputed_visits(tmp_path):
    """LoRA's delta dropout is the one random op of a training forward: the recompute plan replays the random state of
    a recomputed visit when it is on (test_lora.py checks what the replay gives), and only then."""
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "t.bin")
    for dropout in (0.0, 0.2):
        tr = _trainer(tmp_path, ckpt, data, f"o{dropout}", lora_rank=4, lora_dropout=dropout)
        try:
            assert tr.recompute.preserve_rng == (dropout > 0)
        finally:
            tr.close()


def test_train_keeps_the_first_steps_objects_out_of_the_collectors_sight(tmp_path, monkeypatch):
    """train() freezes what is alive after its first step (gc.freeze: full collections no longer walk the model and the
    compiled kernels) and unfreezes it when the run ends."""
    import gc

    import simpleloop.train.trainer as trainer_mod

    calls = []

    class _GC:
        collect = staticmethod(lambda *a: calls.append("collect"))
        freeze = staticmethod(lambda: calls.append(("freeze", tr.step)))
        unfreeze = staticmethod(lambda: calls.append("unfreeze"))

    monkeypatch.setattr(trainer_mod, "gc", _GC)
    cfg = CONFIGS["ouro"]()
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    tr = _trainer(tmp_path, ckpt, _write_data(tmp_path / "t.bin"), "o", steps=3, depth="fixed:2")
    try:
        tr.train()
    finally:
        tr.close()
    assert calls == ["collect", ("freeze", 1), "unfreeze"]
    assert gc.get_freeze_count() == 0
