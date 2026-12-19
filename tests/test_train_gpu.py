"""Trainer and retrofit on CUDA: the FlashAttention varlen training attention against SDPA, training
forwards (bf16) inside the engine's bf16 error envelope, the converted Qwen3 equal to the dense model in
the engine's bf16 kernels, and FSDP2 on two GPUs (one all-gather and one reduce-scatter per unit and
step, parameters equal to a one-rank run). Skipped without CUDA (FSDP: without two GPUs)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest
import torch

from conftest import CONFIGS, checkpoint_for, full_logits, random_prompts, strong_engine

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rank_errors(stderr: str) -> str:
    """The ranks' own tracebacks out of torchrun's stderr (its summary at the end hides them)."""
    i = stderr.find("Traceback")
    return stderr[i : i + 4000] if i >= 0 else stderr[-3000:]


def _fa4_ok() -> bool:
    from simpleloop.train.batch import _fa4

    return _fa4() is not None and torch.cuda.get_device_capability()[0] in (9, 10)


@pytest.mark.skipif(not torch.cuda.is_available() or not _fa4_ok(), reason="needs FlashAttention 4 on sm90 / sm100")
@pytest.mark.parametrize("window", [None, 64])
@pytest.mark.parametrize("heads", [(16, 8), (16, 16)])
def test_fa4_training_attention_matches_sdpa(window, heads):
    """Packed varlen causal attention (forward and backward) at a real head size: FA4 against SDPA
    per sequence, both bf16, within bf16 rounding."""
    from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec
    from simpleloop.train.batch import TrainAttention, TrainBatch

    h, hkv = heads
    d = 128
    layout = CacheLayout("per_loop")
    layout.add_slot(KVSlotSpec(hkv, d, sliding_window=window), "L0")
    lens = [300, 17, 1000, 129, 64]
    T = sum(lens)
    g = torch.Generator(device="cuda").manual_seed(0)
    q0 = torch.randn(T, h * d, device="cuda", generator=g, dtype=torch.bfloat16)
    k0 = torch.randn(T, hkv * d, device="cuda", generator=g, dtype=torch.bfloat16)
    v0 = torch.randn(T, hkv * d, device="cuda", generator=g, dtype=torch.bfloat16)
    go = torch.randn(T, h * d, device="cuda", generator=g, dtype=torch.bfloat16)
    layer = type("L", (), dict(num_heads=h, num_kv_heads=hkv, head_dim=d, v_head_dim=d, scaling=d**-0.5))()
    outs = {}
    for kernel in ("sdpa", "fa4"):
        q, k, v = (t.clone().requires_grad_(True) for t in (q0, k0, v0))
        b = TrainBatch(input_ids=torch.zeros(T, dtype=torch.long, device="cuda"), positions=None, labels=None,
                       seq_lens=lens, cache_layout=layout, attn_backend=TrainAttention(kernel))
        o = b.attn_backend.forward(q, k, v, layer, b, 0, True)
        o.backward(go)
        outs[kernel] = [o.float(), q.grad.float(), k.grad.float(), v.grad.float()]
    for name, a, r in zip(["out", "dq", "dk", "dv"], outs["fa4"], outs["sdpa"]):
        err = float((a - r).abs().max() / r.abs().max())
        assert err < 2e-2, (name, err)


ARCHS = ["ouro", "nanbeige", "dory", "iquest"]
KERNEL_SHAPES = {
    "ouro": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
    "nanbeige": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "iquest": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "dory": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
}


def _logp_err(ref, got):
    r, g = torch.log_softmax(ref.double(), -1), torch.log_softmax(got.double(), -1)
    return float((r.exp() * (r - g)).sum(-1).mean()), float((r - g).abs().mean())


@pytest.mark.parametrize("fused_ops", [False, True])
@pytest.mark.parametrize("arch", ARCHS)
def test_bf16_training_forward_within_the_engines_envelope(arch, fused_ops):
    """The bf16 training forward (reference ops under autograd, training attention) is no further from
    the fp32 engine than the engine's own bf16 prefill is (the bf16 envelope rule of test_cuda.py)."""
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch, needs_kv_reads, resolve_kernel
    from simpleloop.train.model_io import build_model

    cfg = CONFIGS[arch](**KERNEL_SHAPES[arch])
    prompt = random_prompts(1, 48, 48, seed=5)[0]
    fp32 = full_logits(strong_engine(arch, cfg, device="cuda", dtype="float32", attention_backend="torch_native"), prompt)
    bf16 = full_logits(strong_engine(arch, cfg, device="cuda", dtype="bfloat16"), prompt)
    model, _, spec = build_model(config=cfg, load=False, device="cuda", dtype=torch.bfloat16)
    model.load_weights(checkpoint_for(arch, cfg).items())
    if fused_ops:
        from simpleloop.train import fused

        assert fused.install(model) > 0
    kernel = resolve_kernel("auto", torch.device("cuda"), torch.bfloat16, 64)
    b = TrainBatch.from_sequences([prompt], model.cache_layout, TrainAttention(kernel), device="cuda")
    b.keep_kv = needs_kv_reads(model.cache_layout)
    with torch.enable_grad():
        states = LoopRunner().run_train(model, b, spec.default_loops)
        ours = model.compute_logits(model.coda(states[-1], b)).float().detach().cpu()
    kl_e, mean_e = _logp_err(fp32, bf16)
    kl_t, mean_t = _logp_err(fp32, ours)
    assert kl_t <= 1.5 * kl_e + 1e-4 and mean_t <= 1.5 * mean_e + 1e-3, (kl_t, kl_e, mean_t, mean_e)


QWEN3_SHAPES = dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=4, intermediate_size=512)


@pytest.mark.parametrize("backend", ["flashinfer", "trtllm"])
def test_converted_qwen3_equals_dense_in_bf16_kernels(tmp_path, backend):
    """In the engine's bf16 kernels (FlashInfer / trtllm-gen attention, fused norms, CUDA graphs), the
    converted checkpoint at depth 1, 2 and 3 gives the dense model's logits and greedy tokens bit for bit."""
    if backend == "trtllm" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("trtllm-gen needs sm100")
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config

    from simpleloop import Engine, ServerArgs
    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config(**QWEN3_SHAPES, torch_dtype="bfloat16")
    sd = {k: v.to(torch.bfloat16) for k, v in qwen3_checkpoint(cfg).items()}
    dense = _write(tmp_path / "dense", cfg, sd)
    retrofit(dense, str(tmp_path / "loop"), (2, 4), loops=2, max_loops=3)

    def eng(path, **kw):
        return Engine(ServerArgs(model_path=path, skip_tokenizer_init=True, device="cuda", dtype="bfloat16",
                                 attention_backend=backend, max_total_tokens=8192, max_running_requests=8, **kw))

    d, c = eng(dense), eng(str(tmp_path / "loop"), max_loops=3)
    prompts = random_prompts(4, 20, 60, seed=6)
    for ids in prompts[:2]:
        ref = full_logits(d, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c, ids, depth), ref), depth
    sp = dict(max_new_tokens=12, temperature=0.0)
    want = [o["output_ids"] for o in d.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert got == want, depth


@pytest.mark.parametrize("backend", ["flashinfer", "trtllm"])
def test_per_pass_parameters_in_bf16_kernels(tmp_path, backend):
    """Per-pass LoRA + norms in the engine's bf16 kernels: as converted (B = 0, norm copies) the checkpoint is
    the dense model bit for bit at depths 1-3 (prefill and greedy decode through CUDA graphs); trained-looking,
    its graph decode equals eager decode token for token at every depth, and its bf16 prefill stays close
    to the float32 engine's."""
    if backend == "trtllm" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("trtllm-gen needs sm100")
    from test_retrofit import _with_pass_params, _write, qwen3_checkpoint, qwen3_config

    from simpleloop import Engine, ServerArgs
    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config(**QWEN3_SHAPES, torch_dtype="bfloat16")
    sd = {k: v.to(torch.bfloat16) for k, v in qwen3_checkpoint(cfg).items()}
    dense = _write(tmp_path / "dense", cfg, sd)
    retrofit(dense, str(tmp_path / "lora"), (2, 4), loops=2, max_loops=3, pass_lora_rank=8, pass_norms=True)

    def eng(path, dtype="bfloat16", attn=backend, **kw):
        return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cuda", dtype=dtype,
                                 attention_backend=attn, max_total_tokens=8192, max_running_requests=8, **kw))

    d, c = eng(dense), eng(tmp_path / "lora", max_loops=3)
    prompts = random_prompts(4, 20, 60, seed=6)
    for ids in prompts[:2]:
        ref = full_logits(d, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c, ids, depth), ref), depth
    sp = dict(max_new_tokens=12, temperature=0.0)
    want = [o["output_ids"] for o in d.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert got == want, depth
    del d, c
    trained = tmp_path / "trained"
    _with_pass_params(dense, trained, seed=13, rank=8, gates=0.3)
    graphs, eager = eng(trained, max_loops=3), eng(trained, max_loops=3, disable_cuda_graph=True)
    for depth in (1, 2, 3):
        a = [o["output_ids"] for o in graphs.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        b = [o["output_ids"] for o in eager.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert a == b, depth
    fp32 = eng(trained, dtype="float32", attn="auto", max_loops=3)
    for ids in prompts[:2]:
        for depth in (2, 3):
            lo, hi = full_logits(graphs, ids, depth).float(), full_logits(fp32, ids, depth).float()
            assert (lo.argmax(-1) == hi.argmax(-1)).float().mean() > 0.9, depth
            assert float((lo - hi).abs().max()) < 0.1 * float(hi.abs().max()), depth


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fsdp2_loop_aware_sharding(tmp_path):
    """Two ranks, depth 3, two micro-batches per step: one all-gather and one reduce-scatter per FSDP
    unit and optimizer step (no re-gather per loop visit, no partial reduce per visit), and the
    parameters after two steps equal a one-rank run over the same micro-batches (float32)."""
    from test_train import _write_checkpoint, _write_data

    cfg = CONFIGS["ouro"](tie_word_embeddings=True)
    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", cfg)
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}

    def run(nproc, accum, out, *extra):
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port",
               str(29500 + nproc * 7 + accum + 3 * len(extra)), script, "--ckpt", ckpt, "--data", data, "--out",
               str(out), "--accum", str(accum), "--depth", "fixed:3", *extra]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        line = next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))
        return json.loads(line[7:])

    two = run(2, 2, tmp_path / "two.pt")
    units = two["units"]
    for step in two["steps"]:
        assert step["all_gather"] == units and step["reduce_scatter"] == units, (step, units)
    run(1, 4, tmp_path / "one.pt")  # the same 4 micro-batches per step on one rank
    _same_training(tmp_path / "two.pt", tmp_path / "one.pt")


def _same_training(a_path, b_path, later: float = 1e-3):
    """Every step's reduced gradients equal (fp32, up to summation order), and the parameters after them.
    Gradients are the sharp check: AdamW's first steps are ~lr x sign(g), so a gradient entry near 0 whose
    sign the summation order flips moves its parameter by 2 lr. Step 0 starts from the same parameters, so its
    gradients must agree to 1e-4; later steps are taken at parameters that such flips already moved (B200 runs
    measured 1.0e-4 - 1.6e-4 on the base tree, depending on the job), so they get ``later``."""
    ga, gb = torch.load(str(a_path) + ".grads"), torch.load(str(b_path) + ".grads")
    assert len(ga) == len(gb) and ga[0]
    for step, (x, y) in enumerate(zip(ga, gb)):
        assert set(x) == set(y), step
        for k in x:
            err = float((x[k] - y[k]).abs().max() / y[k].abs().max().clamp_min(1e-12))
            assert err < (1e-4 if step == 0 else later), (step, k, err)
    a, b = torch.load(a_path), torch.load(b_path)
    for k in a:
        assert float((a[k] - b[k]).abs().max()) < 2e-2 * max(float(b[k].abs().max()), 1e-6), k  # (<= 2 lr per step)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fsdp2_ranks_at_different_depths(tmp_path):
    """Elastic-depth training's rank override: one rank of two at depth 1, the other at depth 3, in
    turns, with the retrofit loss (the shallow rank has no pass-1 exit term). No hang (the shallow rank
    reduces zero gradients for the gates it never reached; the ranks agree on the metric keys before
    averaging them), one collective of each kind per unit and step, and the parameters equal a one-rank
    run whose micro-batches take the ranks' depths."""
    from test_retrofit import _write, qwen3_checkpoint, qwen3_config
    from test_train import _write_data

    from simpleloop.train.retrofit import retrofit

    cfg = qwen3_config()
    dense = _write(tmp_path / "dense", cfg, qwen3_checkpoint(cfg))
    ckpt = str(tmp_path / "loop")
    retrofit(dense, ckpt, (2, 4), loops=2, max_loops=3, gate_init=0.1)
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}

    def run(nproc, accum, out, port):
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port", str(port),
               script, "--ckpt", ckpt, "--data", data, "--out", str(out), "--accum", str(accum), "--depth", "fixed:3",
               "--override", "1:0.5", "--steps", "3", "--loss", "retrofit", "--teacher", dense]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        return json.loads(next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))[7:])

    two = run(2, 1, tmp_path / "two.pt", 29611)
    for step in two["steps"]:
        assert step["all_gather"] == two["units"] and step["reduce_scatter"] == two["units"], step
        assert sorted(step["depths"]) in ([1], [3])  # (rank 0's own depths)
    one = run(1, 2, tmp_path / "one.pt", 29612)
    assert [s["depths"] for s in one["steps"]] == [[1, 3], [3, 1], [1, 3]]
    _same_training(tmp_path / "two.pt", tmp_path / "one.pt")
    grads = torch.load(str(tmp_path / "two.pt") + ".grads")
    assert any("loop_gate" in k and float(v.abs().max()) > 0 for k, v in grads[0].items())


def test_compiled_training_ops_match_the_reference_ops():
    """train/fused.py: the compiled RMSNorm (with and without the residual add), rope (q and k in one call, also of
    other widths: GQA) and SiLU-and-mul give the reference ops' outputs and gradients (bf16, within a rounding)."""
    from simpleloop.layers.basic import RMSNorm, SiluAndMul
    from simpleloop.layers.rotary import RotaryEmbedding
    from simpleloop.train import fused

    g = torch.Generator(device="cuda").manual_seed(0)
    x0 = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16, generator=g)
    r0 = torch.randn(512, 2048, device="cuda", dtype=torch.bfloat16, generator=g)
    q0 = torch.randn(512, 16 * 128, device="cuda", dtype=torch.bfloat16, generator=g)
    pos = torch.arange(512, device="cuda")
    outs = []
    for install in (False, True):
        with torch.device("cuda"):
            norm, act, rope = RMSNorm(2048).bfloat16(), SiluAndMul(), RotaryEmbedding(128, base=1e6)
        holder = torch.nn.ModuleList([norm, act, rope])
        if install:
            assert fused.install(holder) == 3
        x, r, q, q2 = (t.clone().requires_grad_(True) for t in (x0, r0, q0, q0))
        a = norm(x)
        b, s = norm(x, r)
        c = act(torch.cat([x, r], -1))
        dq, dk = rope(pos, q, q * 0.5)
        dq8, dk8 = rope(pos, q2 * 0.25, q2[:, :8 * 128] * 2)  # (8 of 16 heads for k: GQA widths)
        loss = sum((t.float() * w).sum() for t, w in ((a, 1.0), (b, 0.3), (s, 0.2), (c, 0.7), (dq, 0.1), (dk, 0.4),
                                                       (dq8, 0.2), (dk8, 0.6)))
        loss.backward()
        outs.append([a, b, s, c, dq, dk, dq8, dk8, x.grad, r.grad, q.grad, q2.grad, norm.weight.grad])
    for i, (u, v) in enumerate(zip(*outs)):
        err = float((u.float() - v.float()).abs().max() / v.float().abs().max())
        assert err < 1e-2, (i, err)


def test_triton_training_kernels_equal_the_compiled_ops_bit_for_bit():
    """kernels/train_elementwise.py: the SiLU-and-mul's backward and the q / k rope (forward and backward) give the
    compiled ops' bits (bf16, -0.0 told apart from +0.0), at several widths: GQA, head sizes 16 to 256, row counts
    that fill no whole block, q / k as views of a qkv projection's output."""
    from simpleloop.kernels.train_elementwise import RopeQK, rope_fits
    from simpleloop.train import fused

    def bits(u, v):
        return u.shape == v.shape and torch.equal(u.view(torch.int16), v.view(torch.int16))

    g = torch.Generator(device="cuda").manual_seed(0)
    for t, i, scale in ((1000, 1408, 4.0), (37, 128, 8.0), (2048, 5632, 1.0)):
        x0 = (torch.randn(t, 2 * i, device="cuda", generator=g) * scale).bfloat16()
        gy = torch.randn(t, i, device="cuda", generator=g).bfloat16()
        outs = []
        for f in (fused._compiled().silu_mul, fused._SiluMul.apply):
            x = x0.clone().requires_grad_(True)
            y = f(x)
            y.backward(gy)
            outs.append((y, x.grad))
        assert bits(outs[0][0], outs[1][0]) and bits(outs[0][1], outs[1][1]), (t, i)
    for t, hq, hk, d, scale in ((999, 16, 4, 128, 3.0), (64, 8, 2, 64, 30.0), (300, 4, 2, 16, 1.0),
                                (128, 8, 8, 256, 1.0)):
        qkv0 = (torch.randn(t, (hq + 2 * hk) * d, device="cuda", generator=g) * scale).bfloat16()
        inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device="cuda", dtype=torch.float64) / d))
        freqs = torch.randint(0, 4096, (t,), device="cuda", generator=g).float()[:, None] * inv.float()[None, :]
        cos, sin = freqs.cos(), freqs.sin()
        gq = torch.randn(t, hq * d, device="cuda", generator=g).bfloat16()
        gk = torch.randn(t, hk * d, device="cuda", generator=g).bfloat16()
        outs = []
        for new in (False, True):
            qkv = qkv0.clone().requires_grad_(True)
            q, k, _ = qkv.split([hq * d, hk * d, hk * d], dim=1)
            assert rope_fits(q, k, cos, sin, d, d, True)
            oq, ok = RopeQK.apply(q, k, cos, sin, d) if new else fused._compiled().rope_qk(q, k, cos, sin, d, d, True)
            torch.autograd.backward([oq, ok], [gq, gk])
            outs.append((oq, ok, qkv.grad))
        assert all(bits(u, v) for u, v in zip(*outs)), (t, hq, hk, d)


def test_cuda_train_step_equals_the_manual_loop_and_refuses_a_non_finite_step(tmp_path):
    """On CUDA ``train_step`` makes the next micro-batch and all-gathers its first FSDP units while the GPU still runs a
    step, and fused AdamW skips a non-finite step on the GPU (the host reads the norm after queueing AdamW): its losses,
    gradient norms and parameters are those of ``forward_backward`` + ``optimizer_step`` bit for bit (LoRA: one FSDP
    unit; full parameters: one per layer), and a non-finite step still leaves parameters, AdamW's state and the step
    count as they were."""
    from test_train import _local, _write_checkpoint, _write_data

    from simpleloop.train.trainer import LoopTrainer, TrainConfig

    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", CONFIGS["ouro"]())
    data = _write_data(tmp_path / "t.bin", n=20000)

    def make(out, lora):
        return LoopTrainer(TrainConfig(model_path=ckpt, out_dir=str(tmp_path / out), data=data, eos_id=0,
                                       tokens_per_micro=256, max_seq_len=64, steps=8, lr=3e-3, warmup_steps=1,
                                       depth="fixed:2", seed=1, deterministic=True, resume=False, lora_rank=lora))

    for lora in (4, 0):
        a, b = make(f"a{lora}", lora), make(f"b{lora}", lora)
        try:
            assert a.fsdp and a.device.type == "cuda"
            got = [(m["loss"], m["grad_norm"]) for m in (a.train_step() for _ in range(4))]
            want = []
            for s in range(4):
                loss = b.forward_backward(b.make_batch(b.data.micro_batch(s)), 2)["loss"]
                gnorm, _ = b.optimizer_step()
                want.append((float(loss), gnorm))
            assert got == want, (lora, got, want)

            def masters(tr):  # (the sharded fp32 parameters AdamW steps: after train_step the units' registered
                return [p for g in tr.optimizer.param_groups for p in g["params"]]  # ones are the next step's copies)

            assert all(torch.equal(_local(p), _local(q)) for p, q in zip(masters(a), masters(b))), lora
            params = [_local(p).clone() for p in masters(a)]
            state = [{k: _local(v).clone() for k, v in st.items()} for st in a.optimizer.state.values()]
            a.forward_backward(a.make_batch(a.data.micro_batch(4)), 2, float("inf"))
            with pytest.raises(FloatingPointError, match="step 5"):
                a.optimizer_step()
            assert a.step == 4 and all(p.grad is None for p in a.model.parameters())
            assert all(torch.equal(_local(p), old) for p, old in zip(masters(a), params)), lora
            for st, old in zip(a.optimizer.state.values(), state):
                assert all(torch.equal(_local(v), old[k]) for k, v in st.items()), lora
            m = a.train_step()
            assert a.step == 5 and math.isfinite(m["loss"]) and math.isfinite(m["grad_norm"])
        finally:
            a.close()
            b.close()


def _masters_and_state(tr):
    """AdamW's parameters (under FSDP the sharded fp32 masters, gathered) and their state, in the optimizer's order:
    after ``train_step`` on CUDA the units' registered parameters are the next step's gathered copies."""
    from test_train import _local

    params = [p for g in tr.optimizer.param_groups for p in g["params"]]
    state = [{k: _local(v) for k, v in sorted(tr.optimizer.state[p].items())} for p in params if p in tr.optimizer.state]
    return [_local(p) for p in params], state


def _assert_export_is_the_full_state(tr, out):
    """``export_hf`` (and the LoRA adapter) equal the trainer's full fp32 state: the merged weights ``W + scale B A``
    under the checkpoint's names, in the export's dtype."""
    from safetensors.torch import load_file

    from simpleloop.train.lora import merge_state, peft_tensors
    from simpleloop.train.model_io import export_hf_state_dict

    adapter = str(out) + "-adapter" if tr.lora is not None else None
    tr.export_hf(str(out), adapter_dir=adapter)
    full = tr.full_state_dict()
    want = export_hf_state_dict(tr.model, merge_state(tr.model, full) if tr.lora is not None else full)
    got = load_file(os.path.join(str(out), "model.safetensors"))
    if "lm_head.weight" in got and "lm_head.weight" not in want:  # (tied: the export writes a copy)
        want["lm_head.weight"] = want["model.embed_tokens.weight"]
    assert set(got) == set(want), sorted(set(got) ^ set(want))[:4]
    for k, v in got.items():
        assert torch.equal(v, want[k].to(v.dtype)), k
    if adapter is not None:
        got = load_file(os.path.join(adapter, "adapter_model.safetensors"))
        want = peft_tensors(tr.model, full)
        assert set(got) == set(want) and all(torch.equal(v, want[k].float()) for k, v in got.items())


def test_cuda_checkpoint_resume_and_export_while_the_next_step_is_gathered(tmp_path):
    """On CUDA ``train_step`` returns with fused AdamW queued and the next step's units gathered: a checkpoint saved
    then and resumed trains on to the straight run's masters and AdamW state bit for bit (LoRA: one FSDP unit; full
    parameters: one per layer), and the HF export (with LoRA the merged weights and the adapter) equals the full fp32
    state, also when taken right after a step."""
    from test_train import _write_checkpoint, _write_data

    from simpleloop.train.trainer import LoopTrainer, TrainConfig

    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", CONFIGS["ouro"]())
    data = _write_data(tmp_path / "t.bin", n=20000)

    def make(out, lora, resume=False):
        return LoopTrainer(TrainConfig(model_path=ckpt, out_dir=str(tmp_path / out), data=data, eos_id=0,
                                       tokens_per_micro=256, max_seq_len=64, steps=8, lr=3e-3, warmup_steps=1,
                                       depth="fixed:2", seed=1, deterministic=True, resume=resume, lora_rank=lora))

    for lora in (4, 0):
        straight = make(f"a{lora}", lora)
        trainers = [straight]
        try:
            assert straight.optimizer.defaults["fused"]
            losses = [straight.train_step()["loss"] for _ in range(4)]
            first = make(f"b{lora}", lora)
            trainers.append(first)
            losses_b = [first.train_step()["loss"] for _ in range(2)]
            first.save_checkpoint()
            _assert_export_is_the_full_state(first, tmp_path / f"b{lora}" / "hf-2")
            resumed = make(f"b{lora}", lora, resume=True)
            trainers.append(resumed)
            assert resumed.step == 2
            losses_b += [resumed.train_step()["loss"] for _ in range(2)]
            assert losses_b == losses, (lora, losses_b, losses)
            (pa, sa), (pb, sb) = _masters_and_state(straight), _masters_and_state(resumed)
            assert len(pa) == len(pb) and all(torch.equal(x, y) for x, y in zip(pa, pb)), lora
            assert len(sa) == len(sb) and sa and all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
                                                     for x, y in zip(sa, sb)), lora
            assert {float(st["step"]) for st in sb} == {4.0}
            _assert_export_is_the_full_state(resumed, tmp_path / f"b{lora}" / "hf-4")
            m = resumed.train_step()  # (training goes on after an export)
            assert resumed.step == 5 and math.isfinite(m["loss"])
        finally:
            for tr in reversed(trainers):
                tr.close()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fsdp2_resume_and_export_on_two_ranks(tmp_path):
    """Two ranks, one FSDP unit per layer: a checkpoint saved while the next step's first units are gathered, resumed by
    a new trainer, trains on to the straight run's losses, reduced gradients and parameters bit for bit, and the HF
    export taken right after the last step equals the full fp32 state."""
    from test_train import _write_checkpoint, _write_data

    ckpt = _write_checkpoint(tmp_path / "ckpt", "ouro", CONFIGS["ouro"](tie_word_embeddings=True))
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}

    def run(out, port, *extra):
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2", "--master_port", str(port), script,
               "--ckpt", ckpt, "--data", data, "--out", str(out), "--depth", "fixed:3", "--steps", "4", *extra]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        return json.loads(next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))[7:])

    straight = run(tmp_path / "straight.pt", 29641)
    resumed = run(tmp_path / "resumed.pt", 29642, "--resume-at", "2", "--export")
    assert [s["loss"] for s in resumed["steps"]] == [s["loss"] for s in straight["steps"]]
    a, b = torch.load(tmp_path / "straight.pt"), torch.load(tmp_path / "resumed.pt")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    ga, gb = torch.load(str(tmp_path / "straight.pt") + ".grads"), torch.load(str(tmp_path / "resumed.pt") + ".grads")
    assert len(ga) == len(gb) == 4
    assert all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(ga, gb))
    assert resumed["export_ok"] is True, resumed["export_ok"]  # (else the names that differ)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fsdp2_iquest_at_different_depths(tmp_path):
    """IQuest under FSDP2: its global visit reads the K/V of loop 0 through the batch (FSDP's input cast
    copies the batch per unit), and its gate projections live in the root unit and are used only from loop 1
    on, so a rank held at depth 1 has no gradient for them: the root reduces zeros too. Two ranks at depths
    1 and 2 in turns: no hang, gradients equal a one-rank run."""
    from test_train import _write_checkpoint, _write_data

    cfg = CONFIGS["iquest"](**KERNEL_SHAPES["iquest"])
    ckpt = _write_checkpoint(tmp_path / "ckpt", "iquest", cfg)
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}

    def run(nproc, accum, out, port):
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port", str(port),
               script, "--ckpt", ckpt, "--data", data, "--out", str(out), "--accum", str(accum), "--depth", "fixed:2",
               "--override", "1:0.5", "--steps", "3", "--allow-untrained", "--attention", "auto"]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        return json.loads(next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))[7:])

    two = run(2, 1, tmp_path / "two.pt", 29631)
    for step in two["steps"]:
        assert step["all_gather"] == two["units"] and step["reduce_scatter"] == two["units"], step
    run(1, 2, tmp_path / "one.pt", 29632)
    _same_training(tmp_path / "two.pt", tmp_path / "one.pt")


def test_no_grad_forward_keeps_every_loop_state():
    """Without autograd the fused kernels write some inputs in place (Ouro's sandwich norms add into the
    residual, which is the previous loop's state): run_train copies the earlier states, or an exit read
    from them is wrong. bf16 on CUDA, where those kernels run; the unprotected run shows the hazard."""
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch
    from simpleloop.train.model_io import build_model

    cfg = CONFIGS["ouro"](**KERNEL_SHAPES["ouro"])
    model, _, _ = build_model(config=cfg, load=False, device="cuda", dtype=torch.bfloat16)
    model.load_weights(checkpoint_for("ouro", cfg).items())
    prompts = random_prompts(2, 6, 9, seed=3)

    def states(depth, keep):
        b = TrainBatch.from_sequences(prompts, model.cache_layout, TrainAttention("sdpa"), device="cuda")
        return LoopRunner().run_train(model, b, depth, keep_states=keep)

    with torch.no_grad():
        ref = {r: states(r, True)[-1]["h"].clone() for r in (1, 2)}
        kept = states(3, True)
        lost = states(3, False)
    for r in (1, 2):
        assert torch.equal(kept[r - 1]["h"], ref[r])
    assert any(not torch.equal(lost[r - 1]["h"], ref[r]) for r in (1, 2))  # (the hazard is real)


# ------------------------------------------------- the retrofit's other source architectures (test_retrofit_arch.py)
FAMILY_SHAPES = dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=4, intermediate_size=512)
FAMILY_EXTRA = {"mistral": dict(sliding_window=16), "qwen3_swa": dict(sliding_window=16),
                "qwen3_moe": dict(moe_intermediate_size=128)}


def _family_checkpoint(tmp_path, family, dtype=torch.bfloat16, **over):
    from test_retrofit_arch import _write, family_config, hf_model, hf_to_checkpoint

    cfg = family_config(family, **{**FAMILY_SHAPES, **FAMILY_EXTRA.get(family, {}), **over}, torch_dtype=str(dtype)[6:])
    sd = {k: v.to(dtype) for k, v in hf_to_checkpoint(hf_model(family, cfg).state_dict()).items()}
    if cfg.get("tie_word_embeddings"):
        sd.pop("lm_head.weight", None)
    return cfg, _write(tmp_path / f"dense-{family}", cfg, sd)


@pytest.mark.parametrize("backend", ["flashinfer", "trtllm"])
@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral", "qwen3_swa", "qwen3_moe"])
def test_converted_families_equal_dense_in_bf16_kernels(tmp_path, family, backend):
    """Each family in the engine's bf16 kernels (FlashInfer / trtllm-gen attention with sliding windows, fused norms
    and rope, grouped expert GEMMs, CUDA graphs): the converted checkpoint with per-pass LoRA and norms, as written,
    gives the dense model's prefill logits and greedy tokens bit for bit at depths 1-3 (prompts longer than the
    windows); trained-looking, its graph decode equals eager decode at every depth."""
    if backend == "trtllm" and torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("trtllm-gen needs sm100")
    from test_retrofit_arch import _perturb

    from simpleloop import Engine, ServerArgs
    from simpleloop.train.retrofit import retrofit

    _, dense = _family_checkpoint(tmp_path, family)
    retrofit(dense, str(tmp_path / "loop"), (2, 4), loops=2, max_loops=3, pass_lora_rank=8, pass_norms=True)

    def eng(path, **kw):
        return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cuda", dtype="bfloat16",
                                 attention_backend=backend, max_total_tokens=8192, max_running_requests=8, **kw))

    d, c = eng(dense), eng(tmp_path / "loop", max_loops=3)
    prompts = random_prompts(4, 20, 60, seed=6)
    for ids in prompts[:2]:
        ref = full_logits(d, ids)
        for depth in (1, 2, 3):
            assert torch.equal(full_logits(c, ids, depth), ref), (family, depth)
    sp = dict(max_new_tokens=24, temperature=0.0)
    want = [o["output_ids"] for o in d.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert got == want, (family, depth)
    del d, c
    trained = tmp_path / "trained"
    retrofit(dense, str(trained), (2, 4), loops=2, max_loops=3, pass_lora_rank=8, pass_norms=True)
    _perturb(str(trained), seed=13, gates=0.3)
    graphs, eager = eng(trained, max_loops=3), eng(trained, max_loops=3, disable_cuda_graph=True)
    assert graphs.runner.graph_runner is not None
    for depth in (1, 2, 3):
        a = [o["output_ids"] for o in graphs.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        b = [o["output_ids"] for o in eager.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert a == b, (family, depth)


def test_head_size_80_takes_fa4_and_keeps_the_identity(tmp_path):
    """h2o-danube-1.8B's head size, 80, has no trtllm-gen or FlashInfer kernel: ``auto`` serves it on FlashAttention 4
    (sliding window and CUDA graphs included), and its retrofit equals it bit for bit at depths 1-3."""
    from simpleloop import Engine, ServerArgs
    from simpleloop.train.retrofit import retrofit

    _, dense = _family_checkpoint(tmp_path, "mistral", hidden_size=320, head_dim=80, num_attention_heads=4,
                                  num_key_value_heads=2)
    retrofit(dense, str(tmp_path / "loop"), (2, 4), loops=2, max_loops=3, pass_lora_rank=8, pass_norms=True)

    def eng(path, **kw):
        return Engine(ServerArgs(model_path=str(path), skip_tokenizer_init=True, device="cuda", dtype="bfloat16",
                                 max_total_tokens=8192, max_running_requests=8, **kw))

    d, c = eng(dense), eng(tmp_path / "loop", max_loops=3)
    # (FA4 serves such head sizes on sm100 only, where they were validated: attention/base.py ``_fa4_runs``)
    fa4 = _fa4_ok() and torch.cuda.get_device_capability()[0] == 10
    assert d.runner.attn_backend_name == ("fa4" if fa4 else "torch_native"), d.runner.attn_backend_name
    assert d.runner.graph_runner is not None or d.runner.attn_backend_name == "torch_native"
    prompts = random_prompts(4, 20, 60, seed=8)
    ref = full_logits(d, prompts[0])
    sp = dict(max_new_tokens=24, temperature=0.0)
    want = [o["output_ids"] for o in d.generate(input_ids=prompts, sampling_params=sp)]
    for depth in (1, 2, 3):
        assert torch.equal(full_logits(c, prompts[0], depth), ref), depth
        got = [o["output_ids"] for o in c.generate(input_ids=prompts, sampling_params={**sp, "num_loops": depth})]
        assert got == want, depth


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral", "qwen3_moe"])
def test_family_bf16_training_forward_within_the_engines_envelope(tmp_path, family):
    """The converted (trained-looking) model's bf16 training forward at depth 3 is no further from the fp32 engine
    than the engine's own bf16 prefill is (test_bf16_training_forward_within_the_engines_envelope's rule)."""
    from test_retrofit_arch import _perturb

    from simpleloop import Engine, ServerArgs
    from simpleloop.loop.runner import LoopRunner
    from simpleloop.train.batch import TrainAttention, TrainBatch, needs_kv_reads, resolve_kernel
    from simpleloop.train.model_io import build_model
    from simpleloop.train.retrofit import retrofit

    _, dense = _family_checkpoint(tmp_path, family, torch.float32)
    out = tmp_path / "loop"
    retrofit(dense, str(out), (2, 4), loops=2, max_loops=3, pass_lora_rank=8, pass_norms=True)
    _perturb(str(out), seed=21, gates=0.3)

    def eng(dtype, **kw):
        return Engine(ServerArgs(model_path=str(out), skip_tokenizer_init=True, device="cuda", dtype=dtype, max_loops=3,
                                 max_total_tokens=8192, max_running_requests=8, **kw))

    prompt = random_prompts(1, 48, 48, seed=5)[0]
    fp32 = full_logits(eng("float32", attention_backend="torch_native"), prompt, 3)
    bf16 = full_logits(eng("bfloat16"), prompt, 3)
    model, _, _ = build_model(str(out), device="cuda", dtype=torch.bfloat16)
    kernel = resolve_kernel("auto", torch.device("cuda"), torch.bfloat16, 64)
    b = TrainBatch.from_sequences([prompt], model.cache_layout, TrainAttention(kernel), device="cuda")
    b.keep_kv = needs_kv_reads(model.cache_layout)
    with torch.enable_grad():
        states = LoopRunner().run_train(model, b, 3)
        ours = model.compute_logits(model.coda(states[-1], b)).float().detach().cpu()
    kl_e, mean_e = _logp_err(fp32, bf16)
    kl_t, mean_t = _logp_err(fp32, ours)
    assert kl_t <= 1.5 * kl_e + 1e-4 and mean_t <= 1.5 * mean_e + 1e-3, (family, kl_t, kl_e, mean_t, mean_e)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_fsdp2_qwen3_moe_with_router_balance_and_a_frozen_router(tmp_path):
    """The converted Qwen3-MoE on two ranks, depth 3, with the router load-balancing loss and the routers frozen:
    one all-gather and one reduce-scatter per FSDP unit and step, the frozen routers unchanged, and every step's
    gradients and the parameters equal a one-rank run over the same micro-batches (float32)."""
    from test_retrofit_arch import _write, family_config, hf_model, hf_to_checkpoint
    from test_train import _write_data

    from simpleloop.train.retrofit import retrofit

    cfg = family_config("qwen3_moe")
    dense = _write(tmp_path / "dense", cfg, hf_to_checkpoint(hf_model("qwen3_moe", cfg).state_dict()))
    ckpt = str(tmp_path / "loop")
    retrofit(dense, ckpt, (2, 4), loops=2, max_loops=3, gate_init=0.1)
    data = _write_data(tmp_path / "train.bin", n=20000)
    script = os.path.join(REPO, "scripts", "check_train_fsdp.py")
    env = {**os.environ, "PYTHONPATH": REPO}

    def run(nproc, accum, out, port):
        cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc}", "--master_port", str(port),
               script, "--ckpt", ckpt, "--data", data, "--out", str(out), "--accum", str(accum), "--depth", "fixed:3",
               "--router-aux-loss-coef", "0.05", "--freeze", r"mlp\.gate\."]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
        assert res.returncode == 0, _rank_errors(res.stderr)
        return json.loads(next(x for x in res.stdout.splitlines() if x.startswith("RESULT "))[7:])

    two = run(2, 2, tmp_path / "two.pt", 29631)
    for step in two["steps"]:
        assert step["all_gather"] == two["units"] and step["reduce_scatter"] == two["units"], step
    run(1, 4, tmp_path / "one.pt", 29632)
    _same_training(tmp_path / "two.pt", tmp_path / "one.pt")  # (B200: 1.5e-4 after step 0 on some nodes, as the dense runs)
    from safetensors.torch import load_file

    start = load_file(os.path.join(ckpt, "model.safetensors"))
    final = torch.load(tmp_path / "two.pt")
    for n, t in final.items():
        if ".mlp.gate." in n:
            assert torch.equal(t, start[n].float()), n
    grads = torch.load(str(tmp_path / "two.pt") + ".grads")
    assert any(".mlp.experts." in k and float(v.abs().max()) > 0 for k, v in grads[0].items())
    assert not any(".mlp.gate." in k for k in grads[0])
