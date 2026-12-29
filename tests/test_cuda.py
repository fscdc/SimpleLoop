"""CUDA kernel path: fused ops, the FlashInfer backend and decode CUDA graphs (bf16).

Skipped without CUDA + FlashInfer. Oracles:
* each fused op against its PyTorch reference (``set_fused_kernels(False)``)
* the FlashInfer backend against the reference backend on identical pools and inputs
  (bf16 kernel-level tolerance)
* end to end, the bf16 error envelope: the strong random test weights make the tiny
  models ill-conditioned in bf16, so FlashInfer + fused ops + CUDA graphs must stay
  within the error the reference backend shows in bf16 (vs fp32, or vs the uncached
  full-prefill oracle for the serving path)
* CUDA-graph decode against eager decode (same kernels, tight tolerance)
"""

import pytest
import torch

from conftest import CONFIGS, full_logits, random_prompts, strong_engine
from simpleloop.kernels import has_flashinfer, has_triton, set_fused_kernels

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_flashinfer() and has_triton()), reason="needs CUDA, FlashInfer and Triton"
)

BF16 = dict(device="cuda", dtype="bfloat16")
# FlashInfer kernels need head_dim in {64, 128, 256}; 8 q heads / 2 kv heads also
# exercises the tensor-core decode path (group 4); Ouro keeps MHA-like group 2.
KERNEL_SHAPES = {
    "ouro": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
    "nanbeige": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "iquest": dict(hidden_size=256, head_dim=64, num_attention_heads=8, num_key_value_heads=2),
    "dory": dict(hidden_size=256, head_dim=64, num_attention_heads=4, num_key_value_heads=2),
}
ARCHS = sorted(KERNEL_SHAPES)


def _cfg(arch):
    return CONFIGS[arch](**KERNEL_SHAPES[arch])


def _flash_available(name: str) -> bool:
    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
    try:
        if name == "fa3":
            import flash_attn_interface  # noqa: F401

            return major == 9
        import flash_attn.cute  # noqa: F401

        return major in (9, 10)
    except Exception:
        return False


# FlashAttention 3 (sm90) / 4 (sm90, sm100) backends, when installed
FLASH = [pytest.param(n, marks=pytest.mark.skipif(not _flash_available(n), reason=f"{n} unavailable")) for n in ("fa3", "fa4")]


def _trtllm_available() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache  # noqa: F401
    except Exception:
        return False
    return True


# FlashInfer trtllm-gen backend (sm100, paged KV)
TRTLLM = pytest.param("trtllm", marks=pytest.mark.skipif(not _trtllm_available(), reason="trtllm-gen needs sm100"))


@pytest.fixture(autouse=True)
def _restore_fused():
    yield
    set_fused_kernels(True)


def _rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))


# ------------------------------------------------------------------ fused ops
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ngpt_triton_ops_match_reference(dtype):
    from simpleloop.kernels import triton_ops
    from simpleloop.models import dory

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(37, 3 * 256, device="cuda", generator=g).to(dtype)
    a, b = x[:, :256], x[:, 256:512]  # strided rows
    alpha = torch.randn(256, device="cuda", generator=g).to(dtype)
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    with torch.no_grad():
        set_fused_kernels(False)
        ref = [dory.justnorm(a), dory.slerp_alpha(a, b, alpha, 3.0)]
        set_fused_kernels(True)
        got = [dory.justnorm(a), dory.slerp_alpha(a, b, alpha, 3.0)]
        # per-head q scaling as in DoryAttention
        s = torch.randn(256, device="cuda", generator=g).to(dtype)
        ref.append((((s.float() * 2.0) ** 2) * dory.justnorm(a.reshape(37, 4, 64).contiguous()).float().view(37, -1)).to(dtype))
        got.append(triton_ops.l2norm(a, dory.EPS, 4, s, 2.0))
        o, gate = x[:, :256].contiguous(), x[:, 512:].contiguous()
        sg = (s.float() * 1.5).square()
        ref.append(dory.justnorm((o.float() * torch.sigmoid(gate.float() * sg)).to(dtype)))
        got.append(triton_ops.gated_l2norm(o, gate, s, 1.5, dory.EPS))
        gu = x[:, :512].contiguous()
        f = 2.0
        gg, uu = gu.float().chunk(2, -1)
        ref.append(dory.justnorm((torch.nn.functional.silu(gg * s.float() * f) * (uu * alpha.float() * f)).to(dtype)))
        got.append(triton_ops.ngpt_mlp_act(gu, s, alpha, f, dory.EPS))
    for i, (r, o_) in enumerate(zip(ref, got)):
        assert _rel(o_, r) < tol, f"op {i}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("n", [256, 1000, 2560, 3000, 4096, 5120])
def test_slerp_renorm_is_slerp_then_justnorm_bit_for_bit(dtype, n):
    """Dory's layers fold the next layer's input norm into the residual kernel (``renorm``): its
    output must be the separate kernels' bits (slerp, then justnorm of the rounded result)."""
    from simpleloop.kernels import triton_ops
    from simpleloop.models import dory

    for m, seed in ((1, 0), (7, 1), (64, 2), (257, 3)):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn(m, 3 * n, device="cuda", generator=g).to(dtype)
        a, b = x[:, :n], x[:, n : 2 * n]  # strided rows
        alpha = torch.randn(n, device="cuda", generator=g).to(dtype)
        with torch.no_grad():
            sep = triton_ops.l2norm(triton_ops.slerp_alpha(a, b, alpha, 3.0, dory.EPS), dory.EPS)
            fused = triton_ops.slerp_alpha(a, b, alpha, 3.0, dory.EPS, renorm=True)
        assert torch.equal(fused, sep), (m, n, dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_scale_columns_gives_pytorchs_bits(dtype, monkeypatch):
    """Dory's logits in one kernel (``triton_ops.scale_columns``): ``x.float() * scale`` bit for bit, strided rows,
    a ragged last column block, subnormal and infinite products, and inside a CUDA graph. Triton compiles one binary
    per alignment class of the pointers and integer arguments: the cases cover unaligned views, 16-byte aligned views
    and contiguous [M, 131072] logits (Dory's own call, the vectorized binary)."""
    from simpleloop.kernels import triton_ops
    from simpleloop.models import dory

    cases = ((1, 5, 9, 5, 0), (7, 4099, 9, 5, 1), (256, 131072 + 3, 9, 5, 2), (3, 2 * triton_ops.SCALE_COLUMNS_BLOCK, 9, 5, 3),
             (256, 131072, 0, 0, 4), (1, 131072, 0, 0, 5), (5, 4096, 16, 8, 6))  # (m, n, extra columns, offset, seed)
    for m, n, extra, off, seed in cases:
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = (torch.randn(m, n + extra, device="cuda", generator=g) * 30).to(dtype)[:, off : off + n]
        s = torch.randn(n, device="cuda", generator=g) * 40
        s[:3] = torch.tensor([1e-38, 3e38, -0.0])
        with torch.no_grad():
            got = triton_ops.scale_columns(x, s)
        assert torch.equal(got.view(torch.int32), (x.float() * s).view(torch.int32)), (m, n)
    # the model's own path: logit_scale / initializer_range, as compute_logits computes it unfused
    head = torch.nn.Module()
    head.weight = (torch.randn(1024, 64, device="cuda", generator=g) * 0.1).bfloat16()
    head.logit_scale = torch.randn(1024, device="cuda", generator=g).bfloat16()
    calls = []
    fused = triton_ops.scale_columns
    monkeypatch.setattr(triton_ops, "scale_columns", lambda *a: calls.append(1) or fused(*a))
    model = type("M", (), {"lm_head": head, "config": type("C", (), {"initializer_range": 0.02})()})()
    h = torch.randn(256, 64, device="cuda", generator=g).bfloat16()
    with torch.no_grad():
        ref = dory.linear(h, head.weight).float() * (head.logit_scale.float() / 0.02)
        got = dory.DoryForCausalLM.compute_logits(model, h)
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s_), torch.cuda.graph(graph, stream=s_):
            out = dory.DoryForCausalLM.compute_logits(model, h)
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(got, ref) and torch.equal(out, ref)
    if torch.cuda.get_device_capability()[0] in dory.SCALE_COLUMNS_ARCHS and dory._scale_columns_arch(h.device.index):
        assert calls, "compute_logits did not take the fused kernel"


def test_fill_kv_indices():
    from simpleloop.kernels.triton_ops import fill_kv_indices

    table = torch.arange(5 * 1000, device="cuda").view(5, 1000)
    req, start, n = [3, 0, 4], [10, 0, 990], [700, 1, 10]
    indptr = [0, 700, 701]
    out = torch.empty(711, dtype=torch.int32, device="cuda")
    t = lambda v: torch.tensor(v, dtype=torch.int32, device="cuda")  # noqa: E731
    fill_kv_indices(table, t(req), t(start), t(n), t(indptr), out)
    want = torch.cat([table[r, s : s + k] for r, s, k in zip(req, start, n)]).int()
    assert torch.equal(out, want)


@pytest.mark.parametrize("bound", [None, 1000, 3000, 70_000, 1 << 20])
def test_fill_kv_indices_long_tables_split_across_programs(bound):
    """Long tables are copied by several programs per request (``kv_indices_split``); the bound only sets how many,
    so any bound (none, below the real lengths, far above them) gives the same table."""
    from simpleloop.kernels.triton_ops import fill_kv_indices, kv_indices_split

    dev = torch.device("cuda")
    table = torch.randint(0, 1 << 30, (3, 70_000), device=dev)
    req, start, n = [2, 0, 1], [5, 0, 1000], [69_000, 1, 33_333]
    indptr = [0, 69_000, 69_001]
    out = torch.full((69_001 + 33_333 + 7,), -1, dtype=torch.int32, device=dev)
    t = lambda v: torch.tensor(v, dtype=torch.int32, device=dev)  # noqa: E731
    fill_kv_indices(table, t(req), t(start), t(n), t(indptr), out, max_len=bound)
    want = torch.cat([table[r, s : s + k] for r, s, k in zip(req, start, n)]).int()
    assert torch.equal(out[: want.numel()], want) and (out[want.numel():] == -1).all()
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    assert kv_indices_split(3, bound, dev) == (1 if bound is None or bound <= 2048 else min(-(-bound // 1024), 8 * sms // 3))
    assert kv_indices_split(1, 1024, dev) == 1 and kv_indices_split(512, 1 << 20, dev) >= 1


def test_rel_bias_tables_staged_in_one_block():
    """``RelBiasAttnBackend._build`` stages every window's small arrays in one block and one copy: a static build
    gives the eager build's tables, and its views depend on the batch size only (a CUDA graph's replays rewrite what
    its capture read)."""
    from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

    dev = torch.device("cuda")
    b = object.__new__(RelBiasAttnBackend)
    b.device, b.windows = dev, [None, 4]
    b.tables = {w: torch.randint(0, 1 << 20, (6, 64), device=dev) for w in b.windows}
    b.init_cuda_graph_state(8, 64)
    batches = [([3, 1, 5], [40, 7, 64], [1, 1, 1]), ([2, 0, 4], [9, 33, 12], [1, 1, 1]), ([1, 2], [20, 5], [6, 5])]
    first = None
    for req, seq, ext in batches:
        eager = b._build(req, seq, ext)
        static = b._build(req, seq, ext, out=b.cg)
        for w in b.windows:
            assert static[w]["max_q_len"] == eager[w]["max_q_len"]
            for k, v in eager[w].items():
                if k != "max_q_len":
                    assert torch.equal(static[w][k][: v.numel()], v), (req, w, k)
        if len(req) == 3:  # (the same batch size: the same views)
            ptrs = {(w, k): v.data_ptr() for w in b.windows for k, v in static[w].items() if k != "max_q_len"}
            assert first is None or ptrs == first
            first = ptrs
    starts = [max(0, s - e - 4 + 1) for s, e in zip(batches[0][1], batches[0][2])]  # (the window's first keys)
    want = torch.cat([b.tables[4][r, st:s] for r, st, s in zip(batches[0][0], starts, batches[0][1])]).int()
    assert torch.equal(b._build(*batches[0])[4]["kv_indices"], want)


@pytest.mark.parametrize("passes", [False, True])
def test_rel_bias_device_tables_match_the_host_build(passes):
    """``device_decode_tables`` (the stage graphs' tables, built by kernels inside the graph from its static inputs)
    writes what the host build (``_build`` into the static tables, before each replay) writes for the same one-token
    rows: every staged entry, the zeros of the padding included, and the KV indices; recorded in a CUDA graph, each
    replay builds the tables of the inputs it finds, long tables (several programs per request) too."""
    import types

    from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

    dev = torch.device("cuda")
    b = object.__new__(RelBiasAttnBackend)
    b.device, b.windows = dev, [None, 4]
    b.tables = {w: torch.randint(0, 1 << 20, (6, 5000), device=dev) for w in b.windows}
    pool = types.SimpleNamespace(pass_rows=[1001, 77])
    pool.pass_offset = lambda p, family: p * pool.pass_rows[family]
    b.runner = types.SimpleNamespace(kv_pool=pool, family_of_window=lambda w: 0 if w is None else 1)
    b.init_cuda_graph_state(8, 5000)
    g = torch.Generator().manual_seed(int(passes))
    inputs = torch.zeros(3, 8, dtype=torch.int64, device=dev)

    def batch(bs):
        rows = torch.randint(0, 6, (bs,), generator=g).tolist()
        pos = [int(x) for x in torch.randint(0, 5000, (bs,), generator=g)]
        pos[0] = 4999 if bs > 2 else pos[0]  # (a long table: several programs)
        pos[-1] = 0  # (a padding row's)
        ps = torch.randint(0, 3, (bs,), generator=g).tolist()
        return rows, pos, ps

    def host(bs, rows, pos, ps):
        k = b.TABLE_ROWS + passes
        b._build(rows, [p + 1 for p in pos], [1] * bs, out=b.cg, passes=ps if passes else None)
        staged = b.cg["staged"][: b._staged(bs, k)].clone()
        return staged, {w: b.cg["indices"][w].clone() for w in b.windows}

    for bs in (1, 3, 8):
        rows, pos, ps = batch(bs)
        want, want_idx = host(bs, rows, pos, ps)
        b.cg["staged"].fill_(-7)
        for w in b.windows:
            b.cg["indices"][w].fill_(-7)
        inputs[:, :bs] = torch.tensor([rows, pos, ps], device=dev)
        got = b.device_decode_tables(inputs[0, :bs], inputs[1, :bs], inputs[2, :bs] if passes else None)
        k = b.TABLE_ROWS + passes
        assert torch.equal(b.cg["staged"][: b._staged(bs, k)], want), bs
        for i, w in enumerate(b.windows):
            n = int(got[w]["kv_indptr"][-1])
            assert torch.equal(b.cg["indices"][w][:n], want_idx[w][:n]), (bs, w)
            assert got[w]["max_q_len"] == 1
    bs = 3
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        b.device_decode_tables(inputs[0, :bs], inputs[1, :bs], inputs[2, :bs] if passes else None)
    for _ in range(3):
        rows, pos, ps = batch(bs)
        want, want_idx = host(bs, rows, pos, ps)
        inputs[:, :bs] = torch.tensor([rows, pos, ps], device=dev)
        graph.replay()
        torch.cuda.synchronize()
        k = b.TABLE_ROWS + passes
        staged = b.cg["staged"][: b._staged(bs, k)]
        assert torch.equal(staged, want)
        width = -(-(bs + 1) // 4) * 4
        for i, w in enumerate(b.windows):
            n = int(staged.view(-1, width)[i * k + 5, bs])
            assert torch.equal(b.cg["indices"][w][:n], want_idx[w][:n]), w


@pytest.mark.parametrize("hkv,d,dv", [(2, 64, 64), (16, 128, 128), (4, 256, 256), (3, 64, 32)])
def test_fused_kv_store_matches_index_put(hkv, d, dv):
    from simpleloop.kernels.triton_ops import store_kv

    g = torch.Generator(device="cuda").manual_seed(hkv)
    kb = torch.randn(300, hkv, d, device="cuda", generator=g).bfloat16()
    vb = torch.randn(300, hkv, dv, device="cuda", generator=g).bfloat16()
    qkv = torch.randn(37, 8 * d + hkv * (d + dv), device="cuda", generator=g).bfloat16()
    k = qkv[:, 8 * d : 8 * d + hkv * d].view(37, hkv, d)  # strided rows, as after a qkv split
    v = qkv[:, 8 * d + hkv * d :].view(37, hkv, dv)
    loc = torch.randperm(299, device="cuda", generator=g)[:37] + 1
    want_k, want_v = kb.clone(), vb.clone()
    want_k[loc], want_v[loc] = k, v
    store_kv(kb, vb, loc, k, v)
    assert torch.equal(kb, want_k) and torch.equal(vb, want_v)


@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("h,hkv,d,rot", [(8, 2, 64, 64), (16, 16, 128, 128), (16, 4, 256, 256), (4, 2, 128, 64)])
@pytest.mark.parametrize("norm", [False, True])
def test_fused_rope_store_matches_separate_ops(neox, h, hkv, d, rot, norm):
    """rope + K/V write in one kernel (and Dory's q/k justnorm) vs FlashInfer rope, the
    nGPT l2norm kernels and the fused store, on row-strided q/k/v views."""
    from simpleloop.kernels import triton_ops
    from simpleloop.layers.rotary import RotaryEmbedding

    g = torch.Generator(device="cuda").manual_seed(d + rot)
    with torch.device("cuda"):
        rope = RotaryEmbedding(d, rotary_dim=rot, base=10000.0, is_neox_style=neox)
    t = 37
    qkv = torch.randn(t, (h + 2 * hkv) * d, device="cuda", generator=g).bfloat16()
    pos = torch.randint(0, 5000, (t,), device="cuda", generator=g)
    kb = torch.randn(300, hkv, d, device="cuda", generator=g).bfloat16()
    vb = torch.randn_like(kb)
    loc = torch.randperm(299, device="cuda", generator=g)[:t] + 1
    s = torch.randn(h * d, device="cuda", generator=g).bfloat16()

    def split(x):
        return x[:, : h * d], x[:, h * d : (h + hkv) * d], x[:, (h + hkv) * d :]

    with torch.no_grad():
        q1, k1, v1 = split(qkv.clone())
        q1, k1 = rope(pos, q1, k1, {})
        if norm:
            q1 = triton_ops.l2norm(q1, 1e-6, h, s, 2.0)
            k1 = triton_ops.l2norm(k1, 1e-6, hkv)
        kb1, vb1 = kb.clone(), vb.clone()
        triton_ops.store_kv(kb1, vb1, loc, k1, v1)
        q2, k2, v2 = split(qkv.clone())
        kb2, vb2 = kb.clone(), vb.clone()
        q2 = rope.rotate_and_store(pos, q2, k2, v2, kb2, vb2, loc, h, hkv, (s, 2.0, 1e-6) if norm else None, norm)
        # the same into a contiguous q (for backends whose kernels would copy a strided one): the same bits
        src = qkv.clone()
        q3, k3, v3 = split(src)
        kb3, vb3 = kb.clone(), vb.clone()
        q3 = rope.rotate_and_store(pos, q3, k3, v3, kb3, vb3, loc, h, hkv, (s, 2.0, 1e-6) if norm else None, norm,
                                   contiguous_q=True)
    assert q3.is_contiguous() and torch.equal(q3, q2) and torch.equal(kb3, kb2) and torch.equal(vb3, vb2)
    if not norm:
        assert torch.equal(src[:, : h * d], qkv[:, : h * d])  # the strided q was left alone
    assert torch.equal(vb2, vb1)
    for name, a, b in [("q", q2, q1), ("k cache", kb2, kb1)]:
        assert _rel(a, b) < 1e-2, name
        assert (a.float() - b.float()).abs().gt(0.02 * b.float().abs() + 1e-2).float().mean() < 1e-3, name


@pytest.mark.parametrize("h,hkv,d", [(48, 8, 128), (40, 8, 128), (16, 16, 128), (12, 2, 64), (8, 1, 256), (6, 3, 128)])
@pytest.mark.parametrize("contiguous_q", [True, False])
def test_wide_rope_store_gives_the_per_head_kernels_bits(h, hkv, d, contiguous_q, monkeypatch):
    """The wide rope + K/V store kernel of prefill-size forwards (heads grouped per program, the halves of a head row
    as two loads) gives the per-head kernel's q, K and V bit for bit, in place and into a contiguous q, at a token
    count that is not a multiple of its token tile. The dispatcher takes it from ``wide_from`` tokens on and not
    below: its launches are counted, so a dispatch that falls back to the per-head kernel fails here."""
    from simpleloop.kernels import triton_ops
    from simpleloop.layers.rotary import RotaryEmbedding

    launches = []
    wide = triton_ops._rope_qk_store_wide_kernel

    class _Counted:  # the launcher as the dispatcher indexes it: kernel[grid](...)
        def __getitem__(self, grid):
            launches.append(grid)
            return wide[grid]

    monkeypatch.setattr(triton_ops, "_rope_qk_store_wide_kernel", _Counted())
    g = torch.Generator(device="cuda").manual_seed(h * d + hkv)
    with torch.device("cuda"):
        rope = RotaryEmbedding(d, rotary_dim=d, base=1e6, is_neox_style=True)
    cs = rope._cos_sin_table(torch.device("cuda"))
    t, rows = 1037, 1300
    qkv = (torch.randn(t, (h + 2 * hkv) * d, device="cuda", generator=g) * 4).bfloat16()
    pos = torch.randint(0, cs.shape[0], (t,), device="cuda", generator=g)
    loc = torch.randperm(rows, device="cuda", generator=g)[:t]
    outs = []
    for wide_from, is_wide in ((0, False), (t + 1, False), (t, True)):
        src = qkv.clone()
        q, k, v = src[:, : h * d], src[:, h * d : (h + hkv) * d], src[:, (h + hkv) * d :]
        kb = torch.zeros(rows, hkv, d, device="cuda", dtype=torch.bfloat16)
        vb = torch.zeros_like(kb)
        launches.clear()
        out = triton_ops.rope_qk_store(pos, q, k, v, cs, d, True, kb, vb, loc, h, hkv, contiguous_q=contiguous_q,
                                       wide_from=wide_from)
        assert len(launches) == int(is_wide), (wide_from, launches)
        assert out.is_contiguous() == contiguous_q
        outs.append((out.clone(), kb, vb, src))
    for per_head in outs[:2]:
        for a, b in zip(per_head, outs[2]):
            assert torch.equal(a, b)


@pytest.mark.parametrize("h,hkv,d,window_left", [(8, 2, 128, -1), (8, 2, 128, 63), (4, 4, 64, -1), (8, 1, 256, -1)])
def test_flashinfer_prefill_writes_every_output_row(h, hkv, d, window_left):
    """The FlashInfer backend hands its prefill wrappers an uninitialised output buffer (a slice of one, for a mixed
    batch's two parts): the kernels must write every row of a plan that covers q, whatever the buffer held. Requests
    with and without a cached prefix, one-token rows, a long one (split KV), as the backend plans them (pages of one
    token, causal); NaN-filled buffer = the wrapper's own zero-filled one, and nothing outside the slice written."""
    import flashinfer

    from simpleloop.attention.flashinfer_backend import _WORKSPACE_BYTES

    g = torch.Generator(device="cuda").manual_seed(5)
    reqs = [(0, 300), (700, 37), (5, 1), (0, 1), (2000, 129), (0, 3000)]  # (cached prefix, extend)
    kv_lens = [p + n for p, n in reqs]
    pool = sum(kv_lens) + 64
    k_cache = torch.randn(pool, 1, hkv, d, device="cuda", generator=g).bfloat16()
    v_cache = torch.randn(pool, 1, hkv, d, device="cuda", generator=g).bfloat16()
    indices = torch.randperm(pool, device="cuda", generator=g)[: sum(kv_lens)].int()
    kv_indptr = torch.tensor([0, *torch.tensor(kv_lens).cumsum(0).tolist()], dtype=torch.int32)
    qo_indptr = torch.tensor([0, *torch.tensor([n for _, n in reqs]).cumsum(0).tolist()], dtype=torch.int32)
    t = int(qo_indptr[-1])
    q = torch.randn(t, h, d, device="cuda", generator=g).bfloat16()
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"), "NHD")
    w.plan(qo_indptr, kv_indptr, indices, torch.ones(len(reqs), dtype=torch.int32), h, hkv, d, 1, head_dim_vo=d,
           causal=True, window_left=window_left, sm_scale=d**-0.5, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
    ref = w.run(q, (k_cache, v_cache))
    buf = torch.full((t + 7, h, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    w.run(q, (k_cache, v_cache), out=buf[7:])
    assert torch.equal(buf[7:], ref)
    assert buf[:7].isnan().all()


def test_iquest_gate_mix_matches_reference():
    from simpleloop.kernels.triton_ops import gate_mix
    from simpleloop.models.iquest_loopcoder import LoopGateProjection

    g = torch.Generator(device="cuda").manual_seed(3)
    h, d, t = 8, 128, 37
    with torch.device("cuda"):
        gp = LoopGateProjection(h, d).to(torch.bfloat16)
    with torch.no_grad():
        gp.weight.copy_(torch.randn(h, d, device="cuda", generator=g) * 0.1)
        gp.bias.copy_(torch.randn(h, device="cuda", generator=g))
        q = torch.randn(t, 3 * h * d, device="cuda", generator=g).bfloat16()[:, : h * d]  # strided rows
        go = torch.randn(t, h * d, device="cuda", generator=g).bfloat16()
        lo = torch.randn(t, h * d, device="cuda", generator=g).bfloat16()
        gate = gp(q)
        ref = go * gate + lo * (1 - gate)
        got = gate_mix(q, gp.weight, gp.bias, go, lo)
    assert _rel(got, ref) < 1e-2
    assert (got != ref).float().mean() < 0.02  # same roundings; rare gate ties may differ by an ulp


def test_flashinfer_layers_match_reference():
    from simpleloop.layers.basic import RMSNorm, SiluAndMul
    from simpleloop.layers.rotary import RotaryEmbedding

    torch.manual_seed(0)
    with torch.device("cuda"):
        norm = RMSNorm(256).to(torch.bfloat16)
        norm.weight.data.normal_(1.0, 0.2)
        rope = RotaryEmbedding(64, base=10000.0)
    x = torch.randn(33, 256, device="cuda", dtype=torch.bfloat16)
    res = torch.randn_like(x)
    qkv = torch.randn(33, 3 * 256, device="cuda", dtype=torch.bfloat16)
    pos = torch.randint(0, 5000, (33,), device="cuda")
    with torch.no_grad():
        outs = {}
        for fused in (False, True):
            set_fused_kernels(fused)
            q, k = qkv.clone()[:, :256], qkv.clone()[:, 256:512]  # strided views, as after qkv split
            outs[fused] = [norm(x.clone()), *norm(x.clone(), res.clone()), SiluAndMul()(qkv[:, :512].contiguous()),
                           *rope(pos, q, k, {})]
    for i, (r, o) in enumerate(zip(outs[False], outs[True])):
        assert _rel(o, r) < 2e-2, f"output {i}"


@pytest.mark.parametrize("n", [256, 2048, 1000])
@pytest.mark.parametrize("rows", [1, 16, 33])
def test_sandwich_norm_matches_the_two_norm_kernels(rows, n):
    """``norm_add_norm`` (one Triton launch) against FlashInfer's ``rmsnorm`` followed by its
    ``fused_add_rmsnorm`` and against the PyTorch reference: both outputs, strided rows too.
    Same operations and roundings: only an element whose fp32 value sits at a bf16 rounding
    boundary can differ (by an ulp of the inner norm's output)."""
    from simpleloop.layers import basic
    from simpleloop.layers.basic import RMSNorm, norm_add_norm

    torch.manual_seed(rows * 10007 + n)
    with torch.device("cuda"):
        first, second = RMSNorm(n, 1e-6).to(torch.bfloat16), RMSNorm(n, 1e-5).to(torch.bfloat16)
        first.weight.data.normal_(1.0, 0.3)
        second.weight.data.normal_(1.0, 0.3)
    x = (torch.randn(rows, 2 * n, device="cuda") * 3).bfloat16()[:, :n]  # strided rows, as a split's output
    res = torch.randn(rows, n, device="cuda").bfloat16()

    def run(sandwich, fused=True):
        set_fused_kernels(fused)
        old, basic._SANDWICH = basic._SANDWICH, sandwich
        try:
            with torch.no_grad():
                return norm_add_norm(x.clone(), res.clone(), first, second)
        finally:
            basic._SANDWICH = old
            set_fused_kernels(True)

    got, pair, ref = run(True), run(False), run(False, fused=False)
    for g, p_, r, name in zip(got, pair, ref, ("normalized", "residual")):
        assert g.dtype == torch.bfloat16 and g.shape == (rows, n)
        assert _rel(g, r) < 2e-2, name
        assert (g != p_).float().mean() < 2e-3, name
        assert float((g.float() - p_.float()).abs().max()) <= 2.0 ** -6 * max(1.0, float(p_.float().abs().max())), name


def test_sandwich_norm_runs_the_model_path():
    """Ouro's layers take the one-kernel path on CUDA in bf16 (and the switch turns it off)."""
    from simpleloop.kernels import triton_ops
    from simpleloop.layers import basic

    calls = []
    orig = triton_ops.rms_add_rms

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    engine = strong_engine("ouro", _cfg("ouro"), **BF16, disable_cuda_graph=True)
    layers = engine.runner.model.config.num_hidden_layers
    assert basic.SANDWICH_MAX_ROWS >= 4  # the prompt's rows below
    triton_ops.rms_add_rms = counting
    try:
        params = {"max_new_tokens": 3, "temperature": 0.0, "ignore_eos": True}
        a = engine.generate(input_ids=[1, 2, 3, 4], sampling_params=params)
        n_on = len(calls)
        basic._SANDWICH = False
        calls.clear()
        b = engine.generate(input_ids=[1, 2, 3, 4], sampling_params=params)
        n_off = len(calls)
    finally:
        triton_ops.rms_add_rms = orig
        basic._SANDWICH = True
    per_forward = 2 * layers * engine.runner.default_loops  # after each attention and each MLP
    assert n_on >= 3 * per_forward and n_on % per_forward == 0 and n_off == 0
    assert len(a["output_ids"]) == len(b["output_ids"]) == 3


# ------------------------------------------------------------ attention backend
def _fake_runner(layout, attn, tokens, dtype):
    from types import SimpleNamespace

    from simpleloop.mem_cache.memory_pool import LoopKVPool, ReqToTokenPool

    runner = SimpleNamespace(
        device=torch.device("cuda"), dtype=dtype, cache_layout=layout, model=torch.nn.ModuleList([attn]),
        req_to_token_pool=ReqToTokenPool(4, 128, torch.device("cuda")),
        kv_pool=LoopKVPool(layout, tokens, dtype, torch.device("cuda")),
        slot_family={},  # one KV family: every slot indexed by req_to_token
    )
    runner.table_for_window = lambda window: runner.req_to_token_pool.req_to_token
    return runner


@pytest.mark.parametrize("backend", ["flashinfer", *FLASH])
@pytest.mark.parametrize("shape", [(8, 2, 64), (4, 4, 128), (8, 1, 256)])
@pytest.mark.parametrize("decode", [False, True])
def test_paged_attention_backends_match_reference_backend(backend, shape, decode):
    """Same pool, same q/k/v: FlashInfer / FA3 / FA4 vs SDPA reference per visit kind
    (write+read full slot, write+read windowed slot, read-only visit), with prefixes,
    scattered token slots and requests longer than the window."""
    from simpleloop.attention.base import create_attention_backend
    from simpleloop.attention.torch_native import TorchNativeAttnBackend
    from simpleloop.layers.attention import LoopAttention
    from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec
    from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode

    h, hkv, d = shape
    torch.manual_seed(0)
    layout = CacheLayout("test")
    full = layout.add_slot(KVSlotSpec(hkv, d), "full")
    swa = layout.add_slot(KVSlotSpec(hkv, d, sliding_window=5), "swa")
    layout.bind(0, 0, full)
    layout.bind(0, 1, swa)
    attn = LoopAttention(0, h, hkv, d, d**-0.5)
    runner = _fake_runner(layout, attn, 200, torch.bfloat16)
    for buf in runner.kv_pool.k_buffers + runner.kv_pool.v_buffers:
        buf.normal_()
    prefix, ext = ([0, 14, 32], [1, 1, 1]) if decode else ([0, 7, 20], [9, 1, 4])
    seq = [p + e for p, e in zip(prefix, ext)]
    slots = torch.randperm(200)[: sum(seq)] + 1  # scattered token slots, never the dummy 0
    rows, loc, off = runner.req_to_token_pool.req_to_token, [], 0
    for i, n in enumerate(seq):
        rows[i, :n] = slots[off : off + n].cuda()
        loc.append(rows[i, prefix[i] : n])
        off += n
    loc = torch.cat(loc)
    t = sum(ext)
    q = torch.randn(t, h * d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(t, hkv * d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    outs = {}
    for name, be in [("ref", TorchNativeAttnBackend()), ("fi", create_attention_backend(backend, runner))]:
        fb = ForwardBatch(
            ForwardMode.DECODE if decode else ForwardMode.EXTEND, torch.zeros(t, dtype=torch.long, device="cuda"),
            torch.zeros(t, dtype=torch.long, device="cuda"), loc, [0, 1, 2], seq, ext, [1, 1, 1],
            runner.req_to_token_pool, runner.kv_pool, be, layout, logits_mode="all",
        )
        be.init_forward_metadata(fb)
        outs[name] = [be.forward(q, k, v, attn, fb, full, True), be.forward(q, k, v, attn, fb, swa, True),
                      be.forward(q, None, None, attn, fb, full, False)]
    for i, (a, b) in enumerate(zip(outs["fi"], outs["ref"])):
        assert _rel(a, b) < 2e-2, f"visit {i}"


@pytest.mark.skipif(not _trtllm_available(), reason="trtllm-gen needs sm100")
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("shape", [(8, 2, 64), (4, 4, 128), (16, 4, 256)])
@pytest.mark.parametrize("decode", [False, True])
def test_trtllm_backend_matches_reference_backend(page, shape, decode):
    """trtllm-gen over a paged pool (scattered pages, partial last pages, prefixes, a
    window shorter than the requests, a read-only visit) vs the SDPA reference."""
    from simpleloop.attention.torch_native import TorchNativeAttnBackend
    from simpleloop.attention.trtllm_backend import TrtllmAttnBackend
    from simpleloop.layers.attention import LoopAttention
    from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec
    from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode

    h, hkv, d = shape
    torch.manual_seed(0)
    layout = CacheLayout("test")
    full = layout.add_slot(KVSlotSpec(hkv, d), "full")
    swa = layout.add_slot(KVSlotSpec(hkv, d, sliding_window=37), "swa")
    layout.bind(0, 0, full)
    layout.bind(0, 1, swa)
    attn = LoopAttention(0, h, hkv, d, d**-0.5)
    n_pages = 40
    runner = _fake_runner(layout, attn, n_pages * page - 1, torch.bfloat16)  # pool rows = whole pages
    from simpleloop.mem_cache.memory_pool import ReqToTokenPool

    runner.req_to_token_pool = ReqToTokenPool(4, 4 * page, torch.device("cuda"))
    runner.page_size, runner.max_context_len = page, runner.req_to_token_pool.max_context_len
    for buf in runner.kv_pool.k_buffers + runner.kv_pool.v_buffers:
        buf.normal_()
    prefix, ext = ([0, page + 3, 2 * page + 9], [1, 1, 1]) if decode else ([0, 7, page + 1], [page + 5, 1, 30])
    seq = [p_ + e for p_, e in zip(prefix, ext)]
    assert max(seq) <= runner.max_context_len
    free = (torch.randperm(n_pages - 1) + 1).tolist()  # scattered pages, never page 0
    rows, loc = runner.req_to_token_pool.req_to_token, []
    for i, n in enumerate(seq):
        pages = [free.pop() for _ in range(-(-n // page))]
        slots = (torch.tensor(pages)[:, None] * page + torch.arange(page)).reshape(-1)[:n]
        rows[i, :n] = slots.cuda()
        loc.append(rows[i, prefix[i] : n])
    loc = torch.cat(loc)
    t = sum(ext)
    q = torch.randn(t, h * d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(t, hkv * d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    outs = {}
    for name, be in [("ref", TorchNativeAttnBackend()), ("trt", TrtllmAttnBackend(runner))]:
        fb = ForwardBatch(
            ForwardMode.DECODE if decode else ForwardMode.EXTEND, torch.zeros(t, dtype=torch.long, device="cuda"),
            torch.zeros(t, dtype=torch.long, device="cuda"), loc, [0, 1, 2], seq, ext, [1, 1, 1],
            runner.req_to_token_pool, runner.kv_pool, be, layout, logits_mode="all",
        )
        be.init_forward_metadata(fb)
        outs[name] = [be.forward(q, k, v, attn, fb, full, True), be.forward(q, k, v, attn, fb, swa, True),
                      be.forward(q, None, None, attn, fb, full, False)]
    for i, (a, b) in enumerate(zip(outs["trt"], outs["ref"])):
        assert _rel(a, b) < 2e-2, f"visit {i}"


def _vs_fp32(arch, cfg, prompt, **kw):
    """(KL, mean |dlogp|) of a bf16 engine against the fp32 reference engine."""
    ml = kw.pop("max_loops", None) or {"ouro": 3}.get(arch)
    ref = torch.log_softmax(full_logits(strong_engine(
        arch, cfg, device="cuda", dtype="float32", attention_backend="torch_native", max_loops=ml), prompt).double(), -1)
    got = torch.log_softmax(full_logits(strong_engine(arch, cfg, max_loops=ml, **BF16, **kw), prompt).double(), -1)
    return float((ref.exp() * (ref - got)).sum(-1).mean()), float((ref - got).abs().mean())


@pytest.mark.parametrize("arch", ARCHS)
def test_flashinfer_engine_error_within_bf16_envelope(arch):
    """The strong random test weights make these tiny models ill-conditioned in bf16,
    so absolute tolerances are meaningless; FlashInfer + fused ops must stay within the
    bf16 error envelope of the reference backend (both measured against fp32)."""
    cfg, prompt = _cfg(arch), random_prompts(1, 40, 40, seed=5)[0]
    kl_ref, mean_ref = _vs_fp32(arch, cfg, prompt, attention_backend="torch_native", disable_fused_kernels=True)
    kl_fi, mean_fi = _vs_fp32(arch, cfg, prompt, attention_backend="flashinfer")
    assert kl_fi <= 1.5 * kl_ref + 1e-4 and mean_fi <= 1.5 * mean_ref + 1e-3, (kl_fi, kl_ref, mean_fi, mean_ref)


# --------------------------------------------------------------- serving path
def _oracle_error(engine, prompts, outs, depths=None):
    """Mean |logprob - recompute logprob| and argmax-agreement over all generated tokens."""
    errs, agree = [], []
    for i, (prompt, out) in enumerate(zip(prompts, outs)):
        gen = out["output_ids"]
        logp = torch.log_softmax(full_logits(engine, prompt + gen, depths[i] if depths else None), -1)
        for t, tok in enumerate(gen):
            row = logp[len(prompt) - 1 + t]
            errs.append(abs(float(row[tok]) - out["meta_info"]["output_token_logprobs"][t]))
            agree.append(int(row.argmax()) == tok)
    return sum(errs) / len(errs), sum(agree) / len(agree)


def _serving_envelope(arch, cfg, prompts, sp, **kw):
    """Serving path (FlashInfer + fused ops + CUDA graphs) vs the uncached full-prefill
    oracle. Decode and prefill kernels round differently, and these models amplify
    rounding, so the bound is the model's own bf16 noise: the mean |dlogp| of a bf16
    prefill against fp32 (measured: serving error ~0.5x that noise, at every depth)."""
    depths = [p.get("num_loops") for p in sp] if isinstance(sp, list) else None
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    eng = strong_engine(arch, cfg, **BF16, **kw)
    assert eng.runner.graph_runner is not None
    err, agree = _oracle_error(eng, prompts, eng.generate(input_ids=prompts, sampling_params=sp), depths)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@pytest.mark.parametrize("arch", ARCHS)
def test_serving_path_with_cuda_graphs_matches_full_recompute(arch):
    # chunked prefill with prefixes, sliding windows shorter than the prompts, and
    # 3 requests -> a padded graph batch of 4
    prompts = random_prompts(3, 5, 30, seed=3)
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True}
    _serving_envelope(arch, _cfg(arch), prompts, sp, chunked_prefill_size=16, max_running_requests=8)


@pytest.mark.parametrize("backend", [*FLASH, TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "iquest", "dory", "nanbeige"])
def test_flash_attn_serving_path_matches_full_recompute(arch, backend):
    """FA3 / FA4 / trtllm-gen backends end to end: chunked prefill, decode CUDA graphs,
    IQuest's read-only global visits and per-loop local windows, Dory's sliding windows;
    trtllm also runs the paged allocator and page-aligned prefix cache."""
    prompts = random_prompts(3, 5, 30, seed=3)
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True}
    _serving_envelope(arch, _cfg(arch), prompts, sp, chunked_prefill_size=16, max_running_requests=8,
                      attention_backend=backend)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_prefill_graph_matches_full_recompute(arch, backend):
    """Single-request prefills replayed from padded prefill graphs (prompts of several
    buckets, including one longer than IQuest's/Dory's windows) stay within the bf16
    envelope of the uncached oracle, as the eager prefill does."""
    cfg = _cfg(arch)
    prompts = random_prompts(6, 5, 150, seed=9)
    sp = {"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    eng = strong_engine(arch, cfg, **BF16, attention_backend=backend)
    outs = [eng.generate(input_ids=p, sampling_params=sp) for p in prompts]  # one request at a time
    assert eng.runner.graph_runner.prefill_replays >= 2, "prefill graphs were not used"
    err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)
    # the graph replays the eager prefill: same first-token distribution up to GEMM tiling
    # (fresh prompts on both sides; no prefix-cache hits)
    graph = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=True)
    eager = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=True, disable_prefill_graph=True)
    one = {"max_new_tokens": 1, "temperature": 0.0, "return_logprob": True}
    for p in prompts:
        a = graph.generate(input_ids=p, sampling_params=one)
        b = eager.generate(input_ids=p, sampling_params=one)
        if a["output_ids"] == b["output_ids"]:
            la, lb = a["meta_info"]["output_token_logprobs"][0], b["meta_info"]["output_token_logprobs"][0]
            assert abs(la - lb) <= 2 * noise + 0.02, (la, lb, noise)
    assert graph.runner.graph_runner.prefill_replays >= len(prompts)


def _arrive_while_decoding(eng, prompts, sp):
    """Two prompts start decoding, the others arrive one at a time while requests decode
    (interleaved prefill: one prompt per step). Returns the outputs in prompt order."""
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
    return [eng._output(q) for q in reqs]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_interleaved_prefill_on_graphs(arch, backend):
    """Prompts that arrive while requests decode (interleaved prefill): the prompt's prefill
    graph is replayed behind the decode step in flight, and a decode graph behind it.
    Every request stays within the bf16 envelope of the uncached oracle, as with prefill
    always first."""
    cfg = _cfg(arch)
    prompts = random_prompts(7, 5, 150, seed=13)
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    # (slots: no side stream, no mixed steps, which would take these prompts by default)
    kw = dict(attention_backend=backend, disable_radix_cache=True, max_running_requests=16, prefill_side_stream=False,
              prefill_mixed_step=False)
    eng = strong_engine(arch, cfg, **BF16, **kw)
    assert eng.scheduler.args.prefill_interleave_waiting > 0
    gr = eng.runner.graph_runner
    before = gr.prefill_replays
    outs = _arrive_while_decoding(eng, prompts, sp)
    assert gr.prefill_replays - before == len(prompts) - 2, "the arrivals did not replay prefill graphs one at a time"
    err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)
    # the same arrivals with prefill always first
    first = strong_engine(arch, cfg, **BF16, **kw, prefill_interleave_waiting=0)
    err2, agree2 = _oracle_error(first, prompts, _arrive_while_decoding(first, prompts, sp))
    assert err <= 1.5 * err2 + 0.01 and agree >= agree2 - 0.1, (err, err2, agree, agree2)


@pytest.mark.parametrize("variant", ["split", "ragged", None])
@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_mixed_steps_on_graphs(arch, backend, variant, monkeypatch):
    """Mixed steps: a fresh prompt that arrives while requests decode rides in the next decode
    step, one mixed graph for its tokens and one token of every decoding request (the
    prompt padded to its bucket, the decode rows to the graph's size; attention as two
    calls or as one ragged call). No prefill graph replays for it, and every request stays
    within the bf16 envelope of the uncached oracle, as with a prefill slot and a decode step."""
    if variant is None:  # the backend's own choice (FlashInfer's by GPU: one call on compute capability 10)
        monkeypatch.delenv("SIMPLELOOP_MIXED_ATTN", raising=False)
        ten = torch.cuda.get_device_capability()[0] >= 10
        variant = {"flashinfer": "ragged" if ten else "split", "trtllm": "split"}[backend]
    else:
        monkeypatch.setenv("SIMPLELOOP_MIXED_ATTN", variant)
    cfg = _cfg(arch)
    prompts = random_prompts(7, 5, 150, seed=13)
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    # (every arrival rides: whether one should is the cost rule's, from step times measured as the
    # test runs, which tests/test_engine.py covers; borderline there, it sent 2 of 5 to slots once)
    kw = dict(attention_backend=backend, disable_radix_cache=True, max_running_requests=16, prefill_side_stream=False,
              prefill_mixed_share=1e9)
    eng = strong_engine(arch, cfg, **BF16, **kw, prefill_mixed_step=True)
    gr, sch = eng.runner.graph_runner, eng.scheduler
    assert gr.mixed_ok and sch._mixed is gr and gr.mixed_sizes == [8, 16]
    assert len(gr.mixed_graphs) == len(gr.mixed_buckets) * 2 and eng.runner.attn_backend.mx_mode == variant
    before = gr.prefill_replays
    outs = _arrive_while_decoding(eng, prompts, sp)
    assert gr.mixed_replays == sch.num_mixed_steps == len(prompts) - 2, "the arrivals did not ride in decode steps"
    assert gr.prefill_replays == before
    err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)
    # the same arrivals through prefill slots
    slots = strong_engine(arch, cfg, **BF16, **kw, prefill_mixed_step=False)
    assert not slots.runner.graph_runner.mixed_ok and slots.scheduler._mixed is None
    err2, agree2 = _oracle_error(slots, prompts, _arrive_while_decoding(slots, prompts, sp))
    assert err <= 1.5 * err2 + 0.01 and agree >= agree2 - 0.1, (err, err2, agree, agree2)


@pytest.mark.parametrize("variant", ["split", "ragged"])
@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_prompts_ride_in_chunks_on_graphs(arch, backend, variant, monkeypatch):
    """A prompt longer than a mixed step may carry rides in several consecutive mixed graphs,
    each chunk behind the chunks before it (the graph's prompt rows read their KV as a
    cached prefix; the bucket's padding has positions past the chunk). Every request stays
    within the bf16 envelope of the uncached oracle, and no further from it than the same
    arrivals through slots, by more than bf16's noise between them (H200, FlashInfer: the
    tiny Ouro model's mean error 0.27-0.29 against 0.10 through slots, agreement 0.77-0.78
    against 0.89, inside a noise floor of 0.82; Nanbeige 0.10-0.11 against 0.06)."""
    monkeypatch.setenv("SIMPLELOOP_MIXED_ATTN", variant)
    cfg = _cfg(arch)
    prompts = random_prompts(2, 5, 40, seed=17) + random_prompts(5, 70, 150, seed=19)
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    kw = dict(attention_backend=backend, disable_radix_cache=True, max_running_requests=16, prefill_side_stream=False,
              prefill_mixed_share=1e9)  # (every prompt rides, as above)
    eng = strong_engine(arch, cfg, **BF16, **kw, prefill_mixed_step=True, prefill_mixed_tokens=64)
    gr, sch = eng.runner.graph_runner, eng.scheduler
    before = gr.prefill_replays
    outs = _arrive_while_decoding(eng, prompts, sp)
    chunks = sum(-(-len(p) // 64) for p in prompts[2:])
    assert sch.num_mixed_prompts == len(prompts) - 2 and gr.mixed_replays == sch.num_mixed_steps == chunks > len(prompts) - 2
    assert gr.prefill_replays == before and sch._ride is None
    err, agree = _oracle_error(eng, prompts, outs)
    slots = strong_engine(arch, cfg, **BF16, **kw, prefill_mixed_step=False)
    err2, agree2 = _oracle_error(slots, prompts, _arrive_while_decoding(slots, prompts, sp))
    assert slots.scheduler.num_mixed_steps == 0
    assert err <= noise + 0.01 and err <= 3 * err2 + 0.01 and agree >= min(0.85, agree2 - 0.15), (err, err2, noise, agree, agree2)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["nanbeige", "dory"])
def test_a_ride_goes_on_without_decode_rows(arch, backend):
    """The decoding requests end while a prompt still rides in the decode steps: its remaining
    chunks replay the mixed graph with no decode rows (every one of them padding), in the
    pipeline, instead of an eager prefill behind a prefix. Then the request decodes alone."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    cfg = _cfg(arch)
    prompts = random_prompts(2, 5, 20, seed=29) + random_prompts(1, 200, 200, seed=31)
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    eng = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=True, max_running_requests=16,
                        prefill_side_stream=False, prefill_mixed_step=True, prefill_mixed_tokens=64)
    sch, r = eng.scheduler, eng.runner
    gr = r.graph_runner
    reqs = [Req(rid=str(i), origin_input_ids=list(p), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                sampling_params=SamplingParams.from_dict({"max_new_tokens": n, "temperature": 0.0, "return_logprob": True}))
            for i, (p, n) in enumerate(zip(prompts, (4, 4, 8)))]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step(), sch.step()
    before = gr.prefill_replays
    sch.add_request(reqs[2])  # 200 tokens at 64 a step: four chunks; the two requests have two tokens left
    while sch.has_work():
        sch.step()
    sch.flush()
    assert sch.num_mixed_prompts == 1 and sch.num_mixed_steps == gr.mixed_replays == 4 and gr.prefill_replays == before
    assert [len(q.output_ids) for q in reqs] == [4, 4, 8] and r.req_to_token_pool.available_size() == r.req_to_token_pool.size
    err, agree = _oracle_error(eng, prompts, [eng._output(q) for q in reqs])
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
def test_lflash_folded_prefill_on_graphs(tmp_path, backend):
    """LFlash: prompts admitted while requests decode ride in the round's verification graph, a
    prompt of several blocks as several of the graph's slots (``CudaGraphRunner.extend_shape``
    with ``slot``). No prefill graph is replayed for them, and every request stays within the
    bf16 envelope of the uncached oracle, as with a prefill forward per prompt."""
    from test_lflash import make_drafter

    cfg = _cfg("ouro")
    prompts = random_prompts(9, 5, 90, seed=17)  # one to six 16-token slots
    # staggered ends: a slot frees while the other requests decode
    sp = [{"max_new_tokens": n, "temperature": 0.0, "return_logprob": True} for n in (8, 24, 12, 30, 16, 20, 10, 26, 14)]
    noise = _vs_fp32("ouro", cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    results = {}
    for fold in (True, False):
        eng = strong_engine("ouro", cfg, **BF16, attention_backend=backend, disable_radix_cache=True, max_running_requests=3,
                            speculative_algorithm="lflash_single", speculative_lflash_fold_prefill=fold,
                            speculative_draft_model_path=make_drafter(tmp_path, cfg, block=16))
        gr = eng.runner.graph_runner
        assert gr is not None and gr.extend_ok
        before = gr.prefill_replays
        outs = eng.generate(input_ids=prompts, sampling_params=sp)
        st = eng.scheduler.spec_worker.stats
        if fold:
            # the first three prompts are prefilled together (nothing decodes yet); the others ride in rounds
            assert st["folded_prefills"] >= 4 and st["folded_tokens"] >= 4 * 5
            assert gr.prefill_replays - before + st["folded_prefills"] <= len(prompts)
        else:
            assert st["folded_prefills"] == 0
        results[fold] = _oracle_error(eng, prompts, outs)
    for fold, (err, agree) in results.items():
        assert err <= noise + 0.01 and agree >= 0.85, (fold, err, noise, agree)


def _poison_flashinfer_outputs(monkeypatch) -> dict:
    """Every FlashInfer prefill / decode ``run`` from here on fills the output buffer it is handed with NaN, runs the
    kernel, then counts the buffer's non-finite values on the device. Under CUDA-graph capture the fill and the count
    are captured too, so every replay poisons its buffer again and counts what the kernel left. Patch before the
    engine starts: its graphs are captured at start-up."""
    import flashinfer

    state = {"bad": torch.zeros((), dtype=torch.int64, device="cuda"), "calls": 0, "no_out": 0}
    for cls in (flashinfer.BatchPrefillWithPagedKVCacheWrapper, flashinfer.BatchDecodeWithPagedKVCacheWrapper):
        def run(self, q, kv, *args, out=None, _real=cls.run, **kw):
            state["calls"] += 1
            if out is None:
                state["no_out"] += 1
                return _real(self, q, kv, *args, **kw)
            out.fill_(float("nan"))
            res = _real(self, q, kv, *args, out=out, **kw)
            state["bad"].add_((~torch.isfinite(out)).sum())
            return res

        monkeypatch.setattr(cls, "run", run)
    return state


@pytest.mark.parametrize("arch,case", [("nanbeige", "split"), ("nanbeige", "ragged"), ("iquest", "split"),
                                       ("iquest", "ragged"), ("dory", "split"), ("ouro", "lflash")])
def test_flashinfer_plans_write_every_output_row(arch, case, monkeypatch, tmp_path):
    """The FlashInfer backend gives its wrappers uninitialised output buffers (no zero fill), so every plan it makes
    must cover every q row, padding included. Through the engine on poisoned buffers (``_poison_flashinfer_outputs``):
    eager prefills of one and of several prompts, prefill graphs (a prompt padded to its bucket), mixed graphs (a
    prompt riding in a decode step, attention as two calls on slices of one buffer or one ragged call; decode rows
    padded to the graph's size), decode graphs, and with LFlash the extend graphs of its verification rounds (prompts
    folded in as slots, missing requests padded). No row the kernels hand back may be left unwritten."""
    cfg = _cfg(arch)
    if case == "lflash":
        from test_lflash import make_drafter

        state = _poison_flashinfer_outputs(monkeypatch)
        eng = strong_engine(arch, cfg, **BF16, attention_backend="flashinfer", disable_radix_cache=True,
                            max_running_requests=3, speculative_algorithm="lflash_single",
                            speculative_lflash_fold_prefill=True,
                            speculative_draft_model_path=make_drafter(tmp_path, cfg, block=16))
        gr = eng.runner.graph_runner
        assert gr is not None and gr.extend_ok
        sp = [{"max_new_tokens": n, "temperature": 0.0} for n in (8, 24, 12, 30, 16, 20)]
        eng.generate(input_ids=random_prompts(6, 5, 90, seed=17), sampling_params=sp)
        assert gr.extend_replays > 0 and eng.scheduler.spec_worker.stats["folded_prefills"] > 0
    else:
        monkeypatch.setenv("SIMPLELOOP_MIXED_ATTN", case)
        state = _poison_flashinfer_outputs(monkeypatch)
        eng = strong_engine(arch, cfg, **BF16, attention_backend="flashinfer", disable_radix_cache=True,
                            max_running_requests=16, prefill_side_stream=False, prefill_mixed_share=1e9,
                            prefill_mixed_step=True)
        gr = eng.runner.graph_runner
        assert gr.mixed_ok and eng.runner.attn_backend.mx_mode == case
        sp = {"max_new_tokens": 12, "temperature": 0.0}
        for p in random_prompts(3, 5, 150, seed=21):  # one at a time on an idle engine: prefill graphs
            eng.generate(input_ids=p, sampling_params=sp)
        assert gr.prefill_replays >= 2
        eng.generate(input_ids=random_prompts(3, 5, 150, seed=22), sampling_params=sp)  # several prompts: eager
        _arrive_while_decoding(eng, random_prompts(5, 5, 150, seed=23), sp)
        assert gr.mixed_replays >= 3
    torch.cuda.synchronize()
    assert state["calls"] > 0 and state["no_out"] == 0, state
    assert int(state["bad"]) == 0, int(state["bad"])


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_side_stream_prefill(arch, backend):
    """Prompts that arrive while requests decode run on the side stream, beside the decode
    graphs: their prefill graphs live in a pool of their own, the decode steps go on while
    one runs, and a first token is handed back when its forward ends. Every request stays
    within the bf16 envelope of the uncached oracle, as with the prefill between two decode
    steps on the main stream."""
    cfg = _cfg(arch)
    prompts = random_prompts(9, 5, 150, seed=17)
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    kw = dict(attention_backend=backend, disable_radix_cache=True, max_running_requests=16)
    eng = strong_engine(arch, cfg, **BF16, **kw, prefill_side_stream=True)
    sch, gr = eng.scheduler, eng.runner.graph_runner
    assert sch._side is gr.side_stream is not None and gr.prefill_pool is not None and gr.prefill_pool != gr.pool
    outs = _arrive_while_decoding(eng, prompts, sp)
    assert sch.num_side_prefills == len(prompts) - 2 and not sch._side_prefills and sch._early is None
    # the decode step that waits for a prefill decodes its request too (prefill_side_join); none
    # does when every prefill ends before a decode step has to wait for it (the tiny Ouro model on
    # H200). test_side_stream_prefill_reuses_rows_and_slots requires joins.
    assert sch.num_side_joins <= sch.num_side_prefills and not sch._first_pending
    err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)
    late = strong_engine(arch, cfg, **BF16, **kw, prefill_side_stream=True, prefill_side_join=False)
    err1, agree1 = _oracle_error(late, prompts, _arrive_while_decoding(late, prompts, sp))
    assert late.scheduler.num_side_joins == 0 and late.scheduler.num_side_prefills == len(prompts) - 2
    assert err1 <= noise + 0.01 and agree1 >= 0.85, (err1, noise, agree1)
    main = strong_engine(arch, cfg, **BF16, **kw, prefill_side_stream=False)
    assert main.scheduler._side is None and main.runner.graph_runner.side_stream is None
    err2, agree2 = _oracle_error(main, prompts, _arrive_while_decoding(main, prompts, sp))
    assert main.scheduler.num_side_prefills == 0
    assert err <= 1.5 * err2 + 0.01 and agree >= agree2 - 0.1, (err, err2, agree, agree2)
    # beyond prefill_side_max_running decoding requests every prompt takes a slot
    few = strong_engine(arch, cfg, **BF16, **kw, prefill_side_stream=True, prefill_side_max_running=1)
    _arrive_while_decoding(few, prompts, sp)
    assert few.scheduler._side is not None and few.scheduler.num_side_prefills == 0


@pytest.mark.skipif(not _trtllm_available(), reason="trtllm-gen needs sm100")
def test_trtllm_long_context_decode_graphs(monkeypatch):
    """trtllm's CUDA graphs keep a KV bound below the context length (``GRAPH_MAX_SEQ_LEN``, here 128 of 512): a
    decode step with a request past it replays a long-context graph, captured on first use with the context length
    as its bound, and the outputs stay within the bf16 envelope of the uncached oracle, as with the short graphs."""
    from simpleloop.attention import trtllm_backend

    monkeypatch.setattr(trtllm_backend, "GRAPH_MAX_SEQ_LEN", 128)
    cfg = _cfg("nanbeige")
    prompts = random_prompts(3, 60, 160, seed=29)
    sp = {"max_new_tokens": 40, "temperature": 0.0, "return_logprob": True}
    eng = strong_engine("nanbeige", cfg, **BF16, attention_backend="trtllm", disable_radix_cache=True,
                        max_running_requests=4)
    be, gr = eng.runner.attn_backend, eng.runner.graph_runner
    assert be.graph_max_seq_len == 128 and be.long_graph_seq_len == eng.runner.max_context_len
    outs = eng.generate(input_ids=prompts, sampling_params=sp)
    assert any(key[2] for key in gr.graphs) and any(not key[2] for key in gr.graphs)
    err, agree = _oracle_error(eng, prompts, outs)
    noise = _vs_fp32("nanbeige", cfg, prompts[0] + outs[0]["output_ids"], attention_backend="torch_native",
                     disable_fused_kernels=True)[1]
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_a_recovery_leaves_another_engines_device_alone():
    """Two engines of one process on two GPUs, each served by a thread: the recovery of one waits for its own GPU only,
    so the kernels' scratch of the other's (which a launch in flight there may have counted in) stays as it is."""
    from conftest import interrupts
    from simpleloop import kernels

    engine = strong_engine("ouro", _cfg("ouro"), **{**BF16, "device": "cuda:1"}, max_running_requests=4)
    prompts, sp = random_prompts(4, 6, 20, seed=3), {"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True}

    def outs():
        return [(o["output_ids"], o["meta_info"]["output_token_logprobs"]) for o in engine.generate(input_ids=prompts, sampling_params=sp)]

    want = outs()
    counted = {d: kernels.lane_scratch("test_two_gpus", d, (4,), torch.int32).fill_(3) for d in ("cuda:0", "cuda:1")}
    try:
        with interrupts(2000) as hit, pytest.raises(KeyboardInterrupt):
            engine.generate(input_ids=prompts, sampling_params=sp)
        assert hit and counted["cuda:0"].tolist() == [3] * 4 and counted["cuda:1"].tolist() == [0] * 4
        assert [o[0] for o in outs()] == [o[0] for o in want]
    finally:
        for d in counted:
            kernels._LANE_SCRATCH.pop(kernels.lane_scratch_key("test_two_gpus", d, (4,), torch.int32))


def test_prompts_behind_a_cached_prefix_time_no_gemm_while_serving(monkeypatch):
    """A prompt behind a prefix-cache hit runs eagerly with as many rows in its layers as it has new tokens, each count a
    GEMM shape of its own: they run cuBLAS (timed beside a full KV pool, they stalled every request and ended in an
    out-of-memory error)."""
    from simpleloop.kernels import gemm

    monkeypatch.setattr(gemm, "_CHOICE", {})
    eng = strong_engine("dory", _cfg("dory"), **BF16, max_running_requests=4, cuda_graph_max_bs=4)
    prefix, sp = random_prompts(1, 140, 140, seed=41)[0], {"max_new_tokens": 3, "temperature": 0.0}  # (two KV pages of 64)
    eng.generate(input_ids=prefix + [7], sampling_params=sp)
    before, cached = gemm.STATS["timed"] + gemm.STATS["cached"], 0
    for n in range(1, 30, 3):
        out = eng.generate(input_ids=prefix + random_prompts(1, n, n, seed=n)[0], sampling_params=sp)
        cached += out["meta_info"]["cached_tokens"] > 0
    assert cached >= 5 and gemm.STATS["timed"] + gemm.STATS["cached"] == before


def test_shared_prefix_decode_stays_in_the_graphs():
    """Requests behind one cached prefix each have an index entry per position of it, so a decode batch's entries can
    outnumber the KV pool's tokens: FlashInfer's decode graphs still take it (round 8's merge bounded their index
    table by the pool, and every step of such a batch ran eagerly), within the bf16 envelope of the uncached oracle."""
    cfg = _cfg("nanbeige")
    eng = strong_engine("nanbeige", cfg, **BF16, attention_backend="flashinfer", max_total_tokens=4096,
                        max_running_requests=16)
    prefix = random_prompts(1, 300, 300, seed=41)[0]
    eng.generate(input_ids=prefix + [7], sampling_params={"max_new_tokens": 1, "temperature": 0.0})
    prompts = [prefix + p for p in random_prompts(16, 10, 30, seed=42)]
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    gr, replays = eng.runner.graph_runner, []
    replay = gr.replay
    gr.replay = lambda fb: replays.append(fb.batch_size) or replay(fb)
    outs = eng.generate(input_ids=prompts, sampling_params=sp)
    assert all(o["meta_info"]["cached_tokens"] >= 300 for o in outs)
    assert sum(len(p) for p in prompts) > eng.runner.max_total_tokens + 16  # (entries past round 8's bound)
    assert replays.count(16) >= 20 and gr.eager_over_bound == 0, replays  # (23 decode steps of all 16)
    err, agree = _oracle_error(eng, prompts, outs)
    noise = _vs_fp32("nanbeige", cfg, prompts[0] + outs[0]["output_ids"], attention_backend="torch_native",
                     disable_fused_kernels=True)[1]
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
def test_side_stream_engine_chunks_a_long_prompt_on(backend):
    """A prompt longer than ``chunked_prefill_size`` that arrives while requests decode, on an engine with side-stream
    prefill: its chunks take slot after slot with nothing else waiting (until round 8 its next chunk waited for
    another arrival or for every decoding request to end)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    cfg = _cfg("nanbeige")
    eng = strong_engine("nanbeige", cfg, **BF16, attention_backend=backend, disable_radix_cache=True,
                        max_running_requests=8, prefill_side_stream=True, chunked_prefill_size=64)
    sch, r = eng.scheduler, eng.runner
    assert sch._side is not None

    def req(i, prompt, n):
        return Req(rid=str(i), origin_input_ids=list(prompt), sampling_params=SamplingParams.from_dict(
            {"max_new_tokens": n, "temperature": 0.0}), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy)

    short = [req(i, p, 200) for i, p in enumerate(random_prompts(2, 20, 40, seed=5))]
    for q in short:
        sch.add_request(q)
    while len(sch.running) < 2:
        sch.step()
    long = req(9, random_prompts(1, 300, 300, seed=6)[0], 4)  # five chunks
    sch.add_request(long)
    steps = 0
    while not long.output_ids and steps < 200:
        sch.step()
        steps += 1
    assert long.output_ids and steps <= 30 and not any(q.finished for q in short), steps
    while sch.has_work():
        sch.step()
    sch.flush()
    assert long.finished and all(q.finished for q in short)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("radix", [False, True])
@pytest.mark.parametrize("arch", ["nanbeige", "dory"])
def test_decode_steps_run_beside_a_side_stream_prefill(arch, backend, radix):
    """``prefill_side_gate``: a decode step waits for a side-stream prefill only once the prompt
    has little work left by the graphs' timing; until then decode steps run beside it. With
    0 they do until that timed work is used up (the tiny model's prefills are short, so the
    default would hold back the first step): requests end and free rows and slots beside a
    prefill, and the outputs stay within the bf16 envelope of the uncached oracle."""
    cfg = _cfg(arch)
    prompts = random_prompts(12, 60, 250, seed=23)
    sp = {"max_new_tokens": 12, "temperature": 0.0, "return_logprob": True}
    noise = _vs_fp32(arch, cfg, prompts[0] + prompts[-1][:100], attention_backend="torch_native", disable_fused_kernels=True)[1]
    eng = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=not radix, max_running_requests=16,
                        prefill_side_stream=True, prefill_side_gate=0.0)
    sch, r = eng.scheduler, eng.runner
    assert r.graph_runner.cost and r.graph_runner.prefill_cost(len(prompts[2])) > 0
    outs = _arrive_while_decoding(eng, prompts, sp)
    # (with the prefix cache a prompt that shares its first tokens with an earlier one takes a slot)
    assert sch.num_side_prefills >= (5 if radix else len(prompts) - 2) and sch.num_side_overlaps > 0 and not sch._side_prefills
    assert r.req_to_token_pool.available_size() == r.req_to_token_pool.size
    err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)
    # None: every prompt holds back the first decode step launched after it
    first = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=not radix, max_running_requests=16,
                          prefill_side_stream=True, prefill_side_gate=None)
    _arrive_while_decoding(first, prompts, sp)
    assert first.scheduler.num_side_overlaps == 0 and first.scheduler.num_side_prefills >= (5 if radix else len(prompts) - 2)


def test_side_stream_prefill_default_follows_the_gpu():
    """Left to the GPU (``prefill_side_stream=None``, the default), side-stream prefill is on
    for compute capability 10.0 or newer (B200) and off otherwise (H200): no side stream, no
    second graph pool, the attention backend's single workspace."""
    eng = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, disable_radix_cache=True, max_running_requests=16)
    r, gr, be = eng.runner, eng.runner.graph_runner, eng.runner.attn_backend
    if gr is None or not gr.prefill_ok:
        pytest.skip("no prefill graphs with this attention backend")
    on = torch.cuda.get_device_capability(r.device)[0] >= 10
    assert eng.args.prefill_side_stream is None and r.prefill_side_stream is on
    assert (gr.side_stream is not None) is on and (eng.scheduler._side is not None) is on
    own = getattr(be, "pg_workspace", None)
    assert (gr.prefill_pool is not None) is on and (own is not None and own is not be.workspace) is on
    assert r._side_stream_summary() == ("on (by GPU)" if on else "off (by GPU)")


def test_mixed_graphs_default_follows_the_gpu():
    """Left to the GPU (``prefill_mixed_step=None``), mixed graphs are captured on compute
    capability 9 or newer wherever the scheduler does not use the side stream: on H200 for
    every model, on B200 not for a model the side stream takes (Nanbeige here)."""
    eng = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, disable_radix_cache=True, max_running_requests=16)
    r, gr = eng.runner, eng.runner.graph_runner
    if gr is None or not gr.prefill_ok or not getattr(r.attn_backend, "supports_mixed_graph", False):
        pytest.skip("no prefill or mixed graphs with this attention backend")
    on = torch.cuda.get_device_capability(r.device)[0] >= 9 and not r.prefill_side_stream
    assert eng.args.prefill_mixed_step is None and r.mixed_graphs is on and gr.mixed_ok is on
    assert (eng.scheduler._mixed is gr) is on and (len(gr.mixed_graphs) > 0) is on


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ARCHS)
def test_prefill_graph_beside_decode_graphs_is_bit_identical(arch, backend):
    """A prefill graph replayed on the side stream while decode graphs replay on the main one
    gives the logits it gives alone, and so do the decode graphs: the two kinds of graph share
    neither a memory pool nor a capture stream."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, sort_by_depth
    from simpleloop.model_executor.forward_batch import ForwardMode

    eng = strong_engine(arch, _cfg(arch), **BF16, attention_backend=backend, disable_radix_cache=True,
                        max_running_requests=16, prefill_side_stream=True)
    sch, r = eng.scheduler, eng.runner
    gr = r.graph_runner
    assert gr.side_stream is not None

    def req(rid, prompt):
        return Req(rid=rid, origin_input_ids=list(prompt), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict({"max_new_tokens": 64, "temperature": 0.0}))

    prompts = random_prompts(7, 60, 160, seed=23)
    for i, p in enumerate(prompts[:6]):
        sch.add_request(req(f"d{i}", p))
    for _ in range(4):
        sch.step()
    sch.flush()
    running = sort_by_depth([q for q in sch.running if not q.finished])
    assert len(running) == 6
    fb_d = build_forward_batch(r, ForwardMode.DECODE, running, [[q.output_ids[-1]] for q in running])
    new = req("p", prompts[6])
    assert sch._init_req_memory(new)
    fb_p = build_forward_batch(r, ForwardMode.EXTEND, [new], [new.fill_ids])
    assert gr.can_run(fb_d) and gr.can_run_prefill(fb_p)
    ref_d, ref_p = r.forward(fb_d).clone(), r.forward(fb_p).clone()
    assert torch.equal(r.forward(fb_d), ref_d) and torch.equal(r.forward(fb_p), ref_p)  # (replays repeat exactly)
    for first in ("prefill", "decode"):
        for _ in range(3):
            torch.cuda.synchronize()
            outs = [r.forward(fb_d).clone()] if first == "decode" else []
            with torch.cuda.stream(gr.side_stream):
                got_p = r.forward(fb_p).clone()
            outs += [r.forward(fb_d).clone() for _ in range(4)]
            torch.cuda.synchronize()
            assert torch.equal(got_p, ref_p), first
            assert all(torch.equal(o, ref_d) for o in outs), first


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["nanbeige", "dory"])
def test_prefill_graph_beside_decode_graphs_at_long_contexts(arch, backend):
    """The largest decode batch the side stream runs beside (32 requests) at contexts of several
    thousand keys, where the attention kernels split the keys and use their scratch buffers,
    and a prefill graph of 3000-4000 tokens beside it: the logits of both equal the serial
    run's bit for bit. The prefill graphs' attention has scratch memory of its own."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, sort_by_depth
    from simpleloop.model_executor.forward_batch import ForwardMode

    eng = strong_engine(arch, _cfg(arch), **BF16, attention_backend=backend, disable_radix_cache=True,
                        max_running_requests=32, max_context_len=8192, max_total_tokens=160_000,
                        prefill_side_stream=True)
    sch, r = eng.scheduler, eng.runner
    gr, be = r.graph_runner, r.attn_backend
    assert gr.side_stream is not None and eng.args.prefill_side_max_running == 32
    assert be.pg_workspace is not None and be.pg_workspace is not be.workspace

    def req(rid, prompt):
        return Req(rid=rid, origin_input_ids=list(prompt), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                   sampling_params=SamplingParams.from_dict({"max_new_tokens": 64, "temperature": 0.0}))

    prompts = random_prompts(33, 3000, 4000, seed=29)
    for i, p in enumerate(prompts[:32]):
        sch.add_request(req(f"d{i}", p))
    while sch.waiting or sch.chunked_req is not None or len(sch.running) < 32:
        sch.step()
    for _ in range(3):
        sch.step()
    sch.flush()
    running = sort_by_depth([q for q in sch.running if not q.finished])
    assert len(running) == 32 and min(len(q.fill_ids) for q in running) >= 3000
    fb_d = build_forward_batch(r, ForwardMode.DECODE, running, [[q.output_ids[-1]] for q in running])
    new = req("p", prompts[32])
    assert sch._init_req_memory(new)
    fb_p = build_forward_batch(r, ForwardMode.EXTEND, [new], [new.fill_ids])
    assert gr.can_run(fb_d) and gr.can_run_prefill(fb_p)
    ref_d, ref_p = r.forward(fb_d).clone(), r.forward(fb_p).clone()
    assert torch.equal(r.forward(fb_d), ref_d) and torch.equal(r.forward(fb_p), ref_p)  # (the serial run repeats)
    for first in ("prefill", "decode"):
        for _ in range(3):
            torch.cuda.synchronize()
            outs = [r.forward(fb_d).clone()] if first == "decode" else []
            with torch.cuda.stream(gr.side_stream):
                got_p = r.forward(fb_p).clone()
            outs += [r.forward(fb_d).clone() for _ in range(4)]
            torch.cuda.synchronize()
            assert torch.equal(got_p, ref_p), first
            assert all(torch.equal(o, ref_d) for o in outs), first


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("radix", [False, True])
@pytest.mark.parametrize("first", [3, 1])
@pytest.mark.parametrize("arch", ["nanbeige", "dory"])
def test_side_stream_prefill_reuses_rows_and_slots(arch, backend, radix, first):
    """Short requests end while others arrive: a request row and its token slots are released
    and handed to a side-stream prefill at once, also while the release's device work is
    still queued behind a decode step. Nothing is lost or handed out twice, and the outputs
    stay within the bf16 envelope of the uncached oracle. With the prefix cache, half of the
    arrivals repeat an earlier prompt: those are cache hits, which take a slot instead.
    ``first`` = 1: requests of one to five tokens, which end with their first token, or
    with the token of the decode step they joined behind their prefill, or a step later."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    cfg = _cfg(arch)  # (dory: sliding-window layers, whose rows are freed as the window moves)
    fresh = random_prompts(40, 20, 90, seed=19)
    prompts = [fresh[i // 2] if radix and i % 2 else fresh[i] for i in range(40)]
    noise = _vs_fp32(arch, cfg, fresh[0] + fresh[-1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    eng = strong_engine(arch, cfg, **BF16, attention_backend=backend, disable_radix_cache=not radix,
                        max_running_requests=6, max_total_tokens=2048, prefill_side_stream=True)
    sch, r = eng.scheduler, eng.runner
    assert sch._side is not None
    reqs = [Req(rid=str(i), origin_input_ids=list(p), num_loops=r.default_loops, kv_policy=r.runtime.kv_policy,
                sampling_params=SamplingParams.from_dict({"max_new_tokens": first + i % 5, "temperature": 0.0, "return_logprob": True}))
            for i, p in enumerate(prompts)]
    sch.add_request(reqs[0]), sch.add_request(reqs[1])
    sch.step()
    for q in reqs[2:]:  # one arrival per step, while earlier requests end
        sch.add_request(q)
        sch.step()
    while sch.has_work():
        sch.step()
    sch.flush()
    assert all(q.finished and 1 <= len(q.output_ids) <= first + i % 5 for i, q in enumerate(reqs))
    assert sch.num_side_prefills >= (8 if radix else 20) and sch.num_retractions == 0
    assert sch.num_side_joins > 0 and not sch._first_pending
    assert r.req_to_token_pool.available_size() == r.req_to_token_pool.size
    cached = sch.tree_cache.total_size() if radix else 0
    assert r.token_allocator.available_size() + cached == r.max_total_tokens
    for g in range(1, len(r.allocators)):  # windowed families: free, or held by the cache
        held = sch.tree_cache.window_size(g) if radix else 0
        assert r.allocators[g].available_size() + held == r.family_capacity[g], g
    err, agree = _oracle_error(eng, prompts, [eng._output(q) for q in reqs])
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)


@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_mixed_depth_batch_on_flashinfer(arch):
    """Shallow requests run on depth-prefix views; shared eager wrappers must be
    re-planned when the full batch comes back (Dory's coda attends after the loops)."""
    prompts = random_prompts(3, 6, 18, seed=21)
    sp = [{"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in (3, 1, 2)]
    _serving_envelope(arch, _cfg(arch), prompts, sp, max_loops=3)


# ------------------------------------------- depth graphs (decode batches that mix depths)
def _depth_runs(arch, backend, depths, prompts, new=8, **kw):
    """Greedy outputs of one batch with per-request ``depths``, eagerly (prefix views) and with CUDA
    graphs (depth graphs): [(engine, outputs)] in that order."""
    sp = [{"max_new_tokens": new, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in depths]
    runs = []
    for disable in (True, False):
        e = strong_engine(arch, _cfg(arch), disable_cuda_graph=disable, attention_backend=backend,
                          max_loops=max(depths), **BF16, **kw)
        runs.append((e, e.generate(input_ids=prompts, sampling_params=sp)))
    return runs


def _same_tokens(eager, graph):
    for a, b in zip(eager, graph):
        assert a["output_ids"] == b["output_ids"]
        diff = max(abs(x - y) for x, y in zip(a["meta_info"]["output_token_logprobs"],
                                              b["meta_info"]["output_token_logprobs"]))
        assert diff < 2e-2


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_depth_graph_matches_eager_mixed_batch(arch, backend):
    """A decode batch of mixed depths replays a depth graph (every loop over every row, the rows of
    requests that have stopped masked) and gives the eager prefix views' tokens: 5 requests (padded to
    8), prompts longer than Dory's window, requests that end while others go on."""
    prompts = random_prompts(5, 6, 20, seed=31)
    depths = [3, 1, 2, 3, 1]
    (_, eager), (eng, graph) = _depth_runs(arch, backend, depths, prompts)
    gr = eng.runner.graph_runner
    assert gr.depth is not None and gr.depth.replays > 0 and any(d == 3 for _, d in gr.depth.graphs)
    _same_tokens(eager, graph)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_depth_graphs_captured_at_startup_without_warmup_runs(arch, backend, monkeypatch):
    """The depth graphs of every depth from the shallowest + 1 to max_loops are captured at start-up (round 8: of the
    default depth and of max_loops), without warm-up runs where a decode graph of their batch size exists (one with
    FlashInfer's per-loop wrappers): the same outputs, bit for bit, as graphs captured on first use after two warm-up
    runs."""
    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

    prompts = random_prompts(6, 6, 20, seed=34)
    sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in (3, 1, 2, 3, 2, 1)]
    # (no prefix cache: the second run's prompts would hit it and take another prefill path)
    eng = strong_engine(arch, _cfg(arch), attention_backend=backend, max_loops=3, disable_radix_cache=True, **BF16)
    gr = eng.runner.graph_runner
    assert {(bs, d) for bs in gr.batch_sizes for d in (2, 3)} == set(gr.depth.graphs)
    first = eng.generate(input_ids=prompts, sampling_params=sp)
    gr.depth.graphs.clear()
    monkeypatch.setattr(CudaGraphRunner, "warmups_for", staticmethod(lambda depth, captured: 2))
    again = eng.generate(input_ids=prompts, sampling_params=sp)
    assert gr.depth.graphs and gr.depth.replays > 0
    for a, b in zip(first, again):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_graphs_captured_after_one_warm_up_run(arch, backend, monkeypatch):
    """Each start-up capture whose shapes no earlier graph ran follows one eager run (``CAPTURE_WARMUPS``): every GEMM
    shape of the decode, prefill and mixed graphs is decided before its capture (none first met inside one), and the
    outputs are bit for bit those of an engine whose captures each followed two runs."""
    from simpleloop.kernels import gemm
    from simpleloop.model_executor import cuda_graph_runner as cgr

    for name in ("_CHOICE", "_DECODE", "_BUCKET", "_PREFILL"):  # (decided anew by this test's first engine)
        monkeypatch.setattr(gemm, name, {})
    monkeypatch.setattr(gemm, "UNTIMED_IN_CAPTURE", set())
    assert cgr.CAPTURE_WARMUPS == 1
    kw = dict(attention_backend=backend, disable_radix_cache=True, max_running_requests=16, prefill_side_stream=False,
              prefill_mixed_share=1e9, prefill_mixed_step=True, max_loops=3)
    sp = {"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True}
    runs = []
    for warmups in (1, 2):
        monkeypatch.setattr(cgr, "CAPTURE_WARMUPS", warmups)
        eng = strong_engine(arch, _cfg(arch), **BF16, **kw)
        gr = eng.runner.graph_runner
        assert gr.mixed_ok and gr.prefill_ok
        outs = [eng.generate(input_ids=p, sampling_params=sp) for p in random_prompts(3, 5, 150, seed=41)]  # prefill graphs
        outs += _arrive_while_decoding(eng, random_prompts(5, 5, 150, seed=42), sp)  # mixed graphs
        outs += eng.generate(input_ids=random_prompts(9, 5, 60, seed=43), sampling_params=sp)  # decode graphs
        assert gr.prefill_replays >= 3 and gr.mixed_replays >= 3
        assert not gemm.UNTIMED_IN_CAPTURE, sorted(gemm.UNTIMED_IN_CAPTURE)
        runs.append(outs)
        del eng, gr
    for a, b in zip(*runs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_depth_graph_keeps_shared_kv_of_stopped_requests(arch, backend):
    """kv_policy="last_loop": the loops of a layer share one KV slot, so a row that runs on in a depth
    graph after its request's depth must write the dummy row, not that slot (its next tokens read it)."""
    prompts = random_prompts(4, 6, 20, seed=32)
    depths = [3, 2, 1, 1]
    (_, eager), (eng, graph) = _depth_runs(arch, backend, depths, prompts, new=10, kv_policy="last_loop")
    assert eng.runner.graph_runner.depth.replays > 0
    _same_tokens(eager, graph)


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_graphs_of_another_depth_without_warmup_runs(arch, backend, monkeypatch):
    """Decode and prefill graphs of another depth than the server's, captured on first use where a graph of the same size
    exists at the default depth (its kernels and GEMM shapes are those of every loop), take no warm-up runs, and the decode
    graphs write their logits into the default depth's output of their size: the outputs are bit for bit those of graphs
    captured after two warm-up runs with outputs of their own. (No stand-ins: a uniform batch of depth 1 would replay a
    deeper depth graph until its capture pays, ``depth_graph.STAND_IN``; the captures are this test's subject.)"""
    from simpleloop.model_executor import depth_graph
    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

    monkeypatch.setattr(depth_graph, "STAND_IN", False)
    prompts = random_prompts(5, 6, 20, seed=36)
    eng = strong_engine(arch, _cfg(arch), attention_backend=backend, max_loops=3, disable_radix_cache=True, **BF16)
    gr, depth = eng.runner.graph_runner, 3 if eng.runner.default_loops != 3 else 1
    sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": depth} for _ in prompts]
    capture_one, rule = CudaGraphRunner._capture_one, CudaGraphRunner.warmups_for
    calls, warmups = [], []
    runs = []
    for old_way in (False, True):
        for key in [k for k in gr.graphs if k[1] == depth]:
            del gr.graphs[key]
        for key in [k for k in gr.prefill_graphs if k[1] == depth]:
            del gr.prefill_graphs[key]
        if gr.depth is not None:  # (a uniform batch would replay a depth graph of its depth: here the decode graph)
            for key in [k for k in gr.depth.graphs if k[1] == depth]:
                del gr.depth.graphs[key]
        if old_way:
            monkeypatch.setattr(CudaGraphRunner, "warmups_for", staticmethod(lambda depth, captured: 2))
            monkeypatch.setattr(CudaGraphRunner, "_capture_one", lambda self, *a, into=None: capture_one(self, *a))
        else:
            monkeypatch.setattr(CudaGraphRunner, "warmups_for",
                                staticmethod(lambda depth, captured: warmups.append(rule(depth, captured)) or warmups[-1]))
            monkeypatch.setattr(CudaGraphRunner, "_capture_one", lambda self, *a, into=None: calls.append(into) or capture_one(self, *a, into=into))
        # (one prompt alone replays a prefill graph; the batch, a decode graph of 8 rows)
        alone = [eng.generate(input_ids=[p], sampling_params=[q])[0] for p, q in zip(prompts[:2], sp)]
        runs.append(alone + eng.generate(input_ids=prompts, sampling_params=sp))
        assert any(k[1] == depth for k in gr.graphs) and any(k[1] == depth for k in gr.prefill_graphs)
    assert calls and all(into is not None for into in calls) and warmups and not any(warmups)
    for a, b in zip(*runs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_uniform_batch_replays_the_depth_graph_of_its_depth(arch, backend, monkeypatch):
    """A batch of one depth without a decode graph of its size and depth, where a depth graph of both was captured at
    start-up (max_loops), replays that depth graph instead of capturing a decode graph: the decode graph's tokens and
    log-probabilities, bit for bit. (Default depth 2: Ouro's own default is its deepest, whose decode graphs exist.)"""
    from simpleloop.model_executor import cuda_graph_runner as cgr

    prompts = random_prompts(5, 6, 20, seed=38)
    runs = []
    for reuse in (True, False):
        monkeypatch.setattr(cgr, "UNIFORM_ON_DEPTH_GRAPHS", reuse)
        eng = strong_engine(arch, _cfg(arch), attention_backend=backend, num_loops=2, max_loops=3,
                            disable_radix_cache=True, **BF16)
        gr = eng.runner.graph_runner
        assert eng.runner.default_loops == 2 and not any(k[1] == 3 for k in gr.graphs) and (8, 3) in gr.depth.graphs
        sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": 3} for _ in prompts]
        before = gr.depth.replays
        runs.append(eng.generate(input_ids=prompts, sampling_params=sp))
        assert (gr.depth.replays > before) == reuse and any(k[1] == 3 for k in gr.graphs) != reuse
        del eng
    for a, b in zip(*runs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_batches_without_their_graph_stand_in_a_deeper_one(arch, backend, monkeypatch):
    """Start-up of round 8 (``cuda_graph_other_depths=False``, default depth 3: depth graphs of depth 3 only): mixed
    batches whose deepest request runs 2 loops and uniform ones of depth 2 replay the depth graph of depth 3 of their
    size, its later loops masked with per-loop attention metadata for every loop of the graph (each row reads one key
    there), instead of capturing theirs (``depth_graph.STAND_IN``; uniform ones of depth 1 capture theirs at once,
    ``STAND_IN_MAX_RATIO``): the tokens and log-probabilities of the graphs captured for them on first use, bit for
    bit."""
    from simpleloop.model_executor import depth_graph

    prompts = random_prompts(5, 6, 20, seed=39)
    plans = [(2, 1, 2, 1, 1), (1,) * 5, (2,) * 5, (3, 1, 2, 1, 2)]
    outs = []
    for stand_in in (True, False):
        monkeypatch.setattr(depth_graph, "STAND_IN", stand_in)
        eng = strong_engine(arch, _cfg(arch), attention_backend=backend, num_loops=3, max_loops=3,
                            cuda_graph_other_depths=False, disable_radix_cache=True, **BF16)
        gr = eng.runner.graph_runner
        assert {d for _, d in gr.depth.graphs} == {3} and {d for _, d, _ in gr.graphs} == {3}
        # (the captures as start-up timed them, what a stand-in's own capture is priced by: each decode graph's but the
        # long-context ones, each depth graph's)
        assert set(gr.capture_times) == {(bs, d) for bs, d, long in gr.graphs if not long}
        assert set(gr.depth.capture_times) == set(gr.depth.graphs)
        assert all(t > 0 for t in (*gr.capture_times.values(), *gr.depth.capture_times.values()))
        res = []
        for depths in plans:
            sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in depths]
            res += eng.generate(input_ids=prompts, sampling_params=sp)
        captured = {d for _, d in gr.depth.graphs} | {d for _, d, _ in gr.graphs}
        stood = sum(n for (_, d, _), n in gr.depth.stand_ins.items() if d == 2)
        assert (captured, stood > 0) == (({1, 3}, True) if stand_in else ({1, 2, 3}, False)), (captured, gr.depth.stand_ins)
        outs.append(res)
        del eng
    for a, b in zip(*outs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_every_declared_depth_captured_at_startup(arch, backend):
    """``cuda_graph_all_depths``: requests of any depth (alone, uniform batches, mixed batches) capture nothing while
    serving (decode, prefill, depth, mixed or chunk graphs), and their outputs are bit for bit those of an engine that
    captures their graphs on first use."""
    prompts = random_prompts(6, 6, 20, seed=37)
    plans = [[d] * 6 for d in (1, 2, 3)] + [[3, 1, 2, 3, 2, 1], [2, 1, 2, 1, 1, 2]]
    outs = []
    for all_depths in (True, False):
        eng = strong_engine(arch, _cfg(arch), attention_backend=backend, max_loops=3, disable_radix_cache=True,
                            cuda_graph_all_depths=all_depths, **BF16)
        gr = eng.runner.graph_runner

        def captured():
            return (set(gr.graphs), set(gr.prefill_graphs), set(gr.depth.graphs), set(gr.mixed_graphs),
                    set(gr.chunk.graphs) if gr.chunk is not None else set(), set(gr.extend_graphs))

        before = captured()
        if all_depths:
            assert {(bs, d, False) for bs in gr.batch_sizes for d in (1, 2, 3)} <= before[0]
            assert {(n, d) for n in gr.prefill_buckets() for d in (1, 2, 3)} <= before[1]
            assert {(bs, d) for bs in gr.batch_sizes for d in (2, 3)} == before[2]
        res = []
        for depths in plans:
            sp = [{"max_new_tokens": 8, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in depths]
            res += [eng.generate(input_ids=[prompts[0]], sampling_params=[sp[0]])[0]]
            res += eng.generate(input_ids=prompts, sampling_params=sp)
        if all_depths:
            assert captured() == before
        outs.append(res)
        del eng
    for a, b in zip(*outs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_startup_captures_of_other_depths_follow_the_argument(arch):
    """By default start-up captures the prefill graphs of every declared depth (1-3 here) and the depth graphs of every
    depth above the shallowest; ``cuda_graph_other_depths=False``, and by default ``allow_untrained_loop_config``, keep
    round 8's start-up (the default depth's prefill graphs; depth graphs of the default depth and of max_loops), and
    ``cuda_graph_other_depths=True`` turns it back on there. Decode graphs: the default depth's either way."""
    cases = [  # (default depth, arguments, other depths at start-up)
        (2, {}, True), (2, {"cuda_graph_other_depths": False}, False), (2, {"allow_untrained_loop_config": True}, False),
        (2, {"allow_untrained_loop_config": True, "cuda_graph_other_depths": True}, True),
        (3, {}, True), (3, {"cuda_graph_other_depths": False}, False),
    ]
    for default, kw, on in cases:
        eng = strong_engine(arch, _cfg(arch), num_loops=default, max_loops=3, disable_radix_cache=True, **BF16, **kw)
        gr = eng.runner.graph_runner
        assert gr.other_depths == on, (default, kw)
        assert {d for _, d in gr.prefill_graphs} == ({1, 2, 3} if on else {default}), (default, kw)
        assert {d for _, d in gr.depth.graphs} == ({2, 3} if on else {default, 3}), (default, kw)
        assert {d for _, d, _ in gr.graphs} == {default}, (default, kw)
        del eng


def test_depth_graphs_turned_off(monkeypatch, caplog):
    """``SIMPLELOOP_DEPTH_GRAPHS=0``: no depth graphs, no start-up captures of other depths, and a set
    ``cuda_graph_all_depths`` says once that it does nothing."""
    monkeypatch.setenv("SIMPLELOOP_DEPTH_GRAPHS", "0")
    prompts = random_prompts(3, 6, 12, seed=33)
    with caplog.at_level("WARNING", logger="simpleloop.model_executor.depth_graph"):
        eng = strong_engine("ouro", _cfg("ouro"), max_loops=3, cuda_graph_all_depths=True, **BF16)
    gr = eng.runner.graph_runner
    assert gr.depth is None and not gr.other_depths
    assert {d for _, d in gr.prefill_graphs} <= {eng.runner.default_loops} and {d for _, d, _ in gr.graphs} == {3}
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "does nothing" in r.getMessage()]
    assert len(warned) == 1 and "SIMPLELOOP_DEPTH_GRAPHS=0" in warned[0], caplog.text
    sp = [{"max_new_tokens": 4, "temperature": 0.0, "num_loops": d} for d in (3, 1, 2)]
    assert all(len(o["output_ids"]) == 4 for o in eng.generate(input_ids=prompts, sampling_params=sp))


@pytest.mark.parametrize("arch", ["ouro", "dory"])
def test_flashinfer_eager_mixed_depths_with_the_device_behind(arch, monkeypatch):
    """Eager prefix views re-plan FlashInfer's shared eager wrappers inside one forward, and a plan reaches the device
    by an asynchronous copy from a pinned buffer that the next plan rewrites. With the device behind the host (a long
    kernel queued before every forward) a batch of several depths gives what it gives with the device idle."""
    prompts = random_prompts(5, 6, 20, seed=35)
    sp = [{"max_new_tokens": 6, "temperature": 0.0, "return_logprob": True, "num_loops": d} for d in (3, 1, 2, 3, 1)]
    eng = strong_engine(arch, _cfg(arch), disable_cuda_graph=True, attention_backend="flashinfer", max_loops=3,
                        disable_radix_cache=True, **BF16)
    idle = eng.generate(input_ids=prompts, sampling_params=sp)
    forward = eng.runner.forward

    def behind(fb, *a, **kw):
        torch.cuda._sleep(20_000_000)  # (tens of ms of spinning: the host plans every view meanwhile)
        return forward(fb, *a, **kw)

    monkeypatch.setattr(eng.runner, "forward", behind)
    lagged = eng.generate(input_ids=prompts, sampling_params=sp)
    for a, b in zip(idle, lagged):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


@pytest.mark.parametrize("arch", ARCHS)
def test_cuda_graph_decode_matches_eager(arch):
    cfg = _cfg(arch)
    prompts = random_prompts(5, 8, 20, seed=9)
    sp = {"max_new_tokens": 10, "temperature": 0.0, "return_logprob": True}
    runs = []
    for disable in (True, False):
        e = strong_engine(arch, cfg, disable_cuda_graph=disable, **BF16)
        runs.append(e.generate(input_ids=prompts, sampling_params=sp))
    for eager, graph in zip(*runs):
        assert eager["output_ids"] == graph["output_ids"]
        diff = max(abs(a - b) for a, b in zip(eager["meta_info"]["output_token_logprobs"],
                                              graph["meta_info"]["output_token_logprobs"]))
        assert diff < 2e-2


def test_decode_graphs_sharing_the_largest_logits_give_the_same_bits(monkeypatch):
    """Decode graphs past ``OWN_LOGITS_MAX_BS`` write their logits into the largest graph's output: the same tokens and
    log-probabilities, bit for bit, as graphs with outputs of their own, batch sizes stepping down as requests end; sampled
    requests (temperature 0.8) among greedy ones draw the same tokens (the engines' seed is the same)."""
    from simpleloop.model_executor import cuda_graph_runner as CG

    arch = ARCHS[0]
    prompts = random_prompts(20, 6, 16, seed=3)
    sp = [{"max_new_tokens": 4 + 2 * i, "temperature": 0.8 if i % 2 else 0.0, "return_logprob": True} for i in range(20)]
    runs = []
    for own in (10**9, 8):
        monkeypatch.setattr(CG, "OWN_LOGITS_MAX_BS", own)
        e = strong_engine(arch, _cfg(arch), max_running_requests=32, cuda_graph_max_bs=32, **BF16)
        g, d = e.runner.graph_runner, e.runner.default_loops
        shared = g.graphs[(24, d, False)][1].data_ptr() == g.graphs[(32, d, False)][1].data_ptr()
        assert shared == (own == 8) and g.graphs[(8, d, False)][1].data_ptr() != g.graphs[(32, d, False)][1].data_ptr()
        runs.append(e.generate(input_ids=prompts, sampling_params=sp))
    for a, b in zip(*runs):
        assert a["output_ids"] == b["output_ids"]
        assert a["meta_info"]["output_token_logprobs"] == b["meta_info"]["output_token_logprobs"]


# ------------------------------------------------------ Inkling Triton kernels
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("window", [None, 5])
def test_rel_bias_attention_triton_matches_reference(dtype, decode, window):
    from simpleloop.attention.rel_bias_attention import rel_bias_attention
    from simpleloop.loop.cache_layout import CacheLayout, KVSlotSpec
    from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode

    h, hkv, d, dr, extent = 6, 2, 64, 4, 9  # extent shorter than the longer requests
    torch.manual_seed(0)
    layout = CacheLayout("test")
    slot = layout.add_slot(KVSlotSpec(hkv, d, sliding_window=window), "s")
    layout.bind(0, 0, slot)
    runner = _fake_runner(layout, torch.nn.Identity(), 300, dtype)
    for buf in runner.kv_pool.k_buffers + runner.kv_pool.v_buffers:
        buf.normal_()
    prefix, ext = ([0, 14, 40], [1, 1, 1]) if decode else ([0, 7, 30], [23, 1, 70])
    seq = [p + e for p, e in zip(prefix, ext)]
    slots = torch.randperm(300)[: sum(seq)] + 1
    rows, loc, off = runner.req_to_token_pool.req_to_token, [], 0
    for i, n in enumerate(seq):
        rows[i, :n] = slots[off : off + n].cuda()
        loc.append(rows[i, prefix[i] : n])
        off += n
    loc, t = torch.cat(loc), sum(ext)
    pos = torch.cat([torch.arange(p, s) for p, s in zip(prefix, seq)]).cuda()
    q = torch.randn(t, h * d, device="cuda", dtype=dtype)
    k, v = torch.randn(t, hkv * d, device="cuda", dtype=dtype), torch.randn(t, hkv * d, device="cuda", dtype=dtype)
    rel = torch.randn(t, h, dr, device="cuda", dtype=dtype)
    proj = torch.randn(dr, extent, device="cuda", dtype=dtype)
    sinks = torch.randn(t, h, device="cuda", dtype=dtype)
    from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

    backend = RelBiasAttnBackend(runner)
    outs = []
    for fused in (False, True):
        set_fused_kernels(fused)
        fb = ForwardBatch(
            ForwardMode.DECODE if decode else ForwardMode.EXTEND, torch.zeros(t, dtype=torch.long, device="cuda"),
            pos, loc, [0, 1, 2], seq, ext, [1, 1, 1], runner.req_to_token_pool, runner.kv_pool, backend, layout,
        )
        backend.init_forward_metadata(fb)
        assert (fb.attn_metadata is not None) == fused  # fused: Triton kernel with the backend's tables
        with torch.no_grad():
            outs.append(rel_bias_attention(q, k, v, fb, slot, num_heads=h, num_kv_heads=hkv, head_dim=d,
                                           scale=d**-0.5, window=window, rel_states=rel, rel_proj=proj, sinks=sinks))
    assert _rel(outs[1], outs[0]) < (1e-4 if dtype == torch.float32 else 2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens", [3, 300])
def test_fused_moe_matches_reference(dtype, tokens):
    from simpleloop.kernels.fused_moe_triton import fused_experts
    from simpleloop.layers.moe import experts_reference, sigmoid_topk_route

    torch.manual_seed(0)
    e, hid, inter, top_k = 16, 128, 64, 4
    x = torch.randn(tokens, hid, device="cuda", dtype=dtype)
    w13 = torch.randn(e, 2 * inter, hid, device="cuda", dtype=dtype) * 0.1
    w2 = torch.randn(e, hid, inter, device="cuda", dtype=dtype) * 0.1
    gate = torch.randn(e, hid, device="cuda") * 0.3
    ids, w = sigmoid_topk_route(x, gate, None, top_k, 2.0)

    def act(gu):
        g, u = gu.float().chunk(2, -1)
        return (torch.nn.functional.silu(g) * u).to(gu.dtype)

    with torch.no_grad():
        ref = experts_reference(x, ids, w, w13, w2, act)
        got = fused_experts(x, ids, w, w13, w2, act)
    assert _rel(got, ref) < (1e-4 if dtype == torch.float32 else 2e-2)


def test_triton_silu_and_mul_is_bit_identical_to_flashinfer():
    """``triton_ops.silu_and_mul`` issues FlashInfer's fast-math instructions: equal bits for
    every bf16 gate (NaN, Inf and denormals included) times several ups, and on random rows."""
    from flashinfer.activation import silu_and_mul as fi_silu

    from simpleloop.kernels.triton_ops import silu_and_mul

    gates = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    for up in (1.0, -0.5, 3.0, 1e-3, 1e30, float("inf"), 0.0):
        x = torch.cat([gates, torch.full_like(gates, up)]).view(1, -1)
        a, b = fi_silu(x), silu_and_mul(x)
        same = (a.view(torch.int16) == b.view(torch.int16)) | (torch.isnan(a.float()) & torch.isnan(b.float()))
        assert bool(same.all()), (up, int((~same).sum()))
    g = torch.Generator(device="cuda").manual_seed(2)
    for d, t in ((10752, 64), (7168, 33), (5632, 1), (27648, 16)):
        x = (torch.randn(t, 2 * d, device="cuda", generator=g) * 3).bfloat16()
        assert torch.equal(fi_silu(x).view(torch.int16), silu_and_mul(x).view(torch.int16))


# ------------------------------------------------------------- the kernel cache
def _fresh_gemm(monkeypatch):
    """kernels/gemm.py as a new process finds it: no choices, no cache file read yet."""
    from simpleloop.kernels import gemm

    monkeypatch.setattr(gemm, "_CHOICE", {})
    monkeypatch.setattr(gemm, "_FILES", {})
    monkeypatch.setattr(gemm, "STATS", {"timed": 0, "timed_seconds": 0.0, "cached": 0, "rejected": 0})
    # (without the cuBLASLt candidate: TunableOp's results live in the process, a "second process" in this one
    # would find them there; test_a_second_process_reuses_a_cublaslt_pick runs two processes)
    monkeypatch.setattr(gemm, "_lt", lambda index: False)
    return gemm


# The three shapes of the cuBLASLt tests: (M, N, K).
_LT_SHAPES = ((16, 2048, 1024), (64, 6144, 2048), (128, 1024, 4096))

# Process 0: the names TunableOp gives the cuBLASLt candidates of the first shape (its verbose log, level 3, names every
# candidate it times or skips as slow), with the same algorithm count as kernels/gemm.py. They depend on cuBLASLt's
# heuristic only, not on any timing.
_LT_CANDIDATES = """
import json, os, sys
import torch
import torch.cuda.tunable as tunable
from simpleloop.kernels import gemm

tunable.set_filename(os.devnull, False)
tunable.set_cublaslt_requested_algo_count(gemm.LT_ALGOS)
tunable.set_max_tuning_iterations(1)
tunable.enable(True)
tunable.tuning_enable(True)
m, n, k = (int(v) for v in sys.argv[1:4])
x, w = torch.randn(m, k, device="cuda").bfloat16(), torch.randn(n, k, device="cuda").bfloat16()
with torch.no_grad():
    torch.nn.functional.linear(x, w)
torch.cuda.synchronize()
tunable.tuning_enable(False)
tunable.enable(False)
print(json.dumps({"results": [list(r) for r in tunable.get_results()]}))
"""

_LT_PROCESS = """
import contextlib, json, os, sys, tempfile
import torch
from simpleloop.kernels import gemm

real = gemm._tune
seed = json.loads(os.environ.get("LT_SEED") or "null")  # the first shape's pick: (op, params, algorithm)
pending = []
real_tunable = gemm._tunable


@contextlib.contextmanager
def seeded_tunable(tune):
    # TunableOp's tuning of the seeded shape "picks" the given algorithm: it is handed TunableOp as a result row (a results
    # file of its own format, with this process's validators) when the tuning starts, as if TunableOp's timing had chosen it
    with real_tunable(tune):
        if tune and pending:
            pending.clear()
            fd, tmp = tempfile.mkstemp(dir=os.environ["LT_SEED_DIR"], suffix=".csv")
            with os.fdopen(fd, "w") as f:
                f.writelines(f"Validator,{k},{v}\\n" for k, v in torch.cuda.tunable.get_validators())
                f.write(",".join(seed) + ",0.01\\n")
            assert torch.cuda.tunable.read_file(tmp), "TunableOp refused the seeded row"
            os.unlink(tmp)
        yield


def tune(x, w, times=None, lt_rows=None):  # cuBLASLt's pick wins wherever it is accurate: keeping it is the point
    times = {} if times is None else times
    if seed is not None and (x.shape[0], w.shape[0], w.shape[1]) == tuple(SHAPES[0]):
        pending.append(1)
    real(x, w, times, lt_rows)
    return "cublaslt" if isinstance(times.get("cublaslt"), float) else "cublas"


gemm._tune = tune
gemm._tunable = seeded_tunable
gemm._candidates = lambda index: ()
SHAPES = json.loads(os.environ["LT_SHAPES"])
g = torch.Generator(device="cuda").manual_seed(0)  # (the same inputs in both processes: timing draws numbers too)
inputs = [(torch.randn(m, k, device="cuda", generator=g).bfloat16(),
           (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16())
          for m, n, k in SHAPES]
outs = []
with torch.no_grad(), gemm.deferred_saves():
    for x, w in inputs:
        outs += [gemm.linear(x, w), gemm.linear(x, w)]  # (the first call chooses; the second runs the choice)
torch.save([o.cpu() for o in outs], sys.argv[1])
print(json.dumps({"stats": gemm.STATS, "choices": sorted(gemm.tuned_choices().values()),
                  "results": [list(r) for r in torch.cuda.tunable.get_results()]}))
"""


def _lt_candidate(tmp_path, env) -> tuple[str, str, str]:
    """(operator, parameters, algorithm) of a cuBLASLt algorithm for the first of ``_LT_SHAPES`` that is not cuBLAS's own:
    the first candidate TunableOp's verbose log names after "Default" (cuBLASLt's heuristic's first choice)."""
    import json
    import re
    import subprocess
    import sys

    script, log = tmp_path / "lt_candidates.py", tmp_path / "tunableop_verbose.log"
    script.write_text(_LT_CANDIDATES)
    (tmp_path / "probe").mkdir()
    res = subprocess.run([sys.executable, str(script), *map(str, _LT_SHAPES[0])], capture_output=True, text=True,
                         timeout=600, cwd=tmp_path / "probe",
                         env={**env, "PYTORCH_TUNABLEOP_VERBOSE": "3", "PYTORCH_TUNABLEOP_VERBOSE_FILENAME": str(log)})
    assert res.returncode == 0, res.stderr[-3000:]
    [[op, params, _, _]] = json.loads(res.stdout.strip().splitlines()[-1])["results"]
    text = (log.read_text() if log.exists() else "") + res.stderr + res.stdout
    names = re.findall(rf"instance id=\d+, {re.escape(op)}\({re.escape(params)}\) (\S+)", text)
    names = list(dict.fromkeys(n for n in names if n != "Default"))
    assert names, text[-3000:]
    return op, params, names[0]


def test_a_second_process_reuses_a_cublaslt_pick(tmp_path):
    """A process that picked cuBLASLt algorithms through TunableOp (forced to keep each accurate one) saves them with
    TunableOp's result rows; a second process takes every shape from the cache file without timing anything,
    TunableOp then has the same algorithms, and the outputs are the first process's, bit for bit. Neither process
    leaves a TunableOp file in its working directory or the cache directory.

    Whether TunableOp's timing picks another algorithm than cuBLAS's own ("Default") for these shapes depends on the GPU
    and the node (H200: Default for all three on some nodes, and then nothing was left to reuse). So TunableOp's pick for
    the first shape is given: a cuBLASLt candidate of TunableOp's own list for the shape (``_lt_candidate``), handed to
    TunableOp when its tuning of the shape starts; the other two are tuned as they come."""
    import json
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    (tmp_path / "cwd").mkdir()
    (tmp_path / "seed").mkdir()
    script = tmp_path / "lt_process.py"
    script.write_text(_LT_PROCESS)
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "SIMPLELOOP_CACHE_DIR": str(tmp_path / "cache"), "SIMPLELOOP_CUBLASLT_ALGOS": "1",
           "LT_SHAPES": json.dumps(_LT_SHAPES), "LT_SEED_DIR": str(tmp_path / "seed")}
    seed = _lt_candidate(tmp_path, env)

    def run(name, **extra):
        res = subprocess.run([sys.executable, str(script), str(tmp_path / f"{name}.pt")], capture_output=True, text=True,
                             timeout=600, cwd=tmp_path / "cwd", env={**env, **extra})
        assert res.returncode == 0, res.stderr[-3000:]
        return json.loads(res.stdout.strip().splitlines()[-1]), torch.load(tmp_path / f"{name}.pt")

    first, out1 = run("first", LT_SEED=json.dumps(seed))
    assert first["stats"]["timed"] == 3 and "cublaslt" in first["choices"], first
    assert [seed[0], seed[1], seed[2]] in [r[:3] for r in first["results"]], (seed, first["results"])
    [path] = tmp_path.glob("cache/gemm-*.json")
    records = json.loads(path.read_text())["records"]
    picks = [r["tunableop"]["results"] for r in records.values() if r["backend"] == "cublaslt"]
    assert len(picks) == first["choices"].count("cublaslt") and all(len(rows) == 1 for rows in picks)
    assert [seed[0], seed[1], seed[2]] in [rows[0][:3] for rows in picks], (seed, picks)
    second, out2 = run("second")
    assert second["stats"]["timed"] == 0 and second["stats"]["cached"] == 3 and second["stats"]["rejected"] == 0, second
    assert second["choices"] == first["choices"]
    have = {(op, params): algo for op, params, algo, _ in second["results"]}
    assert all(have.get((op, params)) == algo for [[op, params, algo, _]] in picks)
    assert all(torch.equal(a, b) for a, b in zip(out1, out2, strict=True))
    assert os.listdir(tmp_path / "cwd") == [] and not [p for p in os.listdir(tmp_path / "cache") if p.endswith(".csv")]
    assert os.listdir(tmp_path / "seed") == []


def test_gemm_choices_are_reused_from_the_cache_file(tmp_path, monkeypatch):
    """Decode-size GEMMs at real widths: the kernels a first process chose by timing (inside CUDA graphs) are saved
    at the end of its start-up; a second process takes every one of them from the file without timing anything, and
    runs the same kernels (the same outputs, bit for bit)."""
    monkeypatch.setenv("SIMPLELOOP_CACHE_DIR", str(tmp_path))
    gemm = _fresh_gemm(monkeypatch)
    torch.manual_seed(0)
    widths = [(2048, 1024), (6144, 2048), (1024, 4096)]
    ws = {nk: (torch.randn(*nk, device="cuda") * 0.02).to(torch.bfloat16) for nk in widths}
    xs = {m: torch.randn(m, 4096, device="cuda").to(torch.bfloat16) for m in (1, 3, 16, 32)}
    shapes = [(m, nk) for m in xs for nk in widths]

    def run():
        with torch.no_grad():
            return [gemm.linear(xs[m][:, : nk[1]].contiguous(), ws[nk]) for m, nk in shapes]

    with gemm.deferred_saves():
        first = run()
        assert gemm.cache_files() and not any(tmp_path.glob("gemm-*.json"))  # saved once, at the end
    assert gemm.STATS["timed"] == len(shapes) and len(list(tmp_path.glob("gemm-*.json"))) == 1
    choices = gemm.tuned_choices()
    gemm = _fresh_gemm(monkeypatch)
    second = run()
    assert gemm.STATS == {"timed": 0, "timed_seconds": 0.0, "cached": len(shapes), "rejected": 0}
    assert gemm.tuned_choices() == choices
    for a, b in zip(first, second):
        assert torch.equal(a, b)


def test_engine_chooses_the_lm_head_kernels_at_start_up(tmp_path, monkeypatch):
    """An engine whose eager prefills time new GEMM shapes (here: without CUDA graphs) chooses the LM head's kernel
    for 1 .. MAX_M rows at start-up, so an eager prefill of a few requests never times one while others decode; a
    second engine takes them from the cache. A one-device engine with graphs chooses the decode graphs' batch sizes
    only: its eager prefills' logits run cuBLAS for a row count not chosen yet, and time nothing (gemm.no_tuning)."""
    monkeypatch.setenv("SIMPLELOOP_CACHE_DIR", str(tmp_path))
    gemm = _fresh_gemm(monkeypatch)
    eng = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, max_running_requests=16, disable_cuda_graph=True)
    n, k = eng.runner.model.lm_head.weight.shape
    tuned = {(m, n_, k_) for m, n_, k_, _ in gemm.tuned_choices()}
    assert all((m, n, k) in tuned for m in range(1, gemm.MAX_M + 1))
    su = eng.runner.startup
    assert su["lm_head_shapes"] > 0 and su["gemm_timed"] == gemm.STATS["timed"] > 0
    assert eng.settings["small_m_gemm"].source == "measured" and "timed now" in eng.settings["small_m_gemm"].reason
    gemm = _fresh_gemm(monkeypatch)
    again = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, max_running_requests=16, disable_cuda_graph=True)
    assert gemm.STATS["timed"] == 0 and gemm.STATS["cached"] >= gemm.MAX_M
    assert again.runner.startup["gemm_cached"] == gemm.STATS["cached"]
    prompts = random_prompts(3, 4, 12, seed=3)
    sp = {"max_new_tokens": 6, "temperature": 0.0}
    assert [o["output_ids"] for o in eng.generate(input_ids=prompts, sampling_params=sp)] == \
        [o["output_ids"] for o in again.generate(input_ids=prompts, sampling_params=sp)]
    gemm = _fresh_gemm(monkeypatch)
    graphs = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, max_running_requests=16)
    tuned = {(m, n_, k_) for m, n_, k_, _ in gemm.tuned_choices()}
    assert graphs.runner.startup["lm_head_shapes"] == 0 and (3, n, k) not in tuned
    assert all((m, n, k) in tuned for m in graphs.runner.graph_runner.batch_sizes)
    timed = gemm.STATS["timed"]
    graphs.generate(input_ids=prompts, sampling_params=sp)  # (one eager prefill forward of 3 prompts: logits of 3 rows)
    assert gemm.STATS["timed"] == timed and (3, n, k) not in {(m, n_, k_) for m, n_, k_, _ in gemm.tuned_choices()}


def test_settings_report_on_the_gpu():
    """Who decided each setting on this GPU: with nothing measured (the suite's own cache), the rules."""
    from simpleloop.config import settings as ms

    eng = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, max_running_requests=16)
    s = eng.settings
    cap = torch.cuda.get_device_capability()
    assert s["prefill_side_stream"].source == "rule" and s["prefill_side_stream"].value is (cap[0] >= 10)
    assert s["chunked_prefill_size"].source == "rule" and s["chunked_prefill_size"].value == (16384 if cap[0] >= 10 else 8192)
    assert s["attention_backend"].source == "rule" and f"{cap[0]}.{cap[1]}" in s["attention_backend"].reason
    assert s["cuda_graph_max_bs"].value == 16 and set(s) <= set(ms.BY_NAME)
    eng = strong_engine("nanbeige", _cfg("nanbeige"), **BF16, max_running_requests=16, speculative_algorithm="ngram")
    d = eng.settings["prefill_side_stream"]
    assert d.value is False and (d.source == "fixed" and "speculative" in d.reason or cap[0] < 10)
    assert eng.settings["prefill_mixed_step"].value is False and eng.settings["prefill_mixed_step"].source == "fixed"


# prefill-sized shapes for the pruned last layer: products of 2048+ rows over these widths do not split K
PRUNE_SHAPES = dict(hidden_size=3072, intermediate_size=8192, head_dim=128, num_attention_heads=24,
                    num_key_value_heads=8, max_position_embeddings=4096)


@pytest.mark.parametrize("arch", ["nanbeige", "iquest", "dory"])
def test_pruned_final_layer_gives_the_full_forwards_bits(arch, monkeypatch):
    """A prefill forward of 2048+ tokens runs the last layer's o_proj / MLP on the LM head's rows only
    (model_executor/prune.py): every LM-head input and every first token equal the unpruned forward's bit for bit,
    for one prompt and for several (with and without cached prefixes elsewhere in the batch), and the pruned
    path was taken; shorter forwards keep the full layer."""
    from simpleloop.model_executor import prune

    cfg = CONFIGS[arch](**PRUNE_SHAPES)
    prompts = random_prompts(3, 700, 1100, seed=5) + [random_prompts(1, 2100, 2100, seed=6)[0]]
    one = {"max_new_tokens": 2, "temperature": 0.0}
    runs = {}
    for on in (False, True):
        monkeypatch.setattr(prune, "ENABLED", on)
        eng = strong_engine(arch, cfg, **BF16, disable_radix_cache=True, disable_cuda_graph=True,
                            max_total_tokens=16384, chunked_prefill_size=8192)
        assert eng.runner.prune_final is on, eng.runner.settings["prune_final_layer"]
        # (B200: the pruned layer's attention on the kept rows' query blocks, trtllm_backend.forward_kept)
        kept_attn = on and eng.runner.attn_backend_name == "trtllm" and eng.runner.model.prunes_final_attention
        assert eng.runner.prune_attention is kept_attn, eng.runner.settings["prune_final_attention"]
        calls, rows, model = [], [], eng.runner.model
        real_logits, real_rows = model.compute_logits, prune.rows_linear

        def logits(h, real=real_logits):
            rows.append(h.detach().clone())
            return real(h)

        def counted(x, module, real=real_rows):
            calls.append(x.shape[0])
            return real(x, module)

        model.compute_logits = logits
        monkeypatch.setattr(prune, "rows_linear", counted)
        outs = [eng.generate(input_ids=prompts, sampling_params=one),  # one forward of 3 prompts + the long one
                eng.generate(input_ids=prompts[3], sampling_params=one),  # one prompt of 2100 tokens
                eng.generate(input_ids=prompts[0], sampling_params=one)]  # below prune.MIN_TOKENS: the full layer
        runs[on] = (rows, [[o["output_ids"] for o in (x if isinstance(x, list) else [x])] for x in outs], calls)
        monkeypatch.setattr(prune, "rows_linear", real_rows)
        del eng, model
        torch.cuda.empty_cache()
    (rows0, ids0, calls0), (rows1, ids1, calls1) = runs[False], runs[True]
    # o_proj, gate_up and down (Dory: and the output gate) on the kept rows: the 4 prompts' forward(s) of 2048+
    # tokens, then the long prompt's 1 row
    n = 4 if arch == "dory" else 3
    assert not calls0 and len(calls1) % n == 0 and len(calls1) >= 2 * n and calls1[-n:] == [1] * n, calls1
    assert ids0 == ids1
    assert len(rows0) == len(rows1)
    for a, b in zip(rows0, rows1):  # (bits: the random weights may make some values inf)
        assert a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.skipif(not _trtllm_available(), reason="trtllm-gen needs sm100")
@pytest.mark.parametrize("heads,page", [(24, 64), (48, 64), (40, 16)])
def test_kept_rows_attention_gives_the_whole_calls_bits(heads, page, monkeypatch):
    """trtllm's context kernel on each request's last block of 256 queries gives the last rows the whole call's bits
    (``kept_rows_exact``, the start-up check of the pruned layer's attention), and the check refuses a call whose
    rows differ in one bit."""
    import flashinfer.prefill

    from simpleloop.attention.trtllm_backend import kept_rows_exact

    dev = torch.device("cuda")
    ok, why = kept_rows_exact(heads, 8, 128, page, dev)
    assert ok, why
    real = flashinfer.prefill.trtllm_batch_context_with_kv_cache

    def off_by_one(q, *args, **kw):
        out = real(q, *args, **kw)
        if q.shape[0] < 1024:  # (the block calls)
            out.view(torch.int16)[-1, 0, 0] += 1
        return out

    monkeypatch.setattr(flashinfer.prefill, "trtllm_batch_context_with_kv_cache", off_by_one)
    ok, why = kept_rows_exact(heads, 8, 128, page, dev)
    assert not ok and "differ" in why


@pytest.mark.skipif(not _trtllm_available(), reason="trtllm-gen needs sm100")
def test_pruned_layer_attends_for_the_kept_rows_alone(monkeypatch):
    """On trtllm the pruned final layer's attention runs the context kernel on the kept rows' query blocks only
    (one call per pruned forward, with fewer query rows than the forward), chunked prompts and prompts behind cached
    prefixes included, and every LM-head input and first token equal those of the engine with
    ``SIMPLELOOP_PRUNE_ATTN=0`` bit for bit."""
    from simpleloop.attention import trtllm_backend
    from simpleloop.model_executor import prune

    cfg = CONFIGS["nanbeige"](**PRUNE_SHAPES)
    base = random_prompts(1, 3000, 3000, seed=21)[0]
    batches = [random_prompts(3, 700, 1100, seed=22) + random_prompts(1, 2100, 2100, seed=23),
               random_prompts(1, 4000, 4000, seed=24),  # chunked: forwards of 2048 + 1952 tokens
               [base], [base[:1500] + random_prompts(1, 2500, 2500, seed=25)[0]]]  # 2500+ tokens behind a cached prefix
    sp = {"max_new_tokens": 2, "temperature": 0.0}
    runs = {}
    for on in (False, True):
        monkeypatch.setattr(prune, "ATTENTION", on)
        eng = strong_engine("nanbeige", cfg, **BF16, attention_backend="trtllm", disable_cuda_graph=True,
                            max_total_tokens=16384, chunked_prefill_size=2048)
        assert eng.runner.prune_final and eng.runner.prune_attention is on
        rows, kept, model = [], [], eng.runner.model
        real_logits, real_meta = model.compute_logits, trtllm_backend.TrtllmAttnBackend._kept_meta

        def logits(h, real=real_logits):
            rows.append(h.detach().clone())
            return real(h)

        def meta(self, fb, md, real=real_meta):
            got = real(self, fb, md)
            kept.append((fb.num_tokens, got[1].shape[0]))
            return got

        model.compute_logits = logits
        monkeypatch.setattr(trtllm_backend.TrtllmAttnBackend, "_kept_meta", meta)
        ids = [[o["output_ids"] for o in eng.generate(input_ids=b, sampling_params=sp)] for b in batches]
        runs[on] = (rows, ids, kept)
        monkeypatch.setattr(trtllm_backend.TrtllmAttnBackend, "_kept_meta", real_meta)
        del eng, model
        torch.cuda.empty_cache()
    (rows0, ids0, kept0), (rows1, ids1, kept1) = runs[False], runs[True]
    assert not kept0 and len(kept1) >= 5 and all(q < t for t, q in kept1), kept1
    assert ids0 == ids1 and len(rows0) == len(rows1)
    for a, b in zip(rows0, rows1):
        assert a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_prune_check_refuses_a_product_with_other_bits(monkeypatch):
    """prune.check compares the kept rows' product with the full forward's bit for bit: a product that differs
    in the last bit of one value turns pruning off."""
    from simpleloop.kernels import cublaslt
    from simpleloop.model_executor import prune

    dev = torch.device("cuda")
    ok, why = prune.check([(3072, 3072)], 3072, 1024, 1e-6, dev, (2048,))
    assert ok, why
    real = cublaslt.linear

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    ok, why = prune.check([(3072, 3072)], 3072, 1024, 1e-6, dev, (2048,))
    assert not ok and "GEMM" in why


def test_prefill_algorithms_keep_cublas_bits(monkeypatch):
    """kernels/gemm.PREFILL_ALGOS: a prefill-sized product of a listed shape runs the listed cuBLASLt algorithm (here
    the heuristic's first one without split K for the shape) with cuBLAS's bits, at every row count from
    PREFILL_MIN_M on; an algorithm whose first product differs from cuBLAS's in one bit is not taken."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (n, k) = torch.device("cuda"), (3072, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, 8192, n, k).config)
    table = {(n, k): name}
    monkeypatch.setattr(gemm, "_prefill_table", lambda index: table)
    monkeypatch.setattr(gemm, "_PREFILL", {})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    with torch.no_grad():
        for m in (gemm.PREFILL_MIN_M, 8192, 5000):
            x = torch.randn(m, k, device=dev).bfloat16()
            assert torch.equal(gemm.linear(x, w), torch.nn.functional.linear(x, w)), m
    assert gemm._PREFILL[(0, n, k)] == cublaslt.parse_name(name)
    real = cublaslt.linear

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_PREFILL", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        x = torch.randn(8192, k, device=dev).bfloat16()
        assert torch.equal(gemm.linear(x, w), torch.nn.functional.linear(x, w))
        assert torch.equal(gemm.linear(x, w), torch.nn.functional.linear(x, w))
    assert gemm._PREFILL[(0, n, k)] is None


def test_decode_algorithms_replace_cublas_only_with_its_bits(monkeypatch):
    """kernels/gemm.DECODE_ALGOS: a listed decode shape whose per-shape choice is cuBLAS runs the listed cuBLASLt
    algorithm (here the heuristic's first one without split K) with cuBLAS's bits, inside a CUDA graph too; a shape
    whose choice is another kernel keeps it; an algorithm with other bits is not taken."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k) = torch.device("cuda"), (16, 4096, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, m, n, k).config)
    monkeypatch.setattr(gemm, "_decode_table", lambda index: {(m, n, k): name})
    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(gemm, "_CHOICE", {(m, n, k, 0): "cublas"})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    x = torch.randn(m, k, device=dev).bfloat16()
    ref = torch.nn.functional.linear(x, w)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
        assert gemm._DECODE[(0, m, n, k)] == cublaslt.parse_name(name)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            out = gemm.linear(x, w)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref)
    real = cublaslt.linear

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
    assert gemm._DECODE[(0, m, n, k)] is None


def test_decode_algorithm_checked_on_a_random_input_when_the_product_is_zero(monkeypatch):
    """A decode warm-up's first product can be all zero (zeroed KV pools: the attention output is zero), which every
    algorithm matches; the listed algorithm is then checked on a seeded random input of the same shape, so the graphs
    captured right after the warm-up still take it, and an algorithm with other bits still is not taken."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k) = torch.device("cuda"), (16, 4096, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, m, n, k).config)
    monkeypatch.setattr(gemm, "_decode_table", lambda index: {(m, n, k): name})
    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(gemm, "_CHOICE", {(m, n, k, 0): "cublas"})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    zero = torch.zeros(m, k, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        assert not gemm.linear(zero, w).any()
    assert gemm._DECODE[(0, m, n, k)] == cublaslt.parse_name(name)
    real = cublaslt.linear

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        assert not gemm.linear(zero, w).any()
    assert gemm._DECODE[(0, m, n, k)] is None


def test_decode_algorithms_in_a_multi_device_process(monkeypatch):
    """A process with a multi-device engine (``gemm.base_choices_only``) keeps cuBLAS's default where base-r4 ran it,
    except for a shape that DECODE_ALGOS lists: above the small-M kernels' rows too, it runs the listed algorithm once
    its first product equals cuBLAS's bit for bit, and cuBLAS's default where it does not."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k) = torch.device("cuda"), (64, 4096, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, m, n, k).config)
    monkeypatch.setattr(gemm, "_BASE_ONLY", True)
    monkeypatch.setattr(gemm, "_decode_table", lambda index: {(m, n, k): name})
    monkeypatch.setattr(gemm, "DECODE_ALGOS", {"listed": {}})
    monkeypatch.setattr(gemm, "_DECODE", {})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    x = torch.randn(m, k, device=dev).bfloat16()
    ref = torch.nn.functional.linear(x, w)
    calls = []
    real = cublaslt.linear

    def counted(x, w, config=None):
        calls.append(config)
        return real(x, w, config)

    monkeypatch.setattr(cublaslt, "linear", counted)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
        assert gemm._DECODE[(0, m, n, k)] == cublaslt.parse_name(name)
        n_calls = len(calls)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            out = gemm.linear(x, w)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref) and len(calls) == n_calls + 1
        x2 = torch.randn(m + 8, k, device=dev).bfloat16()  # (not listed: cuBLAS's default)
        assert torch.equal(gemm.linear(x2, w), torch.nn.functional.linear(x2, w)) and len(calls) == n_calls + 1

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
    assert gemm._DECODE[(0, m, n, k)] is None


def test_decode_algorithms_above_the_small_m_rows_without_the_cublaslt_candidate(monkeypatch):
    """On a GPU without the cuBLASLt candidate (H200: decode products above the small-M kernels' rows run cuBLAS's
    default), a shape DECODE_ALGOS lists runs the listed algorithm once its first product equals cuBLAS's bit for bit,
    inside a CUDA graph too; an unlisted row count keeps cuBLAS's default; an algorithm with other bits is not taken.
    """
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k) = torch.device("cuda"), (64, 4096, 2048)
    name = cublaslt.config_name(cublaslt.plan(0, m, n, k).config)
    monkeypatch.setattr(gemm, "_lt", lambda index: False)
    monkeypatch.setattr(gemm, "_decode_table", lambda index: {(m, n, k): name})
    monkeypatch.setattr(gemm, "DECODE_ALGOS", {"listed": {}})
    monkeypatch.setattr(gemm, "_DECODE", {})
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    x = torch.randn(m, k, device=dev).bfloat16()
    ref = torch.nn.functional.linear(x, w)
    calls = []
    real = cublaslt.linear

    def counted(x, w, config=None):
        calls.append(config)
        return real(x, w, config)

    monkeypatch.setattr(cublaslt, "linear", counted)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
        assert gemm._DECODE[(0, m, n, k)] == cublaslt.parse_name(name)
        n_calls = len(calls)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
            out = gemm.linear(x, w)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref) and len(calls) == n_calls + 1
        x2 = torch.randn(m + 8, k, device=dev).bfloat16()  # (not listed: cuBLAS's default)
        assert torch.equal(gemm.linear(x2, w), torch.nn.functional.linear(x2, w)) and len(calls) == n_calls + 1

    def off_by_one(x, w, config=None):
        out = real(x, w, config)
        out.view(torch.int16)[0, 0] += 1
        return out

    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(cublaslt, "linear", off_by_one)
    with torch.no_grad():
        assert torch.equal(gemm.linear(x, w), ref)
    assert gemm._DECODE[(0, m, n, k)] is None


def test_listed_decode_shapes_skip_the_per_shape_timing(monkeypatch):
    """With the cuBLASLt candidate (compute capability 10, one device), a shape above the small-M kernels' rows that
    gemm.UNTIMED lists (DECODE_ALGOS entries measured against TunableOp's pick) is not timed: its choice is cuBLAS,
    which the listed algorithm replaces once its first product equals cuBLAS's bit for bit, inside ``no_tuning`` (an
    eager prefill forward) too. A row count listed in DECODE_ALGOS alone is still timed, and so is a listed shape at
    the small-M kernels' rows (FlashInfer's kernels compete there)."""
    from simpleloop.kernels import cublaslt, gemm

    dev, (m, n, k), small = torch.device("cuda"), (64, 4096, 2048), 16
    table = {(r, n, k): cublaslt.config_name(cublaslt.plan(0, r, n, k).config) for r in (m, m + 8, small)}
    monkeypatch.setattr(gemm, "_lt", lambda index: True)
    monkeypatch.setattr(gemm, "_BASE_ONLY", False)
    monkeypatch.setattr(gemm, "_decode_table", lambda index: table)
    monkeypatch.setattr(gemm, "_gpu_key", lambda index: "gpu")
    monkeypatch.setattr(gemm, "UNTIMED", {"gpu": frozenset({(m, n, k), (small, n, k)})})
    monkeypatch.setattr(gemm, "DECODE_ALGOS", {"listed": {}})
    monkeypatch.setattr(gemm, "_DECODE", {})
    monkeypatch.setattr(gemm, "_CHOICE", {})
    timed = []

    def choose(x, w, index):
        timed.append(x.shape[0])
        return "cublas", None

    monkeypatch.setattr(gemm, "_choose", choose)
    w = (torch.randn(n, k, device=dev) * 0.02).bfloat16()
    with torch.no_grad():
        x = torch.randn(m, k, device=dev).bfloat16()
        with gemm.no_tuning():
            assert torch.equal(gemm.linear(x, w), torch.nn.functional.linear(x, w))
        assert gemm._CHOICE[(m, n, k, 0)] == "cublas"
        assert gemm._DECODE[(0, m, n, k)] == cublaslt.parse_name(table[(m, n, k)])
        for r in (m + 8, small):
            x = torch.randn(r, k, device=dev).bfloat16()
            assert torch.equal(gemm.linear(x, w), torch.nn.functional.linear(x, w))
    assert timed == [m + 8, small]


def test_listed_gemm_algorithms_give_cublas_bits_on_this_gpu():
    """Every algorithm kernels/gemm.PREFILL_ALGOS / DECODE_ALGOS lists for this GPU and cuBLASLt version gives cuBLAS's
    bits for its shape (prefill: at the smallest and two larger row counts)."""
    from simpleloop.kernels import cublaslt, gemm

    key = gemm._gpu_key(0)
    prefill, decode = gemm.PREFILL_ALGOS.get(key, {}), gemm.DECODE_ALGOS.get(key, {})
    if not prefill and not decode:
        pytest.skip(f"no listed algorithms for {key}")
    g = torch.Generator(device="cuda").manual_seed(0)
    shapes = [(m, n, k, name) for (n, k), name in prefill.items() for m in (gemm.PREFILL_MIN_M, 8192, 16384)]
    shapes += [(m, n, k, name) for (m, n, k), name in decode.items()]
    with torch.no_grad():
        for m, n, k, name in shapes:
            w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
            x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
            got = cublaslt.linear(x, w, cublaslt.parse_name(name))
            assert torch.equal(got, torch.nn.functional.linear(x, w)), (m, n, k, name)
            del w, x, got
    torch.cuda.empty_cache()


def test_listed_bucket_algorithms_are_taken_with_cublas_bits_on_this_gpu(monkeypatch):
    """Every algorithm kernels/gemm.BUCKET_ALGOS lists for this GPU and cuBLASLt version, through the engine's path
    (``gemm.linear``, as a prefill-bucket graph's warm-up and replays run it): its first product, on seeded random input,
    takes the listed algorithm (a plan this cuBLASLt build refuses, or a first product with other bits than cuBLAS's
    default, would leave the shape on the default without an error), and the products equal cuBLAS's bit for bit,
    eagerly and replayed in a CUDA graph. (tests/test_dense_prefill_kernels.py checks each algorithm's bits through
    ``cublaslt.linear`` directly.)"""
    from simpleloop.kernels import cublaslt, gemm

    listed = gemm.BUCKET_ALGOS.get(gemm._gpu_key(0), {})
    if not listed:
        pytest.skip(f"no listed prompt-sized algorithms for {gemm._gpu_key(0)}")
    if not gemm._BUCKET_ON:
        pytest.skip("SIMPLELOOP_PREFILL_ALGOS=0")
    # (a multi-device engine earlier in the process keeps cuBLAS's default choices process-wide: not this check's case)
    monkeypatch.setattr(gemm, "_BASE_ONLY", False)
    monkeypatch.setattr(gemm, "_BUCKET", {})
    monkeypatch.setattr(cublaslt, "_OVERLAP", set())  # an earlier engine's side stream must not void H200's plans
    g = torch.Generator(device="cuda").manual_seed(0)
    s = torch.cuda.Stream()
    with torch.no_grad():
        for (m, n, k), name in sorted(listed.items()):
            assert gemm.LT_MAX_M < m < gemm.PREFILL_MIN_M, (m, n, k)  # (rows the bucket path serves)
            w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
            x = torch.randn(m, k, device="cuda", generator=g).bfloat16()
            ref = torch.nn.functional.linear(x, w)
            assert torch.equal(gemm.linear(x, w), ref), (m, n, k, name)  # (the first product: decided here)
            assert gemm._BUCKET[(0, m, n, k)] == cublaslt.parse_name(name), (m, n, k, name)
            assert torch.equal(gemm.linear(x, w), ref), (m, n, k, name)  # (the listed algorithm's product)
            graph = torch.cuda.CUDAGraph()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.cuda.graph(graph, stream=s):
                out = gemm.linear(x, w)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, ref), (m, n, k, name)
            del w, x, ref, out, graph
    torch.cuda.empty_cache()


def test_cublaslt_plans_with_a_workspace_are_refused_where_streams_overlap():
    """``cublaslt.streams_overlap`` (an engine with side-stream prefill graphs): the device's one workspace would be
    shared by two streams at once, so a plan that needs one is refused there, cached plans included, and
    ``gemm.linear`` runs cuBLAS's default instead (the same bits). Plans that need no workspace still run."""
    from simpleloop.kernels import cublaslt, gemm

    key = gemm._gpu_key(0)
    listed = [((n, k), name) for (n, k), name in gemm.PREFILL_ALGOS.get(key, {}).items()]
    if not listed:
        pytest.skip(f"no listed prefill algorithms for {key}")
    (n, k), name = listed[0]
    cfg = cublaslt.parse_name(name)
    g = torch.Generator(device="cuda").manual_seed(0)
    w = (torch.randn(n, k, device="cuda", generator=g) * 0.02).bfloat16()
    x = torch.randn(4096, k, device="cuda", generator=g).bfloat16()
    ref = torch.nn.functional.linear(x, w)
    try:
        with torch.no_grad():
            p = cublaslt.plan(0, 4096, n, k, cfg)
            needs = p.ws_size > 0
            cublaslt.streams_overlap(0)
            if needs:
                with pytest.raises(cublaslt.CublasLtError):
                    cublaslt.linear(x, w, cfg)
                assert all(not (q.dev == 0 and q.ws_size) for q in cublaslt._PLANS.values())
            else:
                assert torch.equal(cublaslt.linear(x, w, cfg), ref)
            assert torch.equal(gemm.linear(x, w), ref)
    finally:
        cublaslt._OVERLAP.discard(0)


@pytest.mark.parametrize("taken", [0, 1], ids=["view", "copy"])
def test_side_stream_slots_keep_their_storage_until_read(taken):
    """Slots handed to a side-stream forward are a view of the free list's storage. A rebuild replaces the free list
    (``TokenToKVPoolAllocator._fold``: torch.cat, once a release has passed); once the view is dropped, the caching
    allocator must not hand that storage to the main stream while the side stream may still read the slots (``alloc``:
    record_stream). Nor while it may still copy them (at an odd offset into the list the slots are a copy, made on the
    side stream): the prompt got rows that were still free, or another request's."""
    from simpleloop.mem_cache.memory_pool import TokenToKVPoolAllocator

    a = TokenToKVPoolAllocator(4096, torch.device("cuda"))
    a.track_releases = True  # (as the scheduler sets it with side-stream prefill)
    side = torch.cuda.Stream()
    a.free(a.alloc(8))  # (the ops below launched once: a first launch loads its kernel, which takes time)
    torch.empty(4096, dtype=torch.int64, device="cuda").sum()
    torch.cuda.synchronize()
    a.alloc(taken)  # (the release has passed: the free list is rebuilt here)
    want = a.free_slots[:64].tolist()
    a.free_slots[:64].clone()
    torch.cuda.synchronize()
    storage = a.free_slots.untyped_storage().data_ptr()
    with torch.cuda.stream(side):
        torch.cuda._sleep(2_000_000_000)  # the side stream is busy (about a second) ...
        loc = a.alloc(64)  # ... and reads the slots after that
        assert (loc.data_ptr() == storage) == (taken == 0)  # (a view of the free list, or a copy)
        loc.sum()
        read = loc.clone()
    a.free(torch.arange(5000, 5010, device="cuda"))  # a release on the main stream, which has nothing queued ...
    torch.cuda.current_stream().synchronize()
    a.alloc(0)  # ... so the next allocation rebuilds the free list
    assert a.free_slots.untyped_storage().data_ptr() != storage
    del loc
    fresh = [torch.empty(4096, dtype=torch.int64, device="cuda") for _ in range(4)]  # the old list's size
    reused = any(t.data_ptr() == storage for t in fresh)
    for t in fresh:
        t.zero_()
    assert not side.query(), "the side stream finished before the check: it proved nothing"
    assert not reused
    torch.cuda.synchronize()
    assert read.tolist() == want


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_an_engine_on_another_gpu_runs_from_any_thread():
    """``device="cuda:1"``: the engine binds its device while it is built and while it is driven, from any thread
    (``ModelRunner.bind_device`` / ``device_scope``), so its kernels, streams and read-back events are on that device
    even when the caller's thread is on device 0 (an event recorded on device 0 proved nothing about device 1's
    copies). The caller's thread gets device 0 back after each call."""
    import threading

    from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest

    cfg = _cfg("ouro")
    prompts = random_prompts(4, 10, 40, seed=5)
    sp = {"max_new_tokens": 16, "temperature": 0.0, "return_logprob": True}
    torch.cuda.set_device(0)
    # (the envelope first: the fused-kernel switch is process-wide, and the reference engines set it)
    noise = _vs_fp32("ouro", cfg, prompts[0] + prompts[1], attention_backend="torch_native", disable_fused_kernels=True)[1]
    torch.cuda.set_device(0)
    # (no prefix cache: the repeated runs below compute every prompt the same way)
    eng = strong_engine("ouro", cfg, device="cuda:1", dtype="bfloat16", max_loops=3, disable_radix_cache=True)
    assert eng.runner.device == torch.device("cuda:1") and torch.cuda.current_device() == 0
    outs = eng.generate(input_ids=prompts, sampling_params=sp)
    assert torch.cuda.current_device() == 0
    with eng.runner.device_scope():  # (the oracle drives the runner itself)
        err, agree = _oracle_error(eng, prompts, outs)
    assert err <= noise + 0.01 and agree >= 0.85, (err, noise, agree)

    got = {}  # a thread that did not build the engine (current device 0)
    t = threading.Thread(target=lambda: got.update(outs=eng.generate(input_ids=prompts, sampling_params=sp)))
    t.start()
    t.join()
    assert [o["output_ids"] for o in got["outs"]] == [o["output_ids"] for o in outs]

    single = eng.generate(input_ids=prompts[0], sampling_params=sp)["output_ids"]
    torch.cuda.set_device(0)
    done, seen = threading.Event(), []  # the HTTP server's engine thread, with an engine built elsewhere
    loop = EngineLoop(eng, lambda batch: (seen.extend(batch), any(o[3] is not None for o in batch) and done.set()))
    loop.start()
    assert loop.ready.wait(60)
    loop.submit([GenerateRequest("x", prompts[0], dict(sp))])
    assert done.wait(60)
    loop.shutdown()
    assert loop.error is None and [i for o in seen for i in o[1]] == single
    assert torch.cuda.current_device() == 0

    # drivers that step the scheduler or call the runner themselves: a tuning trial's workload, accuracy scoring
    from simpleloop.bench.engines.ours import Scorer
    from simpleloop.tuning import workload as W

    m = W.run(eng, W.Workload(kind="offline", num_prompts=4, input_len=16, output_len=8), seed=0)
    assert m["requests"] == 4 and m["output_tokens"] == 32 and torch.cuda.current_device() == 0
    cont = outs[0]["output_ids"][:8]
    lp = Scorer(eng).continuation_logprobs([(prompts[0], cont)], depth=eng.runner.default_loops)
    assert torch.cuda.current_device() == 0
    decoded = sum(outs[0]["meta_info"]["output_token_logprobs"][:8])
    assert abs(lp[0] - decoded) < 0.5, (lp, decoded)  # (the prefill's log-probs of the greedy tokens, bf16)


def test_a_longer_engine_keeps_the_rope_tables_of_the_graphs_before_it(monkeypatch):
    """A second engine with a longer context raises the RoPE tables' length (``rotary.set_max_positions``). The first
    engine's CUDA graphs read its tables without looking them up again, so the shorter tables must stay alive: freed,
    their memory went to whatever was allocated next and the first engine's replays read that."""
    from simpleloop.layers import rotary

    monkeypatch.setattr(rotary, "_MAX_POSITIONS", 256)  # (so that a 1024-token engine raises it)
    cfg = _cfg("ouro")
    prompts = random_prompts(4, 10, 40, seed=7)
    sp = {"max_new_tokens": 24, "temperature": 0.0, "return_logprob": True}
    a = strong_engine("ouro", cfg, **BF16, max_loops=3, max_context_len=256, disable_radix_cache=True)
    assert a.runner.graph_runner is not None
    first = a.generate(input_ids=prompts, sampling_params=sp)
    tables = [t for k, t in rotary._COS_SIN_TABLES.items() if k[-2] == 256]
    assert tables
    b = strong_engine("ouro", cfg, **BF16, max_loops=3, max_context_len=1024, disable_radix_cache=True)
    assert rotary._MAX_POSITIONS == 1024
    b.generate(input_ids=prompts[:1], sampling_params=sp)
    assert all(any(t is u for u in rotary._COS_SIN_TABLES.values()) for t in tables)
    junk = [torch.full_like(t, 1e4) for t in tables for _ in range(8)]  # (memory a freed table would give)
    again = a.generate(input_ids=prompts, sampling_params=sp)
    del junk
    assert [o["output_ids"] for o in again] == [o["output_ids"] for o in first]
    assert [o["meta_info"]["output_token_logprobs"] for o in again] == [o["meta_info"]["output_token_logprobs"] for o in first]


_THREAD_CAPTURE = r"""
import threading
import torch
from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

a = torch.randn(64, 64, device="cuda")
ref = a @ a  # (cuBLAS on the main thread only)
out, err = {}, []


def capture():
    try:
        graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
        with CudaGraphRunner._capturing(graph, None, stream):
            out["c"] = a @ a
        graph.replay()
        torch.cuda.synchronize()
    except BaseException as e:  # noqa: BLE001
        err.append(repr(e))


t = threading.Thread(target=capture)
t.start()
t.join()
assert not err, err
assert torch.equal(out["c"], ref)
print("ok")
"""


def test_a_thread_that_never_ran_cublas_captures_a_graph():
    """cuBLAS handles are per thread, and creating one fails while a stream captures: a graph captured without warm-up
    on a thread that has not run cuBLAS (an ``EngineLoop`` given an ``Engine`` built on another thread, at its first
    prefill graph captured on first use) failed with CUBLAS_STATUS_NOT_INITIALIZED. ``CudaGraphRunner._capturing``
    makes the thread's handle first. In a fresh process (a thread that ends hands its handles to later ones)."""
    import os
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([sys.executable, "-c", _THREAD_CAPTURE], capture_output=True, text=True, timeout=300, cwd=root)
    assert res.returncode == 0 and res.stdout.strip().endswith("ok"), res.stderr[-3000:]
