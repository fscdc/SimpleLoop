"""Decode-step variants of the dense models' small kernels (compute capability 9 and 10): the fused add + RMSNorm with its
residual and weight loaded before the PDL wait (``kernels/norm_cute.py``), the rope + KV store with its tables
loaded before the wait (``triton_ops.preload("rope")``), Dory's nGPT kernels with their scales and vouched-for rows
loaded before it (``preload("ngpt")``), and the embedding's row copy (``triton_ops.embed_rows``).
Each gives the bits of the kernel it replaces, eagerly and inside a CUDA graph behind a PDL predecessor."""

import pytest
import torch

from simpleloop.kernels import has_flashinfer, has_triton

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and has_flashinfer() and has_triton()), reason="needs CUDA, FlashInfer and Triton"
)


def _pdl_variants() -> bool:
    return torch.cuda.get_device_capability()[0] in (9, 10)


needs_variant_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and _pdl_variants()),
                                 reason="compute capability 9 or 10 only (where the variants run)")


def _bits(t):
    return t.view(torch.int16) if t.dtype in (torch.bfloat16, torch.float16) else t


@needs_variant_gpu
@pytest.mark.parametrize("hidden", [3072, 2560, 5120, 4096, 1024])
@pytest.mark.parametrize("rows", [1, 3, 16, 33, 64, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_pdl_fused_add_rmsnorm_gives_flashinfers_bits(hidden, rows, dtype):
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels import norm_cute

    g = torch.Generator(device="cuda").manual_seed(hidden + rows)
    x = (torch.randn(rows, hidden, device="cuda", generator=g) * 4).to(dtype)
    r = (torch.randn(rows, hidden, device="cuda", generator=g) * 2).to(dtype)
    w = (torch.randn(hidden, device="cuda", generator=g)).to(dtype)
    assert norm_cute.usable(x, r, w)
    x1, r1 = x.clone(), r.clone()
    fused_add_rmsnorm(x1, r1, w, 1e-5)
    x2, r2 = x.clone(), r.clone()
    norm_cute.fused_add_rmsnorm(x2, r2, w, 1e-5)
    assert torch.equal(_bits(r2), _bits(r1)) and torch.equal(_bits(x2), _bits(x1))


@needs_variant_gpu
def test_pdl_fused_add_rmsnorm_in_a_graph_behind_a_pdl_gemm():
    """Inside a CUDA graph, behind a GEMM and a Triton PDL kernel that write its inputs (the decode step's order): the
    preloaded residual and the waited-for input give FlashInfer's bits."""
    from flashinfer.norm import fused_add_rmsnorm

    from simpleloop.kernels import norm_cute, triton_ops

    rows, hidden, inter = 64, 3072, 10752
    g = torch.Generator(device="cuda").manual_seed(7)
    a = torch.randn(rows, 2 * inter, device="cuda", generator=g).bfloat16()
    wd = (torch.randn(hidden, inter, device="cuda", generator=g) / 64).bfloat16()
    res0 = torch.randn(rows, hidden, device="cuda", generator=g).bfloat16()
    w = torch.randn(hidden, device="cuda", generator=g).bfloat16()

    def step(use_cute):
        res = res0.clone()
        act = triton_ops.silu_and_mul(a)
        x = torch.nn.functional.linear(act, wd)
        if use_cute:
            norm_cute.fused_add_rmsnorm(x, res, w, 1e-5)
        else:
            fused_add_rmsnorm(x, res, w, 1e-5)
        return x, res

    with torch.no_grad():
        ref = step(False)
        outs = {}
        for use_cute in (False, True):
            step(use_cute)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs[use_cute] = step(use_cute)
            graph.replay()
            torch.cuda.synchronize()
            outs[use_cute] = tuple(t.clone() for t in outs[use_cute])
    for use_cute in (False, True):
        assert torch.equal(_bits(outs[use_cute][0]), _bits(ref[0])) and torch.equal(_bits(outs[use_cute][1]), _bits(ref[1]))


@needs_variant_gpu
@pytest.mark.parametrize("h,hkv,d,rot", [(48, 8, 128, 128), (40, 8, 128, 128), (16, 4, 256, 256), (8, 2, 128, 64)])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("t", [1, 16, 37, 64])
def test_rope_store_with_preloaded_tables_gives_the_same_bits(h, hkv, d, rot, norm, t, monkeypatch):
    """The rope + K/V store with its tables loaded before the PDL wait against the kernel that loads them after it:
    q, K and V bit for bit (neox, partial rotary, the nGPT q / k normalisations)."""
    from simpleloop.kernels import triton_ops

    g = torch.Generator(device="cuda").manual_seed(h + t + norm)
    qkv = torch.randn(t, (h + 2 * hkv) * d, device="cuda", generator=g).bfloat16()
    pos = torch.randint(0, 5000, (t,), device="cuda", generator=g)
    cs = torch.randn(8192, rot, device="cuda", generator=g)
    kb = torch.randn(300, hkv, d, device="cuda", generator=g).bfloat16()
    vb = torch.randn_like(kb)
    loc = torch.randperm(299, device="cuda", generator=g)[:t] + 1
    s = torch.randn(h * d, device="cuda", generator=g).bfloat16()

    def run(pre):
        monkeypatch.setattr(triton_ops, "preload", lambda name: pre)
        x = qkv.clone()
        q, k, v = x[:, : h * d], x[:, h * d : (h + hkv) * d], x[:, (h + hkv) * d :]
        k2, v2 = kb.clone(), vb.clone()
        qo = triton_ops.rope_qk_store(pos, q, k, v, cs, rot, True, k2, v2, loc, h, hkv,
                                      q_norm_scale=s if norm else None, q_norm_factor=2.0, k_norm=norm)
        return qo.clone(), k2, v2

    with torch.no_grad():
        ref = run(False)
        got = run(True)
        for a, b in zip(got, ref):
            assert torch.equal(_bits(a), _bits(b))


@needs_variant_gpu
@pytest.mark.parametrize("n", [2560, 3072, 7168, 1000])
@pytest.mark.parametrize("t", [1, 16, 37, 64, 256])
def test_ngpt_kernels_with_preloads_give_the_same_bits(n, t, monkeypatch):
    """Dory's slerp residual (alpha; with ``a_ready`` the residual row and its norm too), gated norm (the scale; with
    ``gate_ready`` the gate rows too) and MLP activation (the scales) with those inputs loaded before the PDL wait,
    against the kernels that load them after it: bit for bit."""
    from simpleloop.kernels import triton_ops

    g = torch.Generator(device="cuda").manual_seed(n + t)
    a = torch.randn(t, n, device="cuda", generator=g).bfloat16()
    b = (torch.randn(t, n, device="cuda", generator=g) * 3).bfloat16()
    alpha = (torch.randn(n, device="cuda", generator=g) * 0.05).bfloat16()
    gu = torch.randn(t, 2 * n, device="cuda", generator=g).bfloat16()
    sg = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16()
    su = (torch.randn(n, device="cuda", generator=g) * 0.1).bfloat16()

    def run(pre):
        monkeypatch.setattr(triton_ops, "preload", lambda name: pre)
        outs = []
        for ready in (False, True):
            for renorm in (False, True):
                outs.append(triton_ops.slerp_alpha(a, b, alpha, 2.8, 1e-6, renorm=renorm, a_ready=ready))
            outs.append(triton_ops.gated_l2norm(b, a, alpha, 3.0, 1e-6, gate_ready=ready))
        outs.append(triton_ops.ngpt_mlp_act(gu, sg, su, 50.0, 1e-6))
        return outs

    with torch.no_grad():
        ref = run(False)
        got = run(True)
    for x, y in zip(got, ref):
        assert torch.equal(_bits(x), _bits(y))


@needs_variant_gpu
def test_ngpt_slerp_with_preloaded_residual_in_a_graph(monkeypatch):
    """Dory's MLP blocks inside a CUDA graph (the slerp that writes the residual, the gate / up GEMM, the activation,
    the down GEMM, the slerp that loads the residual before its PDL wait, three times): the bits of the kernels that
    load everything after the wait, eagerly."""
    from simpleloop.kernels import triton_ops

    t, hd, inter = 64, 2560, 7168
    g = torch.Generator(device="cuda").manual_seed(11)
    h0 = torch.randn(t, hd, device="cuda", generator=g).bfloat16()
    m0 = torch.randn(t, hd, device="cuda", generator=g).bfloat16()
    wgu = (torch.randn(2 * inter, hd, device="cuda", generator=g) / 50).bfloat16()
    wd = (torch.randn(hd, inter, device="cuda", generator=g) / 80).bfloat16()
    al = (torch.randn(hd, device="cuda", generator=g) * 0.05).bfloat16()
    sg = (torch.randn(inter, device="cuda", generator=g) * 0.1).bfloat16()
    su = (torch.randn(inter, device="cuda", generator=g) * 0.1).bfloat16()

    def step():
        h = triton_ops.slerp_alpha(h0, m0, al, 2.8, 1e-6, renorm=True)
        for _ in range(3):
            act = triton_ops.ngpt_mlp_act(torch.nn.functional.linear(h, wgu), sg, su, 50.0, 1e-6)
            h = triton_ops.slerp_alpha(h, torch.nn.functional.linear(act, wd), al, 2.8, 1e-6, renorm=True, a_ready=True)
        return h

    with torch.no_grad():
        monkeypatch.setattr(triton_ops, "preload", lambda name: False)
        ref = step()
        monkeypatch.setattr(triton_ops, "preload", lambda name: True)
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(out), _bits(ref))


@needs_variant_gpu
def test_norm_variant_switch_and_bounds(monkeypatch):
    """``usable``: decode-size rows of a supported dtype only, and SIMPLELOOP_NORM_PDL=0 (``ON``) turns it off."""
    from simpleloop.kernels import norm_cute

    w = torch.ones(3072, device="cuda", dtype=torch.bfloat16)
    x = torch.zeros(16, 3072, device="cuda", dtype=torch.bfloat16)
    assert norm_cute.usable(x, x.clone(), w)
    assert not norm_cute.usable(torch.zeros(norm_cute.MAX_ROWS + 1, 3072, device="cuda", dtype=torch.bfloat16),
                                torch.zeros(norm_cute.MAX_ROWS + 1, 3072, device="cuda", dtype=torch.bfloat16), w)
    assert not norm_cute.usable(x.float(), x.float(), w.float())
    monkeypatch.setattr(norm_cute, "ON", False)
    assert not norm_cute.usable(x, x.clone(), w)


def test_embed_rows_copies_the_rows_of_f_embedding():
    import torch.nn.functional as F

    from simpleloop.kernels import triton_ops
    from simpleloop.layers.basic import VocabEmbedding

    g = torch.Generator(device="cuda").manual_seed(5)
    for v, h in ((166144, 3072), (1000, 2560), (500, 5120)):
        w = torch.randn(v, h, device="cuda", generator=g).bfloat16()
        for t in (1, 7, 16, 64):
            ids = torch.randint(0, v, (t,), device="cuda", generator=g)
            assert torch.equal(triton_ops.embed_rows(ids, w).view(torch.int16), F.embedding(ids, w).view(torch.int16))
    emb = VocabEmbedding(1000, 2560).cuda().bfloat16()
    ids = torch.randint(0, 1000, (16,), device="cuda", generator=g)
    with torch.no_grad():
        emb.weight.normal_(generator=g)  # (a new parameter is uninitialised memory: NaN patterns fail torch.equal)
        assert torch.equal(emb(ids).view(torch.int16), F.embedding(ids, emb.weight).view(torch.int16))


def test_gather_and_scatter_rows_copy_as_index_select_and_index_copy():
    """``triton_ops.gather_rows`` / ``scatter_rows`` (the loop state of mixed-stage steps, ``loop/stage.py``): the
    values of ``index_select`` / ``index_copy_``, for rows of any shape and dtype."""
    from simpleloop.kernels import triton_ops

    g = torch.Generator(device="cuda").manual_seed(6)
    for shape, dtype in (((2304,), torch.bfloat16), ((3, 2304), torch.bfloat16), ((), torch.int64),
                         ((1, 700), torch.float32)):
        def draw(n):
            if dtype == torch.int64:
                return torch.randint(0, 1 << 40, (n, *shape), device="cuda", generator=g)
            return torch.randn(n, *shape, device="cuda", generator=g).to(dtype)

        src = draw(40)
        for n in (1, 5, 16):
            rows = torch.randperm(40, device="cuda", generator=g)[:n]
            assert torch.equal(triton_ops.gather_rows(src, rows), src.index_select(0, rows))
            vals, dst, ref = draw(n), src.clone(), src.clone()
            triton_ops.scatter_rows(dst, rows, vals)
            assert torch.equal(dst, ref.index_copy_(0, rows, vals))


def test_row_slots_give_the_token_windows_of_pytorch_indexing():
    """``triton_ops.row_slots`` (``ForwardBatch.token_window``, a stage batch's KV rows): the slots and valid flags of
    PyTorch's indexing, with and without per-token offsets, positions before a window's start included."""
    from simpleloop.kernels import triton_ops

    g = torch.Generator(device="cuda").manual_seed(7)
    table = torch.randint(0, 1 << 30, (40, 300), device="cuda", generator=g)
    for t, k in ((1, 1), (16, 4), (300, 4), (7, 3)):
        rows = torch.randint(0, 40, (t,), device="cuda", generator=g)
        pos = torch.randint(0, 300, (t,), device="cuda", generator=g)
        pos[0] = 1  # (lags before position 0)
        off = torch.randint(0, 1 << 20, (t,), device="cuda", generator=g)
        lags = torch.arange(k, device="cuda")
        p = pos[:, None] - lags[None, :]
        ref = table[rows[:, None], p.clamp(min=0)]
        for o in (None, off):
            slots, valid = triton_ops.row_slots(table, rows, pos, k, o)
            assert torch.equal(slots, ref if o is None else ref + o[:, None])
            assert torch.equal(valid, p >= 0)


@pytest.mark.parametrize("page", [64, 16, 1, 48])
def test_decode_tables_kernel_writes_the_pytorch_tables(page):
    """``write_decode_tables`` against the PyTorch ops it replaces (``TRTLLMBackend._block_tables`` and the lengths'
    copy): every family's page table and the int32 lengths, padded dummy rows and negative entries included; the
    columns past ``width`` and the rows past the batch stay as they were."""
    from simpleloop.kernels.decode_tables import write_decode_tables
    from simpleloop.utils.device import h2d, pad_rows

    g = torch.Generator(device="cuda").manual_seed(page)
    ctx, pool_rows, max_bs = 4096, 40, 64
    tables = [torch.randint(-5, 1 << 20, (pool_rows, ctx), device="cuda", generator=g) for _ in range(2)]
    width_max = -(-ctx // page)
    for bs, n in ((64, 61), (16, 16), (1, 1), (8, 3)):
        rows = torch.randint(0, pool_rows - 1, (n,), generator=torch.Generator().manual_seed(bs)).tolist()
        seqs = torch.randint(1, ctx, (n,), generator=torch.Generator().manual_seed(n)).tolist()
        rows += [pool_rows - 1] * (bs - n)  # (the graphs' dummy row, length 1)
        seqs += [1] * (bs - n)
        width = -(-max(seqs) // page)
        ref = [torch.full((max_bs, width_max), 7, dtype=torch.int32, device="cuda") for _ in tables]
        got = [t.clone() for t in ref]
        ref_seq = torch.full((max_bs,), 9, dtype=torch.int32, device="cuda")
        got_seq = ref_seq.clone()
        r = h2d(rows, torch.int64, "cuda")
        for t, o in zip(tables, ref):
            o[:bs, :width].copy_((t[r, : width * page : page] // page).to(torch.int32))
        ref_seq[:bs].copy_(torch.tensor(seqs, dtype=torch.int32))
        packed = h2d(pad_rows([rows, seqs], 2), torch.int64, "cuda")
        write_decode_tables(packed[0, :bs], packed[1, :bs], tables, page, width, got, got_seq)
        for a, b in zip(got, ref):
            assert torch.equal(a, b), (page, bs)
        assert torch.equal(got_seq, ref_seq)


def test_decode_step_host_copy_without_logprobs():
    from simpleloop.managers.scheduler import Scheduler

    ids = torch.arange(5, device="cuda")
    ids_host, lps_host, done = Scheduler._to_host(ids, None)
    done.synchronize()
    assert ids_host.tolist() == [0, 1, 2, 3, 4] and lps_host.tolist() == [0.0] * 5
    ids_host, lps_host, done = Scheduler._to_host(ids, torch.full((5,), 0.5, device="cuda"))
    done.synchronize()
    assert lps_host.tolist() == [0.5] * 5
