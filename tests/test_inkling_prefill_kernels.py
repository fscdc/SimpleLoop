"""Inkling's prefill-shaped kernels (kernels/inkling_triton.py): the token-tiled AttnRes and
conv-residual kernels against the per-token kernels and the fp32 reference."""

import itertools
import math
import types

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("nb,nq", [(2, 1), (4, 3), (5, 1), (0, 1)])
def test_tiled_attn_res_matches_reference(nb, nq):
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.models.inkling2 import attn_res

    torch.manual_seed(nb * 10 + nq)
    t, h = 300, 704  # H not a multiple of the 256-wide chunks
    blocks = torch.randn(t, nb, h, device="cuda").to(torch.bfloat16)
    partial = torch.randn(t, h, device="cuda") * 2
    q = torch.randn(nq, h, device="cuda") * 0.05
    w = (torch.rand(nq, h, device="cuda") + 0.5).to(torch.bfloat16)
    out = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
    K.ATTN_RES_TILE[(nb, nq)] = (16, 256, 4)  # force the tiled kernel
    try:
        K.attn_res(blocks, partial, q, eps=1e-6, norm_weight=w, norm_eps=1e-6, out_weighted=out)
    finally:
        K.ATTN_RES_TILE.pop((nb, nq))
    mix = attn_res(blocks, partial, q).transpose(0, 1)  # [nq, t, h] fp32
    ref = (w.float()[:, None, :] * (mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-6))).to(torch.bfloat16)
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 2.0**-7 * ref.float().abs().max().item()
    assert (diff > 0).float().mean().item() < 0.02


@cuda
@pytest.mark.parametrize("h", [1152, 2304])  # two power-of-two register parts: 1024 + 128, 2048 + 256
@pytest.mark.parametrize("nb,nq", [(0, 1), (1, 4), (3, 3), (5, 1), (7, 3)])
@pytest.mark.parametrize("kernel", ["row", "full"])
def test_full_row_attn_res_matches_reference(h, nb, nq, kernel, monkeypatch):
    """The single-load AttnRes kernels (whole stack in registers) for every output
    combination: weighted RMSNorm only, and the message path's fp32 mix + unweighted norm.
    "row": one program per (token, query), what 300 tokens dispatch to; "full": one token
    per program and every query (the dispatch with the row kernel off)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.models.inkling2 import attn_res

    torch.manual_seed(nb * 10 + nq + h)
    t = 300
    assert K.ATTN_RES_FULL_MIN_TOKENS <= t <= K.ATTN_RES_FULL_MAX_TOKENS and K.pow2_split(h) is not None
    assert K._attn_res_row_ok(t, nq, K._p2(nb + 1), h)
    if kernel == "full":
        monkeypatch.setattr(K, "_attn_res_row_ok", lambda *a: False)
    blocks = torch.randn(t, nb, h, device="cuda").to(torch.bfloat16)
    partial = torch.randn(t, h, device="cuda") * 2
    q = torch.randn(nq, h, device="cuda") * 0.05
    w = (torch.rand(nq, h, device="cuda") + 0.5).to(torch.bfloat16)
    mix = attn_res(blocks, partial, q).transpose(0, 1)  # [nq, t, h] fp32
    normed = mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-6)
    out = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
    K.attn_res(blocks, partial, q, eps=1e-6, norm_weight=w, norm_eps=1e-6, out_weighted=out)
    ref = (w.float()[:, None, :] * normed).to(torch.bfloat16)
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 2.0**-7 * ref.float().abs().max().item()
    assert (diff > 0).float().mean().item() < 0.02
    o32 = torch.empty(nq, t, h, device="cuda")
    on = torch.empty(nq, t, 2 * h, device="cuda", dtype=torch.bfloat16)[:, :, h:]  # strided, as the message buffers
    K.attn_res(blocks, partial, q, eps=1e-6, out32=o32, out_norm=on, norm_eps=1e-6)
    assert ((o32 - mix).abs().max() <= 1e-5 * mix.abs().max() + 1e-6).item()
    diff = (on.float() - normed.to(torch.bfloat16).float()).abs()
    assert diff.max().item() <= 2.0**-7 * normed.abs().max().item()


@cuda
@pytest.mark.parametrize("nb,nq", [(1, 4), (2, 3), (3, 1), (4, 1), (3, 3), (0, 1)])
@pytest.mark.parametrize("row", [False, True])
def test_prefill_attn_res_matches_reference(nb, nq, row, monkeypatch):
    """The one-warp prefill dispatch (ATTN_RES_PREFILL; the row kernel off) and the
    default dispatch (the row kernel where it is faster) for both output kinds: the
    message path's fp32 mix + unweighted norm, and the weighted RMSNorm."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.models.inkling2 import attn_res

    if not row:
        monkeypatch.setattr(K, "_attn_res_row_ok", lambda *a: False)

    torch.manual_seed(nb * 10 + nq)
    t, h = 1100, 704  # past the one-pass kernel's range; H not a multiple of the chunks
    assert t > K.ATTN_RES_FULL_MAX_TOKENS
    blocks = torch.randn(t, nb, h, device="cuda").to(torch.bfloat16)
    partial = torch.randn(t, h, device="cuda") * 2
    q = torch.randn(nq, h, device="cuda") * 0.05
    w = (torch.rand(nq, h, device="cuda") + 0.5).to(torch.bfloat16)
    mix = attn_res(blocks, partial, q).transpose(0, 1)
    normed = mix * torch.rsqrt(mix.pow(2).mean(-1, keepdim=True) + 1e-6)
    o32 = torch.empty(nq, t, h, device="cuda")
    on = torch.empty(nq, t, 2 * h, device="cuda", dtype=torch.bfloat16)[:, :, h:]
    K.attn_res(blocks, partial, q, eps=1e-6, out32=o32, out_norm=on, norm_eps=1e-6)
    assert ((o32 - mix).abs().max() <= 1e-5 * mix.abs().max() + 1e-6).item()
    assert (on.float() - normed.to(torch.bfloat16).float()).abs().max().item() <= 2.0**-7 * normed.abs().max().item()
    out = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
    K.attn_res(blocks, partial, q, eps=1e-6, norm_weight=w, norm_eps=1e-6, out_weighted=out)
    ref = (w.float()[:, None, :] * normed).to(torch.bfloat16)
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 2.0**-7 * ref.float().abs().max().item()
    assert (diff > 0).float().mean().item() < 0.02


@cuda
@pytest.mark.parametrize("topk", [0, 8])
def test_tiled_conv_residual_matches_per_token_kernel(topk):
    import triton

    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(topk)
    b, l, c, kw = 3, 100, 384, 4
    t = b * l
    pos = torch.arange(l, device="cuda").repeat(b).int()
    pos[l:2 * l] += 7  # a request continuing from its conv state
    ext = torch.arange(l, device="cuda").repeat(b).int()
    nslots = t + 64
    perm = torch.randperm(nslots, device="cuda").long()
    cur, hist = perm[:t].view(b, l), perm[t:]
    req = torch.arange(b, device="cuda").repeat_interleave(l)
    win = pos.long()[:, None] - torch.arange(kw, device="cuda")[None, :]
    own = win - torch.where(req == 1, 7, 0)[:, None]
    slots = torch.where(own >= 0, cur[req[:, None], own.clamp(min=0)], hist[win.clamp(min=0) % 64]).contiguous()
    loc = cur.reshape(-1).int()
    x = (torch.randn(t, topk, c, device="cuda") if topk else torch.randn(t, c, device="cuda")).to(torch.bfloat16)
    w = torch.randn(c, 1, kw, device="cuda")
    res = torch.randn(t, c, device="cuda")
    state0 = torch.randn(nslots, c, device="cuda").to(torch.bfloat16)
    outs = []
    for tiled in (False, True):
        st, out = state0.clone(), torch.empty(t, c, device="cuda")
        common = (x, st, res, out, w, loc, slots, pos, ext, loc)  # (XRows unused: HAS_ROWS=False)
        if tiled:
            K._conv_res_tile_kernel[(triton.cdiv(t, 16), triton.cdiv(c, 256))](
                *common, t, c, x.stride(0), res.stride(0), out.stride(0), math.sqrt(kw + 1), KW=kw, X_TOPK=topk,
                HAS_RES=True, BT=16, BC=256, HAS_ROWS=False, USE_PDL=False, num_warps=4)
        else:
            K._conv_res_kernel[(t, triton.cdiv(c, 256))](
                *common, c, x.stride(0), res.stride(0), out.stride(0), math.sqrt(kw + 1), KW=kw, X_TOPK=topk,
                HAS_RES=True, BLOCK_C=256, HAS_ROWS=False, USE_PDL=False, num_warps=4)
        outs.append((out, st))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


def _tma_ok() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)


def _prefill_attention_case(window, h, hkv, d, ext, dr, q_lens, prefixes, with_rel=False):
    """Arguments of a prefill attention call: several requests, prefixes (chunked prefill), query counts that
    do not fill a tile, scattered page-1 slots, a window. with_rel: also the relative states and their projection
    (the bias table is their product)."""
    seq = [p + n for p, n in zip(prefixes, q_lens)]
    n_slots = max(4096, sum(seq))
    perm = torch.randperm(n_slots, device="cuda").int()
    req_slots = [perm[sum(seq[:i]) : sum(seq[: i + 1])] for i in range(len(seq))]
    starts = [0 if window is None else max(0, p - window + 1) for p in prefixes]
    kv_indices = torch.cat([r[st:] for r, st in zip(req_slots, starts)])
    kv_indptr = torch.tensor([0] + list(torch.tensor([s_ - st for s_, st in zip(seq, starts)]).cumsum(0)),
                             dtype=torch.int32, device="cuda")
    q_indptr = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), dtype=torch.int32, device="cuda")
    kv_pos0 = torch.tensor(starts, dtype=torch.int32, device="cuda")
    q_pos0 = torch.tensor(prefixes, dtype=torch.int32, device="cuda")
    t = sum(q_lens)
    k_buf = torch.randn(n_slots, hkv, d, device="cuda").to(torch.bfloat16)
    v_buf = torch.randn(n_slots, hkv, d, device="cuda").to(torch.bfloat16)
    q = (torch.randn(t, h, d, device="cuda") * 0.3).to(torch.bfloat16)
    rel = (torch.randn(t * h, dr, device="cuda") * 0.5).to(torch.bfloat16)
    proj = (torch.randn(dr, ext, device="cuda") * 0.5).to(torch.bfloat16)
    tab = (rel @ proj).view(t, h, ext)
    sinks = torch.randn(t, h, device="cuda").to(torch.bfloat16)
    yq = torch.randn(t, 2 * h * d, device="cuda").to(torch.bfloat16)
    gate = yq[:, h * d :]  # row-strided, as the packed projection's view
    kw = dict(kv_indices=kv_indices, kv_indptr=kv_indptr, kv_pos0=kv_pos0, q_indptr=q_indptr, q_pos0=q_pos0,
              max_q_len=max(q_lens), scale=d**-0.5, window=window, gate=gate)
    if with_rel:
        return (q, k_buf, v_buf, tab, sinks), kw, rel.view(t, h, dr), proj
    return (q, k_buf, v_buf, tab, sinks), kw


@pytest.mark.skipif(not _tma_ok(), reason="TMA prefill kernel: sm_90 / sm_100")
@pytest.mark.parametrize("window", [None, 96])
def test_tma_prefill_attention_matches_pointer_kernel(window):
    """The TMA prefill kernel against the pointer kernel: several requests, prefixes (chunked
    prefill), query counts that do not fill a tile, scattered page-1 slots, a window."""
    from simpleloop.kernels.rel_bias_attention_triton import rel_bias_attention_fwd, rel_bias_attention_prefill

    torch.manual_seed(5 if window else 6)
    (q, k_buf, v_buf, tab, sinks), kw = _prefill_attention_case(
        window, h=6, hkv=2, d=128, ext=256, dr=16, q_lens=[200, 64, 333, 129], prefixes=[0, 40, 300, 7])
    ref = rel_bias_attention_fwd(q, k_buf, v_buf, tab, sinks, **kw).float()
    got = rel_bias_attention_prefill(q, k_buf, v_buf, tab, sinks, **kw).float()
    # the same operations in another tile shape: the online softmax's rescaling order differs
    assert float((got - ref).norm() / ref.norm()) < 5e-3
    assert float((got - ref).abs().max()) <= 0.02 * float(ref.abs().max())


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
                    reason="the bias rows are prefetched on sm_100")
@pytest.mark.parametrize("window", [None, 1024])
def test_tma_prefill_bias_prefetch_changes_nothing(window, monkeypatch):
    """The TMA prefill kernel with its bias rows prefetched ahead of their loads (``TMA_PREFILL_PREFETCH``
    key blocks) against no prefetch, at Inkling 2 Mini's shapes (24 / 8 heads of 128, 1024 distances): the
    same bits for every lookahead, also one past the last key block."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(7 if window else 8)
    args, kw = _prefill_attention_case(
        window, h=24, hkv=8, d=128, ext=1024, dr=16, q_lens=[300, 64, 700, 129], prefixes=[0, 40, 500, 7])
    outs = []
    for pf in (0, 1, 8, 24):
        monkeypatch.setattr(RB, "TMA_PREFILL_PREFETCH", pf)
        outs.append(RB.rel_bias_attention_prefill(*args, **kw))
    for out in outs[1:]:
        assert torch.equal(outs[0].view(torch.int16), out.view(torch.int16))


# ------------------------------------------------- staggered bias table (sm_100)
def _stag_ok() -> bool:
    if not torch.cuda.is_available():
        return False
    from simpleloop.kernels import rel_bias_attention_triton as RB

    return torch.cuda.get_device_capability()[0] in RB.STAG_ARCHS


stag = pytest.mark.skipif(not _stag_ok(), reason="the staggered bias table runs on sm_100")
# Inkling 2 Mini's attention shapes: (heads, kv heads, head dim, extent, d_rel)
INK = dict(h=24, hkv=8, d=128, ext=1024, dr=16)


@stag
@pytest.mark.parametrize("window", [None, 1024])
def test_staggered_bias_table_holds_the_gemm_values(window):
    """Every distance a query can use, read back from the staggered table (row x of head h at
    front + (h TP + x) pitch, bias(dist) at start + extent - dist), equals rel @ proj bit for bit. Each block of
    128 queries has a slot of rows of its own; its first row is shifted so that every key block the pointer kernel
    visits for it starts its bias tile at a multiple of 8 values (TMA's alignment)."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(11)
    q_lens, prefixes = [300, 64, 700, 129, 1], [0, 40, 1500, 7, 3]
    (q, _, _, tab, _), kw, rel, proj = _prefill_attention_case(window, **INK, q_lens=q_lens, prefixes=prefixes, with_rel=True)
    t, h, ext = tab.shape
    sp = RB.stag_proj(proj)
    pitch = RB.stag_pitch(ext)
    assert sp.shape == (8, proj.shape[0], pitch - 1) and pitch % 8 == 1
    mbs = -(-max(q_lens) // 128)
    tok, need, row_start, tp = RB.stag_rows(kw["q_indptr"], kw["q_pos0"], kw["kv_pos0"], t, ext, window, max(q_lens))
    assert tp % 8 == 0 and tok.shape == need.shape == (tp,) and row_start.shape == (len(q_lens) * mbs,) and int(tok.max()) < t
    buf, front = RB.stag_table(rel, sp, tok, need, tp, ext, 128)
    torch.cuda.synchronize()
    rows = buf[front : front + h * tp * pitch].view(h, tp, pitch)[:, :, 1 : 1 + ext].flip(2).transpose(0, 1)  # [x, h, dist]
    dist = torch.arange(ext, device="cuda")
    starts = kw["kv_pos0"].tolist()
    q0 = 0
    for b, (n, pre, s0) in enumerate(zip(q_lens, prefixes, starts)):
        for mb in range(-(-n // 128)):
            r0, m = int(row_start[b * mbs + mb]), min(128, n - 128 * mb)
            first = pre + 128 * mb
            k0 = s0 if window is None else max(s0, first - window + 1)  # the pointer kernel's first key block
            assert (front + r0 * pitch + ext - first + k0) % 8 == 0
            pos = first + torch.arange(m, device="cuda")
            assert torch.equal(tok[r0 : r0 + m].long(), q0 + 128 * mb + torch.arange(m, device="cuda"))
            assert torch.equal(need[r0 : r0 + m].long(), (pos - s0).clamp(max=ext - 1))
            usable = dist[None, None, :] <= (pos - s0)[:, None, None]
            got = rows[r0 : r0 + m].contiguous().view(torch.int16)
            want = tab[q0 + 128 * mb : q0 + 128 * mb + m].contiguous().view(torch.int16)
            assert not bool(((got != want) & usable).any())
        q0 += n


@cuda
@pytest.mark.parametrize("nq,bh", [(4, 512), (3, 256)])
def test_attn_res_one_block_token_tile_keeps_bits(nq, bh):
    """Prefill AttnRes with one finished block on one token per program (``ATTN_RES_PREFILL_ONE_BLOCK``) against
    the two-token tile it replaces: fp32 and normalised outputs bit for bit, at Inkling 2 Mini's width, token counts
    that fill the tiles and not, bf16 blocks as the model's, random and repeated rows. On GPUs outside
    ``ATTN_RES_ONE_BLOCK_ARCHS`` (H200: there the 4-query one-token tile changes bits) both runs take the two-token
    tile, so the test checks that the dispatch keeps it there."""
    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(nq)
    h = 2304
    for t in (513, 2048, 8191):
        blocks = (torch.randn(t, 1, h, device="cuda") * 2).to(torch.bfloat16)
        partial = (torch.randn(t, h, device="cuda") * 2).to(torch.bfloat16)
        if t == 2048:
            blocks[1::2] = blocks[::2]
        queries = torch.randn(nq, h, device="cuda") * 0.05
        outs = {}
        for one_block in (True, False):
            saved = dict(K.ATTN_RES_PREFILL_ONE_BLOCK)
            if not one_block:
                K.ATTN_RES_PREFILL_ONE_BLOCK.clear()
            try:
                o32 = torch.empty(nq, t, h, device="cuda")
                on = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
                K.attn_res(blocks, partial, queries, eps=1e-6, out32=o32, out_norm=on, norm_eps=1e-6)
                outs[one_block] = (o32, on)
            finally:
                K.ATTN_RES_PREFILL_ONE_BLOCK.update(saved)
        assert K.ATTN_RES_PREFILL_ONE_BLOCK.get((nq, True)) == ("tile", 1, bh)
        assert torch.equal(outs[True][0].view(torch.int32), outs[False][0].view(torch.int32)), t
        assert torch.equal(outs[True][1].view(torch.int16), outs[False][1].view(torch.int16)), t


@cuda
@pytest.mark.parametrize("dynamic", [False, True])
def test_attn_prologue_dense_kv_copy(dynamic):
    """The attention prologue with ``kv_dense`` (DENSE): every output as without it, bit for bit, and the extra
    copy of k / v at each token's own row equal to what the KV pool got at the token's slot."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(3 + dynamic)
    heads, kv_heads, d, d_rel, kw = 24, 8, 128, 16, 4  # Inkling 2 Mini's attention
    b, l = 3, 40
    t, c = b * l, kv_heads * d
    p2 = triton.next_power_of_2
    pos = torch.arange(l, device="cuda").repeat(b).int()
    ext = torch.arange(l, device="cuda").repeat(b).int()
    nslots = t + 64
    perm = torch.randperm(nslots, device="cuda").long()
    cur, hist = perm[:t].view(b, l), perm[t:]
    req = torch.arange(b, device="cuda").repeat_interleave(l)
    win = pos.long()[:, None] - torch.arange(kw, device="cuda")[None, :]
    own = torch.arange(l, device="cuda").repeat(b)[:, None] - torch.arange(kw, device="cuda")[None, :]
    slots = torch.where(own >= 0, cur[req[:, None], own.clamp(min=0)], hist[win.clamp(min=0) % 64]).contiguous()
    loc = cur.reshape(-1).int()
    kv_loc = torch.randperm(t + 30, device="cuda")[:t].int()
    rel_col = 2 * heads * d + heads
    yq = torch.randn(t, rel_col + heads * d_rel, device="cuda").to(torch.bfloat16)
    yk = torch.randn(t, c + kv_heads * kw, device="cuda").to(torch.bfloat16)
    yv = torch.randn(t, c + kv_heads * kw, device="cuda").to(torch.bfloat16)
    q_scale, rel_scale = torch.randn(heads, d, device="cuda"), torch.randn(heads, d_rel, device="cuda")
    wk, wv = torch.randn(kw, c, device="cuda"), torch.randn(kw, c, device="cuda")
    sk0 = torch.randn(nslots, c, device="cuda").to(torch.bfloat16)
    sv0 = torch.randn(nslots, c, device="cuda").to(torch.bfloat16)
    outs = []
    for dense in (False, True):
        q = torch.empty(t, heads, d, device="cuda", dtype=torch.bfloat16)
        rel = torch.empty(t, heads, d_rel, device="cuda", dtype=torch.bfloat16)
        sk, sv = sk0.clone(), sv0.clone()
        kc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
        vc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
        kd = torch.full((t, kv_heads, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        vd = torch.full((t, kv_heads, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        K._attn_prologue_kernel[(t, 3)](
            yq, yk, yv, yq.stride(0), yk.stride(0), yv.stride(0), rel_col, c, c, q_scale, rel_scale, q, rel,
            sk, sv, kc, vc, wk, wv, loc, kv_loc, slots, pos, ext, 3.0, 2.0, 2.5, 1e-6, 0.3, 4.0,
            math.sqrt((2 * kw + 1) if dynamic else (kw + 1)), H=heads, HP=p2(heads), D=d, DR=d_rel,
            DRP=p2(d_rel), HKV=kv_heads, HKVP=p2(kv_heads), KW=kw, LOG=False, DYN=dynamic, USE_PDL=False,
            PRE=False, Kd=kd if dense else None, Vd=vd if dense else None, DENSE=dense, num_warps=4)
        outs.append((q, rel, sk, sv, kc, vc))
    for a, bb in zip(*outs):
        assert torch.equal(a.view(torch.int16), bb.view(torch.int16))
    kc, vc = outs[1][4], outs[1][5]
    assert torch.equal(kd.view(t, c).view(torch.int16), kc[kv_loc.long()].view(torch.int16))
    assert torch.equal(vd.view(t, c).view(torch.int16), vc[kv_loc.long()].view(torch.int16))


@stag
@pytest.mark.parametrize("shape", ["small", "inkling", "fresh"])
@pytest.mark.parametrize("window", [None, "window"])
def test_staggered_prefill_attention_equals_the_tma_kernel(shape, window, monkeypatch):
    """The prefill attention on the staggered table against ``rel_bias_attention_prefill`` on the plain table:
    the same key blocks and the same bias values, so the same bits. Several requests, prefixes (chunked prefill),
    query counts that do not fill a tile or reach it, scattered page-1 slots, a window (shorter than the extent,
    and the extent), distances past the extent; and against the pointer kernel within its test's rule."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(13)
    if shape == "small":
        dims = dict(h=6, hkv=2, d=128, ext=256, dr=16)
        q_lens, prefixes, win = [200, 64, 333, 129], [0, 40, 300, 7], 96
    elif shape == "fresh":  # no cached prefixes: also the keys in token order (``kv_dense``)
        dims = INK
        q_lens, prefixes, win = [1024, 700, 300, 64, 129, 1], [0] * 6, 1024
    else:
        dims = INK
        q_lens, prefixes, win = [300, 64, 700, 129, 1024, 65, 1], [0, 40, 500, 7, 2100, 1023, 5], 1024
    window = win if window else None
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj = _prefill_attention_case(
        window, **dims, q_lens=q_lens, prefixes=prefixes, with_rel=True)
    sp = RB.stag_proj(proj)
    # the engine takes this path from STAG_MIN_TOKENS query tokens on, while the table's offsets fit int32
    assert RB.stag_prefill_ok(q, k_buf, kw["gate"], kw["max_q_len"], rel, sp, len(q_lens)) == (q.shape[0] >= RB.STAG_MIN_TOKENS)
    assert not RB.stag_prefill_ok(q, k_buf, kw["gate"], kw["max_q_len"], rel, sp, 10**6)
    cache: dict = {}
    got = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=dims["ext"], cache=cache, cache_key=window,
                                             **kw)
    assert ("stag_rows", window) in cache
    ref = RB.rel_bias_attention_prefill(q, k_buf, v_buf, tab, sinks, **kw)
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
    # the programs launched in the other order (the longest first is the default): the same programs
    alt = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=dims["ext"], cache=cache,
                                             cache_key=window, heavy_first=not RB.STAG_HEAVY_FIRST, **kw)
    assert torch.equal(ref.view(torch.int16), alt.view(torch.int16))
    if not any(prefixes):  # a fresh batch: the keys in token order (the prologue's copy) instead of the gathers
        idx = kw["kv_indices"].long()
        dense = (k_buf[idx].contiguous(), v_buf[idx].contiguous())
        alt = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=dims["ext"], cache=cache,
                                                 cache_key=window, kv_dense=dense, **kw)
        assert torch.equal(ref.view(torch.int16), alt.view(torch.int16))
    again = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=dims["ext"], cache=cache,
                                               cache_key=window, **kw)
    assert torch.equal(got.view(torch.int16), again.view(torch.int16))  # with the cached row map
    if q.shape[0] >= RB.STAG_TWO_PER_SM_MIN_TOKENS:  # the other occupancy (two programs per SM / one): same bits
        monkeypatch.setattr(RB, "STAG_TWO_PER_SM", {} if RB.STAG_TWO_PER_SM else {10: (2, 128)})
        other = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=dims["ext"], cache=cache,
                                                   cache_key=window, **kw)
        assert torch.equal(ref.view(torch.int16), other.view(torch.int16))
    ptr = RB.rel_bias_attention_fwd(q, k_buf, v_buf, tab, sinks, **kw).float()
    assert float((got.float() - ptr).norm() / ptr.norm()) < 5e-3


@pytest.mark.skipif(not _tma_ok(), reason="TMA prefill kernel: sm_90 / sm_100")
@pytest.mark.parametrize("window", [None, 1024])
def test_static_kv_tables_give_the_exact_calls_bits(window):
    """A chunk graph's attention tables (``attention/rel_bias_backend.py``): the index table at a static
    capacity (``kv_rows``, its entries past the batch's stale), empty requests after the batch's and the query
    bound at the graph's token bucket. The prefill kernels copy only the rows in use (``gather_kv_rows``: the
    values of ``index_select``) and their extra programs have no work: the exact call's bits, on the TMA kernel
    and (sm_100) on the staggered table."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(21)
    q_lens, prefixes = [300, 64, 700, 129, 1], [0, 40, 500, 7, 1100]
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj = _prefill_attention_case(
        window, **INK, q_lens=q_lens, prefixes=prefixes, with_rel=True)
    n_slots = k_buf.shape[0]
    total = int(kw["kv_indptr"][-1])
    cap = total + 3000
    stale = torch.randint(0, n_slots, (cap - total,), device="cuda", dtype=torch.int32)
    kc, vc = RB.gather_kv_rows(k_buf, v_buf, torch.cat([kw["kv_indices"], stale]), kw["kv_indptr"])
    idx = kw["kv_indices"].long()
    assert kc.shape[0] == cap and torch.equal(kc[:total], k_buf[idx]) and torch.equal(vc[:total], v_buf[idx])
    z = RB.GATHER_ZERO_ROWS  # (then zero rows: what TMA reads past a buffer of the batch's rows)
    assert not kc[total : total + z].any() and not vc[total : total + z].any()
    empty = 3  # requests without queries or keys after the batch's, as a graph of more requests has
    dev = q.device
    pad = lambda x, v: torch.cat([x, torch.full((empty,), v, dtype=x.dtype, device=dev)])  # noqa: E731
    static = dict(kw, kv_indices=torch.cat([kw["kv_indices"], stale]), kv_indptr=pad(kw["kv_indptr"], total),
                  q_indptr=pad(kw["q_indptr"], q.shape[0]), kv_pos0=pad(kw["kv_pos0"], 0), q_pos0=pad(kw["q_pos0"], 0),
                  max_q_len=2048, kv_rows=cap)
    ref = RB.rel_bias_attention_prefill(q, k_buf, v_buf, tab, sinks, **kw)
    got = RB.rel_bias_attention_prefill(q, k_buf, v_buf, tab, sinks, **static)
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
    if _stag_ok():
        sp = RB.stag_proj(proj)
        ref = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=INK["ext"], cache={},
                                                 cache_key=window, **kw)
        got = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=INK["ext"], cache={},
                                                 cache_key=window, **static)
        assert torch.equal(ref.view(torch.int16), got.view(torch.int16))


def _far_ok() -> bool:
    if not _stag_ok() or torch.cuda.get_device_capability()[0] != 10:
        return False
    from simpleloop.kernels import rel_bias_attention_triton as RB

    return RB._fa4() is not None


@pytest.mark.skipif(not _far_ok(), reason="the far-key split runs on sm_100 with FlashAttention 4")
def test_far_key_split_matches_the_one_kernel_path():
    """A full-attention layer's prefill split at the bias extent (round 8): the band of the last ``extent`` keys with
    the bias and the sink on the staggered kernel, the keys before it on FlashAttention 4, merged by their
    log-sum-exp, then the gate. Long prefixes, several requests (one too short to have far keys), scattered page-1
    slots: within the pointer kernel's rule of the one-kernel path, and no NaN for the queries without far keys."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(17)
    q_lens, prefixes = [700, 64, 1024, 300], [9000, 0, 3000, 12000]
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj = _prefill_attention_case(
        None, **INK, q_lens=q_lens, prefixes=prefixes, with_rel=True)
    sp = RB.stag_proj(proj)
    kv_lens = [p + n for p, n in zip(prefixes, q_lens)]
    assert RB.far_prefill_ok(q, None, kv_lens, None, 1024) and not RB.far_prefill_ok(q, 1024, kv_lens, None, 1024)
    assert not RB.far_prefill_ok(q, None, kv_lens, 4096, 1024) and not RB.far_prefill_ok(q, None, [100, 200], None, 1024)
    assert not RB.far_prefill_ok(q, None, kv_lens, None, 64)  # (few queries: FA4 would build another kernel)
    one = RB.rel_bias_attention_prefill_stag(q, k_buf, v_buf, rel, sp, sinks, extent=INK["ext"], cache={}, cache_key=None,
                                             **kw).float()
    kw2 = {k: v for k, v in kw.items() if k != "window"}
    got = RB.rel_bias_attention_prefill_far(q, k_buf, v_buf, rel, sp, sinks, extent=INK["ext"], kv_lens=kv_lens,
                                            cache={}, **kw2).float()
    assert not torch.isnan(got).any()
    ptr = RB.rel_bias_attention_fwd(q, k_buf, v_buf, tab, sinks, **kw).float()
    for out in (got, one):
        assert float((out - ptr).norm() / ptr.norm()) < 5e-3
        assert float((out - ptr).abs().max()) <= 0.02 * float(ptr.abs().max())
    assert float((got - one).norm() / one.norm()) < 5e-3


@pytest.mark.skipif(not _far_ok(), reason="the far-key split runs on sm_100 with FlashAttention 4")
@pytest.mark.parametrize("q_lens,prefixes", [
    ([4096], [9000]), ([5000], [4096]), ([4100], [3000]), ([700, 64, 1024, 300], [9000, 0, 3000, 12000])])
def test_far_key_calls_keep_the_packed_varlen_bits(q_lens, prefixes, monkeypatch):
    """The far keys on FA4 with one query head per tile (``FAR_PACK_GQA`` off) and, for one request of
    ``FAR_DENSE_MIN_QUERIES``+ queries with far keys for each, on FA4's dense kernel (``FAR_DENSE``): the whole split's
    output bit for bit that of the packed varlen call (round 8's form), and no FA4 kernel built after ``warm_up_far``
    whatever the query and key counts (one request of 4096 / 5000 queries, a request whose first queries have no far
    keys, which stays varlen, and several requests)."""
    import flash_attn.cute.interface as FI

    from simpleloop.kernels import rel_bias_attention_triton as RB

    torch.manual_seed(sum(q_lens) + len(q_lens))
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj = _prefill_attention_case(
        None, **INK, q_lens=q_lens, prefixes=prefixes, with_rel=True)
    sp = RB.stag_proj(proj)
    kv_lens = [p + n for p, n in zip(prefixes, q_lens)]
    kw2 = {k: v for k, v in kw.items() if k != "window"}

    def run():
        return RB.rel_bias_attention_prefill_far(q, k_buf, v_buf, rel, sp, sinks, extent=INK["ext"], kv_lens=kv_lens,
                                                 cache={}, **kw2)

    dense = len(q_lens) == 1 and q_lens[0] >= RB.FAR_DENSE_MIN_QUERIES and kv_lens[0] - INK["ext"] >= q_lens[0]
    assert RB._far_dense(q.shape[0], kv_lens, INK["ext"]) == dense
    assert RB.warm_up_far(torch.device("cuda"), INK["h"], INK["hkv"], INK["d"], INK["ext"], INK["dr"])
    built = []
    compile_ = FI.cute.compile
    monkeypatch.setattr(FI.cute, "compile", lambda *a, **k: built.append(1) or compile_(*a, **k))
    got = run()
    torch.cuda.synchronize()
    assert not built
    monkeypatch.setattr(FI.cute, "compile", compile_)
    monkeypatch.setattr(RB, "FAR_PACK_GQA", True)
    monkeypatch.setattr(RB, "FAR_DENSE", False)
    ref = run()
    assert torch.equal(ref.view(torch.int16), got.view(torch.int16))


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=cuda)])
def test_message_gate_products_keep_bmms_bits(dev):
    """The message gates' batched products (``inkling_triton._bmm``: ``torch.bmm`` into an output of its own, which
    skips the Python router torch keeps in front of ``aten::bmm``) give ``torch.bmm``'s values bit for bit, in the
    shapes and layouts the gates take (a slice of the stacked gate inputs, the transposed down / up weights)."""
    pytest.importorskip("triton")  # the module imports Triton (not installed with the CPU wheel of torch)
    from simpleloop.kernels import inkling_triton as K

    g = torch.Generator(device="cpu").manual_seed(0)
    g_in = torch.randn(4, 300, 2 * 256, generator=g).to(dev, torch.bfloat16)
    down = torch.randn(4, 64, 2 * 256, generator=g).to(dev, torch.bfloat16)
    up = torch.randn(4, 2 * 256, 64, generator=g).to(dev)
    for a, b in ((g_in[:3], down[:3].transpose(1, 2)), (g_in[3:], down[3:].transpose(1, 2))):
        got, want = K._bmm(a, b), torch.bmm(a, b)
        assert got.dtype == want.dtype and got.shape == want.shape and got.is_contiguous()
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    a = torch.bmm(g_in, down.transpose(1, 2)).float()
    assert torch.equal(K._bmm(a, up.transpose(1, 2)), torch.bmm(a, up.transpose(1, 2)))


def test_kv_groups_bound_the_gathered_keys():
    """``kv_groups``: consecutive requests whose keys add up to at most the limit, a request with more alone, the key
    and query ranges in the batch's tables; None when the batch fits."""
    pytest.importorskip("triton")
    from simpleloop.kernels import rel_bias_attention_triton as RB

    assert RB.kv_groups([5, 6, 7], [1, 1, 1], 18) is None
    assert RB.kv_groups([5, 6, 7], [1, 2, 3], 11) == [(0, 2, 0, 11, 0, 3), (2, 3, 11, 18, 3, 6)]
    assert RB.kv_groups([30, 4, 4, 40, 1], [3, 1, 1, 2, 1], 10) == [
        (0, 1, 0, 30, 0, 3), (1, 3, 30, 38, 3, 5), (3, 4, 38, 78, 5, 7), (4, 5, 78, 79, 7, 8)]
    # at most three blocks of 128 queries: a request takes whole ones, one of more than three is alone
    assert RB.query_blocks([1, 128, 129, 600]) == 1 + 1 + 2 + 5
    assert RB.kv_groups([1, 128, 129, 600, 5], [1, 128, 129, 600, 5], 10**9, 3) == [
        (0, 2, 0, 129, 0, 129), (2, 3, 129, 258, 129, 258), (3, 4, 258, 858, 258, 858), (4, 5, 858, 863, 858, 863)]
    assert RB.kv_groups([9, 9, 9], [128, 128, 128], 10**9, 3) is None and len(RB.kv_groups([9, 9, 9], [1, 1, 1], 9, 3)) == 3
    assert [g[:2] for g in RB.kv_groups([9] * 7, [9] * 7, 10**9, 3)] == [(0, 3), (3, 6), (6, 7)]  # (each group counts anew)
    assert RB.gather_limit(1 << 20) == 1 << 20 and RB.gather_limit(1000) == RB.GATHER_MAX_ROWS


def _shared_prefix_case(window, n_req, prefix, q_lens, seed):
    """``_prefill_attention_case`` with every request behind the same cached prefix (the same slots), as requests
    behind one prefix-cache hit in an extend batch."""
    torch.manual_seed(seed)
    dims = INK
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj = _prefill_attention_case(
        window, **dims, q_lens=q_lens, prefixes=[prefix] * n_req, with_rel=True)
    # point every request's prefix at the first request's slots
    seq = [prefix + n for n in q_lens]
    starts = [0 if window is None else max(0, prefix - window + 1)] * n_req
    lens = [s - st for s, st in zip(seq, starts)]
    idx = kw["kv_indices"].clone()
    off = 0
    first = idx[: prefix - starts[0]].clone()
    for n in lens:
        idx[off : off + prefix - starts[0]] = first
        off += n
    kw["kv_indices"] = idx
    return (q, k_buf, v_buf, tab, sinks), kw, rel, proj, lens


@pytest.mark.skipif(not _tma_ok(), reason="TMA prefill kernel: sm_90 / sm_100")
@pytest.mark.parametrize("window", [None, 1024])
def test_prefill_in_groups_gives_the_whole_calls_bits(window):
    """Requests behind one cached prefix in one extend batch, whose gathered keys exceed the limit, run in groups
    of requests (``prefill_in_groups``): each request's output is the whole call's, bit for bit, on the TMA kernel,
    the staggered kernel (sm_100) and the far-key split (sm_100 with FlashAttention 4)."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    q_lens = [700, 64, 1024, 300, 129, 1]
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj, kv_lens = _shared_prefix_case(window, len(q_lens), 9000, q_lens, 23)
    gate, scale, mq = kw["gate"], kw["scale"], kw["max_q_len"]
    tables = {k: kw[k] for k in ("kv_indices", "kv_indptr", "kv_pos0", "q_indptr", "q_pos0", "max_q_len")}
    limit = 2 * max(kv_lens)
    assert len(RB.kv_groups(kv_lens, q_lens, limit)) == 3
    sp = RB.stag_proj(proj)
    paths = ["tma"] + (["stag"] if _stag_ok() else []) + (["far"] if window is None and _far_ok() else [])
    for path in paths:
        def call(rows, tabs, lens, cache):
            r = slice(None) if rows is None else rows
            if path == "far":
                return RB.rel_bias_attention_prefill_far(q[r], k_buf, v_buf, rel[r], sp, sinks[r], scale=scale,
                                                         gate=gate[r], extent=INK["ext"], kv_lens=lens, cache=cache,
                                                         max_kv_len=max(kv_lens), **tabs)
            if path == "stag":
                return RB.rel_bias_attention_prefill_stag(q[r], k_buf, v_buf, rel[r], sp, sinks[r], scale=scale,
                                                          window=window, gate=gate[r], extent=INK["ext"], cache=cache,
                                                          cache_key=window, **tabs)
            return RB.rel_bias_attention_prefill(q[r], k_buf, v_buf, tab[r], sinks[r], scale=scale, window=window,
                                                 gate=gate[r], **tabs)

        whole = RB.prefill_in_groups(call, tables, kv_lens, q_lens, 10**9, {})
        cache: dict = {}
        got = RB.prefill_in_groups(call, tables, kv_lens, q_lens, limit, cache, key="k")
        assert sum(1 for k in cache if k[:2] == ("kv_group", "k")) == 3
        assert torch.equal(whole.view(torch.int16), got.view(torch.int16)), path
        again = RB.prefill_in_groups(call, tables, kv_lens, q_lens, limit, cache, key="k")  # (cached group tables)
        assert torch.equal(got.view(torch.int16), again.view(torch.int16)), path


@pytest.mark.skipif(not _far_ok(), reason="the far-key split runs on sm_100 with FlashAttention 4")
def test_far_split_builds_no_kernel_past_the_warm_up(monkeypatch):
    """Short requests beside a long one behind a cached prefix: FlashAttention 4 would route such a batch (more request
    slots than query tiles) to its dynamic varlen scheduler, a kernel of its own built while serving (~5 s on B200),
    and a group of ``prefill_in_groups`` may route where its batch does not. The far-key split takes the kernel
    ``warm_up_far`` built, whole and in groups (nothing more is built), and the groups give the whole call's bits."""
    import flash_attn.cute.interface as FI

    from simpleloop.kernels import rel_bias_attention_triton as RB

    assert RB.warm_up_far(torch.device("cuda"), INK["h"], INK["hkv"], INK["d"], INK["ext"], INK["dr"])
    q_lens = [1024] + [16] * 40
    (q, k_buf, v_buf, tab, sinks), kw, rel, proj, kv_lens = _shared_prefix_case(None, len(q_lens), 9000, q_lens, 29)
    tables = {k: kw[k] for k in ("kv_indices", "kv_indptr", "kv_pos0", "q_indptr", "q_pos0", "max_q_len")}
    assert RB.far_prefill_ok(q, None, kv_lens, None, kw["max_q_len"])
    sp, gate = RB.stag_proj(proj), kw["gate"]

    def call(rows, tabs, lens, cache):
        r = slice(None) if rows is None else rows
        return RB.rel_bias_attention_prefill_far(q[r], k_buf, v_buf, rel[r], sp, sinks[r], scale=kw["scale"],
                                                 gate=gate[r], extent=INK["ext"], kv_lens=lens, cache=cache,
                                                 max_kv_len=max(kv_lens), **tabs)

    built = []
    compile_ = FI.cute.compile
    monkeypatch.setattr(FI.cute, "compile", lambda *a, **k: built.append(1) or compile_(*a, **k))
    whole = RB.prefill_in_groups(call, tables, kv_lens, q_lens, 10**9, {})
    limit = sum(kv_lens) // 3
    assert len(RB.kv_groups(kv_lens, q_lens, limit)) >= 3
    got = RB.prefill_in_groups(call, tables, kv_lens, q_lens, limit, {}, key="k")
    torch.cuda.synchronize()
    assert not built
    assert torch.equal(whole.view(torch.int16), got.view(torch.int16))


@pytest.mark.skipif(not _stag_ok(), reason="the staggered bias table: sm_90 / sm_100")
@pytest.mark.parametrize("window", [None, 1024])
def test_many_short_prompts_take_a_bounded_bias_table(window, monkeypatch):
    """A fresh batch of many short prompts (170 of 64-128 tokens in one forward ran out of memory in a 2.4 GiB staggered
    table): the table has the rows of the prompts' own blocks, and past ``STAG_TABLE_MAX_BYTES`` the batch runs in groups of
    requests, its keys in token order (``kv_dense``) sliced with them: the bits of one call whose table has rows for any split."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    g = torch.Generator().manual_seed(5)
    q_lens = torch.randint(1, 200, (40,), generator=g).tolist()
    (q, k_buf, v_buf, _, sinks), kw, rel, proj = _prefill_attention_case(
        window, **INK, q_lens=q_lens, prefixes=[0] * len(q_lens), with_rel=True)
    sp, idx = RB.stag_proj(proj), kw["kv_indices"].long()
    dense = (k_buf[idx].contiguous(), v_buf[idx].contiguous())
    tables = {k: kw[k] for k in ("kv_indices", "kv_indptr", "kv_pos0", "q_indptr", "q_pos0", "max_q_len")}
    sizes, table = [], RB.stag_table
    monkeypatch.setattr(RB, "stag_table", lambda *a: (out := table(*a), sizes.append(2 * out[0].numel()))[0])

    def call(rows, tabs, lens, cache):
        r = slice(None) if rows is None else rows
        return RB.rel_bias_attention_prefill_stag(
            q[r], k_buf, v_buf, rel[r], sp, sinks[r], scale=kw["scale"], window=window, gate=kw["gate"][r], extent=INK["ext"],
            cache=cache, cache_key=window, kv_dense=tuple(x[r] for x in dense), **tabs)

    want = call(None, tables, q_lens, {})
    blocks = RB.query_blocks(q_lens)
    exact = RB.prefill_in_groups(call, dict(tables, q_blocks=blocks), q_lens, q_lens, sum(q_lens), {}, max_blocks=blocks)
    monkeypatch.setattr(RB, "STAG_TABLE_MAX_BYTES", sizes[0] // 5)
    most = RB.stag_max_blocks(INK["h"], sp)
    split = RB.prefill_in_groups(call, tables, q_lens, q_lens, sum(q_lens), {}, key="k", max_blocks=most)
    assert sizes[1] < sizes[0] and len(sizes) > 4 and max(sizes[2:]) < sizes[0] // 5 * 1.1, sizes
    for got in (exact, split):
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))


def test_the_bias_tables_rows_and_bound():
    """``stag_rows`` with the batch's own blocks: the rows of a table for any split of the tokens, without those that no block
    reads. ``stag_max_blocks``: as many blocks as fit 1 GiB."""
    pytest.importorskip("triton")
    from simpleloop.kernels import rel_bias_attention_triton as RB

    n, row = RB.stag_max_blocks(24, torch.empty(8, 16, RB.stag_pitch(1024) - 1)), 2 * 24 * RB.STAG_SLOT * RB.stag_pitch(1024)
    assert n * row <= 1 << 30 < (n + 1) * row
    lens = [1, 128, 129, 600, 5]
    indptr, pos = torch.tensor([0, *itertools.accumulate(lens)]), torch.zeros(5, dtype=torch.int64)
    blocks = RB.query_blocks(lens)
    any_split = RB.stag_rows(indptr, pos, pos, sum(lens), 1024, None, 600)
    own = RB.stag_rows(indptr, pos, pos, sum(lens), 1024, None, 600, q_blocks=blocks)
    assert own[3] == RB.STAG_SLOT * blocks < any_split[3] and torch.equal(own[2], any_split[2])
    assert torch.equal(any_split[0][: own[3]], own[0]) and torch.equal(any_split[1][: own[3]], own[1])
    for starts, m in zip(own[2].view(5, -1), lens):
        last = (m - 1) // 128
        assert int(starts[last]) + m - 128 * last <= own[3]


def test_the_model_runs_many_short_prompts_in_groups(monkeypatch):
    """``_prefill_attention`` of a fresh batch whose bias table passes the bound: groups of requests, each with its keys in
    token order and its own number of blocks, whatever the limit of gathered keys (it gathers none)."""
    pytest.importorskip("triton")
    from simpleloop.kernels import rel_bias_attention_triton as RB
    from simpleloop.models.inkling2 import _prefill_attention

    calls = []

    def stag(q, k_buf, v_buf, rel, sp, sinks, *, kv_dense, q_blocks, **kw):
        calls.append((q.shape[0], q_blocks))
        assert torch.equal(kv_dense[0], q)
        return q

    monkeypatch.setattr(RB, "stag_prefill_ok", lambda *a: True)
    monkeypatch.setattr(RB, "far_prefill_ok", lambda *a: False)
    monkeypatch.setattr(RB, "rel_bias_attention_prefill_stag", stag)
    monkeypatch.setattr(RB, "GATHER_MAX_ROWS", 1)
    sp, lens = torch.empty(8, 4, RB.stag_pitch(64) - 1), [70, 80, 130, 90, 20]
    t = sum(lens)
    q, indptr = torch.randn(t, 2, 8), torch.tensor([0, *itertools.accumulate(lens)])
    tables = dict(kv_indices=torch.arange(t), kv_indptr=indptr, kv_pos0=torch.zeros(5), q_indptr=indptr, q_pos0=torch.zeros(5),
                  max_q_len=130)
    fb = types.SimpleNamespace(scratch={}, req_to_token_pool=types.SimpleNamespace(max_context_len=1))
    for blocks, want in ((3, [(150, 2), (220, 3), (20, 1)]), (100, [(390, 6)])):
        monkeypatch.setattr(RB, "STAG_TABLE_MAX_BYTES", blocks * 2 * 2 * RB.STAG_SLOT * RB.stag_pitch(64))
        for window in (None, 16):
            fb.scratch.clear()
            calls.clear()
            attn = types.SimpleNamespace(head_dim=8, heads=2, window=window)
            out = _prefill_attention(attn, sp, q, torch.zeros(t, 2, 4), None, None, torch.zeros(4, 64), torch.zeros(t, 2),
                                     torch.zeros(t, 2), tables, fb, (q, q), lens, lens)
            assert torch.equal(out, q.reshape(t, -1)) and calls == want
