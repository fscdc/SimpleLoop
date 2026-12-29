"""Rows whose output a forward does not use (``ForwardBatch.active_rows``: a depth graph's stopped and padding rows,
``SIMPLELOOP_SKIP_UNUSED_ROWS``): the decode-size kernels of kernels/inkling_triton.py and kernels/split3.py return at
once for them (``inkling_triton.active_rows``). Every used row's outputs bit for bit those without the mask, the
unused rows' outputs and state rows untouched where the kernel writes into the caller's buffers; masks of every row,
none, a prefix (a depth graph's running rows) and a random set; Inkling 2 Mini's shapes, plain and programmatic
dependent launches. The wrappers pass the mask to launches of at least ``ACTIVE_MIN_WAVES`` waves only (smaller ones
compute every row): ``forced`` sets that bound to 0, so every launch here returns for unused rows."""

import math

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
LAUNCH_MODES = (False, True)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16 if x.element_size() == 2 else torch.int32)


@pytest.fixture(params=[True, False], ids=["forced", "default"])
def forced(request, monkeypatch):
    from simpleloop.kernels import inkling_triton as K

    if request.param:
        monkeypatch.setattr(K, "ACTIVE_MIN_WAVES", 0)
    return request.param


def _masks(t: int, g: torch.Generator) -> dict:
    return {"all": torch.ones(t, dtype=torch.bool), "none": torch.zeros(t, dtype=torch.bool),
            "prefix": torch.arange(t) < max(t // 3, 1), "random": torch.rand(t, generator=g) < 0.5}


@cuda
@pytest.mark.parametrize("t", [16, 160])
def test_attn_res_rows(t, forced):
    """The (token, query) AttnRes kernel: the messages' 48 queries, a layer's three and one; every output kind."""
    from simpleloop.kernels import inkling_triton as K

    g = torch.Generator().manual_seed(t)
    h = 2304
    for nb, nq in ((3, 48), (2, 3), (1, 1)):
        blocks = torch.randn(t, nb, h, generator=g).cuda()
        partial = torch.randn(t, h, generator=g).cuda()
        q = torch.randn(nq, h, generator=g).cuda()
        w = torch.randn(nq, h, generator=g).to("cuda", torch.bfloat16)

        def run(active):
            outs = (torch.full((nq, t, h), float("nan"), device="cuda", dtype=torch.bfloat16),
                    torch.full((nq, t, h), float("nan"), device="cuda"),
                    torch.full((nq, t, h), float("nan"), device="cuda", dtype=torch.bfloat16))
            K.attn_res(blocks, partial, q, eps=1e-6, norm_weight=w, norm_eps=1e-6, out_weighted=outs[0], active=active)
            K.attn_res(blocks, partial, q, eps=1e-6, out32=outs[1], out_norm=outs[2], norm_eps=1e-6, active=active)
            return outs

        ref = run(None)
        for kind, act in _masks(t, g).items():
            act = act.cuda()
            for a, b in zip(ref, run(act)):
                assert torch.equal(_bits(a[:, act]), _bits(b[:, act])), (nq, kind)
                assert not forced or bool(b[:, ~act].isnan().all()), (nq, kind)


@cuda
@pytest.mark.parametrize("t", [16, 64, 256])
def test_message_gates_rows(t, forced):
    """The message gates past the decode GEMVs' sizes: the up GEMM's row tiles (``gemm_split3``) and the combine."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels.split3 import split_terms

    g = torch.Generator().manual_seed(t + 1)
    hid, rank = 2304, 64
    for ng in (3, 1):
        x32 = torch.randn(ng, t, hid, generator=g).cuda()
        m32 = torch.randn(ng, t, hid, generator=g).cuda()
        g_in = torch.randn(ng, t, 2 * hid, generator=g).to("cuda", torch.bfloat16)
        down = (torch.randn(ng, rank, 2 * hid, generator=g) * 0.05).to("cuda", torch.bfloat16)
        up = (torch.randn(ng, 2 * hid, rank, generator=g) * 0.2).to(torch.bfloat16).float().cuda()  # (bf16 values)
        up3 = split_terms(up)
        nw = torch.randn(ng, hid, generator=g).to("cuda", torch.bfloat16)
        ref = K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3)
        for kind, act in _masks(t, g).items():
            act = act.cuda()
            got = K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3, active=act)
            assert torch.equal(_bits(ref[:, act]), _bits(got[:, act])), (ng, kind)


@cuda
@pytest.mark.parametrize("m", [16, 64, 100, 256])
def test_split3_row_tiles(m, forced):
    """``gemm_split3`` with a row mask: the router's logits (split-K past 64 rows: an M tile of unused rows leaves
    its counters zero) and a gate's batched up GEMM, three-term and one-term weights."""
    from simpleloop import kernels
    from simpleloop.kernels.split3 import gemm_split3, split3, split_terms

    g = torch.Generator().manual_seed(m)
    shapes = (((), 128, 2304), ((3,), 4608, 64))
    for batch, n, k in shapes:
        a = torch.randn(*batch, m, k, generator=g).to("cuda", torch.bfloat16)
        w = torch.randn(*batch, n, k, generator=g).cuda() * 0.05
        for w3 in (split3(w), split_terms(w.to(torch.bfloat16).float())):
            ref = gemm_split3(a, w3, prefetch=True)
            for kind, act in _masks(m, g).items():
                act = act.cuda()
                got = gemm_split3(a, w3, prefetch=True, active=act)
                assert torch.equal(_bits(ref[..., act, :]), _bits(got[..., act, :])), (n, kind)
    assert all(bool((c == 0).all()) for c in kernels._LANE_SCRATCH.values())  # (the split-K counters)


def _conv_case(t: int, c: int, kw: int, g: torch.Generator):
    """A decode batch's conv inputs: positions, window slots (every window row from the state), state write rows."""
    pos = (torch.arange(t) % 5 + 3).int().cuda()
    nslots = t + 64
    perm = torch.randperm(nslots, generator=g).cuda()
    hist = perm[t:]
    win = pos.long()[:, None] - torch.arange(kw, device="cuda")[None, :]
    slots = torch.where(win == pos.long()[:, None], perm[:t, None], hist[win.clamp(min=0) % 64]).contiguous()
    return pos, torch.zeros(t, dtype=torch.int32, device="cuda"), slots, perm[:t].int(), nslots


@cuda
@pytest.mark.parametrize("topk", [0, 8])
@pytest.mark.parametrize("tiled", [False, True])
def test_conv_rows(topk, tiled):
    """The per-token conv (up to 63 tokens) and the token-tiled one (64+: 8 / 4 tokens a tile): output rows, and no
    state row written for an unused token; plain input and expert rows through a row map."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    g = torch.Generator().manual_seed(topk + tiled)
    t, c, kw = (160 if tiled else 24), 2304, 4
    pos, ext, slots, loc, nslots = _conv_case(t, c, kw, g)
    rows = torch.randperm(t * topk + 40, generator=g)[: t * topk].int().cuda() if topk else loc
    x = torch.randn(t * topk + 40 if topk else t, c, generator=g).to("cuda", torch.bfloat16)
    w = torch.randn(c, 1, kw, generator=g).cuda()
    res = torch.randn(t, c, generator=g).cuda()
    state0 = torch.randn(nslots, c, generator=g).to("cuda", torch.bfloat16)
    for kind, act in _masks(t, g).items():
        act = act.cuda()
        for use_pdl in LAUNCH_MODES:
            outs = []
            for a in (None, act.view(torch.uint8)):
                st = state0.clone()
                out = torch.full((t, c), float("nan"), device="cuda")
                common = dict(KW=kw, X_TOPK=topk, HAS_RES=True, HAS_ROWS=topk > 0, USE_PDL=use_pdl, PRE=True,
                              RPRE=True, Active=a, launch_pdl=use_pdl)
                if tiled:
                    bt, bc, nw = K.CONV_TILE[topk > 0]
                    K._conv_res_tile_kernel[(triton.cdiv(t, bt), triton.cdiv(c, bc))](
                        x, st, res, out, w, loc, slots, pos, ext, rows, t, c, x.stride(0), res.stride(0),
                        out.stride(0), math.sqrt(kw + 1), BT=bt, BC=bc, num_warps=nw, **common)
                else:
                    K._conv_res_kernel[(t, triton.cdiv(c, 256))](
                        x, st, res, out, w, loc, slots, pos, ext, rows, c, x.stride(0), res.stride(0), out.stride(0),
                        math.sqrt(kw + 1), BLOCK_C=256, num_warps=4, **common)
                outs.append((out, st))
            (ref, ref_st), (got, st) = outs
            assert torch.equal(_bits(ref[act]), _bits(got[act])), kind
            used = loc[act].long()
            assert torch.equal(_bits(ref_st[used]), _bits(st[used])), kind
            if not tiled:  # (a tile with a used token computes all of its tokens)
                assert bool(got[~act].isnan().all()) and torch.equal(st[loc[~act].long()], state0[loc[~act].long()])


@cuda
def test_attn_prologue_rows():
    """The attention prologue: q / rel rows of used tokens, and no K / V or conv state row for an unused one."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    g = torch.Generator().manual_seed(7)
    heads, kv_heads, d, d_rel, kw = 24, 8, 128, 16, 4
    t, c = 40, kv_heads * d
    p2 = triton.next_power_of_2
    pos, ext, slots, loc, nslots = _conv_case(t, c, kw, g)
    kv_loc = torch.randperm(t + 30, generator=g)[:t].int().cuda()
    rel_col = 2 * heads * d + heads
    yq = torch.randn(t, rel_col + heads * d_rel, generator=g).to("cuda", torch.bfloat16)
    yk = torch.randn(t, c, generator=g).to("cuda", torch.bfloat16)
    yv = torch.randn(t, c, generator=g).to("cuda", torch.bfloat16)
    q_scale, rel_scale = torch.randn(heads, d, generator=g).cuda(), torch.randn(heads, d_rel, generator=g).cuda()
    wk, wv = torch.randn(kw, c, generator=g).cuda(), torch.randn(kw, c, generator=g).cuda()
    sk0 = torch.randn(nslots, c, generator=g).to("cuda", torch.bfloat16)
    sv0 = torch.randn(nslots, c, generator=g).to("cuda", torch.bfloat16)
    for kind, act in _masks(t, g).items():
        act = act.cuda()
        for use_pdl in LAUNCH_MODES:
            outs = []
            for a in (None, act.view(torch.uint8)):
                q = torch.full((t, heads, d), float("nan"), device="cuda", dtype=torch.bfloat16)
                rel = torch.full((t, heads, d_rel), float("nan"), device="cuda", dtype=torch.bfloat16)
                sk, sv = sk0.clone(), sv0.clone()
                kc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
                vc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
                K._attn_prologue_kernel[(t, 3)](
                    yq, yk, yv, yq.stride(0), yk.stride(0), yv.stride(0), rel_col, c, c, q_scale, rel_scale, q, rel,
                    sk, sv, kc, vc, wk, wv, loc, kv_loc, slots, pos, ext, 3.0, 2.0, 2.5, 1e-6, 0.3, 4.0,
                    math.sqrt(kw + 1), H=heads, HP=p2(heads), D=d, DR=d_rel, DRP=p2(d_rel), HKV=kv_heads,
                    HKVP=p2(kv_heads), KW=kw, LOG=True, DYN=False, USE_PDL=use_pdl, PRE=True, Active=a, num_warps=4,
                    launch_pdl=use_pdl)
                outs.append((q, rel, sk, sv, kc, vc))
            ref, got = outs
            for x, y in zip(ref[:2], got[:2]):
                assert torch.equal(_bits(x[act]), _bits(y[act])) and bool(y[~act].isnan().all()), kind
            for (x, y), rows in zip(zip(ref[2:], got[2:]), (loc, loc, kv_loc, kv_loc)):  # state rows, K / V rows
                assert torch.equal(_bits(x[rows[act].long()]), _bits(y[rows[act].long()])), kind
            for y, y0, rows in ((got[2], sk0, loc), (got[3], sv0, loc)):
                assert torch.equal(y[rows[~act].long()], y0[rows[~act].long()]), kind
            for y in got[4:]:
                assert bool((y[kv_loc[~act].long()] == 0).all()), kind
