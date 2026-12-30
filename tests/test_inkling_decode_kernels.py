"""Inkling's decode-size kernels (kernels/inkling_triton.py, kernels/block_quant_moe.py): the variants that
load (or prefetch) what the step does not write before their PDL wait against the load-after-wait variants,
bit for bit, in the specializations Inkling 2 Mini runs (hidden 2304, 24 / 8 heads of 128, d_rel 16, stacks of
up to 8 rows). The engine uses every variant on sm_100 and those of ``triton_ops.PRELOAD_SM90`` on sm_90 too; the
equality is a property of the compiled code (for sm_90 two of the variants contract other products into fma: the
message gates' up GEMV and the single-load AttnRes), so these tests are what pins it."""

import math

import pytest
import torch

# the pre-wait variants are enabled where they are validated (``triton_ops.PRELOAD_ARCHS``; on sm_90 the kernels of
# ``PRELOAD_SM90``): on sm_90 the same sources gave other bits for the single-load AttnRes and the message gates' up
# GEMV (H200, 2026-12-02 and 2026-12-13)
blackwell = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
                               reason="pre-wait loads of every kernel are enabled on sm_100 only")
# the kernels whose pre-wait variants run on sm_90 as well (``PRELOAD_SM90``), and the unrolled down GEMV
# (``MSG_DOWN_UNROLL_ARCHS``): checked on both
prewait_gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
                                 reason="compute capability 9 or 10 (where the variants run)")
# the kernels called directly below are launched plainly and as programmatic dependent launches (the engine's)
LAUNCH_MODES = (False, True)
# (residual, output dtype) of the conv kernels in the engine: the attention output's conv with its residual and,
# at a block boundary, without one (fp32 out); the expert rows' conv (model dtype out)
FORMS = ((True, torch.float32), (False, torch.float32), (True, torch.bfloat16))


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32)



@prewait_gpu
@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
def test_message_gates_preload_changes_nothing(wdtype, monkeypatch):
    """``message_gates`` at decode sizes with Inkling 2 Mini's shapes (K = 4608, rank 64): the down GEMV
    with its weight rows prefetched before the wait, the up GEMV and the combine with their weights loaded
    before it, against every load after the wait: the same bits (zeros of both signs included). The engine's
    own gating: on sm_90 the up GEMV keeps its loads after the wait (``PRELOAD_SM90``)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import triton_ops as T_OPS

    hid, rank = 2304, 64
    g = torch.Generator().manual_seed(11)
    for ng, t in [(1, 1), (3, 1), (3, 5), (1, 8), (3, 8)]:
        for trial in range(3):
            x32 = torch.randn(ng, t, hid, generator=g).cuda()
            m32 = torch.randn(ng, t, hid, generator=g).cuda()
            g_in = torch.randn(ng, t, 2 * hid, generator=g).to("cuda", torch.bfloat16)
            if trial == 2:
                g_in.zero_()
                g_in.view(torch.int16)[..., ::3] = -32768  # negative zeros
            down = (torch.randn(ng, rank, 2 * hid, generator=g) * 0.05).to("cuda", wdtype)
            up = (torch.randn(ng, 2 * hid, rank, generator=g) * 0.2).cuda()
            nw = torch.randn(ng, hid, generator=g).to("cuda", torch.bfloat16)
            outs = []
            for pre in (False, True):
                monkeypatch.setattr(T_OPS, "PDL_PRELOAD", pre)
                outs.append(K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16))
            assert torch.equal(_bits(outs[0]), _bits(outs[1])), (ng, t, trial)


@prewait_gpu
@pytest.mark.parametrize("name", ["gate", "msg_down"])
@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
def test_message_gates_sm90_variants_change_nothing(name, wdtype, monkeypatch):
    """The message gates' kernels whose pre-wait variants run on sm_90 too (the combine, the down GEMV with its
    prefetch; ``PRELOAD_SM90``), each alone with the others after the wait, the down GEMV looped and unrolled: the
    same bits as every load after the wait (zeros of both signs included)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import triton_ops as T_OPS

    monkeypatch.setattr(T_OPS, "_preload_arch", lambda: True)  # (the variant forced on: the test is the arch's check)
    hid, rank = 2304, 64
    g = torch.Generator().manual_seed(13)
    for ng, t in [(1, 1), (3, 1), (3, 5), (1, 8), (3, 8)]:
        for trial in range(3):
            x32 = torch.randn(ng, t, hid, generator=g).cuda()
            m32 = torch.randn(ng, t, hid, generator=g).cuda()
            g_in = torch.randn(ng, t, 2 * hid, generator=g).to("cuda", torch.bfloat16)
            if trial == 2:
                g_in.zero_()
                g_in.view(torch.int16)[..., ::3] = -32768  # negative zeros
            down = (torch.randn(ng, rank, 2 * hid, generator=g) * 0.05).to("cuda", wdtype)
            up = (torch.randn(ng, 2 * hid, rank, generator=g) * 0.2).cuda()
            nw = torch.randn(ng, hid, generator=g).to("cuda", torch.bfloat16)
            outs = []
            for pre in (False, True):
                monkeypatch.setattr(T_OPS, "PDL_PRELOAD", pre)
                monkeypatch.setattr(T_OPS, "PRELOAD_OFF", {"gate", "msg_down", "msg_up"} - {name})
                for unroll in (False, True):
                    monkeypatch.setattr(K, "MSG_DOWN_UNROLL", unroll)
                    monkeypatch.setattr(K, "_unroll_arch", lambda: True)
                    outs.append(K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16))
            for o in outs[1:]:
                assert torch.equal(_bits(outs[0]), _bits(o)), (name, ng, t, trial)


@prewait_gpu
@pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float32])
def test_message_gates_unrolled_down_gemv_changes_nothing(wdtype, monkeypatch):
    """The down GEMV with its K loop unrolled (``MSG_DOWN_UNROLL``: K a constant, every chunk's loads at once)
    against the loop, with the loads before and after the wait, Inkling 2 Mini's K = 4608 and a K that ends in a
    partial chunk: the same bits (zeros of both signs included): the check behind ``MSG_DOWN_UNROLL_ARCHS`` (sm_100,
    and sm_90 since round 16)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import triton_ops as T_OPS

    rank = 64
    g = torch.Generator().manual_seed(12)
    for hid, ng, t in [(2304, 1, 1), (2304, 3, 1), (2304, 3, 5), (2304, 1, 8), (2304, 3, 8), (1000, 3, 3)]:
        for trial in range(3):
            x32 = torch.randn(ng, t, hid, generator=g).cuda()
            m32 = torch.randn(ng, t, hid, generator=g).cuda()
            g_in = torch.randn(ng, t, 2 * hid, generator=g).to("cuda", torch.bfloat16)
            if trial == 2:
                g_in.zero_()
                g_in.view(torch.int16)[..., ::3] = -32768  # negative zeros
            down = (torch.randn(ng, rank, 2 * hid, generator=g) * 0.05).to("cuda", wdtype)
            up = (torch.randn(ng, 2 * hid, rank, generator=g) * 0.2).cuda()
            nw = torch.randn(ng, hid, generator=g).to("cuda", torch.bfloat16)
            for pre in (False, True):
                monkeypatch.setattr(T_OPS, "PDL_PRELOAD", pre)
                outs = []
                for unroll in (False, True):
                    monkeypatch.setattr(K, "MSG_DOWN_UNROLL", unroll)
                    monkeypatch.setattr(K, "_unroll_arch", lambda: True)  # (the test itself is the arch's check)
                    outs.append(K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16))
                assert torch.equal(_bits(outs[0]), _bits(outs[1])), (hid, ng, t, trial, pre)


@blackwell
@pytest.mark.parametrize("nb,nq", [(0, 1), (1, 1), (2, 1), (3, 3), (4, 4), (7, 2)])
def test_row_attn_res_preload_changes_nothing(nb, nq, monkeypatch):
    """The single-load AttnRes kernel with its query and norm weight loaded before the wait, and with the
    finished blocks too (``attn_res_stack``): every output (fp32 mix, unweighted norm, weighted norm) bit for
    bit, for stacks of 1 to 8 rows and for both warp counts the launcher picks (few programs: 8; more programs
    than SMs: 4)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import triton_ops as T_OPS

    torch.manual_seed(nb * 10 + nq)
    h = 2304
    for t in (5, 160):
        blocks = torch.randn(t, nb, h, device="cuda")
        partial = torch.randn(t, h, device="cuda")
        q = torch.randn(nq, h, device="cuda")
        w = torch.randn(nq, h, device="cuda").to(torch.bfloat16)
        outs = []
        for pre, off in ((False, set()), (True, {"attn_res_stack"}), (True, set())):
            monkeypatch.setattr(T_OPS, "PDL_PRELOAD", pre)
            monkeypatch.setattr(T_OPS, "PRELOAD_OFF", off)
            ow = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
            o32 = torch.empty(nq, t, h, device="cuda")
            on = torch.empty(nq, t, h, device="cuda", dtype=torch.bfloat16)
            K.attn_res(blocks, partial, q, eps=1e-6, norm_weight=w, norm_eps=1e-6, out_weighted=ow)
            K.attn_res(blocks, partial, q, eps=1e-6, out32=o32, out_norm=on, norm_eps=1e-6)
            outs.append((ow, o32, on))
        for other in outs[1:]:
            for a, b in zip(outs[0], other):
                assert torch.equal(_bits(a), _bits(b)), t


@prewait_gpu
@pytest.mark.parametrize("topk,row_map", [(0, False), (8, True), (8, False)])
@pytest.mark.parametrize("decode", [True, False])
def test_conv_residual_preload_changes_nothing(topk, row_map, decode):
    """The per-token conv kernel with its taps, window slots and state rows (and residual rows: RPRE) loaded
    before the wait: output
    and state bit for bit, for decode batches (every window row from the state) and for tokens of one
    forward (window rows from the input); plain input rows, expert rows read through a row map (B200) and
    dense [T, top-k, C] expert rows (H200)."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(topk + 2 * decode + 4 * row_map)
    b, l, c, kw = (24, 1, 2304, 4) if decode else (3, 20, 2304, 4)
    t = b * l
    pos = (torch.arange(l, device="cuda").repeat(b) + (torch.arange(b, device="cuda").repeat_interleave(l) % 5)).int()
    ext = torch.zeros(t, device="cuda", dtype=torch.int32) if decode else torch.arange(l, device="cuda").repeat(b).int()
    nslots = t + 64
    perm = torch.randperm(nslots, device="cuda").long()
    cur, hist = perm[:t].view(b, l), perm[t:]
    req = torch.arange(b, device="cuda").repeat_interleave(l)
    win = pos.long()[:, None] - torch.arange(kw, device="cuda")[None, :]
    own = torch.arange(l, device="cuda").repeat(b)[:, None] - torch.arange(kw, device="cuda")[None, :]
    slots = torch.where(own >= 0, cur[req[:, None], own.clamp(min=0)], hist[win.clamp(min=0) % 64]).contiguous()
    loc = cur.reshape(-1).int()
    if row_map:
        rows = torch.randperm(t * topk + 40, device="cuda")[: t * topk].int()  # expert rows in sorted order
        x = torch.randn(t * topk + 40, c, device="cuda").to(torch.bfloat16)
    elif topk:
        rows, x = loc, torch.randn(t, topk, c, device="cuda").to(torch.bfloat16)
    else:
        rows, x = loc, torch.randn(t, c, device="cuda").to(torch.bfloat16)
    w = torch.randn(c, 1, kw, device="cuda")
    res = torch.randn(t, c, device="cuda")
    state0 = torch.randn(nslots, c, device="cuda").to(torch.bfloat16)
    for has_res, out_dtype in FORMS:
        outs = []
        for block_c, nw in ((128, 1), (256, 4)):
            for use_pdl in LAUNCH_MODES:
                for pre, rpre in ((False, False), (True, False), (True, has_res)):
                    st, out = state0.clone(), torch.empty(t, c, device="cuda", dtype=out_dtype)
                    K._conv_res_kernel[(t, triton.cdiv(c, block_c))](
                        x, st, res, out, w, loc, slots, pos, ext, rows, c, x.stride(0), res.stride(0),
                        out.stride(0), math.sqrt(kw + 1), KW=kw, X_TOPK=topk, HAS_RES=has_res, BLOCK_C=block_c,
                        HAS_ROWS=row_map, USE_PDL=use_pdl, PRE=pre, RPRE=rpre, num_warps=nw, launch_pdl=use_pdl)
                    outs.append((out, st))
        for out, st in outs[1:]:
            assert torch.equal(_bits(outs[0][0]), _bits(out)) and torch.equal(_bits(outs[0][1]), _bits(st))


@prewait_gpu
def test_router_gemv_preload_changes_nothing():
    """The decode router GEMV with its weights loaded before the wait: the same logits bit for bit."""
    import triton

    from simpleloop.kernels.block_quant_moe import _router_gemv_kernel

    torch.manual_seed(5)
    e, k = 128, 2304
    rw = (torch.randn(e, k, device="cuda") * 0.05).contiguous()
    for t in (1, 3, 8):
        x = torch.randn(t, k, device="cuda").to(torch.bfloat16)
        outs = []
        for use_pdl in LAUNCH_MODES:
            for pre in (False, True):
                logits = torch.empty(t, e, device="cuda")
                _router_gemv_kernel[(t * triton.cdiv(e, 2),)](x, x.stride(0), rw, logits, k, e, BE=2,
                                                              BKR=triton.next_power_of_2(k), USE_PDL=use_pdl, PRE=pre,
                                                              num_warps=4, launch_pdl=use_pdl)
                outs.append(logits)
        for logits in outs[1:]:
            assert torch.equal(_bits(outs[0]), _bits(logits))


@prewait_gpu
@pytest.mark.parametrize("dynamic,log", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("decode", [True, False])
def test_attn_prologue_preload_changes_nothing(dynamic, log, decode):
    """The attention prologue (q / rel scale-clip, k / v convs with their state and KV writes) with its
    scales, taps, window slots and state rows loaded before the wait: q, rel, both conv states and
    both KV buffers bit for bit, for static and dynamic taps, decode batches and tokens of one forward."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(dynamic + 2 * decode)
    heads, kv_heads, d, d_rel, kw = 24, 8, 128, 16, 4  # Inkling 2 Mini's attention
    b, l = (20, 1) if decode else (3, 12)
    t, c = b * l, kv_heads * d
    p2 = triton.next_power_of_2
    pos = (torch.arange(l, device="cuda").repeat(b) + (torch.arange(b, device="cuda").repeat_interleave(l) % 5)).int()
    ext = torch.zeros(t, device="cuda", dtype=torch.int32) if decode else torch.arange(l, device="cuda").repeat(b).int()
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
    for use_pdl in LAUNCH_MODES:
        for pre in (False, True):
            q = torch.empty(t, heads, d, device="cuda", dtype=torch.bfloat16)
            rel = torch.empty(t, heads, d_rel, device="cuda", dtype=torch.bfloat16)
            sk, sv = sk0.clone(), sv0.clone()
            kc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
            vc = torch.zeros(t + 30, c, device="cuda", dtype=torch.bfloat16)
            K._attn_prologue_kernel[(t, 3)](
                yq, yk, yv, yq.stride(0), yk.stride(0), yv.stride(0), rel_col, c, c, q_scale, rel_scale, q, rel,
                sk, sv, kc, vc, wk, wv, loc, kv_loc, slots, pos, ext, 3.0, 2.0, 2.5, 1e-6, 0.3, 4.0,
                math.sqrt((2 * kw + 1) if dynamic else (kw + 1)), H=heads, HP=p2(heads), D=d, DR=d_rel,
                DRP=p2(d_rel), HKV=kv_heads, HKVP=p2(kv_heads), KW=kw, LOG=log, DYN=dynamic, USE_PDL=use_pdl,
                PRE=pre, num_warps=4, launch_pdl=use_pdl)
            outs.append((q, rel, sk, sv, kc, vc))
    for got in outs[1:]:
        for a, bb in zip(outs[0], got):
            assert torch.equal(_bits(a), _bits(bb))


@prewait_gpu
@pytest.mark.parametrize("topk,row_map", [(0, False), (8, True), (8, False)])
@pytest.mark.parametrize("decode", [True, False])
def test_tiled_conv_residual_preload_changes_nothing(topk, row_map, decode):
    """The token-tiled conv kernel (64+ tokens) with its taps, window slots and state rows (and residual
    rows: RPRE) loaded before the wait: output and state bit for bit, for a decode batch and for tokens of one forward."""
    import triton

    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(7 + topk + 2 * decode + 4 * row_map)
    b, l, c, kw = (96, 1, 2304, 4) if decode else (3, 40, 2304, 4)
    t = b * l
    pos = (torch.arange(l, device="cuda").repeat(b) + (torch.arange(b, device="cuda").repeat_interleave(l) % 5)).int()
    ext = torch.zeros(t, device="cuda", dtype=torch.int32) if decode else torch.arange(l, device="cuda").repeat(b).int()
    nslots = t + 64
    perm = torch.randperm(nslots, device="cuda").long()
    cur, hist = perm[:t].view(b, l), perm[t:]
    req = torch.arange(b, device="cuda").repeat_interleave(l)
    win = pos.long()[:, None] - torch.arange(kw, device="cuda")[None, :]
    own = torch.arange(l, device="cuda").repeat(b)[:, None] - torch.arange(kw, device="cuda")[None, :]
    slots = torch.where(own >= 0, cur[req[:, None], own.clamp(min=0)], hist[win.clamp(min=0) % 64]).contiguous()
    loc = cur.reshape(-1).int()
    if row_map:
        rows = torch.randperm(t * topk + 40, device="cuda")[: t * topk].int()
        x = torch.randn(t * topk + 40, c, device="cuda").to(torch.bfloat16)
    elif topk:
        rows, x = loc, torch.randn(t, topk, c, device="cuda").to(torch.bfloat16)
    else:
        rows, x = loc, torch.randn(t, c, device="cuda").to(torch.bfloat16)
    w = torch.randn(c, 1, kw, device="cuda")
    res = torch.randn(t, c, device="cuda")
    state0 = torch.randn(nslots, c, device="cuda").to(torch.bfloat16)
    bt, bc, nw = K.CONV_TILE[topk > 0]
    for has_res, out_dtype in FORMS:
        outs = []
        for use_pdl in LAUNCH_MODES:
            for pre, rpre in ((False, False), (True, False), (True, has_res)):
                st, out = state0.clone(), torch.empty(t, c, device="cuda", dtype=out_dtype)
                K._conv_res_tile_kernel[(triton.cdiv(t, bt), triton.cdiv(c, bc))](
                    x, st, res, out, w, loc, slots, pos, ext, rows, t, c, x.stride(0), res.stride(0),
                    out.stride(0), math.sqrt(kw + 1), KW=kw, X_TOPK=topk, HAS_RES=has_res, BT=bt, BC=bc,
                    HAS_ROWS=row_map, USE_PDL=use_pdl, PRE=pre, RPRE=rpre, num_warps=nw, launch_pdl=use_pdl)
                outs.append((out, st))
        for out, st in outs[1:]:
            assert torch.equal(_bits(outs[0][0]), _bits(out)) and torch.equal(_bits(outs[0][1]), _bits(st))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_message_gates_take_the_first_rows_plain_inputs():
    """``message_gates`` with ``first`` / ``plain`` (a mixed-stage pass, ``InklingLayer.forward_fused``): the rows
    at their first pass get ``plain``'s row from the norm kernel, every other row its gated value bit for bit; at
    decode sizes (the GEMV path, then the up GEMM on split terms) and at the blend path's sizes (sm_100)."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels.split3 import split_terms

    hid, rank = 2304, 64
    g = torch.Generator().manual_seed(5)
    for ng, t in [(3, 1), (3, 8), (1, 8), (3, 64), (1, 200), (1, 2048)]:
        x32 = torch.randn(ng, t, hid, generator=g).cuda()
        m32 = torch.randn(ng, t, hid, generator=g).cuda()
        g_in = torch.randn(ng, t, 2 * hid, generator=g).to("cuda", torch.bfloat16)
        down = (torch.randn(ng, rank, 2 * hid, generator=g) * 0.05).to("cuda", torch.bfloat16)
        up = (torch.randn(ng, 2 * hid, rank, generator=g) * 0.2).to(torch.bfloat16).float().cuda()  # (bf16 values)
        nw = torch.randn(ng, hid, generator=g).to("cuda", torch.bfloat16)
        up3 = split_terms(up)
        first = (torch.arange(t) % 3 == 1).to("cuda", torch.int8)
        plain = torch.randn(1, t, hid, generator=g).to("cuda", torch.bfloat16).expand(ng, t, hid)
        ref = K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3)
        got = K.message_gates(x32, m32, g_in, down, up, nw, 1e-6, torch.bfloat16, up3, first, plain)
        want = torch.where(first[None, :, None] != 0, plain, ref)
        assert torch.equal(_bits(got), _bits(want)), (ng, t)
