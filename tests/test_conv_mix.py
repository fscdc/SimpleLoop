"""The fused conv + AttnRes kernel (kernels/conv_mix.py) against the two Triton kernels it
replaces (conv_residual, then attn_res over the conv output): conv outputs and state rows,
and every AttnRes output kind."""

import math
from types import SimpleNamespace

import pytest
import torch


def _available() -> bool:
    if not torch.cuda.is_available():
        return False
    from simpleloop.kernels import conv_mix as CM

    return CM.available()


pytestmark = pytest.mark.skipif(not _available(), reason="fused conv + AttnRes: CUDA sm_90 / sm_100 with FlashInfer JIT")


def _batch(mode: str, c: int, kw: int = 4, seed: int = 0):
    """A forward batch view with what the conv kernels read: prefill (three requests, the
    second continuing from its conv state) or decode (one token per request)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    if mode == "prefill":
        b, l = 3, 100
        pos = torch.arange(l, device="cuda").repeat(b)
        pos[l:2 * l] += 7
        ext = torch.arange(l, device="cuda").repeat(b).int()
        shift = torch.tensor([0, 7, 0], device="cuda")
    else:
        b, l = 24, 1
        pos = torch.randint(3, 50, (b,), device="cuda", generator=g)
        ext = torch.zeros(b, dtype=torch.int32, device="cuda")
        shift = pos.clone()  # every earlier position is in the state
    t = b * l
    nslots = t + 64
    perm = torch.randperm(nslots, device="cuda", generator=g)
    cur, hist = perm[:t].view(b, l), perm[t:]
    req = torch.arange(b, device="cuda").repeat_interleave(l)
    win = pos[:, None] - torch.arange(kw, device="cuda")[None, :]
    own = win - shift[req][:, None]  # the lag token's index in this forward (< 0: in the state)
    slots = torch.where(own >= 0, cur[req[:, None], own.clamp(min=0)], hist[win.clamp(min=0) % 64]).contiguous()
    loc = cur.reshape(-1).long()
    state = torch.randn(nslots, c, device="cuda", generator=g).to(torch.bfloat16)
    fb = SimpleNamespace(
        kv_pool=SimpleNamespace(state_buffers={0: state}), num_tokens=t, positions=pos.long(),
        token_window=lambda k, fam: (slots, win >= 0), state_family=lambda s: 0, loc_of_state=lambda s: loc,
        extend_offsets=lambda: ext, active_rows=None,
    )
    return fb, t


CASES = [  # (mode, input, residual, out dtype, blocks, queries, outputs, C)
    ("prefill", "plain", "bf16", torch.float32, 4, 1, "wtd", 2304),  # after attention
    ("prefill", "plain", None, torch.float32, 3, 1, "msg", 2304),  # block boundary, messages
    ("prefill", "rows", "fp32", torch.bfloat16, 4, 3, "wtd", 2304),  # after the MoE: next layer's q / k / v inputs
    ("prefill", "dense", "fp32", torch.bfloat16, 0, 1, "wtd", 704),
    ("decode", "plain", "bf16", torch.float32, 2, 1, "msg", 704),
    ("decode", "rows", "fp32", torch.bfloat16, 1, 3, "msg", 2304),
]


@pytest.mark.parametrize("tokens_per_cta", [None, 1, 3, 8])
@pytest.mark.parametrize("case", range(len(CASES)))
def test_conv_mix_matches_conv_then_attn_res(case, tokens_per_cta):
    """The conv + residual output against conv_residual (rare one-ulp bf16 differences: the
    conv's division), and the AttnRes outputs against attn_res over the fused kernel's own
    conv output. Several tokens per CTA slide the conv window across a request's tokens and
    reload it where a CTA crosses into the next request (100-token requests: 3 and 8 do)."""
    from simpleloop.kernels import conv_mix as CM
    from simpleloop.kernels import inkling_triton as K

    mode, inp, res_kind, out_dtype, nb, nq, kind, c = CASES[case]
    torch.manual_seed(case)
    fb, t = _batch(mode, c, seed=case)
    kw, topk = 4, 8 if inp != "plain" else 0
    x_rows = None
    if inp == "plain":
        x = torch.randn(t, c, device="cuda").to(torch.bfloat16)
    elif inp == "dense":
        x = (torch.randn(t, topk, c, device="cuda") * 0.3).to(torch.bfloat16)
    else:
        x = (torch.randn(t * topk, c, device="cuda") * 0.3).to(torch.bfloat16)
        x_rows = torch.randperm(t * topk, device="cuda").int()
    w = (torch.randn(c, 1, kw, device="cuda") * 0.5).to(torch.bfloat16)  # model weights: bf16
    res = None if res_kind is None else torch.randn(t, c, device="cuda").to(torch.bfloat16 if res_kind == "bf16" else torch.float32)
    blocks = torch.randn(t, nb, c, device="cuda").to(torch.bfloat16)
    q = torch.randn(nq, c, device="cuda") * 0.05
    nw = (torch.rand(nq, c, device="cuda") + 0.5).to(torch.bfloat16)

    def outs():
        if kind == "wtd":
            return dict(out_weighted=torch.empty(nq, t, c, device="cuda", dtype=torch.bfloat16))
        return dict(out32=torch.empty(nq, t, c, device="cuda"),
                    out_norm=torch.empty(nq, t, 2 * c, device="cuda", dtype=torch.bfloat16)[:, :, c:])

    state0 = fb.kv_pool.state_buffers[0].clone()
    # the Triton conv
    y_ref = K.conv_residual(x, w, fb, 0, res, out_dtype, topk=topk, x_rows=x_rows)
    st_ref = fb.kv_pool.state_buffers[0].clone()
    # fused
    fb.kv_pool.state_buffers[0].copy_(state0)
    got_o = outs()
    y = CM.conv_mix(x, w.reshape(c, kw), fb, 0, res, out_dtype, blocks, q.contiguous(), eps=1e-6,
                    topk=topk, x_rows=x_rows, norm_weight=nw if kind == "wtd" else None,
                    norm_eps=1e-5, tokens_per_cta=tokens_per_cta, **got_o)
    torch.cuda.synchronize()
    ref_o = outs()
    K.attn_res(blocks, y, q, eps=1e-6, norm_weight=nw if kind == "wtd" else None, norm_eps=1e-5, **ref_o)
    assert torch.equal(fb.kv_pool.state_buffers[0], st_ref)
    d = (y.float() - y_ref.float()).abs()
    assert (d > 0).float().mean().item() < 1e-3 and d.max().item() <= 2.0**-6 * y_ref.float().abs().max().item()
    for name in ref_o:
        a, b = got_o[name].float(), ref_o[name].float()
        tol = (1e-5 if name == "out32" else 2.0**-7) * b.abs().max().item()
        assert (a - b).abs().max().item() <= tol, (name, (a - b).abs().max().item(), tol)
        if name != "out32":
            assert ((a - b).abs() > 0).float().mean().item() < 0.02, name
    assert math.isfinite(y.float().abs().max().item())


def test_conv_mix_writes_one_mix_for_several_streams():
    """``norm_copies``: one query feeding three streams (a sliding layer's message path) is
    mixed once; its fp32 mix is written once and its norm into every stream's buffer, with the
    values the three-query kernel computes for three equal queries."""
    from simpleloop.kernels import conv_mix as CM

    c, kw, topk, nb = 2304, 4, 8, 3
    torch.manual_seed(11)
    fb, t = _batch("prefill", c, seed=11)
    x = (torch.randn(t * topk, c, device="cuda") * 0.3).to(torch.bfloat16)
    x_rows = torch.randperm(t * topk, device="cuda").int()
    taps = (torch.randn(c, kw, device="cuda") * 0.5).to(torch.bfloat16)
    res = torch.randn(t, c, device="cuda")
    blocks = torch.randn(t, nb, c, device="cuda").to(torch.bfloat16)
    q = torch.randn(1, c, device="cuda") * 0.05
    state0 = fb.kv_pool.state_buffers[0].clone()

    def run(n, **kw_):
        fb.kv_pool.state_buffers[0].copy_(state0)
        o32 = torch.empty(n, t, c, device="cuda")
        on = torch.zeros(3, t, 2 * c, device="cuda", dtype=torch.bfloat16)
        y = CM.conv_mix(x, taps, fb, 0, res, torch.bfloat16, blocks, q.expand(n, c).contiguous(), eps=1e-6, topk=topk,
                        x_rows=x_rows, norm_eps=1e-5, out32=o32, out_norm=on[:, :, c:], **kw_)
        torch.cuda.synchronize()
        return y, o32, on

    y1, o1, n1 = run(1, norm_copies=3)
    y3, o3, n3 = run(3)
    assert torch.equal(y1, y3)
    assert torch.equal(o1.expand(3, t, c), o3)
    assert torch.equal(n1, n3) and bool((n1[:, :, :c] == 0).all())


@pytest.mark.parametrize("tokens_per_cta", [None, 1, 3, 8])
@pytest.mark.parametrize("mode,inp,res_kind,out_dtype,c", [
    ("prefill", "rows", "fp32", torch.bfloat16, 2304),  # an MoE output materialised (sorted rows)
    ("prefill", "dense", "fp32", torch.bfloat16, 704),  # [T, k, C]
    ("decode", "rows", "fp32", torch.bfloat16, 2304),
    ("prefill", "plain", "bf16", torch.float32, 2304),
])
def test_conv_residual_matches_the_fused_conv(mode, inp, res_kind, out_dtype, c, tokens_per_cta):
    """The conv alone (``CM.conv_residual``: PendingConv.materialize) writes the fused kernel's
    conv output and state rows bit for bit, and matches conv_residual under the fused test's rule."""
    from simpleloop.kernels import conv_mix as CM
    from simpleloop.kernels import inkling_triton as K

    torch.manual_seed(3)
    fb, t = _batch(mode, c, seed=3)
    kw, topk = 4, 8 if inp != "plain" else 0
    x_rows = None
    if inp == "plain":
        x = torch.randn(t, c, device="cuda").to(torch.bfloat16)
    elif inp == "dense":
        x = (torch.randn(t, topk, c, device="cuda") * 0.3).to(torch.bfloat16)
    else:
        x = (torch.randn(t * topk, c, device="cuda") * 0.3).to(torch.bfloat16)
        x_rows = torch.randperm(t * topk, device="cuda").int()
    w = (torch.randn(c, 1, kw, device="cuda") * 0.5).to(torch.bfloat16)
    res = torch.randn(t, c, device="cuda").to(torch.bfloat16 if res_kind == "bf16" else torch.float32)
    state = fb.kv_pool.state_buffers[0]
    state0 = state.clone()
    y_ref = K.conv_residual(x, w, fb, 0, res, out_dtype, topk=topk, x_rows=x_rows)
    st_ref = state.clone()
    state.copy_(state0)
    blocks = torch.randn(t, 2, c, device="cuda").to(torch.bfloat16)
    q = torch.randn(1, c, device="cuda") * 0.05
    y_mix = CM.conv_mix(x, w.reshape(c, kw), fb, 0, res, out_dtype, blocks, q, eps=1e-6, topk=topk, x_rows=x_rows,
                        norm_eps=1e-5, out32=torch.empty(1, t, c, device="cuda"), tokens_per_cta=tokens_per_cta)
    st_mix = state.clone()
    state.copy_(state0)
    y = CM.conv_residual(x, w.reshape(c, kw), fb, 0, res, out_dtype, topk=topk, x_rows=x_rows,
                         tokens_per_cta=tokens_per_cta)
    torch.cuda.synchronize()
    assert torch.equal(y, y_mix) and torch.equal(state, st_mix) and torch.equal(state, st_ref)
    d = (y.float() - y_ref.float()).abs()
    assert (d > 0).float().mean().item() < 1e-3 and d.max().item() <= 2.0**-6 * y_ref.float().abs().max().item()
