"""The decode attention kernel (kernels/inkling_triton.py: rel_attn_decode) on its own, against
a float64 reference: relative bias inside its extent, window, sink, output gate, over every
launch config the dispatch can pick (key block, warps, pipeline stages, KV splits)."""

import itertools

import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
H, HKV, D, DR, EXTENT = 6, 2, 64, 16, 128


def _case(b: int, prompt: int | list[int], n_dec: int, window: int | None, seed: int):
    """KV rows as the engine allocates them: each prompt contiguous, decode tokens interleaved
    across requests; request i has ``prompt + i`` prompt tokens (ragged contexts), or ``prompt[i]``."""
    g = torch.Generator().manual_seed(seed)
    dev = "cuda"
    lens_p = list(prompt) if isinstance(prompt, list) else [prompt + i for i in range(b)]
    base = [0, *itertools.accumulate(lens_p)]
    slots = base[-1] + n_dec * b
    k = (torch.randn(slots, HKV, D, generator=g) * 0.5).to(dev, torch.bfloat16)
    v = (torch.randn(slots, HKV, D, generator=g) * 0.5).to(dev, torch.bfloat16)
    idx, lens, pos0, qpos = [], [], [], []
    for i in range(b):
        own = torch.cat([torch.arange(base[i], base[i + 1]), base[-1] + torch.arange(n_dec) * b + i])
        seq = own.numel()  # the query's own K / V is already written
        n = min(seq, window) if window else seq
        idx.append(own[seq - n:])
        lens.append(n)
        pos0.append(seq - n)
        qpos.append(seq - 1)
    pad4 = lambda x: torch.nn.functional.pad(x, (0, (-x.numel()) % 4))  # noqa: E731 (16-byte rows, as the backend)
    indptr = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32)
    tables = dict(
        kv_indices=torch.cat(idx).int().to(dev), kv_indptr=pad4(indptr).to(dev)[: b + 1],
        kv_pos0=pad4(torch.tensor(pos0, dtype=torch.int32)).to(dev)[:b],
        q_pos0=pad4(torch.tensor(qpos, dtype=torch.int32)).to(dev)[:b],
    )
    q = torch.randn(b, H, D, generator=g).to(dev, torch.bfloat16)
    rel = torch.randn(b, H, DR, generator=g).to(dev, torch.bfloat16)
    proj = (torch.randn(DR, EXTENT, generator=g) * 0.3).to(dev, torch.bfloat16)
    sinks = torch.randn(b, H, generator=g).to(dev, torch.bfloat16)
    gate = torch.randn(b, H * D, generator=g).to(dev, torch.bfloat16)
    return (q, rel, k, v, proj, sinks, gate), tables, (idx, pos0, qpos)


def _reference(ins, meta, window):
    q, rel, k, v, proj, sinks, gate = ins
    idx, pos0, qpos = meta
    b = q.shape[0]
    table = (rel.float() @ proj.float()).to(torch.bfloat16).double()  # [B, H, extent]: the reference's bf16 table
    out = torch.empty(b, H, D, dtype=torch.float64, device=q.device)
    for i in range(b):
        rows = idx[i].to(q.device)
        ki = k[rows].double().repeat_interleave(H // HKV, dim=1)  # [n, H, D]
        vi = v[rows].double().repeat_interleave(H // HKV, dim=1)
        dist = qpos[i] - (pos0[i] + torch.arange(rows.numel(), device=q.device))
        logits = torch.einsum("hd,nhd->hn", q[i].double(), ki) * D**-0.5
        inb = (dist >= 0) & (dist < EXTENT)
        logits = logits + table[i][:, dist.clamp(0, EXTENT - 1)] * inb
        ok = dist >= 0
        if window:
            ok &= dist < window
        logits = logits.masked_fill(~ok, float("-inf"))
        probs = torch.softmax(torch.cat([logits, sinks[i].double()[:, None]], dim=-1), dim=-1)[:, :-1]
        out[i] = torch.einsum("hn,nhd->hd", probs, vi)
    return (out.view(b, H * D) * torch.sigmoid(gate.double())).float()


CONFIGS = [None, (64, 4, 3, 1), (64, 4, 5, 3), (64, 2, 3, 2), (64, 2, 3, 1), (32, 4, 6, 5), (64, 4, 5, 16)]


@cuda
@pytest.mark.parametrize("window", [None, 150])
@pytest.mark.parametrize("b", [3, 17])
def test_rel_attn_decode_matches_reference_under_every_config(b, window):
    """Outputs within bf16 noise of the float64 reference for the default config and for forced
    ones (single split, deep pipelines, more splits than key blocks), and the configs agree
    with each other as closely."""
    from simpleloop.kernels import inkling_triton as K

    ins, tables, meta = _case(b, 190, 9, window, seed=b)
    q, rel, k, v, proj, sinks, gate = ins
    ref = _reference(ins, meta, window)
    scale = float(ref.abs().max())
    outs = []
    try:
        for cfg in CONFIGS:
            K.REL_DECODE_CFG.pop(b, None)
            if cfg is not None:
                K.REL_DECODE_CFG[b] = cfg
            out = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=window, **tables).float()
            err = (out - ref).abs()
            # P is rounded to bf16 before P @ V and the output to bf16 twice: 2^-8 relative per term
            assert float(err.max()) <= 0.03 * scale, (cfg, float(err.max()), scale)
            assert float(err.mean()) <= 2e-3 * scale, (cfg, float(err.mean()))
            outs.append(out)
    finally:
        K.REL_DECODE_CFG.pop(b, None)
    for out in outs[1:]:
        assert float((out - outs[0]).abs().max()) <= 0.03 * scale


@cuda
def test_decode_config_fits_shared_memory():
    """The pipeline depth the dispatch picks keeps the staged K / V / bias tiles within one
    CTA's shared memory for bf16 and for fp32 models (fp32 tiles are twice as large)."""
    from simpleloop.kernels import inkling_triton as K

    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for dtype, b in itertools.product((torch.bfloat16, torch.float32), (1, 2, 4, 8, 16, 24, 32, 64, 128, 256)):
        elem = torch.empty(0, dtype=dtype).element_size()
        bn, warps, stages, splits = K.decode_config(b, 8, 128, elem, dev, 1024)
        copies = (stages - 1) // 2  # staged K / V copies (the kernels' metadata: 39 / 71 / 103 KB at 3 / 5 / 7 stages)
        assert K.DECODE_CTAS_PER_SM * (copies * 2 * bn * 128 * elem + (8 << 10)) <= K.DECODE_SMEM_BYTES
        assert 1 <= splits <= 16 and warps in (2, 4)
        slots, programs = K.DECODE_CTAS_PER_SM * sms, b * 8 * splits
        if b * 8 <= slots:  # at most one wave while the batch fits one, and never a nearly empty extra wave
            assert warps == 4 and (programs <= (1 + K.DECODE_WAVE_SLACK) * slots or programs > 1.3 * slots), (b, splits, slots)
        else:  # beyond one wave of the 4-warp kernel: no split (one wave of the 2-warp kernel, or several)
            assert splits == 1 and (warps == 4 or (b * 8 <= K.DECODE_CTAS_PER_SM_2W * sms and stages == 3)), (b, warps)


@cuda
@pytest.mark.parametrize("b", [48, 256])
def test_large_batches_split_long_full_layer_contexts(b):
    """Batches past the DYN bound (``DECODE_DYN_BIG_*``): a full layer's request is split one way per
    ``DECODE_DYN_BIG_MINB`` key blocks on the device, within the float64 reference's bounds at long contexts, and
    with the configured launch's values, bit for bit, below that (one split's output written by the split kernel,
    nothing merged)."""
    from simpleloop.kernels import inkling_triton as K

    minb = K.DECODE_DYN_BIG_MINB
    cfg = K.decode_config(b, HKV, D, 2, torch.device("cuda"), None)[3]
    assert K.DECODE_DYN_BIG_SPLITS > cfg and b * HKV > K.DECODE_DYN_MAX_GROUPS
    try:
        for prompt in (700, (cfg + 1) * minb * 64 - b - 70, (cfg + 2) * minb * 64):  # (the longest just below: S0)
            ins, tables, meta = _case(b, prompt, 3, None, seed=11 + b)
            q, rel, k, v, proj, sinks, gate = ins
            K.DECODE_DYN_BIG_MINB = minb
            dyn = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
            K.DECODE_DYN_BIG_MINB = 0
            static = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
            longest = -(-(prompt + b - 1 + 3) // 64)
            if longest // minb <= cfg:  # the configured count everywhere: the same values
                assert torch.equal(dyn, static), prompt
            else:
                ref = _reference(ins, meta, None)
                scale = float(ref.abs().max())
                err = (dyn - ref).abs()
                assert float(err.max()) <= 0.03 * scale and float(err.mean()) <= 2e-3 * scale, (prompt, float(err.max()))
                assert float((dyn - static).abs().max()) <= 0.03 * scale
    finally:
        K.DECODE_DYN_BIG_MINB = minb


@cuda
@pytest.mark.parametrize("b", [48, 256])
def test_large_batches_keep_short_requests_beside_long_ones(b):
    """A batch past the DYN bound that mixes short requests (700 tokens) with long ones (past (S0 + 2) x
    ``DECODE_DYN_BIG_MINB`` key blocks), alternating: the short requests' outputs are the configured launch's, bit for
    bit (their split count and merge do not depend on the other requests'), the long ones within the float64
    reference's bounds."""
    from simpleloop.kernels import inkling_triton as K

    minb = K.DECODE_DYN_BIG_MINB
    cfg = K.decode_config(b, HKV, D, 2, torch.device("cuda"), None)[3]
    assert K.DECODE_DYN_BIG_SPLITS > cfg and b * HKV > K.DECODE_DYN_MAX_GROUPS
    n_dec, n_long = 3, (cfg + 2) * minb * 64
    lens = [700 + i if i % 2 == 0 else n_long + i for i in range(b)]
    short, longs = list(range(0, b, 2)), list(range(1, b, 2))
    blocks = [-(-(n + n_dec) // 64) for n in lens]
    assert all(blocks[i] // minb <= cfg for i in short) and all(blocks[i] // minb > cfg for i in longs)
    ins, tables, meta = _case(b, lens, n_dec, None, seed=13 + b)
    q, rel, k, v, proj, sinks, gate = ins
    try:
        K.DECODE_DYN_BIG_MINB = minb
        dyn = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
        K.DECODE_DYN_BIG_MINB = 0
        static = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
    finally:
        K.DECODE_DYN_BIG_MINB = minb
    assert torch.equal(dyn[short], static[short])
    ref = _reference(ins, meta, None)[longs]
    scale = float(ref.abs().max())
    err = (dyn[longs] - ref).abs()
    assert float(err.max()) <= 0.03 * scale and float(err.mean()) <= 2e-3 * scale, float(err.max())
    assert float((dyn[longs] - static[longs]).abs().max()) <= 0.03 * scale


@cuda
@pytest.mark.parametrize("b", [1, 4])
def test_full_layer_splits_grow_with_the_context(b):
    """Full-attention layers (window None) split long contexts further on the device (DYN, round 8): within the
    float64 reference's bounds at a context of several thousand keys, and short contexts value for value as with
    the configured split count (``SIMPLELOOP_DECODE_DYN_MINB=0``'s path)."""
    from simpleloop.kernels import inkling_triton as K

    minb = K.DECODE_DYN_MINB
    try:
        for prompt in (190, 20000):
            ins, tables, meta = _case(b, prompt, 3, None, seed=7 + b)
            q, rel, k, v, proj, sinks, gate = ins
            K.DECODE_DYN_MINB = minb
            dyn = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
            K.DECODE_DYN_MINB = 0
            static = K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=None, **tables).float()
            cfg = K.decode_config(b, HKV, D, 2, q.device, None)[3]
            nblk = -(-(prompt + 3) // 64)
            if nblk // minb <= cfg:  # the configured count: the same values
                assert torch.equal(dyn, static), prompt
            else:
                ref = _reference(ins, meta, None)
                scale = float(ref.abs().max())
                err = (dyn - ref).abs()
                assert float(err.max()) <= 0.03 * scale and float(err.mean()) <= 2e-3 * scale, (prompt, float(err.max()))
                assert float((dyn - static).abs().max()) <= 0.03 * scale
    finally:
        K.DECODE_DYN_MINB = minb


@cuda
@pytest.mark.parametrize("window", [None, 1024])
@pytest.mark.parametrize("b", [16, 64, 256])
def test_unused_rows_return_at_once(b, window):
    """A depth graph's later loop, which the first k rows run (``active``, ``SIMPLELOOP_SKIP_UNUSED_ROWS``): the others'
    programs return at once and every running row's output is the launch's without the mask, bit for bit."""
    from simpleloop.kernels import inkling_triton as K

    dev = torch.device("cuda")
    ins, tables, _ = _case(b, 1000, 3, window, seed=17 + b)
    q, rel, k, v, proj, sinks, gate = ins

    def run(**kw):
        return K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=window, **tables, **kw).float()

    plain = run()
    for n in sorted({1, 3, b // 4, b - 1, b}):
        act = (torch.arange(b) < n).to(dev)
        assert torch.equal(run(active=act)[act], plain[act]), n


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
                    reason="the decode attention's L2 prefetch is enabled on sm_100 and sm_90 only")
@pytest.mark.parametrize("window", [None, 150])
@pytest.mark.parametrize("b,prompt", [(3, 190), (17, 300), (64, 400)])
@pytest.mark.parametrize("heads", [(24, 8, 128), (4, 2, 32)])
def test_decode_prefetch_changes_nothing(b, prompt, window, heads, monkeypatch):
    """The decode kernel's L2 prefetch (``DECODE_PREFETCH_CFG``: the block PF ahead in the key loop, the first PW
    blocks, the tables, the sink and the gate rows before the PDL wait) against none: the same bits under every
    launch config (the dynamic split counts of full layers included), Inkling 2 Mini's heads (24 / 8 of 128) and
    rows shorter than a 128-byte line (the tiny test models' 32)."""
    from simpleloop.kernels import inkling_triton as K

    # the variant at every size (on sm_90 the engine limits it to one wave of groups: _decode_prefetch_fits)
    monkeypatch.setattr(K, "_decode_prefetch_fits", lambda groups, device_index: True)
    for name, val in zip(("H", "HKV", "D"), heads):
        monkeypatch.setitem(globals(), name, val)
    ins, tables, _ = _case(b, prompt, 9, window, seed=b + 1)
    q, rel, k, v, proj, sinks, gate = ins

    def run(pf, pw):
        K.DECODE_PREFETCH_CFG.clear()
        K.DECODE_PREFETCH_CFG.update({(w, st): (pf, pw) for w in (2, 4, 8) for st in range(1, 8)})
        return K.rel_attn_decode(q, rel, k, v, proj, sinks, gate, scale=D**-0.5, window=window, **tables)

    saved = dict(K.DECODE_PREFETCH_CFG)
    try:
        for cfg in CONFIGS:
            K.REL_DECODE_CFG.pop(b, None)
            if cfg is not None:
                K.REL_DECODE_CFG[b] = cfg
            ref = run(0, 0)
            for pf, pw in ((0, 1), (3, 3), (2, 0), (1, 4)):
                assert torch.equal(ref.view(torch.int16), run(pf, pw).view(torch.int16)), (cfg, pf, pw)
    finally:
        K.REL_DECODE_CFG.pop(b, None)
        K.DECODE_PREFETCH_CFG.clear()
        K.DECODE_PREFETCH_CFG.update(saved)

