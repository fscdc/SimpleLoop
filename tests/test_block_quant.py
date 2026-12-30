"""Block-scaled activation quantization (layers/block_quant.py) and its fused kernels
(kernels/block_quant_moe.py): the oracle's rules on hand-built cases, then the CUDA
quantizers (bit-exact) and the fused MoE (equal products, fp32 summation order)."""

import pytest
import torch

from simpleloop.layers import block_quant as R


def test_e2m1_rounding_is_nearest_even_and_saturating():
    x = torch.tensor([0.25, 0.26, 0.74, 0.75, 1.25, 1.26, 1.74, 1.75, 2.5, 2.51, 3.49, 3.5, 5.0, 5.01, 9.0])
    want = [0.0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 6.0, 6.0]
    assert R.e2m1_round(x).tolist() == want
    assert R.e2m1_round(-x).tolist() == [-v for v in want]
    codes = R.e2m1_codes(R.e2m1_round(torch.tensor([-0.1, 0.3, 3.0, -6.5])))
    assert codes.tolist() == [8, 1, 5, 15]  # -0 keeps its sign bit
    v = torch.tensor([[0.0, 0.5, -1.5, 6.0, -4.0, 2.0, 3.0, -0.5]])
    assert torch.equal(R.unpack_e2m1(R.pack_e2m1(R.e2m1_codes(v))), v)


def test_nvfp4_fouroversix_picks_the_better_scale():
    # a block whose values sit on the grid once its max is scaled to 4 (not to 6)
    row = torch.tensor([[4.0, 3.0, 2.0, 1.0] * 4 + [0.1] * 16])
    vals, scales, amax = R.nvfp4_quantize(row)
    assert float(amax) == 4.0
    deq = (vals.view(1, 2, 16) * scales[..., None]).view(1, 32) * amax / 1536
    assert torch.equal(deq[0, :16], row[0, :16])  # exact: the "4" candidate
    assert float(scales[0, 0]) == 384.0  # = 4 * (1536 / amax) / 4
    # random rows: the chosen candidate is never worse than "6" alone
    x = torch.randn(64, 256) * torch.rand(64, 1) * 10
    vals, scales, amax = R.nvfp4_quantize(x)
    deq = (vals.view(64, -1, 16) * scales[..., None]).view(64, 256) * (amax / 1536)[:, None]
    assert float((deq - x).norm() / x.norm()) < 0.12
    assert float(scales.max()) <= 448.0 and torch.all(vals.abs() <= 6)


def test_mxfp8_uses_power_of_two_scales_without_saturation():
    x = torch.randn(16, 128) * torch.logspace(-6, 6, 16)[:, None]
    vals, exps = R.mxfp8_quantize(x)
    scale = R._ue8m0(exps)
    assert torch.all(vals.abs() <= 448)
    # scale = 2^ceil(log2(amax / 448)): the block max lands in (224, 448]
    bmax = vals.view(16, 4, 32).abs().amax(-1)
    assert torch.all((bmax >= 224) & (bmax <= 448))
    deq = (vals.view(16, 4, 32) * scale[..., None]).view(16, 128)
    assert float(((deq - x).abs() / x.abs().clamp_min(1e-30)).median()) < 0.04
    # values already on the grid survive exactly
    exact = torch.tensor([[1.0, -2.0, 0.5, 448.0] * 8])
    v, e = R.mxfp8_quantize(exact)
    assert torch.equal(v * R._ue8m0(e)[..., None].repeat_interleave(32, -1)[0], exact)


# ------------------------------------------------------------------------ CUDA
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
H, I, E, TOPK = 256, 128, 16, 4


def _scratch_cleared() -> bool:
    """Every kernel scratch tensor (``kernels.lane_scratch``: counters, the fused routing's words) is zero, as each
    call leaves it for the next."""
    from simpleloop import kernels

    torch.cuda.synchronize()
    return all(bool((c == 0).all()) for c in kernels._LANE_SCRATCH.values())


def test_lane_scratch_is_one_tensor_per_lane(monkeypatch):
    """``kernels.lane_scratch``: one zeroed tensor per name, device, shape, dtype and scratch lane (the stage graphs'
    side stream, lane 1, runs kernels beside lane 0's: each needs counters of its own), the same one at every call. On
    a CPU device (the capture rule needs CUDA: test_cuda_lane_scratch_users_and_capture)."""
    from simpleloop import kernels

    monkeypatch.setattr(kernels, "_LANE_SCRATCH", {})
    a = kernels.lane_scratch("t", "cpu", (3,), torch.int32)
    assert torch.equal(a, torch.zeros(3, dtype=torch.int32))
    assert kernels.lane_scratch("t", torch.device("cpu"), [3], torch.int32) is a
    with kernels.scratch_lane(1):
        b = kernels.lane_scratch("t", "cpu", (3,), torch.int32)
        assert kernels.lane_scratch_key("t", "cpu", (3,), torch.int32)[-1] == 1
    others = [kernels.lane_scratch(*args) for args in (("u", "cpu", (3,), torch.int32), ("t", "cpu", (4,), torch.int32),
                                                        ("t", "cpu", (3,), torch.int64))]
    assert len({id(t) for t in (a, b, *others)}) == 5 == len(kernels._LANE_SCRATCH)
    assert kernels.lane_scratch("t", "cpu", (3,), torch.int32) is a  # (lane 0 again)


@cuda
def test_cuda_lane_scratch_users_and_capture():
    """The kernels' scratch is ``lane_scratch``'s: the split-K counters (``block_quant_moe``, ``split3``),
    ``moe_align``'s expert counters, the TRT-LLM-gen routing's counters and the fused routing's words give scratch lane
    1 tensors of their own, lane 0 the same ones every time. While a stream captures a graph, a tensor that does not
    exist yet is not allocated (None: the callers' other paths) and one that exists is returned."""
    from simpleloop import kernels
    from simpleloop.kernels import block_quant_moe as BQ
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import trtllm_moe as T

    dev = torch.device("cuda", torch.cuda.current_device())
    rows = torch.arange(16, dtype=torch.int32, device=dev)[:, None] * 8
    ids = (rows + torch.arange(8, dtype=torch.int32, device=dev)) % 8  # 16 tokens, top-8 of 8 experts
    assert K.align_path(ids.numel(), 16, 16, True) == "atomic"

    def lane_tensors():
        K.moe_align(ids, 16, 8)
        align = kernels._LANE_SCRATCH[kernels.lane_scratch_key("moe_align", dev, (8,), torch.int32)]
        return [BQ._split_counters(dev), align, T._counters(dev, 8), T._route_sync(dev, 8)]

    lane0 = lane_tensors()
    with kernels.scratch_lane(1):
        lane1 = lane_tensors()
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(lane0, lane1))
    assert all(a is b for a, b in zip(lane0, lane_tensors()))
    graph, stream, x = torch.cuda.CUDAGraph(), torch.cuda.Stream(), torch.zeros(4, device=dev)
    with torch.cuda.graph(graph, stream=stream):
        x.add_(1)
        missing = kernels.lane_scratch("not_yet", dev, (4,), torch.int32)
        found = BQ._split_counters(dev)
    assert missing is None and found is lane0[0]
    assert kernels.lane_scratch_key("not_yet", dev, (4,), torch.int32) not in kernels._LANE_SCRATCH
    assert _scratch_cleared()


def _packed(fmt, rows, cols, g, dev, E=E):
    from simpleloop.kernels.block_quant_moe import scale_atoms
    from simpleloop.models.inkling2 import ExpertWeights

    if fmt == "nvfp4":
        data = torch.randint(0, 256, (E, rows, cols // 2), generator=g, dtype=torch.uint8)
        scale = (torch.rand(E, rows, cols // 16, generator=g) * 0.5 + 0.02).to(torch.float8_e4m3fn)
        amax = torch.rand(E, generator=g) * 2 + 1
        rcp = torch.reciprocal(torch.tensor([2.5]) * 1536.0)
        w = ExpertWeights("nvfp4", data.to(dev), scale.to(dev), amax.to(dev), rcp.to(dev))
    else:
        data = (torch.randn(E, rows, cols, generator=g) * 0.3).to(torch.float8_e4m3fn)
        scale = torch.randint(118, 122, (E, rows, cols // 32), generator=g, dtype=torch.uint8)
        w = ExpertWeights("mxfp8", data.to(dev), scale.to(dev))
    if torch.cuda.get_device_capability()[0] >= 10:  # as the loader: sorted prefill GEMMs on Blackwell
        w.atoms = scale_atoms(w.scale)
    return w


@cuda
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_cuda_quantizers_are_bit_exact(fmt):
    from simpleloop.kernels.block_quant_moe import quantize_rows

    g = torch.Generator().manual_seed(0)
    for k in (256, 1152):
        x = (torch.randn(67, k, generator=g) * torch.rand(67, 1, generator=g) ** 4 * 8).to("cuda", torch.bfloat16)
        x[3] = 0
        x[5, :17] *= 1000
        q, s, a = quantize_rows(x, fmt)
        if fmt == "nvfp4":
            vals, scales, amax = R.nvfp4_quantize(x)
            assert torch.equal(q, R.pack_e2m1(R.e2m1_codes(vals)))
            assert torch.equal(s.view(torch.float8_e4m3fn).float(), scales)
            assert torch.equal(a, amax)
        else:
            vals, exps = R.mxfp8_quantize(x)
            assert torch.equal(q.view(torch.float8_e4m3fn).float(), vals)
            assert torch.equal(s, exps)


@cuda
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
# swapped (16-token blocks); on Hopper's byte codes swapped with 32-token blocks (fused and
# separate routing); plain / expert-sorted
@pytest.mark.parametrize("tokens", [1, 7, 64, 100, 300, 2000])
@pytest.mark.parametrize("expanded", [False, True])  # block-scaled MMA / exact bf16 values
def test_cuda_quantized_moe_matches_reference(fmt, tokens, expanded):
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels.inkling_triton import router_topk
    from simpleloop.models.inkling2 import ExpertWeights

    g = torch.Generator().manual_seed(1)
    dev = "cuda"
    w13, w2 = _packed(fmt, 2 * I, H, g, dev), _packed(fmt, H, I, g, dev)
    if expanded:
        w13, w2 = (ExpertWeights(w.kind, Q.expand_experts(w), w.scale, w.amax, w.rcp, expanded=True) for w in (w13, w2))
    rw = (torch.randn(E, H, generator=g) * 0.05).to(dev)
    rb = (torch.randn(E, generator=g) * 0.1).to(dev)
    x = (torch.randn(tokens, H, generator=g) * 0.7).to(dev, torch.bfloat16)
    got = Q.quantized_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0).float()
    if tokens <= Q.FUSED_ROUTE_MAX_TOKENS:  # the routing the kernels used
        ids, wts, *_ = Q.route_quantize_align(x, rw, rb, TOPK, 8.0, 16, E, fmt, expanded)
    else:
        ids, wts = router_topk(torch.nn.functional.linear(x.float(), rw), rb, TOPK, 8.0)
    ref = R.quantized_experts_reference(x, ids.long(), wts, w13, w2, 4.0, 25.0)
    # equal products; only the fp32 summation order differs (the reference sums in fp64),
    # which now and then moves a value across a model-dtype rounding boundary
    assert float((got - ref).norm() / ref.norm()) < 1e-3
    assert float((got != ref).float().mean()) < 1e-2


def test_split4_layout_roundtrip():
    """pack_split4 is a permutation of the checkpoint's nibbles: unpacked in K order it gives
    the same E2M1 values as the checkpoint's low-nibble-first packing."""
    from types import SimpleNamespace

    g = torch.Generator().manual_seed(4)
    w = SimpleNamespace(data=torch.randint(0, 256, (3, 64, 96), generator=g, dtype=torch.uint8))  # K = 192
    packed = R.pack_split4(w)
    assert packed.shape == w.data.shape and packed.dtype == torch.uint8
    assert torch.equal(R.unpack_split4(packed), R.unpack_e2m1(w.data))


@cuda
def test_cuda_split4_decoder_is_exact():
    """The in-register decoder of the 4-bit Hopper kernels on all 256 byte values: the low
    and high nibbles' E2M1 values, bit for bit in fp16."""
    import triton
    import triton.language as tl

    from simpleloop.kernels.block_quant_moe import _split4_to_f16

    @triton.jit
    def _decode(Q, Lo, Hi, N: tl.constexpr):
        o = tl.arange(0, N)
        lo, hi = _split4_to_f16(tl.load(Q + o))
        tl.store(Lo + o, lo)
        tl.store(Hi + o, hi)

    q = torch.arange(256, dtype=torch.int32).to(torch.uint8).cuda()
    lo = torch.empty(256, dtype=torch.float16, device="cuda")
    hi = torch.empty_like(lo)
    _decode[(1,)](q, lo, hi, N=256, num_warps=1)
    lut = torch.tensor(R.E2M1_VALUES + tuple(-v for v in R.E2M1_VALUES), dtype=torch.float16, device="cuda")
    assert torch.equal(lo.view(torch.int16), lut[(q & 15).long()].view(torch.int16))
    assert torch.equal(hi.view(torch.int16), lut[(q >> 4).long()].view(torch.int16))


@cuda
@pytest.mark.parametrize("tokens", [1, 7, 300, 2000])  # swapped (+ one-token split-K) / expert-sorted
def test_cuda_pack4_moe_matches_codes8(tokens):
    """4-bit Hopper storage (pack_split4) against the one-byte codes: the same fp16 operands,
    the same K order, so the same outputs; and the oracle as for the other paths."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.models.inkling2 import ExpertWeights

    g = torch.Generator().manual_seed(1)
    dev = "cuda"
    w13, w2 = _packed("nvfp4", 2 * I, H, g, dev), _packed("nvfp4", H, I, g, dev)
    rw = (torch.randn(E, H, generator=g) * 0.05).to(dev)
    rb = (torch.randn(E, generator=g) * 0.1).to(dev)
    x = (torch.randn(tokens, H, generator=g) * 0.7).to(dev, torch.bfloat16)
    c8 = [ExpertWeights(w.kind, Q.expand_experts(w), w.scale, w.amax, w.rcp, expanded=True) for w in (w13, w2)]
    p4 = [ExpertWeights(w.kind, Q.pack_split4(w), w.scale, w.amax, w.rcp, expanded=True, pack4=True) for w in (w13, w2)]
    assert p4[0].shape == w13.shape and p4[1].shape == w2.shape
    ref8 = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *c8, 4.0, 25.0).float()
    got = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *p4, 4.0, 25.0).float()
    assert float((got != ref8).float().mean()) < 1e-3  # K order kept: equal up to the MMA's reassociation
    assert float((got - ref8).norm() / ref8.norm()) < 1e-4


def test_nib4_layout_roundtrip_and_decode():
    """pack_nib4 is a permutation of the checkpoint's codes and scales into the Hopper CUDA
    kernel's stream (rows padded to 256): unpacked it gives them back, and the kernel's
    decode of a word (one mask, one shift and two multiplies, ``csrc/hopper_moe.cu``:
    decode1) reads each code as its E2M1 value times 2^-14 in fp16."""
    import struct

    from simpleloop.kernels import hopper_moe as HM

    g = torch.Generator().manual_seed(5)
    for e, r, k in ((3, 256, 256), (2, 512, 128), (2, 300, 192)):
        data = torch.randint(0, 256, (e, r, k // 2), generator=g, dtype=torch.uint8)
        scale = (torch.rand(e, r, k // 16, generator=g) * 0.5 + 0.02).to(torch.float8_e4m3fn)
        packed = HM.pack_nib4(data, scale, chunk=2)
        assert packed.shape == (e, -(-r // 256), k // 64, HM.CHUNK) and packed.dtype == torch.uint8
        codes_ref = torch.stack((data & 15, data >> 4), dim=-1).reshape(e, r, k)
        for i in range(e):
            codes, sc = HM.unpack_nib4(packed[i], r, k)
            assert torch.equal(codes, codes_ref[i])
            assert torch.equal(sc.view(torch.uint8), scale[i].view(torch.uint8))
    # every word of the last stack's first chunk (expert 0, row tile 0, stage 0): word (K step j,
    # m16 tile m, warp pair w, lane 4 g + t), fragment register i = row half (i & 1), K half (i >> 1)
    mask, u32 = 0x8E008E00, 0xFFFFFFFF
    words = packed[0, 0, 0, : HM.CODE_BYTES].reshape(-1, 4).tolist()
    for n, by in enumerate(words):
        word = int.from_bytes(bytes(by), "little")
        j, m, w, gg, t = n >> 9, (n >> 8) & 1, (n >> 5) & 7, (n >> 2) & 7, n & 3
        regs = (((word & 0x40074007) * 514) & u32 & mask, ((word & 0x20382038) * 68) & u32 & mask,
                (word << 3) & u32 & mask, word & mask)
        for i, reg in enumerate(regs):
            row = 32 * w + 16 * m + 8 * (i & 1) + gg
            for b, val in enumerate(struct.unpack("<2e", struct.pack("<I", reg))):
                code = int(codes_ref[0, row, 16 * j + 8 * (i >> 1) + 2 * t + b])
                want = R.E2M1_VALUES[code & 7] * (-1.0 if code & 8 else 1.0)
                assert val * 16384.0 == want and (val < 0 or str(val)[0] == "-") == bool(code & 8)


def test_nib4_only_weights_reference_values():
    """An ExpertWeights stack kept only as the 4-bit stream (SIMPLELOOP_HOPPER_NIB4=only): the
    reference's weight values come back from pack_nib4's chunks, equal to the packed stack's."""
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.models.inkling2 import ExpertWeights

    g = torch.Generator().manual_seed(9)
    data = torch.randint(0, 256, (E, 300, 96), generator=g, dtype=torch.uint8)
    scale = (torch.rand(E, 300, 12, generator=g) * 0.5 + 0.02).to(torch.float8_e4m3fn)
    w = ExpertWeights("nvfp4", data, scale, torch.rand(E, generator=g) + 1, torch.tensor([1.0 / 3840.0]))
    only = ExpertWeights("nvfp4", None, None, w.amax, w.rcp, expanded=True, shape=w.shape)
    only.nib4 = HM.pack_nib4(w.data, w.scale, chunk=4)
    assert only.shape == w.shape == (E, 300, 192) and only.packed
    for e in (0, E - 1):
        assert torch.equal(R.weight_values(only, e), R.weight_values(w, e))


def _nib4_ok() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return False
    from simpleloop.kernels import hopper_moe as HM

    return HM.available()


nib4 = pytest.mark.skipif(not _nib4_ok(), reason="Hopper 4-bit expert GEMMs need sm_90 and FlashInfer's JIT")


def _nib4_experts(w, only: bool = False):
    """A packed NVFP4 stack as the loader prepares it on Hopper: byte codes + the 4-bit stream, or
    (only) the 4-bit stream alone."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.models.inkling2 import ExpertWeights

    if only:
        ew = ExpertWeights(w.kind, None, None, w.amax, w.rcp, expanded=True, shape=w.shape)
    else:
        ew = ExpertWeights(w.kind, Q.expand_experts(w), w.scale, w.amax, w.rcp, expanded=True)
    ew.nib4 = HM.pack_nib4(w.data, w.scale)
    return ew


def _sorted_ref(values, src_row, valid):
    """The rows of values at their sorted positions (src_row[p] for every valid position p), with
    the mask of the positions written."""
    ref = torch.zeros(valid.numel(), values.shape[1], dtype=values.dtype, device=values.device)
    ref[valid] = values[src_row[valid]]
    return ref, valid


@nib4
@pytest.mark.parametrize("tokens", [3, 40, 150])
@pytest.mark.parametrize("bm", [8, 16, 32, 64, 128])
def test_cuda_nib4_sorted_rows(tokens, bm):
    """The Hopper 4-bit GEMM's activation rows in moe_align's sorted order: ``gather_rows`` places
    quantize_rows' values of the routed rows; the CUDA quantizer (``hopper_moe.quantize_sorted``)
    writes the same values and row amax as quantize_rows, bit for bit, for token rows (each at its
    top-k positions) and for rows in sorted order."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.kernels.inkling_triton import moe_align, router_topk

    g = torch.Generator().manual_seed(bm + tokens)
    x = (torch.randn(tokens, H, generator=g) * 0.7).to("cuda", torch.bfloat16)
    rw = (torch.randn(E, H, generator=g) * 0.05).cuda()
    ids, _ = router_topk(torch.nn.functional.linear(x.float(), rw), None, TOPK, 8.0)
    sorted_ids, expert_ids = moe_align(ids, bm, E)
    tk, cap = tokens * TOPK, sorted_ids.numel()
    valid = (sorted_ids >= 0) & (sorted_ids < tk) & (expert_ids.repeat_interleave(bm) < E)
    assert int(valid.sum()) == tk
    src = torch.where(valid, sorted_ids, 0).long()
    xq, _, _ = Q.quantize_rows(x, "nvfp4", True)
    got = Q.gather_rows(xq, sorted_ids, expert_ids, tk, TOPK, bm, E)
    ref, m = _sorted_ref(xq, src // TOPK, valid)
    assert got.shape == (cap, H) and torch.equal(got[m].view(torch.int16), ref[m].view(torch.int16))
    for dtype in (torch.bfloat16, torch.float32):
        # token rows, each at the positions of its top-k routed rows
        xd = x.to(dtype) * 1.37
        xd[0, :48] = 0  # all-zero blocks
        xd[-1] = 0  # an all-zero row (amax 0)
        xd[tokens // 2, 5] = 3.0e4  # one outlier: the other blocks' scales underflow
        rows, amax = HM.quantize_sorted(xd, sorted_ids, expert_ids, tk, bm, E, copies=TOPK)
        xq2, _, xa2 = Q.quantize_rows(xd, "nvfp4", True)
        ref, m = _sorted_ref(xq2, src // TOPK, valid)
        assert torch.equal(rows[m].view(torch.int16), ref[m].view(torch.int16)) and torch.equal(amax, xa2)
        # rows in sorted order (as the gate / up GEMM writes h): position p = block * bm + slot
        hs = (torch.randn(cap, I, generator=g) * 3).to("cuda", dtype)
        rows, amax = HM.quantize_sorted(hs, sorted_ids, expert_ids, tk, bm, E)
        hq, _, ha = Q.quantize_rows(hs, "nvfp4", True)
        assert torch.equal(rows[valid].view(torch.int16), hq[valid].view(torch.int16))
        assert torch.equal(amax[valid], ha[valid])


@nib4
def test_cuda_nib4_e2m1_rounding_is_exact():
    """The CUDA quantizer's E2M1 rounding (add and subtract 2^22 / 2^23 / 2^24) equals the
    seven-threshold rounding of the Triton quantizer on every non-NaN float32."""
    from simpleloop.kernels import hopper_moe as HM

    assert HM._module().hopper_moe_e2m1_check() == 0


@nib4
@pytest.mark.parametrize("tokens", [1, 7, 64, 100, 300, 2000])  # 1: the byte-code GEMMs (split K); block rows 16 .. 128
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("only", [False, True])  # with the byte codes / the 4-bit stream alone (every size on it)
def test_cuda_nib4_moe_matches_reference(tokens, dtype, only):
    """The Hopper 4-bit GEMMs (wgmma, weights decoded from pack_nib4's stream) inside
    quantized_moe: the reference's products, the MMAs' fp32 summation order; and the
    byte-code GEMMs they replace (the same operands in the same K order)."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels.inkling_triton import router_topk

    g = torch.Generator().manual_seed(1)
    w13, w2 = _packed("nvfp4", 2 * I, H, g, "cuda"), _packed("nvfp4", H, I, g, "cuda")
    n13, n2 = _nib4_experts(w13, only), _nib4_experts(w2, only)
    rw = (torch.randn(E, H, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    x = (torch.randn(tokens, H, generator=g) * 0.7).to("cuda", dtype)
    got = Q.quantized_moe(x, rw, rb, TOPK, 8.0, n13, n2, 4.0, 25.0).float()
    if tokens <= Q.FUSED_ROUTE_MAX_TOKENS:
        ids, wts, *_ = Q.route_quantize_align(x, rw, rb, TOPK, 8.0, 16, E, "nvfp4", True)
    else:
        ids, wts = router_topk(torch.nn.functional.linear(x.float(), rw), rb, TOPK, 8.0)
    ref = R.quantized_experts_reference(x, ids.long(), wts, w13, w2, 4.0, 25.0)
    c8 = [ExpertWeights_c8(w) for w in (w13, w2)]
    ref8 = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *c8, 4.0, 25.0).float()
    assert float((got - ref).norm() / ref.norm()) < 1e-3
    assert float((got - ref8).norm() / ref8.norm()) < 1e-3
    if dtype == torch.bfloat16:  # fp32 outputs show the summation order in their last bits
        assert float((got != ref).float().mean()) < 1e-2
        assert float((got != ref8).float().mean()) < 1e-2


def ExpertWeights_c8(w):
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.models.inkling2 import ExpertWeights

    return ExpertWeights(w.kind, Q.expand_experts(w), w.scale, w.amax, w.rcp, expanded=True)


@nib4
# rows per moe_align block (powers of two): wgmma N 8 .. 128; K = 5 stages of 64: an odd stage count (the 4-deep ring
# of 64-row blocks wraps mid-way)
@pytest.mark.parametrize("bm,k", [(8, H), (16, H), (32, H), (64, H), (128, H), (64, 5 * 64), (128, 5 * 64)])
@pytest.mark.parametrize("small_scales", [False, True])
@pytest.mark.parametrize("staged_min", [64, 8])  # the epilogue through shared memory from 64 rows on / always
def test_cuda_nib4_accumulators(bm, k, small_scales, staged_min):
    """The 4-bit GEMM's fp32 accumulators against fp64 sums of the same products, for every
    block size the kernel takes and an odd number of K stages; small_scales: subnormal and zero
    e4m3 block scales (operands down to fp16 subnormals stay exact). Rows written by id, by
    sorted position and through an output-row map."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.kernels.inkling_triton import moe_align, router_topk

    g = torch.Generator().manual_seed(bm if k == H else bm + k)
    w = _packed("nvfp4", 2 * I + 42, k, g, "cuda")  # 298 rows: a padded tile whose last 16-byte piece is partial
    if small_scales:
        tiny = (torch.rand(w.scale.shape, generator=g) * 0.02).to(torch.float8_e4m3fn).cuda()
        w.scale = torch.where(torch.rand(w.scale.shape, generator=g).cuda() < 0.5, tiny, w.scale)
        w.scale.view(torch.uint8)[:, :, 0] = 0
    packed = HM.pack_nib4(w.data, w.scale)
    tokens = 150
    x = (torch.randn(tokens, k, generator=g) * 0.7).to("cuda", torch.bfloat16)
    rw = (torch.randn(E, k, generator=g) * 0.05).cuda()
    ids, gam = router_topk(torch.nn.functional.linear(x.float(), rw), None, TOPK, 8.0)
    sorted_ids, expert_ids = moe_align(ids, bm, E)
    xq, _, xa = Q.quantize_rows(x, "nvfp4", True)
    tk, rows, cap = tokens * TOPK, w.shape[1], sorted_ids.numel()
    act = Q.gather_rows(xq, sorted_ids, expert_ids, tk, TOPK, bm, E)
    perm = torch.randperm(tk, generator=g).to("cuda", torch.int32)  # output row of id i
    # positions with a routed row (blocks past the last expert may hold stale ids)
    valid = (sorted_ids >= 0) & (sorted_ids < tk) & (expert_ids.repeat_interleave(bm) < E)
    out_rows = torch.where(valid, perm[torch.where(valid, sorted_ids, 0).long()], -1).to(torch.int32)
    pos = torch.arange(cap, device="cuda")[valid]
    for mode in ("id", "sorted", "map"):
        out = torch.full((cap if mode == "sorted" else tk, rows + 6), float("nan"), dtype=torch.float32, device="cuda")
        out = out[:, :rows]  # 16-byte aligned rows
        HM.gemm(act, xa, packed, rows, w.amax, w.rcp, out, gam.reshape(-1), sorted_ids, expert_ids, tk, TOPK, True,
                bm, raw=True, out_sorted=mode == "sorted", out_rows=out_rows if mode == "map" else None,
                staged_min=staged_min)
        if mode == "sorted":  # by id again; the positions without a row stay untouched
            assert int(torch.isnan(out).all(1).sum()) == cap - tk
            by_id = torch.empty(tk, rows, dtype=torch.float32, device="cuda")
            by_id[sorted_ids[valid].long()] = out[pos]
            out = by_id
        elif mode == "map":
            out = out[perm.long()]
        assert not torch.isnan(out).any()  # every (row, routed token) written once
        for e in range(E):
            tok, slot = (ids == e).nonzero(as_tuple=True)
            ref = xq[tok].double() @ R.weight_values(w, e).double().T
            got = out[tok * TOPK + slot].double()
            assert float((got - ref).abs().max()) <= 1e-5 * float(ref.abs().max()) + 1e-30


@nib4
def test_cuda_nib4_softcap_division_is_exact():
    """The CUDA epilogue's x / cap for the softcaps in use (4: a scaling; 25: reciprocal and one
    FMA correction) equals the IEEE division on every float32 bit pattern."""
    from simpleloop.kernels import hopper_moe as HM

    for cap in (4.0, 25.0):
        assert HM._module().hopper_moe_div_check(cap) == 0


@nib4
@pytest.mark.parametrize("bf16", [True, False])
def test_cuda_nib4_swiglu_arithmetic_equals_triton(bf16):
    """The CUDA epilogue's capped SwiGLU against the Triton epilogue's operations
    (_qmoe_epilogue: libdevice exp / tanh, IEEE divisions), bit for bit: on every bf16
    value as gate and as up, and on random fp32 pairs."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.kernels.inkling_triton import _tanh_f32
    from simpleloop.kernels.triton_ops import _round_to

    @triton.jit
    def _ref(G, U, Gam, Out, n, gate_cap, up_cap, BF16: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        gate = tl.load(G + i, mask=m, other=0.0)
        up = tl.load(U + i, mask=m, other=0.0)
        if BF16:
            gate = _round_to(gate, tl.bfloat16)
            up = _round_to(up, tl.bfloat16)
        sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
        h = ((gate_cap * _tanh_f32(tl.div_rn(gate, gate_cap))) * sig) * (up_cap * _tanh_f32(tl.div_rn(up, up_cap)))
        tl.store(Out + i, h * tl.load(Gam + i, mask=m, other=0.0), mask=m)

    g = torch.Generator(device="cuda").manual_seed(0)
    every = (torch.arange(65536, dtype=torch.int32, device="cuda") << 16).view(torch.float32)
    every = every[torch.isfinite(every)]
    n = every.numel()
    rnd = (torch.randn(1 << 22, generator=g, device="cuda") * 8).float()
    gate = torch.cat((every, every[torch.randperm(n, generator=g, device="cuda")], rnd))
    up = torch.cat((every[torch.randperm(n, generator=g, device="cuda")], every, rnd.flip(0) * 3))
    gam = torch.rand(gate.numel(), generator=g, device="cuda") * 2
    for caps in ((4.0, 25.0), (3.0, 7.5)):  # the softcaps in use (division-free forms) and others
        got, ref = torch.empty_like(gate), torch.empty_like(gate)
        HM._module().hopper_moe_swiglu(gate.data_ptr(), up.data_ptr(), gam.data_ptr(), got.data_ptr(), gate.numel(),
                                       *caps, bf16, torch.cuda.current_stream().cuda_stream)
        _ref[(triton.cdiv(gate.numel(), 1024),)](gate, up, gam, ref, gate.numel(), *caps, BF16=bf16, BLOCK=1024,
                                                 num_warps=4, enable_fp_fusion=False)
        assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


def _c8_experts(w, only: bool = False):
    """A packed MXFP8 stack as the loader prepares it on Hopper: the byte codes + ``pack_codes8``'s stream,
    or (only) the stream alone."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.models.inkling2 import ExpertWeights

    if only:
        ew = ExpertWeights(w.kind, None, None, expanded=True, shape=w.shape)
    else:
        ew = ExpertWeights(w.kind, Q.expand_experts(w), w.scale, expanded=True)
    ew.c8 = HM.pack_codes8(w.data, w.scale)
    return ew


@nib4
@pytest.mark.parametrize("tokens", [1, 3, 12, 40, 150, 700, 1100])  # 1: split-K; 700+: sorted kernel; 8-128-row blocks
@pytest.mark.parametrize("shape", [(H, I), (320, 192)])  # (320, 192): K of 5 / 3 stages, a partial row tile
@pytest.mark.parametrize("scales", ["real", "small", "large"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("approx", [False, True])
@pytest.mark.parametrize("sorted_h", [False, True])
def test_cuda_codes8_moe_equals_triton(tokens, shape, scales, dtype, approx, sorted_h, monkeypatch):
    """MXFP8 experts on the CUDA byte-code GEMMs (``hopper_moe.gemm8``) against the Triton byte-code GEMMs:
    the same outputs bit for bit at every call size and block size, with the stream alone too. scales: a
    checkpoint's range (118-121); small: exponents down to 0 (products in bf16's subnormal range) and zero blocks;
    large: exponents 135-140 in some blocks (the kernel's fp32-product branch). approx: SwiGLU's approximate
    instructions in both epilogues; sorted_h: h written and quantized in sorted order."""
    from simpleloop.kernels import block_quant_moe as Q

    monkeypatch.setattr(Q, "C8_SORTED_H_MAX_TOKENS", 1 << 30 if sorted_h else 0)
    hid, inter = shape
    g = torch.Generator().manual_seed(tokens + hid)
    w13, w2 = _packed("mxfp8", 2 * inter, hid, g, "cuda"), _packed("mxfp8", hid, inter, g, "cuda")
    if scales == "small":
        for w in (w13, w2):
            tiny = torch.randint(0, 12, w.scale.shape, generator=g, dtype=torch.uint8).cuda()
            w.scale = torch.where(torch.rand(w.scale.shape, generator=g).cuda() < 0.3, tiny, w.scale)
            w.data.view(torch.uint8)[:, :, :32] = 0
    elif scales == "large":
        for w in (w13, w2):
            big = torch.randint(135, 141, w.scale.shape, generator=g, dtype=torch.uint8).cuda()
            w.scale = torch.where(torch.rand(w.scale.shape, generator=g).cuda() < 0.02, big, w.scale)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", dtype)
    both = [_c8_experts(w) for w in (w13, w2)]
    monkeypatch.setattr(Q, "C8_GEMM", False)
    ref = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *both, 4.0, 25.0, approx=approx)
    monkeypatch.setattr(Q, "C8_GEMM", True)
    got = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *both, 4.0, 25.0, approx=approx)
    only8 = [_c8_experts(w, only=True) for w in (w13, w2)]
    only = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *only8, 4.0, 25.0, approx=approx)
    assert ref.isfinite().all()
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    for out in (got, only):
        assert torch.equal(out.view(bits), ref.view(bits)), int((out.view(bits) != ref.view(bits)).sum())


def _mixed_warp_scales(scale: torch.Tensor) -> torch.Tensor:
    """Exponents 135-140 (the kernel's fp32-product branch) on one row of some warps: per expert, 64-K stage and
    warpgroup (64 rows, 4 warps of 16) a 4-bit mask of slow warps, so that warpgroups hold fast and slow warps
    together, besides all-fast and all-slow ones. Every other exponent stays in a checkpoint's range."""
    s = scale.cpu().clone()
    e, r, nb = s.shape
    for ei in range(e):
        for q in range(-(-r // 64)):
            for st in range(nb // 2):
                mask = (7 * ei + 3 * st + q) % 16
                for i in range(4):
                    row = 64 * q + 16 * i + (st + i) % 16
                    if mask >> i & 1 and row < r:
                        s[ei, row, 2 * st + (i & 1)] = 135 + (ei + st + i) % 6
    return s.to(scale.device)


def _slow_warps_per_group(scale: torch.Tensor) -> torch.Tensor:
    """[E, warpgroups, stages]: how many of a warpgroup's 4 warps see an exponent above 134 in a 64-K stage (the
    kernel's per-warp vote over its 16 rows and the stage's two 32-code blocks)."""
    e, r, nb = scale.shape
    rp = -(-r // 256) * 256
    big = torch.nn.functional.pad((scale.cpu() > 134).to(torch.int32), (0, 0, 0, rp - r))
    warp = big.reshape(e, rp // 16, 16, nb // 2, 2).amax(dim=(2, 4))  # [E, warps, stages]
    return warp.reshape(e, rp // 64, 4, nb // 2).sum(dim=2)


@nib4
@pytest.mark.parametrize("tokens", [1, 12, 40, 150, 1100])  # 8-128-row blocks, split-K at 1, the sorted kernel
@pytest.mark.parametrize("shape", [(H, I), (320, 192)])
@pytest.mark.parametrize("approx", [False, True])
def test_cuda_codes8_mixed_warps_equal_triton(tokens, shape, approx, monkeypatch):
    """The fast/slow decode choice is a vote per warp, not per warpgroup, while wgmma is warpgroup-wide: with fast
    and slow warps in one warpgroup (and stage) the CUDA byte-code GEMMs still give the Triton GEMMs' outputs bit
    for bit, which holds only if both decodes lead to the same wgmma instructions."""
    from simpleloop.kernels import block_quant_moe as Q

    hid, inter = shape
    g = torch.Generator().manual_seed(17 * tokens + hid)
    w13, w2 = _packed("mxfp8", 2 * inter, hid, g, "cuda"), _packed("mxfp8", hid, inter, g, "cuda")
    for w in (w13, w2):
        w.scale = _mixed_warp_scales(w.scale)
        n = _slow_warps_per_group(w.scale)
        assert ((n > 0) & (n < 4)).any() and (n == 0).any() and (n == 4).any()
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
    both = [_c8_experts(w) for w in (w13, w2)]
    monkeypatch.setattr(Q, "C8_GEMM", False)
    ref = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *both, 4.0, 25.0, approx=approx)
    monkeypatch.setattr(Q, "C8_GEMM", True)
    got = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *both, 4.0, 25.0, approx=approx)
    only = Q.quantized_moe(x, rw, rb, TOPK, 8.0, *[_c8_experts(w, only=True) for w in (w13, w2)], 4.0, 25.0,
                           approx=approx)
    assert ref.isfinite().all()
    for out in (got, only):
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), int((out.view(torch.int16)
                                                                                != ref.view(torch.int16)).sum())


@nib4
def test_cuda_codes8_pack_roundtrip():
    """``pack_codes8`` / ``unpack_codes8`` are inverse, and the reference reads the stream alone."""
    from simpleloop.kernels import hopper_moe as HM
    from simpleloop.layers.block_quant import weight_values

    g = torch.Generator().manual_seed(1)
    w = _packed("mxfp8", 300, 320, g, "cuda", E=3)
    packed = HM.pack_codes8(w.data, w.scale, chunk=2)
    only = _c8_experts(w, only=True)
    for e in range(3):
        codes, ex = HM.unpack_codes8(packed[e], 300, 320)
        assert torch.equal(codes.view(torch.uint8), w.data[e].view(torch.uint8)) and torch.equal(ex, w.scale[e])
        assert torch.equal(weight_values(only, e), weight_values(w, e))


def _trtllm_ok() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    from simpleloop.kernels import trtllm_moe

    return trtllm_moe.available()


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 7, 64, 256, 600, 2000])  # tiles 8 / 8 / 32 / 128 / 256 / 256
def test_cuda_trtllm_moe_matches_reference(fmt, tokens):
    """TRT-LLM-gen batched GEMMs between the same quantizers, scales and SwiGLU: equal
    products, the MMAs' fp32 summation order (rows in sorted order, read via src2dst)."""
    from simpleloop.kernels import trtllm_moe as T
    from simpleloop.kernels.inkling_triton import router_topk

    hid, inter = 1152, 1152  # K not a multiple of the GEMMs' K tile (Inkling: 2304 / 1152)
    g = torch.Generator().manual_seed(2)
    w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda"), _packed(fmt, hid, inter, g, "cuda")
    assert T.supports(w13) and T.supports(w2)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    assert T.tune_all(w13, w2)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
    for _ in range(2):  # the second call checks that the expert counters were reset
        down, rows, (ids, wts) = T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, return_routing=True)
    ref_ids, ref_wts = router_topk(T._router_logits(x, rw, None), rb, TOPK, 8.0)  # the logits it used
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(wts, ref_wts, rtol=1e-6, atol=0)
    # every assignment has its own row, inside its expert's segment
    assert rows.unique().numel() == tokens * TOPK
    got = down[rows.long()].float().view(tokens, TOPK, hid)
    # the Triton path (same routing, same quantizers and SwiGLU): equal up to the MMAs'
    # fp32 summation order (measured: bit for bit on these shapes)
    from simpleloop.kernels import block_quant_moe as Q

    tri = Q.quantized_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0).float()
    assert float((got != tri).float().mean()) < 1e-3
    ref = R.quantized_experts_reference(x, ids.long(), wts, w13, w2, 4.0, 25.0)
    # the oracle sums in fp64: at 7 tokens (MXFP8) 2.7% of the bf16 outputs land across a
    # rounding boundary (the Triton path's too, norm error 2.6e-3); a layout or scale error
    # would be of order 1
    assert float((got - ref).norm() / ref.norm()) < 5e-3
    assert float((got != ref).float().mean()) < 4e-2


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_cuda_trtllm_fused_route_matches_three_launches(fmt, monkeypatch):
    """The fused routing launch (top-k, layout and the quantized gate/up operand of up to 64 tokens, a
    program per token, ``_route_place_kernel``) against the three launches it replaces: the same
    experts and routing weights bit for bit, and the same expert output for every assignment (rows
    read through src2dst: the order of an expert's rows differs, no row depends on it). Token counts
    on both sides of every boundary (one token: no waiting; 8 / 9: router GEMV / GEMM; token tiles 8
    and 16; 64: the last mask bit; 65: back to three launches), with and without the selection
    bias, with every token routed alike (full segments), twice in a row (the launch's words are
    cleared). Inkling 2 Mini's shapes
    (hidden 2304, 128 experts, top-8): the kernel's layouts and the order of the 8-score sum
    depend on them."""
    from simpleloop.kernels import trtllm_moe as T

    hid, inter, E, TOPK = 2304, 1152, 128, 8  # Inkling 2 Mini's: the sum of 8 scores has more than one order
    g = torch.Generator().manual_seed(2)
    w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda", E), _packed(fmt, hid, inter, g, "cuda", E)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    assert T.tune_all(w13, w2)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rw_neg = rw.clone()
    rw_neg[:, 0] = -1.0  # with x[:, 0] = 4: every logit about 4 lower, the top ones negative
    rb = (torch.randn(E, generator=g) * 0.1).cuda()

    def run(x, router, bias, fused):
        monkeypatch.setattr(T, "_FUSED_ROUTE", fused)
        down, rows, (ids, wts) = T.trtllm_moe(x, router, bias, TOPK, 8.0, w13, w2, 4.0, 25.0, return_routing=True)
        assert rows.unique().numel() == x.shape[0] * TOPK
        return down[rows.long()].clone(), ids.clone(), wts.clone()

    negative = 0
    for tokens in (1, 2, 3, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65):
        for trial in range(4):
            x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
            x[:, 0] = 4.0
            if trial == 2:
                x = x[:1].expand(tokens, hid).contiguous()
            # negative top logits (trial 3): 1 + exp(-logit) keeps exp's last bit, so the weights
            # show any difference in how the sigmoid is compiled (as the real router's do)
            router = rw_neg if trial == 3 else rw
            for bias in (rb, None):
                d0, i0, w0 = run(x, router, bias, False)
                for _ in range(2):
                    d1, i1, w1 = run(x, router, bias, True)
                    assert torch.equal(i0, i1), (tokens, trial)
                    assert torch.equal(w0.view(torch.int32), w1.view(torch.int32)), (tokens, trial)
                    assert torch.equal(d0.view(torch.int16), d1.view(torch.int16)), (tokens, trial)
            if trial == 3:
                negative += int((T._router_logits(x, router, None).topk(TOPK, 1).values < 0).sum())
    assert negative > 2000  # the case is really exercised
    assert _scratch_cleared()


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_cuda_trtllm_stopped_tokens_take_no_rows(fmt, monkeypatch):
    """``active`` (a depth graph's running rows, ``SIMPLELOOP_SKIP_UNUSED_ROWS``): a stopped token takes no expert row and
    points its assignments at row 0, and every running token's routing and expert outputs are those without the mask
    bit for bit (a stopped token's routing may be left uncomputed: the router GEMM's and the three launches' tiles of
    stopped tokens only), on the fused launch (up to 64 tokens), the three launches, and the row quantizer of rows
    that are not 32-bit words; with every token running, none, the first ones (a depth graph's prefix) and a random
    half, twice in a row (the launch's words are cleared). Inkling 2 Mini's shapes."""
    from simpleloop.kernels import trtllm_moe as T

    hid, inter, E, TOPK = 2304, 1152, 128, 8
    g = torch.Generator().manual_seed(3)
    w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda", E), _packed(fmt, hid, inter, g, "cuda", E)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    assert T.tune_all(w13, w2)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()

    def run(x, active, fused):
        monkeypatch.setattr(T, "_FUSED_ROUTE", fused)
        down, rows, (ids, wts) = T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, return_routing=True,
                                              active=active)
        rows = rows.view(-1, TOPK).long()
        return down[rows].clone(), rows, ids.clone(), wts.clone()

    for tokens in (1, 2, 9, 33, 64, 65, 150, 600):
        x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
        odd = torch.empty(tokens, hid + 1, dtype=torch.bfloat16, device="cuda")[:, 1:]  # (rows not 32-bit words)
        odd.copy_(x)
        ref, _, ref_ids, ref_wts = run(x, None, True)
        half = torch.rand(tokens, generator=g) < 0.5
        masks = {"all": torch.ones(tokens, dtype=torch.bool), "none": torch.zeros(tokens, dtype=torch.bool),
                 "first": torch.arange(tokens) < max(tokens // 3, 1), "half": half}
        for kind, act in masks.items():
            act = act.cuda()
            for xin, fused in ((x, True), (x, True), (x, False), (odd, False)):
                got, rows, ids, wts = run(xin, act, fused)
                assert torch.equal(ids[act], ref_ids[act])
                assert torch.equal(wts[act].view(torch.int32), ref_wts[act].view(torch.int32))
                assert torch.equal(got[act].view(torch.int16), ref[act].view(torch.int16)), (tokens, kind, fused)
                assert bool((rows[~act] == 0).all()), (tokens, kind)
                assert rows[act].unique().numel() == int(act.sum()) * TOPK  # every running assignment its own row
    assert _scratch_cleared()


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
def test_cuda_trtllm_stopped_tokens_route_from_zero_logits(monkeypatch):
    """A stopped token's row of the router logits may be unwritten (the router GEMM skips the tiles of stopped tokens):
    NaN there picked no expert or one past E (with an expert count that is no power of two the top-k runs over padded
    lanes: an index past E, whose weight amax the fused launch read out of bounds). Stopped tokens are routed from
    zero logits instead, valid experts on both routing paths, and the used tokens' routing and outputs are those
    without NaN, bit for bit. 120 experts (EP 128)."""
    from simpleloop.kernels import trtllm_moe as T

    hid, inter, E, TOPK = 2304, 1152, 120, 8
    g = torch.Generator().manual_seed(4)
    w13, w2 = _packed("nvfp4", 2 * inter, hid, g, "cuda", E), _packed("nvfp4", hid, inter, g, "cuda", E)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    if not T.tune_all(w13, w2):
        pytest.skip("no TRT-LLM-gen GEMM configuration for 120 experts")
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    logits = T._router_logits

    def run(x, act, fused, nan):
        monkeypatch.setattr(T, "_FUSED_ROUTE", fused)
        monkeypatch.setattr(T, "_router_logits", lambda *a, **k: logits(*a, **k).masked_fill(~act[:, None], float("nan"))
                            if nan else logits(*a, **k))
        down, rows, (ids, wts) = T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, return_routing=True,
                                              active=act)
        rows = rows.view(-1, TOPK).long()
        return down[rows].clone(), ids.clone(), wts.clone()

    for tokens in (9, 33, 64, 150):
        x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
        act = (torch.rand(tokens, generator=g) < 0.6).cuda()
        act[0] = True
        for fused in (True, False):
            ref, ref_ids, ref_wts = run(x, act, fused, False)
            got, ids, wts = run(x, act, fused, True)
            assert torch.equal(ids[act], ref_ids[act]) and torch.equal(got[act].view(torch.int16), ref[act].view(torch.int16))
            assert torch.equal(wts[act].view(torch.int32), ref_wts[act].view(torch.int32))
            check = ~act
            if not (fused and tokens <= T.FUSED_ROUTE_MAX_TOKENS):  # (three launches: a program of stopped tokens
                prog = torch.arange(tokens, device="cuda") // T.ROUTE_TOKENS  # only writes none of their ids)
                live = torch.zeros(int(prog.max()) + 1, dtype=torch.bool, device="cuda")
                live[prog[act]] = True
                check = check & live[prog]
            assert bool(((ids[check] >= 0) & (ids[check] < E)).all()), (tokens, fused)
    assert _scratch_cleared()


@cuda
def test_cuda_triton_moe_unused_rows_route_from_zero_logits():
    """The Triton MoE paths (``quantized_moe``: Hopper, and Blackwell without the TRT-LLM-gen GEMMs; dense experts'
    ``moe_experts``) with ``active``: a masked forward may leave the rows it does not use unwritten, and their router
    logits NaN, which with an expert count that is no power of two the top-k turned into an expert one past E. Such
    rows are routed from zero logits (valid experts, the route of zero logits) on every routing kernel (the fused
    decode top-k with the row quantizer, the separate top-k of larger batches), and every used row's routing and
    expert outputs are those of the unmasked call on finite rows, bit for bit: packed and expanded experts, both
    formats, the fused decode routing, the swapped GEMMs and the sorted prefill GEMMs. 120 experts (EP 128), top-8."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.models.inkling2 import ExpertWeights

    E, TOPK = 120, 8
    g = torch.Generator().manual_seed(5)
    rw = (torch.randn(E, H, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()

    def masks(tokens):
        act = torch.rand(tokens, generator=g) < 0.6
        act[0] = True  # (every masked launch has a used row: ``inkling_triton.active_rows``)
        return act.cuda()

    def poisoned(x, act):
        return x.masked_fill(~act[:, None], float("nan"))

    def bits(v):
        return v.contiguous().view(torch.int16 if v.element_size() == 2 else torch.int32)

    # the top-k alone: unused rows take the route of zero logits, whatever their logits hold
    for tokens in (2, 9, 64, 300):
        logits = torch.randn(tokens, E, generator=g).cuda()
        act = masks(tokens)
        bad = poisoned(logits, act)
        bad[~act, ::3] = 0.5  # partly NaN rows too
        ref_ids, ref_w = K.router_topk(logits, rb, TOPK, 8.0)
        zero_ids, zero_w = K.router_topk(torch.zeros_like(logits), rb, TOPK, 8.0)
        ids, w = K.router_topk(bad, rb, TOPK, 8.0, act)
        assert torch.equal(ids[act], ref_ids[act]) and torch.equal(bits(w[act]), bits(ref_w[act])), tokens
        assert torch.equal(ids[~act], zero_ids[~act]) and torch.equal(bits(w[~act]), bits(zero_w[~act])), tokens
        assert bool(((ids >= 0) & (ids < E)).all()), tokens

    # the fused decode routing (top-k + row quantizer in one launch)
    for fmt in ("nvfp4", "mxfp8"):
        for values in (False, True):
            for tokens in (2, 9, 64):
                x = (torch.randn(tokens, H, generator=g) * 0.7).to("cuda", torch.bfloat16)
                act = masks(tokens)
                ref = Q.route_quantize_align(x, rw, rb, TOPK, 8.0, 16, E, fmt, values)
                got = Q.route_quantize_align(poisoned(x, act), rw, rb, TOPK, 8.0, 16, E, fmt, values, active=act)
                assert torch.equal(got[0][act], ref[0][act]), (fmt, values, tokens)
                assert torch.equal(bits(got[1][act]), bits(ref[1][act])), (fmt, values, tokens)
                assert bool(((got[0] >= 0) & (got[0] < E)).all()), (fmt, values, tokens)
                for a, b in zip(got[4], ref[4]):  # the used rows' quantized values
                    if a is not None and a.shape[0] == tokens:
                        assert torch.equal(a[act], b[act]), (fmt, values, tokens)

    # whole MoE calls: fused routing (<= 64 tokens), separate top-k (swapped GEMMs), sorted prefill GEMMs
    for fmt in ("nvfp4", "mxfp8"):
        w13, w2 = _packed(fmt, 2 * I, H, g, "cuda", E), _packed(fmt, H, I, g, "cuda", E)
        for expanded in (False, True):
            if expanded:
                w13, w2 = (ExpertWeights(w.kind, Q.expand_experts(w), w.scale, w.amax, w.rcp, expanded=True)
                           for w in (w13, w2))
            for tokens in (2, 9, 64, 100, 300):
                x = (torch.randn(tokens, H, generator=g) * 0.7).to("cuda", torch.bfloat16)
                act = masks(tokens)
                ref = Q.quantized_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0)
                got = Q.quantized_moe(poisoned(x, act), rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, active=act)
                assert torch.equal(bits(got[act]), bits(ref[act])), (fmt, expanded, tokens)
    w13 = (torch.randn(E, 2 * I, H, generator=g) * 0.05).to("cuda", torch.bfloat16)
    w2 = (torch.randn(E, H, I, generator=g) * 0.05).to("cuda", torch.bfloat16)
    for tokens in (2, 9, 64, 300):  # dense experts: 16- and 64-row blocks
        x = (torch.randn(tokens, H, generator=g) * 0.7).to("cuda", torch.bfloat16)
        act = masks(tokens)
        ref = K.moe_experts(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0)
        got = K.moe_experts(poisoned(x, act), rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, active=act)
        assert torch.equal(bits(got[act]), bits(ref[act])), tokens
    assert _scratch_cleared()  # (no expert counted past E)


_GREEN_ROUTE = r"""
import sys
import torch
sys.path.insert(0, "tests")
from test_block_quant import _packed
from simpleloop.kernels import scratch_lane
from simpleloop.kernels import triton_ops as T_OPS
from simpleloop.kernels import trtllm_moe as T
from torch.cuda.green_contexts import GreenContext

hid, inter, E, TOPK = 2304, 1152, 128, 8
g = torch.Generator().manual_seed(3)
w13, w2 = _packed("nvfp4", 2 * inter, hid, g, "cuda", E), _packed("nvfp4", hid, inter, g, "cuda", E)
T.prepare_experts(w13)
T.prepare_experts(w2)
assert T.tune_all(w13, w2)
rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
rb = (torch.randn(E, generator=g) * 0.1).cuda()
launched = []  # (whether the fused launch ran, its kernel's programs per SM)
fits = T_OPS.cooperative_fits


def recorded(n, dev, compiled):
    launched.append((fits(n, dev, compiled), T_OPS._blocks_per_sm(compiled())))
    return launched[-1][0]


T_OPS.cooperative_fits = recorded
for sms in (8, 16):
    green = GreenContext(num_sms=sms)
    stream = green.Stream()
    for tokens in (24, 32, 48, 64):
        x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
        act = torch.rand(tokens, generator=g).cuda() < 0.8

        def run():
            return T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, active=act)

        def used(out):  # (the used tokens' expert outputs, by assignment)
            down, rows = out
            return down[rows.view(-1, TOPK)[act].long()].clone()

        ref = used(run())
        with scratch_lane(1, green.sm_count):  # (as the stage graphs' side lane: its warm-up, then the capture)
            with torch.cuda.stream(stream):
                eager = run()
            stream.synchronize()
            eager = used(eager)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                got = run()
        with torch.cuda.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(eager.view(torch.int16), ref.view(torch.int16)), (sms, tokens)
        assert torch.equal(used(got).view(torch.int16), ref.view(torch.int16)), (sms, tokens)
        print("ok", sms, tokens, *launched[-1], flush=True)
"""


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
def test_cuda_trtllm_fused_route_on_a_small_green_context_finishes():
    """The fused routing launch is cooperative: its programs (one per token) spin until all have arrived, so all must be
    resident at once. With a used-row mask it takes 141 registers per thread: 3 programs per SM. On a green context of 8
    or 16 SMs (``stage_side_sms``, its side lane: ``scratch_lane(1, sms)``) 24 to 64 tokens run eagerly and as a graph
    captured there (it hung at its replay where 3 per SM do not hold the tokens: 8 SMs x 32, 16 SMs x 64), the fused
    launch where its programs fit, else the three launches: the expert outputs of the used tokens bit for bit those on
    every SM. In a subprocess, under a timeout (a hang fails the test)."""
    import os
    import subprocess
    import sys

    try:
        from torch.cuda import green_contexts

        green_contexts.GreenContext(num_sms=8).Stream()
    except Exception as e:  # noqa: BLE001 - no green contexts here (driver, cuda-bindings)
        pytest.skip(f"no green contexts: {e}")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = subprocess.run([sys.executable, "-c", _GREEN_ROUTE], capture_output=True, text=True, timeout=600,
                             cwd=root)
    except subprocess.TimeoutExpired as e:
        pytest.fail(f"no result in 600 s (hung): {e.stdout}")
    assert out.returncode == 0, out.stderr[-3000:]
    lines = [line.split() for line in out.stdout.splitlines() if line.startswith("ok")]
    assert len(lines) == 8
    fused = {(int(s), int(t)): (f == "True", int(b)) for _, s, t, f, b in lines}
    assert all(f == (t <= b * s) for (s, t), (f, b) in fused.items()), fused
    assert not all(f for f, _ in fused.values()), fused  # (B200: 3 per SM, the fused launch where t <= 3 sms)


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
def test_cuda_trtllm_swiglu_programs_change_nothing(monkeypatch):
    """The NVFP4 SwiGLU kernel on fewer programs than sorted rows (``SWIGLU_PROGRAMS``: each takes every n-th row of
    the segments in use) against a program per row: every expert output bit for bit, at prefill token counts (tiles
    of 128 and 256 rows), with a few programs and with the default, every token routed alike (full segments) and
    not, approximate and exact SwiGLU. Inkling 2 Mini's shapes."""
    from simpleloop.kernels import trtllm_moe as T

    hid, inter, E, TOPK = 2304, 1152, 128, 8
    g = torch.Generator().manual_seed(3)
    w13, w2 = _packed("nvfp4", 2 * inter, hid, g, "cuda", E), _packed("nvfp4", hid, inter, g, "cuda", E)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    assert T.tune_all(w13, w2)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()

    def run(x, programs, approx):
        monkeypatch.setattr(T, "SWIGLU_PROGRAMS", programs)
        down, rows = T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, approx=approx)
        assert rows.unique().numel() == x.shape[0] * TOPK
        return down[rows.long()].clone()

    for tokens in (300, 1025, 4097, 8192):
        for uniform in (False, True):
            x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
            if uniform:
                x = x[:1].expand(tokens, hid).contiguous()
            for approx in (True, False):
                ref = run(x, 0, approx)
                for programs in (37, 16384):
                    got = run(x, programs, approx)
                    assert torch.equal(ref.view(torch.int16), got.view(torch.int16)), (tokens, uniform, approx, programs)


@pytest.mark.skipif(not _trtllm_ok(), reason="TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_cuda_trtllm_route_packed_changes_nothing(fmt, monkeypatch):
    """The fused routing launch's top-k rounds as one max over packed keys (``ROUTE_PACKED``) against an argmax and
    a sum per round: the same experts in the same order, routing weights and expert outputs bit for bit, with ties
    among the biased scores (experts with equal router rows and biases: the lower index first), negative biased
    scores, every token routed alike, one token and up to 64. Inkling 2 Mini's shapes."""
    from simpleloop.kernels import trtllm_moe as T

    hid, inter, E, TOPK = 2304, 1152, 128, 8
    g = torch.Generator().manual_seed(9)
    w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda", E), _packed(fmt, hid, inter, g, "cuda", E)
    T.prepare_experts(w13)
    T.prepare_experts(w2)
    assert T.tune_all(w13, w2)
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    tied_w, tied_b = rw.clone(), rb.clone()
    for a, b in ((5, 3), (40, 7), (41, 7), (100, 99)):  # equal scores: the pairs tie wherever they are picked
        tied_w[a], tied_b[a] = tied_w[b], tied_b[b]
    tied_b[[3, 5, 7, 40, 41, 99, 100]] += 2.0  # and are picked
    neg_b = rb - 3.0  # every biased score negative

    def run(x, router, bias, packed):
        monkeypatch.setattr(T, "ROUTE_PACKED", packed)
        down, rows, (ids, wts) = T.trtllm_moe(x, router, bias, TOPK, 8.0, w13, w2, 4.0, 25.0, return_routing=True)
        return down[rows.long()].clone(), ids.clone(), wts.clone()

    ties = 0
    for tokens in (1, 2, 9, 16, 33, 64):
        for trial in range(3):
            x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
            if trial == 2:
                x = x[:1].expand(tokens, hid).contiguous()
            for router, bias in ((rw, rb), (rw, None), (rw, neg_b), (tied_w, tied_b)):
                ref, got = run(x, router, bias, False), run(x, router, bias, True)
                for a, b in zip(ref, got):
                    assert torch.equal(a.view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32),
                                       b.view(torch.int16 if b.dtype == torch.bfloat16 else torch.int32)), (
                        tokens, trial, bias is None)
                if router is tied_w:
                    ties += int(((ref[1] == 5) | (ref[1] == 41) | (ref[1] == 100)).sum())
    assert ties > 0  # the tied experts were picked
    assert _scratch_cleared()


def _offsets_reference(counts, tile, ctas, ntp):
    """``_bmm_offsets_kernel``'s outputs from the counts, in Python: (start [E], tiles [2 * ctas + 2])."""
    start, tiles = [], [0] * (2 * ctas + 2)
    t0 = 0
    for e, c in enumerate(counts):
        n = -(-c // tile)
        assert n <= ntp
        start.append(t0 * tile)
        for j in range(n):
            tiles[t0 + j] = e
            tiles[ctas + t0 + j] = min((t0 + j + 1) * tile, t0 * tile + c)
        t0 += n
    assert t0 <= ctas
    tiles[2 * ctas], tiles[2 * ctas + 1] = t0, t0 * tile
    for b in range(t0, ctas):
        tiles[b], tiles[ctas + b] = 0, b * tile
    return start, tiles


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("experts", [8, 16, 32, 64, 128])
def test_cuda_bmm_offsets_with_fewer_experts_than_threads(experts):
    """``_bmm_offsets_kernel`` (4 warps) reads the expert counts and resets them: with fewer experts than its 128
    threads the counts are replicated across warps, and without a barrier between the reads and the reset a warp
    could reset them before another had read them (tile metadata from zero counts). Here the warps reach the read
    together, so the window is small: base-r3's kernel without the barrier gave no wrong launch in 2000 per expert
    count on B200, while a kernel of the same pattern whose warps reached the read apart (8 warps, after uneven
    work) went wrong in most launches. Segments, tile metadata and the reset, as launched by ``route``, 300 times
    per expert count."""
    import random

    from simpleloop.kernels import trtllm_moe as T
    from simpleloop.kernels.triton_ops import pdl

    rng = random.Random(experts)
    dev = torch.device("cuda")
    counts_dev = torch.zeros(experts, dtype=torch.int32, device=dev)
    bad = 0
    for trial in range(300):
        tile = rng.choice([8, 16, 32, 128, 256])
        tokens = rng.randint(1, 4096)
        counts = [rng.randint(0, tokens) if rng.random() < 0.8 else 0 for _ in range(experts)]
        counts = [min(c, tile * T.MAX_TILES_PER_EXPERT) for c in counts]
        ctas = sum(-(-c // tile) for c in counts) + rng.randint(0, 40)
        start = torch.full((experts,), -1, dtype=torch.int32, device=dev)
        tiles = torch.full((2 * ctas + 2,), -1, dtype=torch.int32, device=dev)
        counts_dev.copy_(torch.tensor(counts, dtype=torch.int32))
        T._bmm_offsets_kernel[(1,)](counts_dev, start, tiles, ctas, experts, EP=T._p2(experts), TILE=tile,
                                    NTP=T.MAX_TILES_PER_EXPERT, BLOCK=128, num_warps=4, **pdl(counts_dev))
        ref_start, ref_tiles = _offsets_reference(counts, tile, ctas, T.MAX_TILES_PER_EXPERT)
        bad += int(start.tolist() != ref_start or tiles.tolist() != ref_tiles or bool(counts_dev.any()))
    assert bad == 0, f"{bad} of 300 launches wrong"


@cuda
def test_cuda_div_by_cap_is_exact():
    """The SwiGLU kernel's divisions by the softcaps (4: a scaling; 25: reciprocal + one
    FMA correction) equal ``tl.div_rn`` on every float32 bit pattern."""
    import triton
    import triton.language as tl

    from simpleloop.kernels.trtllm_moe import _div_const

    @triton.jit
    def _check(Bad, D: tl.constexpr, BLOCK: tl.constexpr):
        base = tl.program_id(0).to(tl.int64) * BLOCK
        bits = (base + tl.arange(0, BLOCK)).to(tl.uint32)
        x = bits.to(tl.float32, bitcast=True)
        a = _div_const(x, D).to(tl.uint32, bitcast=True)
        b = tl.div_rn(x, D).to(tl.uint32, bitcast=True)
        nan = (a & 0x7FFFFFFF) > 0x7F800000
        bad = (a != b) & ~(nan & ((b & 0x7FFFFFFF) > 0x7F800000))  # any NaN equals any NaN
        tl.atomic_add(Bad, tl.sum(bad.to(tl.int32), 0))

    for d in (4.0, 25.0):
        bad = torch.zeros(1, dtype=torch.int32, device="cuda")
        block = 1 << 16
        _check[(1 << 32) // block,](bad, D=d, BLOCK=block, num_warps=8, enable_fp_fusion=False)
        assert int(bad) == 0, (d, int(bad))


def _bf16(v: float) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.bfloat16)


@cuda
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [7, 300, 2000])  # token tiles 8 / 32 / 128
def test_cuda_moe_row_kernels_match_the_block_layout(fmt, tokens):
    """The B200 MoE glue's row kernels (whole quantization blocks per thread) against the
    kernels of the earlier layout, bit for bit: the gate/up operand (codes, tile-layout
    scales, row scales, both row maps) and, NVFP4, the SwiGLU's down-projection operand. Random
    rows plus rows with zeros of both signs, subnormals, infinities, NaNs and blocks spanning
    a huge range, and (SwiGLU) every bf16 gate value. Hopper runs the software E2M1 rounding."""
    import triton

    from simpleloop.kernels import trtllm_moe as T
    from simpleloop.kernels.block_quant_moe import FMT, hw_e2m1
    from simpleloop.kernels.triton_ops import pdl

    dev = torch.device("cuda")
    e, top_k, hid, inter = 128, 8, 2304, 1152  # Inkling 2 Mini: 2048 + 256 and 1024 + 128 columns
    g = torch.Generator().manual_seed(3)
    nv = fmt == "nvfp4"
    grp, pk = (16, 2) if nv else (32, 1)
    hw = hw_e2m1(dev)
    tk = tokens * top_k
    tile = T.token_tile(tk, e)
    x = torch.randn(tokens, hid, generator=g) * torch.rand(tokens, 1, generator=g) ** 4 * 8
    x[0] = 0
    x[1] = -0.0
    x[2, :40], x[2, 40:80] = 9.2e-41, -9.2e-41  # bf16 subnormals
    x[3, ::7], x[4, 5::11] = float("inf"), float("-inf")
    x[5, 3::13] = float("nan")
    x[-1, :32] *= 1e30  # a huge block with tiny and negative-zero neighbours
    x[-1, 1:32:3], x[-1, 2:32:3], x[-1, 64:80] = 1e-38, -1e-38, -0.0
    x = x.to(torch.bfloat16)
    x.view(torch.int16)[6, 1::17] = -64  # 0xFFC0: a negative NaN (conversions canonicalize the sign)
    x = x.to(dev)
    logits = T._router_logits(x, torch.randn(e, hid, generator=g).to(dev), None)
    ctas = T.max_ctas(tk, tile, e)
    ids, gam, rank, start, tiles = T.route(logits, None, top_k, 1.0, e, tile, ctas)
    rows = ctas * tile
    w_amax = (torch.rand(e, generator=g) * 2 + 1).to(dev)
    w_rcp = torch.tensor([1 / (2.5 * 1536)], device=dev)

    def operand(*shape, dtype=torch.uint8, fill=0xA5):
        return torch.full(shape, fill, dtype=dtype, device=dev)

    ka, kb = T.split_k(hid)

    def place(rows_kernel):
        out = (operand(rows, hid // pk), operand(rows * (hid // grp), fill=0x5A), operand(rows, dtype=torch.float32, fill=-7.5),
               operand(tk, dtype=torch.int32, fill=-3), operand(rows, dtype=torch.int32, fill=-3))
        aq, a_s, rs, s2d, d2s = out
        args = (ids, rank, start, aq, a_s, rs if nv else aq, w_amax if nv else aq, w_rcp if nv else aq, s2d, d2s)
        if rows_kernel:
            nt, la, lb = T._row_lanes(ka, kb, grp, 8 if nv else 16, 1 if nv else 2)
            T._place_rows_kernel[(tokens,)](x.view(torch.int32), x.stride(0) // 2, *args, KA=ka, KB=kb, TOPK=top_k,
                                            FMT=FMT[fmt], TILE=tile, NT=nt, LA=la, LB=lb, HW=hw, num_warps=nt // 32,
                                            enable_fp_fusion=False, **pdl(x))
        else:
            T._place_quant_kernel[(tokens,)](x, x.stride(0), *args, tokens, KA=ka, KB=kb, TOPK=top_k, FMT=FMT[fmt],
                                             TILE=tile, BR=1, HW=hw, num_warps=8, enable_fp_fusion=False, **pdl(x))
        return out

    old, new = place(False), place(True)
    for name, a, b in zip(("codes", "scales", "row scales", "src2dst", "dst2src"), old, new):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
    if not nv:
        return  # the MXFP8 SwiGLU keeps its kernel
    src2dst, dst2src = new[3].long(), new[4]
    gu = (torch.randn(rows, 2 * inter, generator=g) * torch.rand(rows, 2 * inter, generator=g).mul(6).exp2()).to(torch.bfloat16)
    valid = src2dst.cpu()
    r = valid[torch.randperm(valid.numel(), generator=g)]
    gu[r[0], 0::2], gu[r[0], 1::2] = 0.0, -gu[r[0], 1::2].abs() - 1  # gate +0, up < 0: h = -0
    gu[r[1], 0::2], gu[r[1], 0:64:2], gu[r[1], 1::2] = _bf16(1e-39), _bf16(-3e-39), 3.0  # subnormal h
    gu[r[2], 0::32], gu[r[2], 1::32], gu[r[2], 2::32] = 60.0, 60.0, _bf16(1e-38)  # a large output per block
    gu[r[3], :128] = -0.0
    gu[r[4], ::9], gu[r[4], 3::9] = float("inf"), float("-inf")
    gu[r[5], 4::7] = float("nan")
    sel = r[6 : 6 + min(r.numel() - 6, -(-65536 // inter))]  # rows holding every bf16 gate value
    pairs = gu[sel].view(len(sel), inter, 2)
    gates = pairs[..., 0].reshape(-1)
    m = min(gates.numel(), 65536)
    gates[:m] = torch.arange(m, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    pairs[..., 0] = gates.view(len(sel), inter)
    gu[sel] = pairs.view(len(sel), 2 * inter)
    gu = gu.to(dev)
    ia, ib = T.split_k(inter)

    def swiglu(rows_kernel):
        out = operand(rows, inter // 2), operand(rows * (inter // 16), fill=0x5A), operand(rows, dtype=torch.float32, fill=-7.5)
        args = (gu.view(torch.int32), gu.stride(0) // 2, dst2src, gam, tiles, *out, w_amax, w_rcp, ctas)
        if rows_kernel:
            nt, la, lb = T._row_lanes(ia, ib, 16, 8)
            T._swiglu_nvfp4_rows_kernel[(rows,)](*args, IA=ia, IB=ib, GATE_CAP=4.0, UP_CAP=25.0, TILE=tile, NT=nt, LA=la,
                                                 LB=lb, HW=hw, num_warps=nt // 32, enable_fp_fusion=False, **pdl(gu))
        else:
            T._swiglu_quant_kernel[(triton.cdiv(rows, 2),)](*args, IA=ia, IB=ib, GATE_CAP=4.0, UP_CAP=25.0, FMT=0,
                                                            TILE=tile, BR=2, HW=hw, num_warps=4, enable_fp_fusion=False,
                                                            **pdl(gu))
        return out

    for name, a, b in zip(("codes", "scales", "row scales"), swiglu(False), swiglu(True)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name


@cuda
@pytest.mark.parametrize("tokens", [1, 5, 64])
def test_cuda_fused_decode_routing_matches_unfused(tokens):
    """route_quantize_align (2 launches) against router_topk + moe_align + quantize_rows."""
    from simpleloop.kernels import block_quant_moe as Q
    from simpleloop.kernels.inkling_triton import moe_align, router_topk

    g = torch.Generator().manual_seed(2)
    e, h, bm = 128, 2304, 16
    x = (torch.randn(tokens, h, generator=g) * 0.7).to("cuda", torch.bfloat16)
    rw = (torch.randn(e, h, generator=g) * 0.05).cuda()
    rb = (torch.randn(e, generator=g) * 0.1).cuda()
    ids, w, sorted_ids, expert_ids, (q, s, a) = Q.route_quantize_align(x, rw, rb, 8, 8.0, bm, e, "nvfp4", False)
    ref_ids, ref_w = router_topk(torch.nn.functional.linear(x.float(), rw), rb, 8, 8.0)
    assert torch.equal(ids, ref_ids)
    assert torch.allclose(w, ref_w, rtol=1e-5, atol=1e-6)
    ref_sorted, ref_blocks = moe_align(ref_ids, bm, e)
    # the same rows per expert (block order and the order inside an expert are free; one
    # token takes a fast path with one block per routed expert)
    for ex in range(e):
        rows = sorted_ids.view(-1, bm)[expert_ids == ex].flatten()
        ref = ref_sorted.view(-1, bm)[ref_blocks == ex].flatten()
        assert torch.equal(rows.sort().values, ref.sort().values), ex
    rq, rs, ra = Q.quantize_rows(x, "nvfp4")
    assert torch.equal(q, rq) and torch.equal(s, rs) and torch.equal(a, ra)


@cuda
@pytest.mark.parametrize("tokens,bm", [(3, 128), (100, 16), (100, 128), (300, 16), (700, 128), (5000, 128),
                                       (9000, 128), (5, 48), (100, 48), (700, 40), (5000, 48)])
def test_cuda_moe_align_segments(tokens, bm):
    _check_moe_align(tokens, bm)
    _check_moe_align(tokens, bm)  # the expert counters were reset


def _check_moe_align(tokens, bm, k=8, path=None):
    """Every expert's rows sit in its own BM-padded segment, padding holds the sentinel,
    and each block names its expert (one-program and chunked paths: rows in assignment
    order; the atomic paths between them, up to 8192 tokens at 128-row blocks: any order).
    ``path``: the one ``moe_align`` must take (``align_path``)."""
    from simpleloop.kernels import inkling_triton as K

    g = torch.Generator().manual_seed(3)
    e = 128
    hot = 0 if k == 8 else tokens // 2  # top-1 / top-4: expert 0 takes half the tokens, as such a router can
    ids = torch.stack([torch.randperm(e, generator=g)[:k] if t >= hot else
                       torch.cat([torch.zeros(1, dtype=torch.int64), 1 + torch.randperm(e - 1, generator=g)[: k - 1]])
                       for t in range(tokens)]).int().cuda()
    sorted_ids, expert_ids = K.moe_align(ids, bm, e)
    flat = ids.reshape(-1).cpu()
    tk = flat.numel()
    taken = K.align_path(tk, tokens, bm, True)
    assert path is None or taken == path, (taken, path)
    ordered = taken in ("small", "parallel")
    if k == 8:
        assert K.align_parallel(tk, tokens, bm) == (tokens >= 9000 or (tokens, bm) == (5000, 48))
    sid, eid = sorted_ids.cpu(), expert_ids.cpu()
    pos = 0
    for ex in range(e):
        rows = (flat == ex).nonzero().flatten()
        n = -(-rows.numel() // bm) * bm
        seg = sid[pos : pos + n]
        got = seg[: rows.numel()]
        assert torch.equal(got if ordered else got.sort().values, rows.int()), ex
        assert torch.all(seg[rows.numel():] == tk)
        assert torch.all(eid[pos // bm : (pos + n) // bm] == ex)
        pos += n
    assert torch.all(eid[pos // bm :] == e)


@cuda
@pytest.mark.parametrize("k,tokens,bm,path", [
    (4, 600, 8, "count"), (4, 1023, 8, "count"), (4, 200, 8, "atomic"), (4, 600, 16, "atomic"),
    (1, 1000, 8, "small"), (1, 3000, 16, "count"), (1, 4095, 32, "count"), (1, 300, 128, "atomic"),
    (1, 5000, 8, "parallel"), (1, 5000, 128, "atomic")])
def test_cuda_moe_align_segments_top_k_below_8(k, tokens, bm, path):
    """Top-1 / top-4 routing (an expert may hold every token): where an expert's rows could need more blocks than
    the atomic path writes (ALIGN_MAX_BLOCKS_PER_EXPERT), moe_align takes the one-program, count or chunked path
    instead (it asserted before), and its output is a valid alignment on every path."""
    _check_moe_align(tokens, bm, k, path)
    _check_moe_align(tokens, bm, k, path)  # the expert counters were reset


def test_moe_align_path_of_top_8_is_unchanged():
    """Inkling (top-8, block rows 8-128) takes the path it took before the atomic path's block bound joined the
    routing, at every token count up to 128k, with and without the expert counters (graph capture): the rule
    before it, whose assert never fired for these shapes, against ``align_path``. Below 4096 assignments an
    expert holds at most 511 rows, which 64 blocks of 8 hold."""
    pytest.importorskip("triton")  # the module defines its kernels at import
    from simpleloop.kernels import inkling_triton as K

    def before(tk, rows_max, bm, atomic):
        if tk >= K.PARALLEL_ALIGN_MIN and (not atomic or K.align_parallel(tk, rows_max, bm)):
            return "parallel"
        if tk >= K.ATOMIC_ALIGN_MIN and atomic:
            assert -(-rows_max // bm) <= K.ALIGN_MAX_BLOCKS_PER_EXPERT, (tk, bm)
            return "atomic"
        return "small" if tk <= K.ALIGN_SMALL_MAX else "count"

    seen = set()
    for bm in (8, 16, 32, 64, 128):
        for atomic in (True, False):
            for t in range(1, 131073):
                a = K.align_path(8 * t, t, bm, atomic)
                assert a == before(8 * t, t, bm, atomic), (t, bm, atomic)
                seen.add(a)
    assert seen == {"parallel", "atomic", "small", "count"}
    # top-4 / top-1: the atomic path only where an expert's rows fit its blocks
    for k, t, bm in ((4, 600, 8), (1, 1000, 8), (1, 4095, 32)):
        assert -(-t // bm) > K.ALIGN_MAX_BLOCKS_PER_EXPERT and K.align_path(k * t, t, bm, True) != "atomic"


@cuda
def test_scale_atoms_layout():
    """scale_atoms puts row r, column c of a 128-row block at atom c // 4, byte
    (r % 32) * 16 + (r // 32) * 4 + c % 4 (tcgen05 / CUTLASS block-scale layout)."""
    from simpleloop.kernels.block_quant_moe import scale_atoms

    sc = torch.randint(0, 256, (2, 256, 8), dtype=torch.uint8)
    at = scale_atoms(sc).reshape(2, 2, 2, 512)
    for e, r, c in ((0, 0, 0), (1, 37, 5), (0, 200, 7), (1, 127, 3)):
        assert at[e, r // 128, c // 4, (r % 128 % 32) * 16 + (r % 128 // 32) * 4 + c % 4] == sc[e, r, c]


# ------------------------------------------------------- swiglu_math="approx"
def _swiglu_inputs():
    """Every bf16 value as gate against shuffled bf16 values as up and back, and random pairs (as bf16 values)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    every = (torch.arange(65536, dtype=torch.int32, device="cuda") << 16).view(torch.float32)
    every = every[torch.isfinite(every)]
    n = every.numel()
    rnd = (torch.randn(1 << 21, generator=g, device="cuda") * 3).to(torch.bfloat16).float()
    gate = torch.cat((every, every[torch.randperm(n, generator=g, device="cuda")], rnd))
    up = torch.cat((every[torch.randperm(n, generator=g, device="cuda")], every, (rnd.flip(0) * 3).to(torch.bfloat16).float()))
    gam = torch.rand(gate.numel(), generator=g, device="cuda") * 2
    return gate, up, gam


def _triton_swiglu(gate, up, gam, caps, approx: bool, round_bf16: bool = True):
    """The Triton epilogues' SwiGLU on (gate, up) pairs, times the routing weight, rounded to bf16 (as fp32; with
    round_bf16=False the fp32 product, as the Hopper kernel's test entry returns it)."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    from simpleloop.kernels.block_quant_moe import _sigmoid_approx, _tanh_approx
    from simpleloop.kernels.inkling_triton import _tanh_f32
    from simpleloop.kernels.triton_ops import _round_to

    @triton.jit
    def _k(G, U, Gam, Out, n, gate_cap, up_cap, APPROX: tl.constexpr, ROUND: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        g = tl.load(G + i, mask=m, other=0.0)
        u = tl.load(U + i, mask=m, other=0.0)
        if APPROX:
            sig = _sigmoid_approx(g)
            h = ((gate_cap * _tanh_approx(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_approx(tl.div_rn(u, up_cap)))
        else:
            sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
            h = ((gate_cap * _tanh_f32(tl.div_rn(g, gate_cap))) * sig) * (up_cap * _tanh_f32(tl.div_rn(u, up_cap)))
        h = h * tl.load(Gam + i, mask=m, other=0.0)
        if ROUND:
            h = _round_to(h, tl.bfloat16)
        tl.store(Out + i, h, mask=m)

    out = torch.empty_like(gate)
    _k[(triton.cdiv(gate.numel(), 1024),)](gate, up, gam, out, gate.numel(), *caps, APPROX=approx, ROUND=round_bf16,
                                           BLOCK=1024, num_warps=4, enable_fp_fusion=False)
    return out


@cuda
def test_cuda_approximate_swiglu_stays_within_one_bf16_step():
    """swiglu_math="approx" (the GPU's approximate tanh, exponential and reciprocal) against the exact epilogue
    arithmetic, on every bf16 value as gate and as up and on random pairs: the bf16 result is the exact one or its
    neighbour, and the exact one for almost every pair. Results below 2^-60 (a sigmoid that underflows: the
    approximate instructions flush subnormal values to zero) only have to stay that small."""
    gate, up, gam = _swiglu_inputs()
    exact = _triton_swiglu(gate, up, gam, (4.0, 25.0), False)
    approx = _triton_swiglu(gate, up, gam, (4.0, 25.0), True)
    ok = torch.isfinite(exact)
    assert torch.equal(torch.isfinite(approx), ok), int((torch.isfinite(approx) != ok).sum())
    e, a = exact[ok], approx[ok]
    tiny = e.abs() < 2.0**-60
    assert bool((a[tiny].abs() < 2.0**-59).all()), float(a[tiny].abs().max())
    e, a = e[~tiny], a[~tiny]
    step = torch.exp2(torch.floor(torch.log2(torch.maximum(e.abs(), a.abs()))) - 7)  # one bf16 step
    worst = float(((e - a).abs() / step).max())
    share = float((e != a).float().mean())
    assert worst <= 1.0, (worst, share)
    assert 0 < share < 0.05, share  # real activations: 0.08% (docs/user_guide/expert_precision.md)


@nib4
def test_cuda_nib4_approximate_swiglu_equals_triton():
    """The H200 kernel's approximate SwiGLU build against the Triton epilogues' approximate branch: the same
    instructions in the same order, bit for bit."""
    from simpleloop.kernels import hopper_moe as HM

    gate, up, gam = _swiglu_inputs()
    for caps in ((4.0, 25.0), (3.0, 7.5)):
        got = torch.empty_like(gate)
        HM._module(approx=True).hopper_moe_swiglu(gate.data_ptr(), up.data_ptr(), gam.data_ptr(), got.data_ptr(), gate.numel(),
                                                  *caps, True, torch.cuda.current_stream().cuda_stream)
        ref = _triton_swiglu(gate, up, gam, caps, True, round_bf16=False)
        same = (got.view(torch.int32) == ref.view(torch.int32)) | (torch.isnan(got) & torch.isnan(ref))
        assert bool(same.all()), int((~same).sum())


@cuda
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("backend", ["triton", "trtllm", "nib4"])
def test_cuda_moe_with_approximate_swiglu_is_close_to_exact(fmt, backend):
    """The whole MoE with the approximate SwiGLU against the exact one, per backend: the routing is the same, a
    small share of the rows differs (an activation code or block scale moved), and the outputs stay close."""
    from simpleloop.kernels import block_quant_moe as Q

    tokens = 600
    g = torch.Generator().manual_seed(3)
    if backend == "trtllm":
        if not _trtllm_ok():
            pytest.skip("TRT-LLM-gen expert GEMMs need sm_100 and FlashInfer's JIT")
        from simpleloop.kernels import trtllm_moe as T

        hid, inter = 1152, 1152
        w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda"), _packed(fmt, hid, inter, g, "cuda")
        T.prepare_experts(w13)
        T.prepare_experts(w2)
        assert T.tune_all(w13, w2)
    elif backend == "nib4":
        if fmt != "nvfp4" or not _nib4_ok():
            pytest.skip("Hopper 4-bit expert GEMMs: NVFP4 on sm_90 with FlashInfer's JIT")
        hid, inter = 128, 64
        w13, w2 = (_nib4_experts(_packed(fmt, r, c, g, "cuda"), only=True) for r, c in ((2 * inter, hid), (hid, inter)))
    else:
        hid, inter = H, I
        w13, w2 = _packed(fmt, 2 * inter, hid, g, "cuda"), _packed(fmt, hid, inter, g, "cuda")
    rw = (torch.randn(E, hid, generator=g) * 0.05).cuda()
    rb = (torch.randn(E, generator=g) * 0.1).cuda()
    x = (torch.randn(tokens, hid, generator=g) * 0.7).to("cuda", torch.bfloat16)
    outs = []
    for approx in (False, True):
        if backend == "trtllm":
            down, rows = T.trtllm_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, approx=approx)
            outs.append(down[rows.long()].float().view(tokens * TOPK, hid))
        else:
            outs.append(Q.quantized_moe(x, rw, rb, TOPK, 8.0, w13, w2, 4.0, 25.0, None, approx).float().view(tokens * TOPK, hid))
    exact, approx = outs
    rows_differ = float((exact != approx).any(1).float().mean())
    assert 0 < rows_differ < 0.5, rows_differ
    assert float((exact - approx).norm() / exact.norm()) < 2e-2, float((exact - approx).norm() / exact.norm())
