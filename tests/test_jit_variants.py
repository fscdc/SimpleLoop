"""Start-up compilation of Triton kernel variants (kernels/jit_variants.py): the launches noted while the engine starts
are compiled again for the other classes of their batch-dependent integer arguments, so serving does not compile."""

import pytest
import torch

from simpleloop.kernels import jit_variants as JV

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_classes_and_signatures():
    assert [JV._cls(v) for v in (1, 16, 0, 17, 2, 4096, 4097)] == ["1", "d", "d", "n", "n", "d", "n"]
    p = JV._Ptr(torch.bfloat16, 0)
    assert JV._sig(p) == ("ptr", torch.bfloat16, True) and JV._sig(JV._Ptr(torch.bfloat16, 8))[2] is False
    assert JV._sig(True) is True and JV._sig(None) is None and JV._sig(2.5) == "float"
    assert JV._sig(48) == JV._sig(16) != JV._sig(17)


class _FakeFn:
    module = "tests.fake"

    def __init__(self, name, arg_names):
        self.fn = type("F", (), {"__qualname__": name})
        self.arg_names = arg_names


def test_configurations_are_told_apart_by_the_other_arguments(monkeypatch):
    rec = JV._Recorder()
    k, other = _FakeFn("_k", ["X", "T", "S", "BLOCK"]), _FakeFn("_other", ["X", "T"])
    k.constexprs, other.constexprs = [3], []
    monkeypatch.setitem(JV.VARYING, "tests.fake:_k", {"T": "dn"})
    x = torch.zeros(4)
    for t, s, block, warps in ((32, 16, 64, 4), (33, 32, 64, 4), (32, 17, 64, 4), (32, 16, 128, 4), (32, 16, 64, 8)):
        rec.note(k, (x, t, s), {"BLOCK": block, "num_warps": warps})
    rec.note(other, (x, 32), {})
    # the listed T does not count, S by its class, BLOCK and num_warps by value (64 / 128 both divisible by 16)
    assert len(rec.launches[k]) == 4
    assert other not in rec.launches  # kernels not listed are not noted


def test_variants_are_the_classes_of_the_listed_arguments(monkeypatch):
    rec = JV._Recorder()
    a = _FakeFn("_a", ["X", "T", "M", "s"])
    p = JV._Ptr(torch.float32, 0)
    rec.launches = {a: {"c1": (0, {"X": p, "T": 32, "M": 2, "s": 64}, {"BLOCK": 64}),
                        "c2": (0, {"X": p, "T": 33, "M": 1, "s": 64}, {"BLOCK": 128})}}
    monkeypatch.setitem(JV.VARYING, "tests.fake:_a", {"T": "dn", "M": "1n"})
    got = sorted((args["T"], args["M"], args["s"], opts["BLOCK"]) for _, _, args, opts in JV._variants(rec))
    # per configuration every combination of the listed classes; s keeps its value
    assert got == sorted((t, m, 64, b) for t in (16, 17) for m in (1, 17) for b in (64, 128))


def test_off_switch(monkeypatch):
    monkeypatch.setenv("SIMPLELOOP_JIT_VARIANTS", "0")
    with JV.recording() as rec:
        assert rec is None
    assert JV.compile_recorded(rec) == (0, 0.0)


def test_overlapping_recordings_restore_triton(monkeypatch):
    """Engines starting in overlapping windows (threads): ``JITFunction.run`` is restored when the last recording
    ends, whichever ends first (the one that ended first used to restore Triton's, the other then reinstalled the
    first one's wrapper for good)."""
    pytest.importorskip("triton")
    from triton.runtime.jit import JITFunction

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    orig = JITFunction.run
    a, b = JV.recording(), JV.recording()
    ra, rb = a.__enter__(), b.__enter__()
    try:
        assert ra is not None and rb is not None and JITFunction.run is not orig
        a.__exit__(None, None, None)
        assert JITFunction.run is not orig  # b still records
    finally:
        b.__exit__(None, None, None)
    assert JITFunction.run is orig and not JV._ACTIVE


def test_listed_arguments_are_integer_parameters_of_the_kernels():
    import importlib

    pytest.importorskip("triton")
    for key, listed in JV.VARYING.items():
        module, name = key.split(":")
        fn = getattr(importlib.import_module(module), name)
        assert JV._key(fn) == key
        for arg in listed:
            assert arg in fn.arg_names and fn.arg_names.index(arg) not in fn.constexprs, (key, arg)
            assert set(listed[arg]) <= set(JV._REPR), (key, arg)


def _toy_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _toy(X, Y, T, N, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < T
        x = tl.load(X + i, mask=m, other=0.0)
        tl.store(Y + i, x * 2.0 + N, mask=m)

    return _toy


def _launch(k, x, t, block=64):
    import triton

    y = torch.zeros_like(x)
    k[(triton.cdiv(t, block),)](x, y, t, 3, BLOCK=block)
    return y


@cuda
def test_recorded_launches_compile_other_classes(monkeypatch):
    k = _toy_kernel()
    key = f"{k.module}:{k.fn.__qualname__}"
    monkeypatch.setitem(JV.VARYING, key, {"T": "1dn"})
    x = torch.randn(256, device="cuda")
    with JV.recording() as rec:
        y = _launch(k, x, 32)  # T divisible by 16 only
    assert torch.equal(y[:32], x[:32] * 2 + 3)
    assert JV._cached(k) == 1
    n, secs = JV.compile_recorded(rec)
    assert n == 2 and JV._cached(k) == 3  # T == 1 and T of neither class, compiled without a launch
    for t in (1, 17, 200):  # served from the compiled variants
        y = _launch(k, x, t)
        assert torch.equal(y[:t], x[:t] * 2 + 3) and torch.equal(y[t:], torch.zeros_like(y[t:]))
    assert JV._cached(k) == 3
    assert JV.compile_recorded(rec)[0] == 0  # nothing left to compile


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_variants_noted_on_two_devices_run_on_both(monkeypatch):
    """Tensor parallelism launches every rank's kernels from one process: a variant noted on two devices is compiled
    for each of them. Triton's AsyncCompileMode shares one compiled kernel between submissions of the same source, and
    its module is loaded on the device that runs it first, so compiled in one mode the second device launched the
    first device's function ("invalid resource handle")."""
    k = _toy_kernel()
    monkeypatch.setitem(JV.VARYING, f"{k.module}:{k.fn.__qualname__}", {"T": "1dn"})
    xs = [torch.randn(256, device=f"cuda:{d}") for d in (0, 1)]
    with JV.recording() as rec:
        for d, x in zip((0, 1), xs):
            with torch.cuda.device(d):
                _launch(k, x, 32)
    assert JV.compile_recorded(rec)[0] == 4  # T == 1 and T of neither class, on each device
    for d, x in zip((1, 0), xs[::-1]):  # (the second device first)
        with torch.cuda.device(d):
            for t in (1, 17):
                y = _launch(k, x, t)
                torch.cuda.synchronize(d)
                assert torch.equal(y[:t], x[:t] * 2 + 3)


@cuda
def test_each_configuration_gets_every_class(monkeypatch):
    k = _toy_kernel()
    monkeypatch.setitem(JV.VARYING, f"{k.module}:{k.fn.__qualname__}", {"T": "dn"})
    x = torch.randn(512, device="cuda")
    with JV.recording() as rec:
        _launch(k, x, 32)
        _launch(k, x, 33)
        _launch(k, x, 64, block=128)  # this configuration saw T % 16 == 0 only
    assert JV._cached(k) == 3
    assert JV.compile_recorded(rec)[0] == 1 and JV._cached(k) == 4
    _launch(k, x, 65, block=128)
    assert JV._cached(k) == 4


@cuda
def test_kernels_not_listed_are_left_alone():
    k = _toy_kernel()
    x = torch.randn(256, device="cuda")
    with JV.recording() as rec:
        _launch(k, x, 32)
    assert not rec.launches and JV.compile_recorded(rec) == (0, 0.0) and JV._cached(k) == 1


def test_align_block_rows_follow_quantized_moe():
    from types import SimpleNamespace as NS

    pytest.importorskip("triton")
    from simpleloop.kernels import block_quant_moe as BQ, hopper_moe as HM

    def w(shape):  # Hopper NVFP4 experts kept as byte codes and as the 4-bit stream
        return NS(shape=shape, expanded=True, kind="nvfp4", data=object(), c8=None, nib4=object())

    w13, w2 = w((128, 1536, 2048)), w((128, 2048, 768))
    assert BQ.align_block_rows(8 * 64, w13, w2) == HM.block_rows(512, 128) == 16
    assert BQ.align_block_rows(8 * 768, w13, w2) == HM.block_rows(6144, 128) == 64  # 4-bit GEMMs: up to 48 per expert
    assert BQ.align_block_rows(8 * 769, w13, w2) == 128  # then the sorted prefill GEMMs
    w13.data = None  # the 4-bit stream only: always the 4-bit GEMMs
    assert BQ.align_block_rows(8 * 8192, w13, w2) == HM.block_rows(65536, 128) == 128


@cuda
def test_align_warm_up_runs_each_path_and_block_size(monkeypatch):
    from simpleloop.kernels import hopper_moe as HM, inkling_triton as K

    calls, orig = [], K.moe_align

    def spy(ids, bm, num_experts):
        calls.append((bm, K.align_path(ids.numel(), ids.shape[0], bm, True)))
        return orig(ids, bm, num_experts)

    monkeypatch.setattr(K, "moe_align", spy)
    dev = torch.device("cuda", torch.cuda.current_device())
    assert K.warm_up_align(dev, 128, 8, 16384, lambda tk: HM.block_rows(tk, 128)) == len(calls) == len(set(calls))
    assert {bm for bm, _ in calls} == {8, 16, 32, 64, 128}
    assert {p for _, p in calls} == {"small", "atomic", "parallel"}
    assert int(K._ALIGN_COUNTERS[(dev, 128)].abs().sum()) == 0  # reset, as after any call


@pytest.mark.parametrize("num_experts,top_k", [(128, 8), (256, 8), (64, 4)])
def test_the_routing_of_few_tokens_is_compiled_for_every_count(num_experts, top_k):
    """``_route_place_kernel`` (up to 64 tokens in one launch): the start-up launches it once per token tile, for one token and for
    several, and the classes of its two counts are compiled from there. (Counts from 17 to 63, a prompt's rest behind a
    prefix-cache hit, were compiled while serving: a step of 4.4 s on B200.)"""
    M = pytest.importorskip("simpleloop.kernels.trtllm_moe")
    listed = JV.VARYING["simpleloop.kernels.trtllm_moe:_route_place_kernel"]
    warm = {t for t in (*M._WARM_FUSED_TOKENS, *M._WARM_TOKENS.values()) if t <= M.FUSED_ROUTE_MAX_TOKENS}
    launched = {(M.token_tile(t * top_k, num_experts), t > 1) for t in warm}
    for t in range(1, M.FUSED_ROUTE_MAX_TOKENS + 1):
        tile = M.token_tile(t * top_k, num_experts)
        assert (tile, t > 1) in launched, t
        assert t in warm or (JV._cls(t) in listed["T"] and JV._cls(M.max_ctas(t * top_k, tile, num_experts)) in listed["ctas"]), t
