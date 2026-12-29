"""Inkling 2 Mini's short conv + residual fused with the AttnRes mix that reads it
(``csrc/conv_mix.cu``): one kernel per sublayer boundary instead of ``conv_residual`` then
``attn_res`` (``kernels/inkling_triton.py``), with their numerics. One CTA holds a token's
whole stack (8 channels per thread), so the stack is read once; the Triton kernels stay at
2-4x the traffic floor (registers hold the queries and mixes, few programs per SM), this one
at about 2x (B200, 8192 tokens). ``conv_residual`` runs the same kernel's conv alone, for an
MoE output whose conv no AttnRes reads in the same kernel (B200, 8192 tokens: 81 us against 220
for Triton's top-k gather conv; outputs bit for bit those of the fused boundaries' conv).

Built on first use by FlashInfer's JIT (nvcc from ``CUDA_HOME``) for sm_90 / sm_100, without
fast math. ``SIMPLELOOP_CONV_MIX=0`` keeps the two Triton kernels."""

from __future__ import annotations

import functools
import math
import os

import torch

from simpleloop.kernels.inkling_triton import _num_sms
from simpleloop.utils.device import cuda_major

_SOURCE = os.path.join(os.path.dirname(__file__), "csrc", "conv_mix.cu")
MAX_ROWS = 8  # stack rows (blocks + the conv output) of the compiled kernels
MAX_TOKENS_PER_CTA = 64  # BT_MAX of the kernel: a CTA stages its tokens' indices in shared memory
QUERIES = (1, 3)
# tokens per CTA: by default one wave of CTAs (SMs x resident CTAs per SM), ceil(T / slots)
# consecutive tokens each, so no tail wave, and the conv window slides across a request's
# consecutive tokens (one input row per token instead of KW). First version of the kernel, B200,
# 8192 tokens, us per call, one wave against 4 / 8 tokens per CTA: after the MoE 178 vs. 209 /
# 227 (1 query), 313 vs. 346 / 369 (3 queries). An int fixes it (tests, benchmarks).
TOKENS_PER_CTA: int | None = None

# the register budget, CTAs per SM by query count: 3 (72 registers) with one query, 2 (96) with
# three. A spill costs more than the occupancy gains: at 4 CTAs per SM (56 registers) one query
# spills 32-160 bytes per thread. First version, H200, 8192 tokens, us per call at 2 / 3 / 4
# CTAs: one query 220 / 220 / 245, three 399-404 / 452-482 / 500-589
MIN_BLOCKS = {1: 3, 3: 2}
EXPERIMENT: dict[str, int] = {}  # measurement builds: kernel macros (CM_*) by name
# prefetch distance: while a CTA computes token i, the rows of token i + d are prefetched into L2
# (the first d tokens' while it copies its tables), so a token's loads wait for L2 rather than
# HBM. B200, us per call without / with (d = 1), 8192 tokens (19-28 per CTA): after attention
# 108.6 / 93.3, after the MoE 139.1 / 120.7 (1 query), 202.1 / 193.7 (3); two tokens ahead is
# slower than one at every size. With 2 tokens per CTA it loses: B200 prefill 1 x 512, conv +
# AttnRes 1.72 / 1.74 ms; from 3 it gains, 1 x 1024 3.06 / 3.02 ms, 8 x 1024 16.9 / 15.6 ms
# (engine profiles; the micro-benchmark cannot judge small sizes, its inputs stay in L2 across
# graph replays). H200 gains after attention (8192 tokens: 126.7 / 116.7, messages 130.2 / 125.6)
# but loses after the MoE, whose 8 dense expert rows per token double the prefetches (1 query
# 174.8 / 183.2, messages 275.5 / 284.5, one mix for three streams 224.4 / 262.3; at 2048 tokens
# all four after-MoE cases), so sm_90 prefetches plain inputs only. An int fixes it.
PREFETCH: int | None = None
PREFETCH_MIN_TOKENS_PER_CTA = 3


@functools.cache
def _module(major: int):
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    b1, b3 = MIN_BLOCKS[1], MIN_BLOCKS[3]
    exp = "".join(f"_{k[3:].lower()}{v}" for k, v in sorted(EXPERIMENT.items()))
    spec = gen_jit_spec(
        f"simpleloop_conv_mix4_sm{major}0_b{b1}{b3}{exp}", [_SOURCE],
        extra_cuda_cflags=["-O3", f"-DCM_MIN_BLOCKS1={b1}", f"-DCM_MIN_BLOCKS3={b3}"]
        + [f"-D{k}={v}" for k, v in sorted(EXPERIMENT.items())]
        + current_compilation_context.get_nvcc_flags_list(supported_major_versions=[major]),
        use_fast_math=False,
    )
    return spec.build_and_load()


@functools.cache
def _ctas_per_sm(major: int, nbe: int, nq: int) -> int:
    return max(1, int(list(_module(major).conv_mix_attrs(nbe, nq))[2]))


@functools.cache
def available(device_index: int = 0) -> bool:
    if os.environ.get("SIMPLELOOP_CONV_MIX", "1") == "0" or not torch.cuda.is_available():
        return False
    major = torch.cuda.get_device_capability(device_index)[0]
    if major not in (9, 10):
        return False
    try:
        _module(major)
    except Exception as e:  # noqa: BLE001 - no nvcc / FlashInfer JIT: the Triton kernels run
        import logging

        logging.getLogger(__name__).warning("fused conv + AttnRes unavailable (%s); using the Triton kernels", e)
        return False
    return True


# where the fused kernel beats conv_residual + attn_res (Inkling shapes; see
# docs/design/inkling_kernels.md): from 512 tokens on B200 and H200 alike, at every sublayer
# boundary. Decode-size batches stay on the Triton kernels: one token per CTA is latency-bound
# there (B200 decode at batch 128: 16-20 us per fused call with 3 queries against about 10 for
# the pair, 0.2 ms per step slower)
FUSED_MIN_TOKENS = 512
# programmatic dependent launch (the prologue overlapping the previous kernel's tail): off. The
# CTAs, launched early, wait holding the SM's registers, which the previous kernel's later CTAs
# then lack: B200, 8 x 1024 prefill, critical path 123.6 ms with it against 122.4 without
PDL = os.environ.get("SIMPLELOOP_CONV_MIX_PDL", "0") == "1"


def wins(t: int, nq: int, msg: bool, topk: int, dense: bool = False) -> bool:
    """Whether the fused kernel runs a boundary of ``t`` tokens: ``nq`` queries, ``msg`` the
    message path's fp32 + norm outputs (else the weighted norm), ``topk`` expert rows summed in
    the conv (0: plain input), ``dense`` their layout ([T, topk, C] rather than rows in the
    MoE's sorted order). One rule today: the kernel issues every row load of a token at once, so
    the layouts cost the same, and it is ahead of the pair for both output kinds."""
    return os.environ.get("SIMPLELOOP_CONV_MIX", "1") != "0" and t >= FUSED_MIN_TOKENS


def prefetch_distance(bt: int, topk: int = 0, major: int = 10) -> int:
    """The prefetch distance for ``bt`` tokens per CTA (see PREFETCH)."""
    if bt < PREFETCH_MIN_TOKENS_PER_CTA or (major == 9 and topk):
        return 0
    return 1


def _aligned(*ts: torch.Tensor | None) -> bool:
    return all(t is None or (t.data_ptr() % 16 == 0 and t.stride(-1) == 1
                             and all(s % 8 == 0 for s in t.stride()[:-1])) for t in ts)


def supported(x: torch.Tensor, blocks: torch.Tensor, nq: int, out_dtype, residual=None, outs=(), weights=()) -> bool:
    """Whether ``conv_mix`` runs these tensors (else the caller keeps the two kernels).
    ``weights``: the taps and norm weights it would be given (bf16 tables, or None)."""
    c = x.shape[-1]
    return (x.is_cuda and available(x.device.index or 0) and x.dtype == torch.bfloat16
            and blocks.dtype == torch.bfloat16 and blocks.shape[1] + 1 <= MAX_ROWS and nq in QUERIES
            and c % 8 == 0 and c // 8 <= 288 and out_dtype in (torch.float32, torch.bfloat16)
            and (residual is None or residual.dtype in (torch.float32, torch.bfloat16))
            and _aligned(x, blocks, residual, *outs)
            and all(w is None or _table(w) for w in weights))


def supported_conv(x: torch.Tensor, out_dtype, residual=None, taps=None) -> bool:
    """Whether ``conv_residual`` (the conv alone) runs these tensors."""
    c = x.shape[-1]
    return (x.is_cuda and available(x.device.index or 0) and x.dtype == torch.bfloat16 and c % 8 == 0
            and c // 8 <= 288 and out_dtype in (torch.float32, torch.bfloat16)
            and (residual is None or residual.dtype in (torch.float32, torch.bfloat16))
            and _aligned(x, residual) and taps is not None and _table(taps))


def _table(w: torch.Tensor) -> bool:
    return w.dtype == torch.bfloat16 and w.is_contiguous() and w.data_ptr() % 16 == 0


def conv_mix(
    x: torch.Tensor,
    taps: torch.Tensor,
    fb,
    slot: int,
    residual: torch.Tensor | None,
    out_dtype,
    blocks: torch.Tensor,
    queries: torch.Tensor,
    *,
    eps: float,
    topk: int = 0,
    x_rows: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    out32: torch.Tensor | None = None,
    out_norm: torch.Tensor | None = None,
    out_weighted: torch.Tensor | None = None,
    tokens_per_cta: int | None = None,
    norm_copies: int = 1,
) -> torch.Tensor:
    """``conv_residual(x, ...)`` followed by ``attn_res(blocks, <its output>, queries, ...)``
    in one kernel. ``taps`` [C, KW] and ``norm_weight`` [NQ, C] bf16 (the kernel keeps them in
    shared memory; the checkpoint stores both in bf16), ``queries`` [NQ, C] fp32, all contiguous; ``blocks``
    [T, NB, C] bf16. Returns the conv + residual output [T, C] in ``out_dtype`` and writes the
    requested AttnRes outputs. ``norm_copies``: with one query, the number of streams its
    ``out_norm`` is written to (``out_norm`` [copies, T, C]); ``out32`` is written once."""
    assert queries.dtype == torch.float32 and queries.is_contiguous()
    assert norm_weight is None or _table(norm_weight)
    assert out32 is not None or out_norm is not None or out_weighted is not None
    assert norm_copies == 1 or (queries.shape[0] == 1 and out_norm is not None)
    return _run(x, taps, fb, slot, residual, out_dtype, blocks, queries, eps, topk, x_rows, norm_weight, norm_eps,
                out32, out_norm, out_weighted, tokens_per_cta, norm_copies)


def conv_residual(
    x: torch.Tensor,
    taps: torch.Tensor,
    fb,
    slot: int,
    residual: torch.Tensor | None,
    out_dtype,
    *,
    topk: int = 0,
    x_rows: torch.Tensor | None = None,
    tokens_per_cta: int | None = None,
) -> torch.Tensor:
    """``inkling_triton.conv_residual`` on this kernel's conv, without an AttnRes: an MoE output
    the fused path deferred (``PendingConv``) where no AttnRes reads it in the same kernel. The
    outputs equal ``conv_mix``'s conv output bit for bit; ``taps`` [C, KW] bf16."""
    return _run(x, taps, fb, slot, residual, out_dtype, None, None, 0.0, topk, x_rows, None, 0.0, None, None, None,
                tokens_per_cta, 1)


def _run(x, taps, fb, slot, residual, out_dtype, blocks, queries, eps, topk, x_rows, norm_weight, norm_eps, out32,
         out_norm, out_weighted, tokens_per_cta, norm_copies) -> torch.Tensor:
    state = fb.kv_pool.state_buffers[slot]
    t = fb.num_tokens if x_rows is not None else x.shape[0]
    c = state.shape[1]
    kw = taps.shape[1]
    assert kw == 4 and state.dtype == torch.bfloat16 and _table(taps)
    slots, _ = fb.token_window(kw, fb.state_family(slot))
    loc = fb.loc_of_state(slot)
    pos, ext = fb.positions, fb.extend_offsets()
    out = torch.empty(t, c, dtype=out_dtype, device=x.device)
    nq = 0 if queries is None else queries.shape[0]
    nbe = 1 if blocks is None else blocks.shape[1] + 1

    def ptr(z):
        return 0 if z is None else z.data_ptr()

    def st(z):
        return (0, 0) if z is None else (z.stride(0), z.stride(1))

    if topk and x_rows is None:  # [T, topk, C]
        xs_t, xs_k = x.stride(0), x.stride(1)
    else:
        xs_t, xs_k = x.stride(0), 0
    if x_rows is not None:
        assert x_rows.dtype == torch.int32 and x.is_contiguous()
    major = cuda_major(x.device)
    bt = tokens_per_cta or TOKENS_PER_CTA
    if not bt:
        resident = _num_sms(x.device.index or 0) * _ctas_per_sm(major, nbe, nq)
        bt = max(1, -(-t // resident))
    bt = min(bt, MAX_TOKENS_PER_CTA)
    pf = PREFETCH if PREFETCH is not None else prefetch_distance(bt, topk, major)
    _module(major).conv_mix(
        x.data_ptr(), ptr(x_rows), xs_t, xs_k, topk, state.data_ptr(),
        slots.data_ptr(), pos.data_ptr(), ext.data_ptr(), loc.data_ptr(), taps.data_ptr(), math.sqrt(kw + 1),
        ptr(residual), 0 if residual is None else residual.stride(0), residual is not None and residual.dtype == torch.bfloat16,
        out.data_ptr(), out.stride(0), out_dtype == torch.bfloat16,
        ptr(blocks), *st(blocks), nbe,
        ptr(queries), nq, ptr(norm_weight),
        ptr(out32), *st(out32), ptr(out_norm), *st(out_norm), norm_copies, ptr(out_weighted), *st(out_weighted),
        c**-0.5, eps, norm_eps, t, c, bt, pf, torch.cuda.current_stream(x.device).cuda_stream,
        PDL and major >= 9,
    )
    return out
