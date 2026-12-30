"""Triton kernels: paged-KV index tables, the nGPT (Dory) elementwise ops and the
sandwich norm (Ouro).

The nGPT ops reproduce the PyTorch reference in ``models/dory.py`` step by step,
including its intermediate roundings to the activation dtype, so the fused and the
reference path differ only by float reassociation inside the row reductions. The
sandwich norm does the same for the two FlashInfer norm kernels it replaces.
"""

from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait


# ``triton.cdiv`` and ``triton.next_power_of_2`` are constexpr functions (Triton 3.9): called from host code, each call
# goes through ``ConstexprFunction.__call__``, which unwraps its arguments into a new list and dict first (about 3 us a
# call; the launches of an Inkling layer visit made 28 of them, B200 profile of an eager prefill). The same functions,
# called directly, for host code (a kernel body keeps ``triton.cdiv`` / ``tl.cdiv``):
cdiv = getattr(triton.cdiv, "fn", triton.cdiv)
next_power_of_2 = getattr(triton.next_power_of_2, "fn", triton.next_power_of_2)


def _warps(block: int) -> int:
    return max(1, min(16, block // 512))


@functools.cache
def _pdl_ok(index: int) -> bool:
    return torch.cuda.get_device_capability(index)[0] >= 9


def pdl(x: torch.Tensor) -> dict:
    """Launch options for programmatic dependent launch (sm90+): the kernel may start
    while the previous one drains; it waits (``_pdl_wait``) before reading its inputs."""
    on = x.is_cuda and _pdl_ok(x.device.index or 0)
    return {"USE_PDL": on, "launch_pdl": on}


@triton.jit
def _round_to(x, DT: tl.constexpr):
    """Round fp32 ``x`` to ``DT``'s precision and keep it in fp32: an intermediate rounding
    of the reference. ``x.to(DT).to(tl.float32)`` does not survive compilation (measured:
    ~21% of bf16 values differ from PyTorch's step-by-step rounding), so bf16 rounds
    with integer round-to-nearest-even on the fp32 bits."""
    if DT == tl.bfloat16:
        b = x.to(tl.uint32, bitcast=True)
        b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
        r = b.to(tl.float32, bitcast=True)
    elif DT == tl.float16:
        r = x.to(tl.float16).to(tl.float32)
    else:
        r = x
    return r


# Decode-size kernels load what no kernel of the step writes (weights, queries, taps) before their PDL wait: the
# early-launched program fetches them while its predecessor runs. The predecessor's output (in L2) is read after the wait
# only, also behind a launch without PDL (else stale: docs/design/inkling_kernels.md). Every kernel on sm_100: there every
# variant compiles to the bits of the load-after-wait kernel (tests/test_inkling_decode_kernels.py
# pins it). On sm_90 only the kernels of ``PRELOAD_SM90``, whose variants give the load-after-wait
# kernels' bits there too (tests/test_dense_decode_kernels.py, tests/test_inkling_decode_kernels.py); for
# the rest of Inkling's, moving the loads changes which products are contracted into fma (the message
# gates' up GEMV and the single-load AttnRes kernel), so Hopper keeps their load-after-wait kernels. SIMPLELOOP_PDL_PRELOAD=0 selects the
# load-after-wait kernels on every GPU.
PDL_PRELOAD = os.environ.get("SIMPLELOOP_PDL_PRELOAD", "1") == "1"
# kernels kept on the load-after-wait variant (diagnostics, A/B: see ``preload``; SIMPLELOOP_PRELOAD_OFF=name,name)
PRELOAD_OFF: set = set(filter(None, os.environ.get("SIMPLELOOP_PRELOAD_OFF", "").split(",")))
PRELOAD_ARCHS = (10,)  # compute capability majors every variant is validated on
# the variants validated on compute capability 9 (H200) as well: the dense models' rope + K/V store tables, Dory's
# nGPT scales / rows, and Inkling's router GEMV, conv (taps, slots, state rows), attention prologue, gate combine and
# message down GEMV (the same statements; bit for bit against the load-after-wait kernels on H200; round 16: an Inkling
# 2 Mini decode step 5.11 -> 4.67 ms at batch 1 with the unrolled down GEMV and the attention's K / V prefetch). Not
# ``conv_res``: on H200 the convs' residual row loaded before the wait made the tiny checkpoint's mixed graphs drift
# from separate steps (tests/test_inkling.py::test_mixed_graph_matches_separate_steps[checkpoint-64]: 0.124)
PRELOAD_SM90 = frozenset(("rope", "ngpt", "router", "conv", "prologue", "gate", "msg_down"))


@functools.cache
def _preload_arch() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] in PRELOAD_ARCHS


@functools.cache
def _sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] == 9


def preload(name: str) -> bool:
    """Whether kernel ``name`` (router, attn_res, gate, msg_down, msg_up, conv, prologue, route_row,
    swiglu; attn_res_stack: AttnRes's finished blocks; conv_res: the conv's residual row; split3: the
    decode router GEMM's weight prefetch; rope: the dense models' rope + KV store tables; ngpt: Dory's nGPT kernels'
    scales, and the residual / gate rows their callers vouch for: ``slerp_alpha``) loads its static inputs before the
    PDL wait."""
    return PDL_PRELOAD and name not in PRELOAD_OFF and (_preload_arch() or (name in PRELOAD_SM90 and _sm90()))


@triton.jit
def _prefetch_l2(ptrs, mask):
    """Pull the 128-byte lines at ``ptrs`` (one pointer per line) into L2 where ``mask``: for
    weights too large to hold in registers across the PDL wait (the instruction form of
    vLLM's Inkling kernels, Apache-2.0)."""
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.b32 p, $2, 0; @p prefetch.global.L2 [$1]; mov.b32 $0, 0; }",
        "=r,l,r", [ptrs, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _pdl_wait(USE_PDL: tl.constexpr):
    if USE_PDL:
        gdc_wait()  # previous grid finished and its writes are visible
        gdc_launch_dependents()  # let the next kernel start its prologue


@triton.jit
def release_dependents(NT: tl.constexpr):
    """Let the next kernel start, for a kernel (of NT threads a program) whose stores so far that kernel loads before its
    own wait: the trigger alone does not order them (the next kernel read what was there before, beside a second stream that
    loads the memory). "A release fence preceding a griddepcontrol.launch_dependents in program-order synchronizes with the
    start of a dependent grid" (PTX ISA, griddepcontrol; gpu scope, one memory synchronization domain)."""
    tl.debug_barrier()  # every thread's stores before any thread's fence and trigger
    tl.inline_asm_elementwise("fence.release.gpu; mov.b32 $0, $1;", "=r,r", [tl.arange(0, NT)], dtype=tl.int32,
                              is_pure=False, pack=1)
    gdc_launch_dependents()


# --------------------------------------------------------------------------- KV indices
@triton.jit
def _kv_indices_kernel(
    req_to_token, req_pool_idx, kv_start, kv_len, kv_indptr, out, offsets, stride_row, BLOCK: tl.constexpr,
    HAS_OFF: tl.constexpr = False,
):
    """Program (i, c) copies blocks c, c + C, c + 2C, ... of request i's entries (C: the grid's second size),
    plus ``offsets[i]`` with HAS_OFF."""
    pid = tl.program_id(0)
    row = tl.load(req_pool_idx + pid).to(tl.int64)
    start = tl.load(kv_start + pid).to(tl.int64)
    n = tl.load(kv_len + pid)
    dst = tl.load(kv_indptr + pid).to(tl.int64)
    src = req_to_token + row * stride_row + start
    add = 0
    if HAS_OFF:
        add = tl.load(offsets + pid).to(tl.int64)
    for off in range(tl.program_id(1) * BLOCK, n, tl.num_programs(1) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < n
        v = tl.load(src + idx, mask=m)
        if HAS_OFF:
            v = v + add
        tl.store(out + dst + idx, v.to(tl.int32), mask=m)


# A request's table is copied by one program up to KV_INDICES_SPLIT_FROM entries, past that by a program per
# KV_INDICES_BLOCKS_PER_PROGRAM blocks of 512 (at most KV_INDICES_PROGRAMS_PER_SM per SM). One program per request
# took a 1M-token table in 2048 dependent loop steps: B200, 1 request, per launch, 1M entries 367.8 -> 15.5 us, 256k
# 93.9 -> 15.5, 128k 48.2 -> 15.4, once per decode step of Inkling 2 Mini at 1M tokens. In the engine the request
# table is cold in L2 at every step (the step reads gigabytes between two fills), and each loop step of one program
# waits for DRAM: B200, cold L2, per launch, 1 or 8 requests of 32k entries 38.9 -> 8.2 us (CUDA events, ~8 us floor),
# 8k 14.3 -> 8.2, 64 requests of 20k 28.7 -> 10.2; up to 2048 entries a request keeps one program.
KV_INDICES_SPLIT_FROM = 2048
KV_INDICES_BLOCKS_PER_PROGRAM = 2
KV_INDICES_PROGRAMS_PER_SM = 8


@functools.cache
def _sm_count(index: int) -> int:
    return torch.cuda.get_device_properties(index).multi_processor_count


def cooperative_fits(programs: int, device: torch.device, compiled) -> bool:
    """Whether a cooperative launch of ``programs`` programs fits the SMs it runs on: those of the current scratch lane
    (``kernels.scratch_lane``: a green context's), else every SM of the device. Its programs wait for one another, so
    all of them must be resident at once: one program per SM always is; past that, the compiled kernel's occupancy
    decides (``compiled()``: the kernel the launch runs, compiled and not launched). A graph captured with a launch that
    does not fit hangs at its first replay; eagerly the driver refuses it ("too many blocks in cooperative launch")."""
    from simpleloop.kernels import lane_sms

    sms = lane_sms() or _sm_count(device.index or 0)
    return programs <= sms or programs <= _blocks_per_sm(compiled()) * sms


_BLOCKS_PER_SM: dict[int, int] = {}


def _blocks_per_sm(kernel) -> int:
    """The most blocks of a compiled Triton kernel resident on one SM (the driver's occupancy: registers, shared
    memory, threads)."""
    kernel._init_handles()
    n = _BLOCKS_PER_SM.get(kernel.function)
    if n is None:
        import ctypes

        from torch.cuda._utils import _get_cuda_library

        out = ctypes.c_int()
        err = _get_cuda_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(out), ctypes.c_void_p(kernel.function), ctypes.c_int(kernel.metadata.num_warps * 32),
            ctypes.c_size_t(kernel.metadata.shared))
        if err:
            raise RuntimeError(f"cuOccupancyMaxActiveBlocksPerMultiprocessor failed ({err}) for {kernel.name}")
        n = _BLOCKS_PER_SM[kernel.function] = out.value
    return n


def kv_indices_split(bs: int, max_len: int | None, device: torch.device) -> int:
    """Programs per request of ``fill_kv_indices`` for ``bs`` requests of at most ``max_len`` entries: one up to
    ``KV_INDICES_SPLIT_FROM``, else enough for ``KV_INDICES_BLOCKS_PER_PROGRAM`` blocks each, at most
    ``KV_INDICES_PROGRAMS_PER_SM`` programs per SM in all."""
    span = KV_INDICES_BLOCKS_PER_PROGRAM * 512
    if not max_len or max_len <= KV_INDICES_SPLIT_FROM or device.type != "cuda" or bs <= 0:
        return 1
    sms = _sm_count(device.index if device.index is not None else torch.cuda.current_device())
    return max(1, min(cdiv(max_len, span), KV_INDICES_PROGRAMS_PER_SM * sms // bs))


def fill_kv_indices(
    req_to_token: torch.Tensor,
    req_pool_idx: torch.Tensor,
    kv_start: torch.Tensor,
    kv_len: torch.Tensor,
    kv_indptr: torch.Tensor,
    out: torch.Tensor,
    max_len: int | None = None,
    offsets: torch.Tensor | None = None,
) -> None:
    """out[indptr[i] : indptr[i] + len[i]] = req_to_token[req[i], start[i] : start[i] + len[i]] (+ ``offsets[i]``:
    a mixed-stage forward's pass rows, ``ForwardBatch.pass_offsets``).
    ``max_len``: a bound on every ``len[i]`` (a CUDA graph's: on those of all its replays, since the launch is
    recorded with the graph); long tables are copied by several programs per request (``kv_indices_split``)."""
    bs = req_pool_idx.numel()
    if bs:
        _kv_indices_kernel[(bs, kv_indices_split(bs, max_len, out.device))](
            req_to_token, req_pool_idx, kv_start, kv_len, kv_indptr, out,
            offsets if offsets is not None else kv_start, req_to_token.stride(0), BLOCK=512,
            HAS_OFF=offsets is not None,
        )


# (the batch's size, the window and the block's offsets are the same for every replay of a graph: not specialized, so
# one variant per kind serves every graph size)
@triton.jit(do_not_specialize=["bs", "row0", "width", "window", "pass_rows"])
def _decode_index_tables_kernel(
    req_to_token, rows, pos, passes, staged, out, bs, row0, width, window, pass_rows, stride_row,
    BLOCK_B: tl.constexpr, BLOCK: tl.constexpr, WINDOWED: tl.constexpr, HAS_PASS: tl.constexpr,
):
    """Program (i, c) of ``decode_index_tables``: the staged entries of row i (c == 0; the last row writes the
    indptrs' last entries and the zeros up to ``width`` too), and blocks c, c + C, ... of its KV indices."""
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK_B)
    pj = tl.load(pos + j, mask=j < bs, other=0).to(tl.int64)
    p = tl.load(pos + i).to(tl.int64)
    if WINDOWED:
        sj = tl.maximum(pj - window + 1, 0)
        start = tl.maximum(p - window + 1, 0)
    else:
        sj = pj * 0
        start = p * 0
    n = p + 1 - start
    dst = tl.sum(tl.where(j < i, pj + 1 - sj, 0))  # (the rows before i: what they take of the table)
    row = tl.load(rows + i).to(tl.int64)
    add = p * 0
    if HAS_PASS:
        add = tl.load(passes + i).to(tl.int64) * pass_rows
    if tl.program_id(1) == 0:
        s = staged + row0.to(tl.int64) * width
        tl.store(s + i, row.to(tl.int32))
        tl.store(s + width + i, start.to(tl.int32))
        tl.store(s + 2 * width + i, n.to(tl.int32))
        tl.store(s + 3 * width + i, dst.to(tl.int32))
        tl.store(s + 4 * width + i, p.to(tl.int32))
        tl.store(s + 5 * width + i, dst.to(tl.int32))
        tl.store(s + 6 * width + i, i)
        if HAS_PASS:
            tl.store(s + 7 * width + i, add.to(tl.int32))
        if i == bs - 1:  # (the indptrs' last entries; zeros up to ``width``, as the host build's padding)
            tl.store(s + 5 * width + bs, (dst + n).to(tl.int32))
            tl.store(s + 6 * width + bs, bs.to(tl.int32))
            k = tl.arange(0, 4)
            zero = tl.zeros([4], dtype=tl.int32)
            for r in tl.static_range(0, 5):
                tl.store(s + r * width + bs + k, zero, mask=bs + k < width)
            if HAS_PASS:
                tl.store(s + 7 * width + bs + k, zero, mask=bs + k < width)
            for r in tl.static_range(5, 7):
                tl.store(s + r * width + bs + 1 + k, zero, mask=bs + 1 + k < width)
    src = req_to_token + row * stride_row + start
    n32 = n.to(tl.int32)
    for off in range(tl.program_id(1) * BLOCK, n32, tl.num_programs(1) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < n32
        v = tl.load(src + idx, mask=m)
        if HAS_PASS:
            v = v + add
        tl.store(out + dst + idx, v.to(tl.int32), mask=m)


def decode_index_tables(
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    pos: torch.Tensor,
    passes: torch.Tensor | None,
    staged: torch.Tensor,
    out: torch.Tensor,
    row0: int,
    window: int | None,
    pass_rows: int,
    max_len: int,
    block_b: int,
) -> None:
    """The index tables of ``rows.numel()`` one-token rows (request rows ``rows``, positions ``pos``; ``passes``: each
    row's loop pass, its keys ``passes * pass_rows`` rows on in the stacked slots), all on the device: the staged rows
    of ``RelBiasAttnBackend._build`` (``staged``, rows ``row0`` on of the 2-D block: request rows, key starts, key
    counts, index offsets, query positions, key and query offsets, the pass offsets), and their KV indices into ``out``
    (``fill_kv_indices``), the same values the host build gives a decode batch. With no host value in its arguments
    but the batch's size, it is a kernel a CUDA graph records and replays with the graph's inputs. ``max_len``: a
    bound on every row's key count (the grid: ``kv_indices_split``); ``block_b``: a power of 2 of at least the rows."""
    bs = rows.numel()
    assert bs <= block_b and staged.dim() == 2 and staged.shape[1] >= bs + 1
    _decode_index_tables_kernel[(bs, kv_indices_split(bs, max_len, out.device))](
        req_to_token, rows, pos, passes if passes is not None else pos, staged, out, bs, row0, staged.shape[1],
        window or 0, pass_rows, req_to_token.stride(0), BLOCK_B=block_b, BLOCK=512, WINDOWED=window is not None,
        HAS_PASS=passes is not None,
    )


# --------------------------------------------------------------------------- embedding rows
@triton.jit
def _embed_rows_kernel(IDS, W, O, H, stride_w, stride_o, BLOCK: tl.constexpr):
    """Program (t, b) copies columns [b * BLOCK, (b + 1) * BLOCK) of row IDS[t] of W into row t of O."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < H
    row = tl.load(IDS + t).to(tl.int64)
    tl.store(O + t * stride_o + offs, tl.load(W + row * stride_w + offs, mask=m), mask=m)


# Token counts up to this take ``embed_rows`` (F.embedding runs PyTorch's indexSelectSmallIndex kernel for up to 16
# indices: B200, 16 x 3072 bf16 rows, 12-17 us in a decode graph against about 2 us for this copy).
EMBED_ROWS_MAX = int(os.environ.get("SIMPLELOOP_EMBED_ROWS", "64"))


def embed_rows(ids: torch.Tensor, w: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """``F.embedding(ids, w)`` for 1-D ids (a copy of rows: the same values)."""
    t, h = ids.shape[0], w.shape[1]
    out = torch.empty((t, h), dtype=w.dtype, device=w.device)
    if t:
        assert w.stride(1) == 1
        _embed_rows_kernel[(t, cdiv(h, block))](ids, w, out, h, w.stride(0), out.stride(0), BLOCK=block,
                                                         num_warps=4)
    return out


@triton.jit
def _scatter_rows_kernel(IDX, S, D, H, stride_s, stride_d, BLOCK: tl.constexpr):
    """Program (t, b) copies columns [b * BLOCK, (b + 1) * BLOCK) of row t of S into row IDX[t] of D."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < H
    row = tl.load(IDX + t).to(tl.int64)
    tl.store(D + row * stride_d + offs, tl.load(S + t * stride_s + offs, mask=m), mask=m)


def gather_rows(src: torch.Tensor, rows: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """``src.index_select(0, rows)`` for a contiguous ``src`` of any row shape (a copy: the same values). PyTorch's
    small-index kernel runs one block per few rows: B200, 16 rows of 3 x 2304 bf16 in a graph, 10 us against ~2."""
    return embed_rows(rows, src.view(src.shape[0], -1), block).view(rows.shape[0], *src.shape[1:])


def scatter_rows(dst: torch.Tensor, rows: torch.Tensor, src: torch.Tensor, block: int = 1024) -> None:
    """``dst.index_copy_(0, rows, src)`` for contiguous ``dst`` and ``src`` of the same row shape (a copy). Where
    ``rows`` repeats a row, one of its sources lands there (as with ``index_copy_``)."""
    d, s = dst.view(dst.shape[0], -1), src.reshape(src.shape[0], -1)
    if s.shape[0]:
        assert d.shape[1] == s.shape[1] and s.stride(1) == 1
        _scatter_rows_kernel[(s.shape[0], cdiv(d.shape[1], block))](rows, s, d, d.shape[1], s.stride(0),
                                                                           d.stride(0), BLOCK=block, num_warps=4)


@triton.jit
def _row_slots_kernel(Table, Rows, Pos, Off, Out, Valid, T, stride_t, K: tl.constexpr, KP: tl.constexpr,
                      HAS_OFF: tl.constexpr, BLOCK: tl.constexpr):
    """Out[t, j] = Table[Rows[t], max(Pos[t] - j, 0)] (+ Off[t]) and Valid[t, j] = Pos[t] - j >= 0, for j < K."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < T
    row = tl.load(Rows + offs, mask=m, other=0).to(tl.int64)
    pos = tl.load(Pos + offs, mask=m, other=0).to(tl.int64)
    j = tl.arange(0, KP)
    p = pos[:, None] - j[None, :]
    mk = m[:, None] & (j[None, :] < K)
    slot = tl.load(Table + row[:, None] * stride_t + tl.maximum(p, 0), mask=mk, other=0)
    if HAS_OFF:
        slot += tl.load(Off + offs, mask=m, other=0).to(tl.int64)[:, None]
    out = offs.to(tl.int64)[:, None] * K + j[None, :]
    tl.store(Out + out, slot, mask=mk)
    tl.store(Valid + out, p >= 0, mask=mk)


def row_slots(table: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor, k: int,
              offsets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """(slots [T, k] of ``table``'s dtype, valid [T, k] bool): ``table[rows, (positions - j).clamp(min=0)]`` (+
    ``offsets``) and ``positions - j >= 0`` for lags j < k, in one launch (the token windows and KV rows of a decode
    batch: six small PyTorch kernels each otherwise)."""
    t = rows.shape[0]
    slots = torch.empty(t, k, dtype=table.dtype, device=table.device)
    valid = torch.empty(t, k, dtype=torch.bool, device=table.device)
    if t:
        assert table.stride(1) == 1
        block = 128
        _row_slots_kernel[(cdiv(t, block),)](
            table, rows, positions, offsets if offsets is not None else rows, slots, valid, t, table.stride(0), K=k,
            KP=max(2, next_power_of_2(k)), HAS_OFF=offsets is not None, BLOCK=block, num_warps=4)
    return slots, valid


# --------------------------------------------------------------------------- KV store
@triton.jit
def _store_kv_kernel(
    K, V, KB, VB, LOC, stride_k, stride_v, stride_kb, stride_vb, DK, DV, BLOCK: tl.constexpr, USE_PDL: tl.constexpr
):
    """Program (t, 0) writes token t's K row, (t, 1) its V row, into the slot buffers."""
    _pdl_wait(USE_PDL)
    t = tl.program_id(0).to(tl.int64)
    loc = tl.load(LOC + t).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    if tl.program_id(1) == 0:
        m = offs < DK
        tl.store(KB + loc * stride_kb + offs, tl.load(K + t * stride_k + offs, mask=m), mask=m)
    else:
        m = offs < DV
        tl.store(VB + loc * stride_vb + offs, tl.load(V + t * stride_v + offs, mask=m), mask=m)


def store_kv(k_buf: torch.Tensor, v_buf: torch.Tensor, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    """``k_buf[loc] = k; v_buf[loc] = v`` in one launch (two ``index_put`` kernels otherwise).

    Buffers are token-major ([tokens, ...], rows contiguous); k / v are [T, ...] whose
    per-token rows are contiguous (row-strided views such as qkv splits are fine).
    """
    t = loc.numel()
    if t == 0:
        return
    k2, v2 = k.reshape(t, -1), v.reshape(t, -1)
    dk, dv = k2.shape[1], v2.shape[1]
    assert k2.stride(1) == 1 and v2.stride(1) == 1 and k_buf[0].numel() == dk and v_buf[0].numel() == dv
    block = next_power_of_2(max(dk, dv))
    _store_kv_kernel[(t, 2)](
        k2, v2, k_buf, v_buf, loc, k2.stride(0), v2.stride(0), k_buf.stride(0), v_buf.stride(0), dk, dv,
        BLOCK=block, num_warps=max(1, min(8, block // 256)), **pdl(k2),
    )


# ----------------------------------------------------------- rope + KV store (fused)
@triton.jit
def _rope_qk_store_kernel(
    Q, K, V, QO, KB, VB, LOC, POS, CS, SQ, T,
    stride_q, stride_k, stride_v, stride_qo, stride_kb, stride_vb, stride_cs,
    sq_factor, eps,
    H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, ROT: tl.constexpr,
    NEOX: tl.constexpr, Q_NORM: tl.constexpr, K_NORM: tl.constexpr,
    TB: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr, USE_PDL: tl.constexpr,
    PRE: tl.constexpr = False,
):
    """Program (i, j) handles tokens [i*TB, (i+1)*TB) of head j: j < H rotates q head j (into
    QO: q itself or another tensor; normalised first with Q_NORM); j < H + HKV rotates k head
    j - H and stores it at the tokens' LOC; otherwise it stores v head j - H - HKV. Rotation in fp32 rounded to the
    activation dtype (as FlashInfer's in-place rope), then the optional nGPT L2
    normalisation with the same roundings as ``l2norm``.

    PRE (``preload("rope")``): the step's tables (slots, positions, their cos / sin rows, the q-norm scale) are loaded
    before the PDL wait, the q / k / v rows (the predecessor's output) after it; the same statements otherwise."""
    if not PRE:
        _pdl_wait(USE_PDL)
    rows = tl.program_id(0) * TB + tl.arange(0, TB)
    rmask = rows < T
    r64 = rows.to(tl.int64)
    j = tl.program_id(1)
    loc = tl.load(LOC + r64, mask=rmask, other=0).to(tl.int64)
    half: tl.constexpr = ROT // 2
    if PRE:
        # (the q / k programs' tables, computed as below)
        offs_p = tl.arange(0, BLOCK_D)
        if NEOX:
            fi_p = tl.where(offs_p < half, offs_p, offs_p - half)
        else:
            fi_p = offs_p // 2
        rot2_p = rmask[:, None] & (offs_p < ROT)[None, :]
        pos_p = tl.load(POS + r64, mask=rmask, other=0).to(tl.int64)
        cs_p = CS + pos_p[:, None] * stride_cs
        cos_p = tl.load(cs_p + fi_p[None, :], mask=rot2_p & (j < H + HKV), other=1.0)
        sin_p = tl.load(cs_p + half + fi_p[None, :], mask=rot2_p & (j < H + HKV), other=0.0)
        if Q_NORM:
            sc_p = tl.load(SQ + j * D + offs_p, mask=(offs_p < D) & (j < H), other=0.0).to(tl.float32) * sq_factor
        _pdl_wait(USE_PDL)
    if j >= H + HKV:
        hv = j - H - HKV
        ov = tl.arange(0, BLOCK_DV)
        m2 = rmask[:, None] & (ov < DV)[None, :]
        x = tl.load(V + r64[:, None] * stride_v + hv * DV + ov[None, :], mask=m2)
        tl.store(VB + loc[:, None] * stride_vb + hv * DV + ov[None, :], x, mask=m2)
    else:
        is_q = j < H
        if is_q:
            h = j
            src = Q + r64[:, None] * stride_q + h * D
        else:
            h = j - H
            src = K + r64[:, None] * stride_k + h * D
        offs = tl.arange(0, BLOCK_D)
        cmask = offs < D
        m2 = rmask[:, None] & cmask[None, :]
        x = tl.load(src + offs[None, :], mask=m2, other=0.0)
        dt = x.dtype
        in_rot = offs < ROT
        if NEOX:
            partner = tl.where(offs < half, offs + half, offs - half)
            sign = tl.where(offs < half, -1.0, 1.0)
            fi = tl.where(offs < half, offs, offs - half)
        else:
            partner = offs ^ 1
            sign = tl.where((offs % 2) == 0, -1.0, 1.0)
            fi = offs // 2
        rot2 = rmask[:, None] & in_rot[None, :]
        if PRE:
            cos = cos_p
            sin = sin_p
        else:
            pos = tl.load(POS + r64, mask=rmask, other=0).to(tl.int64)
            cs = CS + pos[:, None] * stride_cs
            cos = tl.load(cs + fi[None, :], mask=rot2, other=1.0)
            sin = tl.load(cs + half + fi[None, :], mask=rot2, other=0.0)
        xp = tl.load(src + partner[None, :], mask=rot2, other=0.0).to(tl.float32)
        xf = x.to(tl.float32)
        # fma(x, cos, (sign * partner) * sin), written out: the instruction this expression compiled to (PTX, sm_90 /
        # sm_100, Triton 3.9), fixed by hand so that a compiler that fuses the other product cannot move these bits
        # away from the wide kernel's (same form there).
        y = _round_to(tl.where(in_rot[None, :], tl.fma(xf, cos, sign[None, :] * xp * sin), xf), dt)
        if is_q:
            if Q_NORM:
                yn = _round_to(y * tl.math.rsqrt(tl.sum(y * y, axis=1) + eps)[:, None], dt)
                if PRE:
                    sc = sc_p
                else:
                    sc = tl.load(SQ + h * D + offs, mask=cmask, other=0.0).to(tl.float32) * sq_factor
                out = sc[None, :] * sc[None, :] * yn
                tl.store(QO + r64[:, None] * stride_qo + h * D + offs[None, :], out.to(dt), mask=m2)
            else:
                tl.store(QO + r64[:, None] * stride_qo + h * D + offs[None, :], y.to(dt), mask=m2)
        else:
            if K_NORM:
                y = y * tl.math.rsqrt(tl.sum(y * y, axis=1) + eps)[:, None]
            tl.store(KB + loc[:, None] * stride_kb + h * D + offs[None, :], y.to(dt), mask=m2)


@triton.jit
def _rope_qk_store_wide_kernel(
    Q, K, V, QO, KB, VB, LOC, POS, CS, T,
    stride_q, stride_k, stride_v, stride_qo, stride_kb, stride_vb, stride_cs,
    H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, HG: tl.constexpr, TB: tl.constexpr, USE_PDL: tl.constexpr,
):
    """``_rope_qk_store_kernel`` for prefill-size forwards, neox rope over whole heads (rotary_dim == head_dim), no
    q / k normalisation: program (i, j) takes tokens [i*TB, (i+1)*TB) of HG heads, j < H / HG a group of q heads,
    then the groups of k heads, then those of v heads. Each half of a head row is one load (the per-head kernel
    loads a row and its partner, twice the loads), and cos / sin are [TB, HG, D / 2] loads of the tokens' table
    rows, which L1 serves for the HG heads after the first (a [TB, D / 2] tile broadcast over the heads goes through
    shared memory: slower).

    The arithmetic is the per-head kernel's: ``fma(x, cos, (sign * partner) * sin)``, an explicit ``tl.fma`` in both
    kernels (the instruction the per-head kernel's expression compiled to, PTX sm_90 / sm_100, Triton 3.9). Left to
    contraction, the same expression in this kernel's tiles fused the other product in some layouts (16 values a
    thread): 26 of 3.1M q values of a 512-token Nanbeige forward differed by an ulp."""
    _pdl_wait(USE_PDL)
    HALF: tl.constexpr = D // 2
    NQ: tl.constexpr = H // HG
    NK: tl.constexpr = HKV // HG
    rows = tl.program_id(0) * TB + tl.arange(0, TB)
    rmask = rows < T
    r64 = rows.to(tl.int64)
    j = tl.program_id(1)
    hh = tl.arange(0, HG)
    m3 = rmask[:, None, None]
    if j >= NQ + NK:
        loc = tl.load(LOC + r64, mask=rmask, other=0).to(tl.int64)
        od = tl.arange(0, D)
        vcols = ((j - NQ - NK) * HG + hh)[None, :, None] * D + od[None, None, :]
        x = tl.load(V + r64[:, None, None] * stride_v + vcols, mask=m3)
        tl.store(VB + loc[:, None, None] * stride_vb + vcols, x, mask=m3)
    else:
        oh = tl.arange(0, HALF)
        pos = tl.load(POS + r64, mask=rmask, other=0).to(tl.int64)
        cs = CS + pos[:, None, None] * stride_cs + (hh * 0)[None, :, None] + oh[None, None, :]
        cos = tl.load(cs, mask=m3, other=1.0)
        sin = tl.load(cs + HALF, mask=m3, other=0.0)
        is_q = j < NQ
        if is_q:
            cols = (j * HG + hh)[None, :, None] * D + oh[None, None, :]
            src = Q + r64[:, None, None] * stride_q + cols
        else:
            cols = ((j - NQ) * HG + hh)[None, :, None] * D + oh[None, None, :]
            src = K + r64[:, None, None] * stride_k + cols
        x1 = tl.load(src, mask=m3, other=0.0)
        x2 = tl.load(src + HALF, mask=m3, other=0.0)
        dt = x1.dtype
        f1 = x1.to(tl.float32)
        f2 = x2.to(tl.float32)
        y1 = _round_to(tl.fma(f1, cos, (-f2) * sin), dt)  # (sign -1: an exact negation, as -1.0 * x)
        y2 = _round_to(tl.fma(f2, cos, f1 * sin), dt)
        if is_q:
            dst = QO + r64[:, None, None] * stride_qo + cols
        else:
            loc = tl.load(LOC + r64, mask=rmask, other=0).to(tl.int64)
            dst = KB + loc[:, None, None] * stride_kb + cols
        tl.store(dst, y1.to(dt), mask=m3)
        tl.store(dst + HALF, y2.to(dt), mask=m3)


# Forwards of at least this many tokens take the wide rope kernel where it applies (neox, whole heads, no q / k
# normalisation); smaller ones (decode steps and their graphs) keep the per-head kernel. SIMPLELOOP_ROPE_WIDE_FROM=0
# turns the wide kernel off.
ROPE_WIDE_FROM = int(os.environ.get("SIMPLELOOP_ROPE_WIDE_FROM", "512"))


@triton.jit(do_not_specialize=["T"])
def _rope_qk_store_heads_kernel(
    Q, K, V, QO, KB, VB, LOC, POS, CS, SQ, T,
    stride_q, stride_k, stride_v, stride_qo, stride_kb, stride_vb, stride_cs,
    sq_factor, eps,
    H: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, DV: tl.constexpr, ROT: tl.constexpr,
    NEOX: tl.constexpr, Q_NORM: tl.constexpr, K_NORM: tl.constexpr,
    TB: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_DV: tl.constexpr, USE_PDL: tl.constexpr,
):
    """``_rope_qk_store_kernel``'s per-head statements for every head of a token tile in one program (prefill sizes,
    ``ROPE_HEADS_FROM``): the tile's slots, positions and cos / sin rows are loaded once, before the PDL wait, instead
    of once per q / k head; head j + 1's rows are loaded before head j is reduced. Each head's [TB, BLOCK_D] tile has
    the per-head kernel's layout (a warp per row), so the same per-row reduction tree and bits."""
    rows = tl.program_id(0) * TB + tl.arange(0, TB)
    rmask = rows < T
    r64 = rows.to(tl.int64)
    half: tl.constexpr = ROT // 2
    offs = tl.arange(0, BLOCK_D)
    cmask = offs < D
    m2 = rmask[:, None] & cmask[None, :]
    in_rot = offs < ROT
    if NEOX:
        partner = tl.where(offs < half, offs + half, offs - half)
        sign = tl.where(offs < half, -1.0, 1.0)
        fi = tl.where(offs < half, offs, offs - half)
    else:
        partner = offs ^ 1
        sign = tl.where((offs % 2) == 0, -1.0, 1.0)
        fi = offs // 2
    rot2 = rmask[:, None] & in_rot[None, :]
    loc = tl.load(LOC + r64, mask=rmask, other=0).to(tl.int64)
    pos = tl.load(POS + r64, mask=rmask, other=0).to(tl.int64)
    cs = CS + pos[:, None] * stride_cs
    cos = tl.load(cs + fi[None, :], mask=rot2, other=1.0)
    sin = tl.load(cs + half + fi[None, :], mask=rot2, other=0.0)
    _pdl_wait(USE_PDL)
    xn = tl.load(Q + r64[:, None] * stride_q + offs[None, :], mask=m2, other=0.0)
    for j in range(0, H + HKV):
        is_q = j < H
        if is_q:
            src = Q + r64[:, None] * stride_q + j * D
        else:
            src = K + r64[:, None] * stride_k + (j - H) * D
        x = xn
        jn = j + 1
        if jn < H:
            xn = tl.load(Q + r64[:, None] * stride_q + jn * D + offs[None, :], mask=m2, other=0.0)
        else:
            xn = tl.load(K + r64[:, None] * stride_k + (jn - H) * D + offs[None, :], mask=m2 & (jn < H + HKV), other=0.0)
        dt = x.dtype
        xp = tl.load(src + partner[None, :], mask=rot2, other=0.0).to(tl.float32)
        xf = x.to(tl.float32)
        y = _round_to(tl.where(in_rot[None, :], tl.fma(xf, cos, sign[None, :] * xp * sin), xf), dt)
        if is_q:
            if Q_NORM:
                yn = _round_to(y * tl.math.rsqrt(tl.sum(y * y, axis=1) + eps)[:, None], dt)
                sc = tl.load(SQ + j * D + offs, mask=cmask, other=0.0).to(tl.float32) * sq_factor
                out = sc[None, :] * sc[None, :] * yn
                tl.store(QO + r64[:, None] * stride_qo + j * D + offs[None, :], out.to(dt), mask=m2)
            else:
                tl.store(QO + r64[:, None] * stride_qo + j * D + offs[None, :], y.to(dt), mask=m2)
        else:
            if K_NORM:
                y = y * tl.math.rsqrt(tl.sum(y * y, axis=1) + eps)[:, None]
            tl.store(KB + loc[:, None] * stride_kb + (j - H) * D + offs[None, :], y.to(dt), mask=m2)
    ov = tl.arange(0, BLOCK_DV)
    mv = rmask[:, None] & (ov < DV)[None, :]
    for hv in range(0, HKV):
        xv = tl.load(V + r64[:, None] * stride_v + hv * DV + ov[None, :], mask=mv)
        tl.store(VB + loc[:, None] * stride_vb + hv * DV + ov[None, :], xv, mask=mv)


# Forwards of at least this many tokens whose rope the wide kernel does not take (Dory's q / k norms) run every head
# of a token tile in one program (``_rope_qk_store_heads_kernel``, sm_100), with the bits of the per-head kernel. B200,
# Dory's 16 + 4 heads of 256 at 2 tokens and 2 warps a program: L2 flushed, 8192 / 16384 tokens 69.6 -> 64.0 / 130.6 ->
# 113.4 us (internal benchmark); in the engine's forward of 8192 tokens 76.4 ->
# 69.6 us (nsys). SIMPLELOOP_ROPE_HEADS_FROM=0 turns it off.
ROPE_HEADS_FROM = int(os.environ.get("SIMPLELOOP_ROPE_HEADS_FROM", "2048"))


def _wide_tile(num_heads: int, num_kv_heads: int, head_dim: int) -> tuple[int, int]:
    """(heads, tokens) per program of the wide rope kernel: up to 4 heads (a power of two dividing both head counts),
    and tokens for 1024 values of a half row per program, 8 a thread at 4 warps (B200, Nanbeige at 16384 tokens:
    4 heads x 4 tokens 93 us, 4 x 8 or 8 x 4 at 8 warps 95-96 us, the per-head kernel 125 us)."""
    g = 4
    while g > 1 and (num_heads % g or num_kv_heads % g):
        g //= 2
    return g, max(1, min(16, 2048 // (g * head_dim)))


def rope_qk_store(
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos_sin: torch.Tensor,
    rotary_dim: int,
    is_neox: bool,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    loc: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    q_norm_scale: torch.Tensor | None = None,
    q_norm_factor: float = 1.0,
    k_norm: bool = False,
    eps: float = 1e-6,
    contiguous_q: bool = False,
    wide_from: int | None = None,
) -> torch.Tensor:
    """Rope on q / k plus the K/V cache write of one attention visit, in one launch
    (replaces rope + K/V store, and for nGPT models also the two q/k L2 normalisations).

    q: [T, H*D], k: [T, Hkv*D], v: [T, Hkv*Dv] (row-strided views are fine); ``cos_sin``
    is the [positions, rotary_dim] cos|sin table. Returns q, rotated in place, or the
    normalised q (new tensor) when ``q_norm_scale`` is given (Dory's scaled justnorm).
    ``contiguous_q``: a q whose rows are strided (the slice of a qkv projection) is rotated
    into a new contiguous tensor instead, for a backend whose kernels would copy it
    otherwise (a copy kernel per attention visit; one row is contiguous as it is).
    ``wide_from``: the token count from which a neox rope over whole heads takes the wide kernel (the same bits;
    None: ``ROPE_WIDE_FROM``, 0: never)."""
    t = q.shape[0]
    d = q.shape[1] // num_heads
    dv = v.shape[1] // num_kv_heads
    assert q.stride(1) == 1 and k.stride(1) == 1 and v.stride(1) == 1 and cos_sin.stride(1) == 1
    assert k_buf[0].numel() == num_kv_heads * d and v_buf[0].numel() == num_kv_heads * dv
    fresh = q_norm_scale is not None or (contiguous_q and not q.is_contiguous())
    q_out = torch.empty((t, num_heads * d), dtype=q.dtype, device=q.device) if fresh else q
    limit = ROPE_WIDE_FROM if wide_from is None else wide_from
    if 0 < limit <= t:
        if (is_neox and rotary_dim == d and dv == d and d >= 32 and d & (d - 1) == 0 and q_norm_scale is None
                and not k_norm):
            hg, tb = _wide_tile(num_heads, num_kv_heads, d)
            _rope_qk_store_wide_kernel[(cdiv(t, tb), (num_heads + 2 * num_kv_heads) // hg)](
                q, k, v, q_out, k_buf, v_buf, loc, positions, cos_sin, t,
                q.stride(0), k.stride(0), v.stride(0), q_out.stride(0), k_buf.stride(0), v_buf.stride(0),
                cos_sin.stride(0), H=num_heads, HKV=num_kv_heads, D=d, HG=hg, TB=tb, num_warps=4, **pdl(q),
            )
            return q_out
    # (the measured configuration: Dory's normed heads of 256, whose per-head tiles at 2 tokens keep the per-head
    # kernel's layout, a warp of 8-element threads per row; it loads the tables before the PDL wait, so only where the
    # per-head kernel does: ``preload("rope")``; on compute capability 10 only, where its bits are checked against the
    # per-head kernel's: tests/test_dense_prefill_kernels.py)
    if (0 < ROPE_HEADS_FROM <= t and q_norm_scale is not None and k_norm and d == dv == 256 and q.dtype == torch.bfloat16
            and q.is_cuda and preload("rope") and _preload_arch()):
        _rope_qk_store_heads_kernel[(cdiv(t, 2),)](
            q, k, v, q_out, k_buf, v_buf, loc, positions, cos_sin, q_norm_scale, t,
            q.stride(0), k.stride(0), v.stride(0), q_out.stride(0), k_buf.stride(0), v_buf.stride(0), cos_sin.stride(0),
            float(q_norm_factor), eps,
            H=num_heads, HKV=num_kv_heads, D=d, DV=dv, ROT=rotary_dim, NEOX=is_neox,
            Q_NORM=q_norm_scale is not None, K_NORM=k_norm,
            TB=2, BLOCK_D=next_power_of_2(d), BLOCK_DV=next_power_of_2(dv),
            num_warps=2, **pdl(q),
        )
        return q_out
    if t:
        tb = min(16, next_power_of_2(t))  # token tile: one program per (tile, head)
        block = next_power_of_2(max(d, dv))
        opts = pdl(q)
        # positions, tables and q-norm scale before the PDL wait (sm_100 and sm_90: the same bits,
        # tests/test_dense_decode_kernels.py), at any token count (one binary per configuration, as before)
        pre = opts["USE_PDL"] and preload("rope")
        _rope_qk_store_kernel[(cdiv(t, tb), num_heads + 2 * num_kv_heads)](
            q, k, v, q_out, k_buf, v_buf, loc, positions, cos_sin, q_norm_scale if q_norm_scale is not None else q, t,
            q.stride(0), k.stride(0), v.stride(0), q_out.stride(0), k_buf.stride(0), v_buf.stride(0), cos_sin.stride(0),
            float(q_norm_factor), eps,
            H=num_heads, HKV=num_kv_heads, D=d, DV=dv, ROT=rotary_dim, NEOX=is_neox,
            Q_NORM=q_norm_scale is not None, K_NORM=k_norm,
            TB=tb, BLOCK_D=next_power_of_2(d), BLOCK_DV=next_power_of_2(dv),
            num_warps=max(1, min(8, tb * block // 512)), PRE=pre, **opts,
        )
    return q_out


# --------------------------------------------------------------------- IQuest gate mix
@triton.jit
def _gate_mix_kernel(Q, W, B, G, L, O, T, stride_q, stride_g, stride_l, H: tl.constexpr, D: tl.constexpr,
                     BLOCK_D: tl.constexpr, TB: tl.constexpr, USE_PDL: tl.constexpr):
    """out[t, h] = global[t, h] * g + local[t, h] * (1 - g), g = sigmoid(q[t, h] . w[h] + b[h]),
    with the reference's roundings (g and every product / sum rounded to the dtype).

    Program (i, h) takes tokens [i * TB, (i + 1) * TB) of head h one after the other: each
    token's gate is the same one-row reduction whatever TB is (TB = 1 is one program per token
    and head), so the bits do not depend on the tiling. A prefill launches T x H / TB programs
    instead of T x H: with a program per token and head the launch was bound by starting
    programs (8192 tokens x 40 heads: 338 us on B200 for 336 MB of traffic, 99 us at TB = 4)."""
    _pdl_wait(USE_PDL)
    h = tl.program_id(1)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    w = tl.load(W + h * D + offs, mask=m, other=0.0).to(tl.float32)
    bias = tl.load(B + h).to(tl.float32)
    t0 = tl.program_id(0).to(tl.int64) * TB
    for i in range(TB):
        t = t0 + i
        mt = m & (t < T)
        q = tl.load(Q + t * stride_q + h * D + offs, mask=mt, other=0.0)
        dt = q.dtype
        g = _round_to(tl.sigmoid(tl.sum(q.to(tl.float32) * w, axis=0) + bias), dt)
        go = tl.load(G + t * stride_g + h * D + offs, mask=mt, other=0.0).to(tl.float32)
        lo = tl.load(L + t * stride_l + h * D + offs, mask=mt, other=0.0).to(tl.float32)
        a = _round_to(go * g, dt)
        omg = _round_to(1.0 - g, dt)
        b = _round_to(lo * omg, dt)
        tl.store(O + t * (H * D) + h * D + offs, (a + b).to(dt), mask=mt)


# tokens per program of the gate mix: one below GATE_MIX_TILE_FROM tokens (decode batches:
# the launch is what a few thousand programs cost), GATE_MIX_TILE from it on. B200, 40 heads
# x 128, us per launch in a graph by tile 1 / 4 / 16 / 64: 16 tokens 1.6 / 2.9 / 8.7 / 21;
# 256 tokens 11.3 / 5.4 / 9.3 / 32; 8192 tokens 338 / 99 / 106 / 156 (a program's tokens go one
# after the other, so a long tile is a long chain; four is where starting programs stops
# being the cost).
GATE_MIX_TILE = 4
GATE_MIX_TILE_FROM = 128


def gate_mix(q: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, global_out: torch.Tensor, local_out: torch.Tensor,
             tile: int | None = None):
    """IQuest's per-head gated mix of global and local attention in one launch. ``tile``:
    tokens per program (default: by token count; the result does not depend on it)."""
    t = q.shape[0]
    h, d = weight.shape
    assert q.stride(1) == 1 and global_out.stride(1) == 1 and local_out.stride(1) == 1
    out = torch.empty((t, h * d), dtype=q.dtype, device=q.device)
    if t:
        tb = tile or (GATE_MIX_TILE if t >= GATE_MIX_TILE_FROM else 1)
        _gate_mix_kernel[(cdiv(t, tb), h)](
            q, weight, bias, global_out, local_out, out, t, q.stride(0), global_out.stride(0), local_out.stride(0),
            H=h, D=d, BLOCK_D=next_power_of_2(d), TB=tb, num_warps=max(1, min(4, d // 64)), **pdl(q),
        )
    return out


# ------------------------------------------------------------------- SiLU x mul (decode)
@triton.jit
def _silu_mul_fast_math(x, y):
    """``silu(x) * y`` with FlashInfer's instructions: its ``val / (1.0f + __expf(-val))``
    compiled with ``-use_fast_math`` (nvcc 13, sm_100a) is exactly this PTX, so the products
    are bit-identical, denormal inputs flushed the same way."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .f32 t, e, d, s;
        mul.ftz.f32 t, $1, 0fBFB8AA3B;
        ex2.approx.ftz.f32 e, t;
        add.ftz.f32 d, e, 0f3F800000;
        div.approx.ftz.f32 s, $1, d;
        mul.ftz.f32 $0, $2, s;
        }""",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _silu_and_mul_kernel(X, O, D, stride_x, stride_o, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < D
    x = tl.load(X + row * stride_x + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.load(X + row * stride_x + D + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(O + row * stride_o + offs, _silu_mul_fast_math(x, y).to(O.dtype.element_ty), mask=m)


def silu_and_mul(x: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """``silu(x[:, :d]) * x[:, d:]`` for bf16 rows, bit-identical to FlashInfer's
    ``silu_and_mul``: one program per (row, ``block`` outputs), launched with PDL. At decode
    sizes FlashInfer runs a row-split kernel that takes longer (B200, 64 x 10752 outputs: 2.7 us
    in the decode graph against 1.8 us for SGLang's kernel)."""
    t, d2 = x.shape
    d = d2 // 2
    assert x.stride(1) == 1 and x.dtype == torch.bfloat16
    out = torch.empty((t, d), dtype=x.dtype, device=x.device)
    if t:
        _silu_and_mul_kernel[(t, cdiv(d, block))](
            x, out, d, x.stride(0), out.stride(0), BLOCK=block, num_warps=4, **pdl(x),
        )
    return out


# --------------------------------------------------------------------------- nGPT ops
# Prefill-sized forwards (from NGPT_PREFILL_ROWS rows, sm_100, where these launches were measured): Dory's nGPT row
# kernels load everything after the PDL wait (the gated norm: all but its scale) and run under a register cap, which
# fits more CTAs per SM. The statements, BLOCK and warps are the decode steps' ones, so are the reduction trees and the
# bits (tests/test_dense_prefill_kernels.py). With thousands of rows per launch, loading the first wave's rows before
# the wait saves little and the registers it holds cost CTAs per SM. B200, Dory's forward of 8192 rows, per call in the
# engine (nsys): slerp 66.1 -> 58.2 us, MLP activation 124.6 -> 104.9 us, gated
# norm 41.2 -> 40.2 us. Persistent row loops that load row i + 1 before reducing row i were faster alone (L2 flushed)
# but slower in the engine (61.2 / 119.2 us). SIMPLELOOP_NGPT_PREFILL_ROWS=0: the decode steps' launches everywhere.
NGPT_PREFILL_ROWS = int(os.environ.get("SIMPLELOOP_NGPT_PREFILL_ROWS", "2048"))


def _prefill_rows(t: int, x: torch.Tensor) -> bool:
    return 0 < NGPT_PREFILL_ROWS <= t and x.is_cuda and x.dtype == torch.bfloat16 and _preload_arch()


@triton.jit
def _l2norm_kernel(
    x, y, scale, stride_xm, H, D, scale_factor, eps, HAS_SCALE: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    pid = tl.program_id(0).to(tl.int64)
    m = pid // H
    h = pid % H
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    xv = tl.load(x + m * stride_xm + h * D + offs, mask=mask, other=0.0).to(tl.float32)
    out = _round_to(xv * tl.math.rsqrt(tl.sum(xv * xv, axis=0) + eps), y.dtype.element_ty)
    if HAS_SCALE:
        s = tl.load(scale + h * D + offs, mask=mask, other=0.0).to(tl.float32) * scale_factor
        out = s * s * out
    tl.store(y + pid * D + offs, out.to(y.dtype.element_ty), mask=mask)


def l2norm(
    x: torch.Tensor,
    eps: float,
    num_heads: int = 1,
    sq_scale: torch.Tensor | None = None,
    scale_factor: float = 1.0,
) -> torch.Tensor:
    """Row-wise (or per-head) L2 normalisation of a [M, H*D] tensor (rows may be strided).

    With ``sq_scale``: ``((sq_scale * scale_factor) ** 2 * norm(x)).to(dtype)``, the
    Dory query scaling, where ``norm(x)`` is rounded to the dtype first as in the reference.
    """
    assert x.dim() == 2 and x.stride(-1) == 1
    m, hd = x.shape
    d = hd // num_heads
    y = torch.empty((m, hd), dtype=x.dtype, device=x.device)
    block = next_power_of_2(d)
    _l2norm_kernel[(m * num_heads,)](
        x, y, sq_scale if sq_scale is not None else x, x.stride(0), num_heads, d, float(scale_factor), eps,
        HAS_SCALE=sq_scale is not None, BLOCK=block, num_warps=_warps(block), **pdl(y),
    )
    return y


@triton.jit
def _gated_l2norm_kernel(o, g, s, y, stride_o, stride_g, N, s_factor, eps, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
                         PRE: tl.constexpr = 0):
    """PRE (``preload("ngpt")``): 1 loads the scale before the PDL wait, 2 the gate row as well (the caller vouches
    for it: ``gated_l2norm``); the same statements otherwise."""
    if PRE == 0:
        _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if PRE == 2:
        gv = tl.load(g + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    sv = tl.load(s + offs, mask=mask, other=0.0).to(tl.float32) * s_factor
    if PRE != 0:
        _pdl_wait(USE_PDL)
    ov = tl.load(o + row * stride_o + offs, mask=mask, other=0.0).to(tl.float32)
    if PRE != 2:
        gv = tl.load(g + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    t = _round_to(ov * tl.sigmoid(gv * (sv * sv)), y.dtype.element_ty)
    out = t * tl.math.rsqrt(tl.sum(t * t, axis=0) + eps)
    tl.store(y + row * N + offs, out.to(y.dtype.element_ty), mask=mask)


def gated_l2norm(o: torch.Tensor, gate: torch.Tensor, s_gate: torch.Tensor, s_factor: float, eps: float,
                 gate_ready: bool = False) -> torch.Tensor:
    """justnorm((o * sigmoid(gate * (s_gate * s_factor) ** 2)).to(dtype)), row-wise. ``gate_ready``: the caller vouches
    that a kernel which waits for its predecessor before it lets its dependent launch (``_pdl_wait``) runs between
    ``gate``'s writer and this call, so the gate rows may be loaded before the PDL wait (``slerp_alpha``)."""
    assert o.stride(-1) == 1 and gate.stride(-1) == 1
    t, n = o.shape
    y = torch.empty((t, n), dtype=o.dtype, device=o.device)
    block = next_power_of_2(n)
    opts = pdl(y)
    pre = (2 if gate_ready else 1) if opts["USE_PDL"] and preload("ngpt") else 0
    kw = {}
    if block == 4096 and opts["USE_PDL"] and _prefill_rows(t, o):  # (NGPT_PREFILL_ROWS: only the scale before the wait)
        pre, kw = min(pre, 1), {"maxnreg": 48}
    _gated_l2norm_kernel[(t,)](
        o, gate, s_gate, y, o.stride(0), gate.stride(0), n, float(s_factor), eps, BLOCK=block, num_warps=_warps(block),
        PRE=pre, **opts, **kw
    )
    return y


@triton.jit
def _ngpt_mlp_act_kernel(gu, sg, su, y, stride_gu, N, factor, eps, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
                         PRE: tl.constexpr = False):
    """PRE (``preload("ngpt")``): the two scales loaded before the PDL wait; the same statements otherwise."""
    if not PRE:
        _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if PRE:
        fg = tl.load(sg + offs, mask=mask, other=0.0).to(tl.float32) * factor
        fu = tl.load(su + offs, mask=mask, other=0.0).to(tl.float32) * factor
        _pdl_wait(USE_PDL)
    gv = tl.load(gu + row * stride_gu + offs, mask=mask, other=0.0).to(tl.float32)
    uv = tl.load(gu + row * stride_gu + N + offs, mask=mask, other=0.0).to(tl.float32)
    if not PRE:
        fg = tl.load(sg + offs, mask=mask, other=0.0).to(tl.float32) * factor
        fu = tl.load(su + offs, mask=mask, other=0.0).to(tl.float32) * factor
    gv = gv * fg
    uv = uv * fu
    t = _round_to(gv * tl.sigmoid(gv) * uv, y.dtype.element_ty)
    out = t * tl.math.rsqrt(tl.sum(t * t, axis=0) + eps)
    tl.store(y + row * N + offs, out.to(y.dtype.element_ty), mask=mask)


def ngpt_mlp_act(gate_up: torch.Tensor, suv_gate: torch.Tensor, suv_up: torch.Tensor, factor: float, eps: float):
    """justnorm((silu(g * suv_gate * f) * (u * suv_up * f)).to(dtype)) for [T, 2I] gate_up."""
    assert gate_up.stride(-1) == 1
    t, n2 = gate_up.shape
    n = n2 // 2
    y = torch.empty((t, n), dtype=gate_up.dtype, device=gate_up.device)
    block = next_power_of_2(n)
    opts = pdl(y)
    if block == 8192 and opts["USE_PDL"] and _prefill_rows(t, gate_up):  # (NGPT_PREFILL_ROWS)
        _ngpt_mlp_act_kernel[(t,)](
            gate_up, suv_gate, suv_up, y, gate_up.stride(0), n, float(factor), eps, BLOCK=block,
            num_warps=_warps(block), PRE=False, maxnreg=32, **opts)
        return y
    _ngpt_mlp_act_kernel[(t,)](
        gate_up, suv_gate, suv_up, y, gate_up.stride(0), n, float(factor), eps, BLOCK=block, num_warps=_warps(block),
        PRE=opts["USE_PDL"] and preload("ngpt"), **opts
    )
    return y


@triton.jit
def _slerp_kernel(a, b, alpha, y, stride_a, stride_b, N, alpha_scale, eps, BLOCK: tl.constexpr, USE_PDL: tl.constexpr,
                  RENORM: tl.constexpr = False, PRE: tl.constexpr = 0):
    """PRE (``preload("ngpt")``): 1 loads alpha before the PDL wait, 2 also the residual row ``a`` and its norm (the
    caller vouches for it: ``slerp_alpha``); the same statements otherwise."""
    if PRE == 0:
        _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if PRE == 2:
        av = tl.load(a + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
        ya = _round_to(av * tl.math.rsqrt(tl.sum(av * av, axis=0) + eps), y.dtype.element_ty)
    if PRE != 0:
        rate = tl.abs(tl.load(alpha + offs, mask=mask, other=0.0).to(tl.float32) * alpha_scale)
        _pdl_wait(USE_PDL)
    if PRE != 2:
        av = tl.load(a + row * stride_a + offs, mask=mask, other=0.0).to(tl.float32)
    bv = tl.load(b + row * stride_b + offs, mask=mask, other=0.0).to(tl.float32)
    if PRE != 2:
        ya = _round_to(av * tl.math.rsqrt(tl.sum(av * av, axis=0) + eps), y.dtype.element_ty)
    yb = _round_to(bv * tl.math.rsqrt(tl.sum(bv * bv, axis=0) + eps), y.dtype.element_ty)
    if PRE == 0:
        rate = tl.abs(tl.load(alpha + offs, mask=mask, other=0.0).to(tl.float32) * alpha_scale)
    z = ya + rate * (yb - ya)
    out = z * tl.math.rsqrt(tl.sum(z * z, axis=0) + eps)
    if RENORM:
        # the next layer's input norm on the rounded output, as ``_l2norm_kernel`` computes it
        o = _round_to(out, y.dtype.element_ty)
        out = o * tl.math.rsqrt(tl.sum(o * o, axis=0) + eps)
    tl.store(y + row * N + offs, out.to(y.dtype.element_ty), mask=mask)


def slerp_alpha(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float, eps: float,
                renorm: bool = False, a_ready: bool = False) -> torch.Tensor:
    """nGPT residual: justnorm(na + |alpha * scale| * (nb - na)), na/nb = justnorm(a/b). ``renorm``:
    justnorm of that (rounded to the dtype first), the next layer's input norm in the same kernel
    (``l2norm`` of the result, bit for bit: the same roundings and the same row reduction).

    ``a_ready``: the caller vouches that a kernel which waits for its predecessor before it lets its dependent launch
    (``_pdl_wait``: Dory's MLP activation, the attention's gated norm) runs between ``a``'s writer and this call. A
    kernel launches only once the one before it has triggered, so when this one launches that kernel has passed its
    wait and ``a``'s writer has finished: ``a`` and its norm are loaded before the PDL wait (``preload("ngpt")``)."""
    assert a.stride(-1) == 1 and b.stride(-1) == 1 and a.shape == b.shape
    t, n = a.shape
    y = torch.empty((t, n), dtype=a.dtype, device=a.device)
    block = next_power_of_2(n)
    # (float32: the norm stays a kernel of its own. Fused, some rows of 3000 columns differed from l2norm's in the
    # last bit on B200; bf16 rows matched bit for bit at every width tested, and Dory end to end.)
    fused = renorm and a.dtype != torch.float32
    opts = pdl(y)
    pre = (2 if a_ready else 1) if opts["USE_PDL"] and preload("ngpt") else 0
    if block == 4096 and opts["USE_PDL"] and _prefill_rows(t, a):  # (NGPT_PREFILL_ROWS)
        pre, kw = 0, {"maxnreg": 48}
    else:
        kw = {}
    _slerp_kernel[(t,)](
        a, b, alpha, y, a.stride(0), b.stride(0), n, float(alpha_scale), eps, BLOCK=block, num_warps=_warps(block),
        RENORM=fused, PRE=pre, **opts, **kw
    )
    return l2norm(y, eps) if renorm and not fused else y


@triton.jit
def _scale_columns_kernel(x, s, y, stride_x, N, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    xv = tl.load(x + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    sv = tl.load(s + offs, mask=mask, other=0.0)
    tl.store(y + row * N + offs, xv * sv, mask=mask)


SCALE_COLUMNS_BLOCK = 2048


def scale_columns(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x.float() * scale`` for a [M, N] bf16 / fp16 ``x`` (rows may be strided) and a float32 [N] ``scale``, in one
    pass: Dory's logits (vocabulary-wide scale). PyTorch's broadcast multiply after the conversion runs its
    non-vectorized kernel: B200, 256 x 131072 logits, 27.4 us conversion + 96.4 us multiply against ~35 us here; the
    same product in float32, so the same bits."""
    assert x.dim() == 2 and x.stride(-1) == 1 and scale.dtype == torch.float32 and scale.is_contiguous()
    assert scale.shape == (x.shape[1],) and scale.device == x.device
    m, n = x.shape
    y = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m:
        _scale_columns_kernel[(m, cdiv(n, SCALE_COLUMNS_BLOCK))](
            x, scale, y, x.stride(0), n, BLOCK=SCALE_COLUMNS_BLOCK, num_warps=4, **pdl(y))
    return y


# ------------------------------------------------------------ sandwich norm (Ouro)
@triton.jit
def _rms_add_rms_kernel(X, R, W1, W2, stride_x, stride_r, N, eps1, eps2, BLOCK: tl.constexpr, USE_PDL: tl.constexpr):
    """Row program: y = RMSNorm(x; W1) rounded to the dtype; s = y + r in fp32; R <- s,
    X <- RMSNorm(s; W2). The second norm reads the fp32 sum, not the rounded residual, as
    FlashInfer's fused add + RMSNorm does."""
    _pdl_wait(USE_PDL)
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(W1 + offs, mask=mask, other=0.0).to(tl.float32)
    y = _round_to(x * tl.math.rsqrt(tl.sum(x * x, axis=0) / N + eps1) * w1, X.dtype.element_ty)
    s = y + tl.load(R + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(R + row * stride_r + offs, s.to(R.dtype.element_ty), mask=mask)
    w2 = tl.load(W2 + offs, mask=mask, other=0.0).to(tl.float32)
    h = s * tl.math.rsqrt(tl.sum(s * s, axis=0) / N + eps2) * w2
    tl.store(X + row * stride_x + offs, h.to(X.dtype.element_ty), mask=mask)


def rms_add_rms(x: torch.Tensor, residual: torch.Tensor, w1: torch.Tensor, eps1: float, w2: torch.Tensor,
                eps2: float) -> tuple[torch.Tensor, torch.Tensor]:
    """A sandwich norm's inner RMSNorm, the residual add and the next RMSNorm in one launch,
    in place: ``residual += RMSNorm(x; w1)``, ``x = RMSNorm(residual; w2)``. Returns
    (x, residual).

    The operations and roundings of FlashInfer's ``rmsnorm`` followed by its
    ``fused_add_rmsnorm``: fp32 arithmetic, ``x * rsqrt(mean(x^2) + eps) * w`` rounded once to
    the dtype, the sum kept in fp32 for the second norm. Only the order of the row sums
    differs. x, residual: [T, N] with unit stride along a row (rows may be strided)."""
    assert x.dim() == 2 and x.shape == residual.shape and x.stride(1) == 1 and residual.stride(1) == 1
    t, n = x.shape
    if t:
        block = next_power_of_2(n)
        _rms_add_rms_kernel[(t,)](
            x, residual, w1, w2, x.stride(0), residual.stride(0), float(n), eps1, eps2,
            BLOCK=block, num_warps=_warps(block), **pdl(x),
        )
    return x, residual
