"""Triton kernel for relative-bias + sink attention over the paged (page_size 1) KV pool.

One program per (request, query block, head), flash-attention style online softmax:
* the bias table ``tab[t, h, dist] = rel_states[t, h] @ rel_proj[:, dist]`` is one
  GEMM per visit (bf16, as the reference rounds it); the kernel reads it along
  ``dist``, which for a query row is contiguous over the key block
* the sink is the initial running max (value 0, weight exp(sink - m)), so fully
  masked blocks never produce NaN
* keys before ``kv_pos0`` are already trimmed from the index table for windowed
  slots; the window/causal masks are applied per element
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from simpleloop.kernels.triton_ops import _pdl_wait, _prefetch_l2, _round_to, cdiv, next_power_of_2, pdl
from simpleloop.utils.device import cuda_major


@triton.jit
def _rel_attn_fwd(
    Q, K, V, O, Tab, Sinks, Gate, KvIdx, KvIndptr, KvPos0, QIndptr, QPos0,
    stride_qt, stride_qh, stride_kn, stride_kh, stride_vn, stride_vh, stride_ot, stride_oh,
    stride_tt, stride_th, stride_st, stride_gt,
    scale, extent,
    WINDOW: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IEEE: tl.constexpr, HAS_GATE: tl.constexpr, USE_PDL: tl.constexpr,
):
    _pdl_wait(USE_PDL)
    b = tl.program_id(0)
    mb = tl.program_id(1)
    h = tl.program_id(2)
    q0 = tl.load(QIndptr + b)
    q1 = tl.load(QIndptr + b + 1)
    m_start = q0 + mb * BLOCK_M
    if m_start >= q1:
        return
    qpos0 = tl.load(QPos0 + b)
    kv0 = tl.load(KvIndptr + b)
    kv1 = tl.load(KvIndptr + b + 1)
    kpos0 = tl.load(KvPos0 + b)

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < q1
    pos_m = qpos0 + (offs_m - q0)
    offs_d = tl.arange(0, D)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * stride_qt + h * stride_qh + offs_d[None, :],
                mask=mask_m[:, None], other=0.0)
    m_i = tl.load(Sinks + offs_m.to(tl.int64) * stride_st + h, mask=mask_m, other=0.0).to(tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    kvh = h // GROUP

    last_pos = qpos0 + (tl.minimum(m_start + BLOCK_M, q1) - 1 - q0)
    hi = tl.minimum(kv1, kv0 + (last_pos - kpos0) + 1)
    lo = kv0
    if WINDOW > 0:
        first_pos = qpos0 + (m_start - q0)
        lo = tl.maximum(kv0, kv0 + (first_pos - WINDOW + 1 - kpos0))
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hi
        slot = tl.load(KvIdx + offs_n, mask=mask_n, other=0).to(tl.int64)
        k = tl.load(K + slot[:, None] * stride_kn + kvh * stride_kh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        if IEEE:  # fp32 inputs: no tf32 rounding
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        else:
            s = tl.dot(q, tl.trans(k)) * scale
        dist = pos_m[:, None] - (kpos0 + (offs_n - kv0))[None, :]
        valid = (dist >= 0) & mask_n[None, :] & mask_m[:, None]
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        bias = tl.load(Tab + offs_m[:, None].to(tl.int64) * stride_tt + h * stride_th + dist,
                       mask=valid & (dist < extent), other=0.0).to(tl.float32)
        s = tl.where(valid, s + bias, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + slot[:, None] * stride_vn + kvh * stride_vh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    if HAS_GATE:  # sigmoid(gate) * attention, rounded to the dtype in between as the reference
        gate = tl.load(Gate + offs_m[:, None].to(tl.int64) * stride_gt + h * D + offs_d[None, :],
                       mask=mask_m[:, None], other=0.0).to(tl.float32)
        out = _round_to(out, O.dtype.element_ty) * tl.sigmoid(gate)
    tl.store(O + offs_m[:, None].to(tl.int64) * stride_ot + h * stride_oh + offs_d[None, :],
             out.to(O.dtype.element_ty), mask=mask_m[:, None])


def rel_bias_attention_fwd(
    q: torch.Tensor,  # [T, H, D]
    k_buf: torch.Tensor,  # [N, Hkv, D]
    v_buf: torch.Tensor,
    tab: torch.Tensor,  # [T, H, extent]
    sinks: torch.Tensor,  # [T, H]
    kv_indices: torch.Tensor,  # [nnz] int32 token slots
    kv_indptr: torch.Tensor,  # [B + 1] int32
    kv_pos0: torch.Tensor,  # [B] int32 position of each request's first indexed key
    q_indptr: torch.Tensor,  # [B + 1] int32
    q_pos0: torch.Tensor,  # [B] int32 position of each request's first query
    max_q_len: int,
    scale: float,
    window: int | None,
    gate: torch.Tensor | None = None,  # [T, H * D] (row-strided): output = sigmoid(gate) * attention
    **_,
) -> torch.Tensor:
    t, h, d = q.shape
    out = torch.empty_like(q)
    # prefill, 8 x 1024 tokens, window 1024: 64 x 128 tiles / 8 warps / 3 stages on B200
    # (975 -> 466 us per call against 64 x 64 / 4 / 2), 128 x 128 on H200 (1364 -> 664 us)
    if max_q_len <= 16:
        block_m, block_n, warps, stages = 16, 64, 4, 2
    else:
        block_m = 64 if cuda_major(q.device) >= 10 else 128
        block_n, warps, stages = 128, 8, 3
    grid = (kv_pos0.numel(), cdiv(max_q_len, block_m), h)
    _rel_attn_fwd[grid](
        q, k_buf, v_buf, out, tab, sinks, gate if gate is not None else q,
        kv_indices, kv_indptr, kv_pos0, q_indptr, q_pos0,
        q.stride(0), q.stride(1), k_buf.stride(0), k_buf.stride(1), v_buf.stride(0), v_buf.stride(1),
        out.stride(0), out.stride(1), tab.stride(0), tab.stride(1), sinks.stride(0),
        0 if gate is None else gate.stride(0),
        scale, tab.shape[-1],
        WINDOW=window or 0, GROUP=h // k_buf.shape[1], D=d, BLOCK_M=block_m, BLOCK_N=block_n,
        IEEE=q.dtype == torch.float32, HAS_GATE=gate is not None,
        num_warps=warps, num_stages=stages, **pdl(q),
    )
    return out



# ---------------------------------------------------------------- prefill on TMA tiles
@triton.jit
def _rel_bias_tile(Tab, offs_m, pos_m, h, K0, s_tt, s_th, EXT, BN: tl.constexpr, ok):
    """bf16 bias of the keys K0 + [0, BN) for the query rows offs_m (0 outside [0, EXT))."""
    dist = pos_m[:, None] - (K0 + tl.arange(0, BN))[None, :]
    return tl.load(Tab + offs_m[:, None].to(tl.int64) * s_tt + h * s_th + dist,
                   mask=(dist >= 0) & (dist < EXT) & ok, other=0.0)


@triton.jit
def _rel_bias_prefetch(Tab, offs_m, pos_m, h, K0, s_tt, s_th, EXT, ok, NKEYS: tl.constexpr, NL: tl.constexpr,
                       NLP: tl.constexpr):
    """L2 prefetch of the bias of the keys K0 + [0, NKEYS) for the query rows offs_m (where ``ok``):
    of each row's span of distances, one address per 128-byte line (64 elements of 2 bytes) and
    the last one, NL addresses in all."""
    d_hi = tl.minimum(pos_m - K0, EXT - 1)  # the distance of key K0: the row's last address
    d_lo = tl.maximum(pos_m - (K0 + NKEYS - 1), 0)
    ol = tl.arange(0, NLP)
    d = tl.minimum(d_lo[:, None] + ol[None, :] * 64, d_hi[:, None])
    _prefetch_l2(Tab + offs_m[:, None].to(tl.int64) * s_tt + h * s_th + d,
                 (d_lo <= d_hi)[:, None] & ok[:, None] & (ol < NL)[None, :])


@triton.jit
def _rel_attn_tma_kernel(
    Qd, Kd, Vd, Tab, O, Sinks, Gate, QIndptr, KvIndptr, KvPos0, QPos0,
    s_ot, s_tt, s_th, s_st, s_gt, scale, extent,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WINDOW: tl.constexpr,
    USE_PDL: tl.constexpr, PF: tl.constexpr = 0, PFN: tl.constexpr = 1, PFP: tl.constexpr = 1,
    LN: tl.constexpr = 1, LNP: tl.constexpr = 1, BlockMap=None, MBS=1, FLAT: tl.constexpr = False,
):
    """``_rel_attn_fwd`` with Q and the keys' K / V (gathered into contiguous rows) through
    TMA, and the bias of the next key block loaded while the current one is computed (its
    pointer loads cannot use TMA: the bias table runs along decreasing distances). PF > 0:
    the bias rows are prefetched into L2 PF key blocks ahead of those loads
    (``TMA_PREFILL_PREFETCH``); the arithmetic is unchanged. FLAT: grid (heads, blocks), each
    program's (request, query block) from ``BlockMap`` (``block_map``); the programs are the same."""
    _pdl_wait(USE_PDL)
    if FLAT:
        h = tl.program_id(0)
        blk = tl.load(BlockMap + tl.program_id(1))
        if blk < 0:
            return
        b = blk // MBS
        mb = blk % MBS
    else:
        b = tl.program_id(0)
        mb = tl.program_id(1)
        h = tl.program_id(2)
    q0 = tl.load(QIndptr + b)
    q1 = tl.load(QIndptr + b + 1)
    m_start = q0 + mb * BLOCK_M
    if m_start >= q1:
        return
    kv0 = tl.load(KvIndptr + b)
    kv1 = tl.load(KvIndptr + b + 1)
    kpos0 = tl.load(KvPos0 + b)
    qpos0 = tl.load(QPos0 + b)
    kvh = h // GROUP
    offs_m = m_start + tl.arange(0, BLOCK_M)
    mm = offs_m < q1
    first_pos = qpos0 + (m_start - q0)
    pos_m = first_pos + tl.arange(0, BLOCK_M)
    last_pos = qpos0 + (tl.minimum(m_start + BLOCK_M, q1) - 1 - q0)
    q = Qd.load([m_start, h * D])
    m_i = tl.load(Sinks + offs_m.to(tl.int64) * s_st + h, mask=mm, other=0.0).to(tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)  # the sink: a zero-value logit, the initial running max
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    hi = tl.minimum(kv1, kv0 + (last_pos - kpos0) + 1)
    lo = kv0
    if WINDOW > 0:
        lo = tl.maximum(kv0, kv0 + (first_pos - WINDOW + 1 - kpos0))
    if PF > 0:  # the first PF + 1 key blocks
        _rel_bias_prefetch(Tab, offs_m, pos_m, h, kpos0 + (lo - kv0), s_tt, s_th, extent, mm,
                           (PF + 1) * BLOCK_N, PFN, PFP)
    bias_next = _rel_bias_tile(Tab, offs_m, pos_m, h, kpos0 + (lo - kv0), s_tt, s_th, extent, BLOCK_N, mm[:, None])
    for start in range(lo, hi, BLOCK_N):
        k0pos = kpos0 + (start - kv0)
        bias = bias_next
        if PF > 0:  # the block PF after the one loaded below
            _rel_bias_prefetch(Tab, offs_m, pos_m, h, k0pos + (PF + 1) * BLOCK_N, s_tt, s_th, extent,
                               mm & (start + (PF + 1) * BLOCK_N < hi), BLOCK_N, LN, LNP)
        bias_next = _rel_bias_tile(Tab, offs_m, pos_m, h, k0pos + BLOCK_N, s_tt, s_th, extent, BLOCK_N,
                                   mm[:, None] & (start + BLOCK_N < hi))
        k = Kd.load([start, kvh * D])
        s = tl.dot(q, tl.trans(k)) * scale
        dist = pos_m[:, None] - (k0pos + tl.arange(0, BLOCK_N))[None, :]
        valid = dist >= 0
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        s = tl.where(valid, s + bias.to(tl.float32), float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = Vd.load([start, kvh * D])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    od = tl.arange(0, D)
    gate = tl.load(Gate + offs_m[:, None].to(tl.int64) * s_gt + h * D + od[None, :], mask=mm[:, None], other=0.0)
    out = _round_to(out, O.dtype.element_ty) * tl.sigmoid(gate.to(tl.float32))
    tl.store(O + offs_m[:, None].to(tl.int64) * s_ot + h * D + od[None, :], out.to(O.dtype.element_ty), mask=mm[:, None])


@triton.jit
def _gather_rows_kernel(K, V, KC, VC, Idx, Indptr, NB, CAP, s_k, s_v, ROW: tl.constexpr, ROWP: tl.constexpr,
                        BR: tl.constexpr, ZPAD: tl.constexpr):
    """Rows ``Idx[r]`` of K and V into rows r of KC and VC for every r below ``Indptr[NB]`` (the table's last
    offset), zeros into the ZPAD rows after them (a key block of the last request reads up to a block past its
    keys, masked; from a buffer of exactly the batch's rows those are TMA's zero fill, here the copies' rows,
    which must hold no NaN: 0 * NaN in the P V product would be NaN). The grid is static (a CUDA graph's), the
    row count on the device only: the programs stride over the rows in use and leave the rest of KC / VC as it is."""
    total = tl.load(Indptr + NB)
    end = tl.minimum(total + ZPAD, CAP)
    cols = tl.arange(0, ROWP)
    cm = cols < ROW
    for r0 in range(tl.program_id(0) * BR, end, tl.num_programs(0) * BR):
        rows = r0 + tl.arange(0, BR)
        m = rows < total
        slot = tl.load(Idx + rows, mask=m, other=0).to(tl.int64)
        m2 = m[:, None] & cm[None, :]
        w2 = (rows < end)[:, None] & cm[None, :]
        dst = rows.to(tl.int64)[:, None] * ROW + cols[None, :]
        tl.store(KC + dst, tl.load(K + slot[:, None] * s_k + cols[None, :], mask=m2, other=0.0), mask=w2)
        tl.store(VC + dst, tl.load(V + slot[:, None] * s_v + cols[None, :], mask=m2, other=0.0), mask=w2)


GATHER_ROWS = 8  # rows per program and loop step of ``gather_kv_rows`` (8 warps; 16 KB of K and V per step)
GATHER_ZERO_ROWS = 128  # zero rows after the batch's (at least a key block of the prefill kernels)


def gather_kv_rows(k_buf: torch.Tensor, v_buf: torch.Tensor, kv_indices: torch.Tensor, kv_indptr: torch.Tensor):
    """``k_buf.index_select(0, kv_indices)`` and the same of ``v_buf`` for an index table of static size (a chunk
    graph's, ``attention/rel_bias_backend.py``) of which only the first ``kv_indptr[-1]`` entries are the batch's:
    those rows only are copied, then ``GATHER_ZERO_ROWS`` zero rows (what the prefill kernels' TMA loads past a
    buffer of the batch's rows read); the rest of the copies is left unwritten, and no kernel reads it. The same
    values as the two ``index_select`` of those entries."""
    rows, (_, hkv, d) = kv_indices.numel(), k_buf.shape
    kc = torch.empty(rows, hkv, d, dtype=k_buf.dtype, device=k_buf.device)
    vc = torch.empty_like(kc)
    assert k_buf.stride(1) == v_buf.stride(1) == d and k_buf.stride(2) == v_buf.stride(2) == 1
    sms = torch.cuda.get_device_properties(k_buf.device).multi_processor_count
    grid = (max(1, min(cdiv(rows, GATHER_ROWS), 4 * sms)),)
    _gather_rows_kernel[grid](k_buf, v_buf, kc, vc, kv_indices, kv_indptr, kv_indptr.numel() - 1, rows, k_buf.stride(0),
                              v_buf.stride(0), ROW=hkv * d, ROWP=next_power_of_2(hkv * d), BR=GATHER_ROWS,
                              ZPAD=GATHER_ZERO_ROWS, num_warps=8)
    return kc, vc


def _gathered_kv(k_buf, v_buf, kv_indices, kv_indptr, kv_rows):
    """The keys' K / V rows in the batch's order (``kv_rows``: a static table, ``gather_kv_rows``)."""
    if kv_rows is not None:
        return gather_kv_rows(k_buf, v_buf, kv_indices, kv_indptr)
    idx = kv_indices.long()
    return k_buf.index_select(0, idx), v_buf.index_select(0, idx)


# ---------------------------------------------------------------- prefill calls in groups of requests
# The TMA, staggered and far-key prefill kernels read every request's keys from gathered copies (``_gathered_kv``):
# K and V of sum(keys) rows (the pointer kernel reads them in place: its batches run whole). Requests behind one
# cached prefix each gather all of it: 128 requests behind a 32k-token prefix in one extend batch held 4.2M rows, 8 GiB
# per copy for Inkling 2 Mini, and ran out of memory (round 8). A batch with more keys than ``gather_limit`` runs in
# groups of consecutive requests (``kv_groups``), each a call of its own with the whole batch's kernel and query bound:
# every request's programs and so its output are those of the whole call, and a group never gathers more than
# ``gather_limit`` rows or, alone, one request of the engine's longest context (which the engine must hold anyway).
# Fresh batches (keys = their tokens) and static tables (chunk graphs, ``kv_rows``) never exceed it (a fresh batch may run in
# groups for its bias table: ``STAG_TABLE_MAX_BYTES``).
# 1M rows (4 GiB of K and V at Inkling 2 Mini's 8 x 128 bf16 heads): what one request of its default 1M context
# gathers; at 2^18 the prefix cell's batches of 8 requests behind a 32k prefix (264k keys) were split for nothing.
GATHER_MAX_ROWS = int(os.environ.get("SIMPLELOOP_GATHER_MAX_ROWS", str(1 << 20)))


def gather_limit(context_len: int) -> int:
    """Keys a prefill call gathers at most (a request with more: alone): ``GATHER_MAX_ROWS``, or the engine's context
    length if longer."""
    return max(GATHER_MAX_ROWS, context_len)


def query_blocks(q_lens) -> int:
    """Blocks of 128 queries that requests of ``q_lens`` queries take on the staggered kernel (none is shared)."""
    return sum(-(-n // 128) for n in q_lens)


def kv_groups(kv_lens: list[int], q_lens: list[int], limit: int,
              max_blocks: int | None = None) -> list[tuple[int, int, int, int, int, int]] | None:
    """Consecutive requests [r0, r1) whose keys add up to at most ``limit`` and whose queries take at most ``max_blocks``
    ``query_blocks`` (None: any number; a request with more of either: a group of its own), with their key range [k0, k1)
    and query range [t0, t1) in the batch's tables, in order; None when the whole batch fits."""
    if max_blocks is None:
        max_blocks = query_blocks(q_lens)
    if sum(kv_lens) <= limit and query_blocks(q_lens) <= max_blocks:
        return None
    out, r0, k0, t0, k, t, blocks = [], 0, 0, 0, 0, 0, 0
    for i, (n, m) in enumerate(zip(kv_lens, q_lens)):
        if i > r0 and (k + n - k0 > limit or blocks + query_blocks([m]) > max_blocks):
            out.append((r0, i, k0, k, t0, t))
            r0, k0, t0, blocks = i, k, t, 0
        k += n
        t += m
        blocks += query_blocks([m])
    out.append((r0, len(kv_lens), k0, k, t0, t))
    return out


def group_tables(tables: dict, r0: int, r1: int, k0: int, k1: int, t0: int) -> dict:
    """A prefill call's tables (``attention/rel_bias_backend.py``) of requests [r0, r1), keys [k0, k1), first query
    t0: offsets from 0, on rows of their own (16-byte aligned, as the kernels were compiled for); the batch's query
    bound kept."""
    out = dict(tables)
    out.update(kv_indices=tables["kv_indices"][k0:k1].clone(), kv_indptr=tables["kv_indptr"][r0 : r1 + 1] - k0,
               kv_pos0=tables["kv_pos0"][r0:r1].clone(), q_indptr=tables["q_indptr"][r0 : r1 + 1] - t0,
               q_pos0=tables["q_pos0"][r0:r1].clone())
    return out


def prefill_in_groups(call, tables: dict, kv_lens: list[int], q_lens: list[int], limit: int, cache: dict | None,
                      key=None, max_blocks: int | None = None) -> torch.Tensor:
    """``call(rows, tables, kv_lens, cache)``: a prefill attention call over the query rows ``rows`` (a slice; None:
    every row) of the requests of ``tables`` (their key counts, a scratch dict for the kernels' per-batch maps)
    returning those rows' output. The whole batch in one call when its keys fit ``limit`` and its queries
    ``max_blocks``; else one call per group of ``kv_groups``, written into one output. ``cache``: the forward batch's
    scratch dict, which keeps each group's tables and scratch under (``key``, group) for the batch's other layers."""
    groups = kv_groups(kv_lens, q_lens, limit, max_blocks)
    if groups is None:
        return call(None, tables, kv_lens, cache)
    out = None
    for i, (r0, r1, k0, k1, t0, t1) in enumerate(groups):
        ck = ("kv_group", key, i)
        if cache is not None and ck in cache:
            sub, scratch = cache[ck]
        else:
            sub, scratch = dict(group_tables(tables, r0, r1, k0, k1, t0), q_blocks=query_blocks(q_lens[r0:r1])), {}
            if cache is not None:
                cache[ck] = (sub, scratch)
        part = call(slice(t0, t1), sub, kv_lens[r0:r1], scratch)
        if out is None:
            out = part.new_empty((sum(q_lens), *part.shape[1:]))
        out[t0:t1] = part
    return out


def block_map(q_indptr: torch.Tensor, nb: int, mbs: int, bm: int, t: int) -> torch.Tensor:
    """The (request, query block) of every program of a prefill call over static tables (a chunk graph's: their
    request count and query bound are the graph's, so a grid of requests x ``mbs`` blocks would be mostly
    programs without work, B200, 8 x 1024 tokens in an 8192-token graph of 16 requests: 12 288 programs per head
    row for 64 blocks), int32 [t // bm + nb + 1] (enough for any split of t queries into nb requests): ``b * mbs +
    mb`` for each block of each request, the last blocks first (the most key blocks, as ``STAG_HEAVY_FIRST``),
    then -1. On the device, no host sync (computed inside the graph)."""
    dev = q_indptr.device
    rows = t // bm + nb + 1
    lens = (q_indptr[1 : nb + 1] - q_indptr[:nb]).long()
    nblk = (lens + bm - 1) // bm
    lvl = mbs - 1 - torch.arange(mbs, device=dev)  # [mbs]: block index, the last first
    has = (nblk[None, :] > lvl[:, None]).flatten()  # [mbs * nb]: (block level, request)
    pos = torch.cumsum(has.int(), 0) - 1
    val = (torch.arange(nb, device=dev)[None, :] * mbs + lvl[:, None]).flatten().int()
    out = torch.full((rows + 1,), -1, dtype=torch.int32, device=dev)
    out.scatter_(0, torch.where(has, pos, rows), val)  # (the blocks past the last land on the dropped entry)
    return out[:rows]


def _block_map(cache, cache_key, q_indptr, nb, mbs, bm, t):
    """``block_map``, once per batch and window (``cache``: the forward batch's scratch dict, cleared by a capture)."""
    key = ("blk_map", cache_key)
    if cache is not None and key in cache:
        return cache[key]
    out = block_map(q_indptr, nb, mbs, bm, t)
    if cache is not None:
        cache[key] = out
    return out


# compute capability major -> (BLOCK_M, BLOCK_N, num_warps, num_stages) of the TMA prefill kernel
TMA_PREFILL_TILES: dict = {10: (128, 64, 8, 3), 9: (128, 64, 8, 3)}
TMA_PREFILL_MIN_QUERIES = 64
# sm_100: the bias rows of a key block are prefetched into L2 this many blocks ahead of their loads (0: not).
# B200, 8 x 1024 tokens, 48 calls of a prefill: 19.45 ms without, 18.59 two blocks ahead, 18.25 eight
TMA_PREFILL_PREFETCH = int(os.environ.get("SIMPLELOOP_BIAS_PREFETCH", "8"))


def tma_prefill_ok(q: torch.Tensor, k_buf: torch.Tensor, gate: torch.Tensor | None, max_q_len: int) -> bool:
    """Prefill-sized batches on sm_90 / sm_100 in 16-bit types with a gate (Inkling's form)."""
    if gate is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16) or k_buf.dtype != q.dtype:
        return False
    if max_q_len < TMA_PREFILL_MIN_QUERIES or os.environ.get("SIMPLELOOP_TMA_PREFILL", "1") == "0":
        return False
    return cuda_major(q.device) in TMA_PREFILL_TILES and q.shape[-1] % 16 == 0 \
        and q.is_contiguous()


def rel_bias_attention_prefill(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, tab: torch.Tensor, sinks: torch.Tensor,
    kv_indices: torch.Tensor, kv_indptr: torch.Tensor, kv_pos0: torch.Tensor, q_indptr: torch.Tensor,
    q_pos0: torch.Tensor, max_q_len: int, scale: float, window: int | None, gate: torch.Tensor,
    kv_rows: int | None = None, cache: dict | None = None, cache_key=None, **_,
) -> torch.Tensor:
    """``rel_bias_attention_fwd`` (same arguments and result, with the output gate) on TMA
    tiles: each request's keys are gathered once into contiguous rows (page-1 pool slots).
    B200, 8 x 1024 tokens, 24 / 8 heads: 513 -> 377 us per call. ``kv_rows``: static tables (a
    chunk graph's): ``kv_indices`` has that many entries (``gather_kv_rows``), and the programs
    come from a block map (``block_map``; once per batch and window with ``cache`` / ``cache_key``,
    as ``rel_bias_attention_prefill_stag``)."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    t, h, d = q.shape
    hkv = k_buf.shape[1]
    cap = cuda_major(q.device)
    bm, bn, warps, stages = TMA_PREFILL_TILES[cap]
    pf = TMA_PREFILL_PREFETCH if cap == 10 and tab.element_size() == 2 else 0
    pfn, ln = (pf + 1) * bn // 64 + 1, bn // 64 + 1  # prefetched addresses per row: before the loop, in it
    kc, vc = _gathered_kv(k_buf, v_buf, kv_indices, kv_indptr, kv_rows)
    out = torch.empty_like(q)
    qd = TensorDescriptor.from_tensor(q.view(t, h * d), [bm, d])
    kd = TensorDescriptor.from_tensor(kc.view(-1, hkv * d), [bn, d])
    vd = TensorDescriptor.from_tensor(vc.view(-1, hkv * d), [bn, d])
    nb, mbs = kv_pos0.numel(), cdiv(max_q_len, bm)
    flat = kv_rows is not None
    blocks = _block_map(cache, cache_key, q_indptr, nb, mbs, bm, t) if flat else q_indptr
    grid = (h, blocks.numel()) if flat else (nb, mbs, h)
    _rel_attn_tma_kernel[grid](
        qd, kd, vd, tab, out, sinks, gate, q_indptr, kv_indptr, kv_pos0, q_pos0,
        out.stride(0), tab.stride(0), tab.stride(1), sinks.stride(0), gate.stride(0), scale, tab.shape[-1],
        GROUP=h // hkv, D=d, BLOCK_M=bm, BLOCK_N=bn, WINDOW=window or 0, PF=pf, PFN=pfn,
        PFP=next_power_of_2(pfn), LN=ln, LNP=next_power_of_2(ln), BlockMap=blocks, MBS=mbs, FLAT=flat,
        num_warps=warps, num_stages=stages, **pdl(q),
    )
    return out


# ======================================================== staggered bias table (prefill, sm_100)
# ``rel_bias_attention_prefill`` reads the bias with pointer loads: along a query row the distance
# falls from key to key, and from row to row it grows by one, so a tile of the plain table is a
# parallelogram. In a table whose rows are staggered by one value per token it is a rectangle,
#
#     row x of head h starts at  FRONT + (h TP + x) * pitch,    bias(dist) at  start + extent - dist,
#
# and in the view with row stride pitch - 1 the tile of the queries i against the keys j sits at
# base + (pitch - 1) i + j: one TMA load per key block. Two facts of TMA shape the rest (measured on
# B200 with an internal probe):
#   - a box must start at a multiple of 16 bytes (8 values), or the load is an illegal instruction;
#     it may run past the view's row stride when the view declares the columns;
#   - so rows staggered by one value cannot all be 16-byte aligned, and cuBLAS writes unaligned
#     rows on a slower kernel with other bits (230 against 70 us at 8 x 1024).
# Hence: pitch = 1 (mod 8); the table is written by a Triton kernel, one MMA of K = d_rel per tile
# (the bits of cuBLAS's GEMM), stored through TMA per residue p of the row index: those rows are
# 8 pitch values apart and their tiles start p values before the row, at a multiple of 8 values
# (``stag_proj``: p + 1 zero columns, then proj with the distance reversed). And base must be a
# multiple of 8 for every key block the pointer kernel visits (its first key: the request's first,
# or the first inside the window; then every 64), so each block of 128 queries gets rows of its own,
# a slot of 136 rows whose first query row is shifted to the residue that aligns that block's tiles
# (``stag_rows``). With the same key blocks and the same bias values, the outputs are the pointer
# kernel's, bit for bit.
# compute capability majors that run it (H200, per call, the plain table's cuBLAS GEMM + the pointer kernel against
# the staggered table + its kernel, both with the K / V gathers, same bits: 8 x 1024 562.3 -> 472.4 us with window
# 1024, 556.4 -> 481.9 full attention; one 4096-token prompt 702.6 -> 501.1; one of 1024 114.9 -> 76.5)
STAG_ARCHS = (9, 10)
# rows, columns, warps, stages of the table kernel (B200, GPU time per call, 8 x 1024 fresh tokens with the
# 136-row slots: 16 x 64 columns 107 us, 16 x 128 99, 16 x 256 98, 32 x 256 (8 warps) 109; one 4096-token
# prompt 66 / 58 / 54 / 59; cuBLAS's plain table 70 and 38)
STAG_TABLE_TILE = (16, 256, 4, 3)
# from this many query tokens per call on. B200, GPU time per call (CUDA graph replays), cuBLAS table +
# pointer-load kernel against the staggered table: one 1024-token prompt 93 -> 74 us (window 1024) and
# 103 -> 76 (full attention), two of 512 68 -> 54, 8 x 1024 457 -> 371 and 509 -> 380, one 4096-token
# prompt 692 -> 449 (full attention). Smaller calls are not measured.
STAG_MIN_TOKENS = 1024


def stag_pitch(extent: int) -> int:
    """Values from one row of the staggered table to the next: the extent and the up to 8 values
    a row's tiles start before it or end after it, in whole column tiles of 64, plus the stagger."""
    return 64 * ((extent + 8 + 63) // 64) + 1


def stag_proj(proj: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """[8, d_rel, pitch - 1]: for the rows of residue p, ``proj`` with the distance axis
    reversed behind p + 1 zero columns (zeros to the end). ``out``: refreshed in place."""
    dr, ext = proj.shape
    if out is None:
        out = torch.zeros(8, dr, stag_pitch(ext) - 1, dtype=proj.dtype, device=proj.device)
    rev = proj.detach().flip(1)
    for p in range(8):
        out[p, :, p + 1 : p + 1 + ext] = rev
    return out


STAG_SLOT = 136  # table rows per block of 128 queries: the block's rows and up to 8 rows of shift
# The table holds the extent's distances for every head and row, however few keys a request has, and a request takes whole
# blocks: with rows for any split of its tokens, a 16384-token forward of 170 prompts of 64-128 tokens wrote one of 2.0 GiB, one
# of 256 requests 2.4 (Inkling 2 Mini / TML, 24 heads), and ran out of memory beside a KV pool of the default size (B200).
# It has the rows of the batch's own blocks (``q_blocks``), and a batch whose blocks need more than this runs in groups of
# requests (``prefill_in_groups``: the same bits). 1 GiB: what 16384 tokens of prompts of 1024 (0.85) and a few shorter ones
# take. The far-key split (``rel_bias_attention_prefill_far``) runs whole whatever its band's table takes: a group may take
# another path there (``_far_dense``). Static tables keep rows for any split, whole.
STAG_TABLE_MAX_BYTES = 1 << 30


def stag_max_blocks(heads: int, stag: torch.Tensor) -> int:
    """The query blocks whose staggered table (bf16, ``heads`` x ``STAG_SLOT`` rows each) fits ``STAG_TABLE_MAX_BYTES``."""
    return max(1, STAG_TABLE_MAX_BYTES // (2 * heads * STAG_SLOT * (stag.shape[-1] + 1)))


def stag_rows(q_indptr: torch.Tensor, q_pos0: torch.Tensor, kv_pos0: torch.Tensor, t: int, extent: int,
              window: int | None, max_q_len: int, block_m: int = 128, q_blocks: int | None = None):
    """The table's rows for a batch, computed on the GPU (no host sync): (token of every row,
    int32 [TP]; the largest distance its query can use, below the extent, int32 [TP]; the first
    row of every (request, query block), int32 [B * MB] with MB = cdiv(max_q_len, block_m); TP).
    Query block (b, m) owns the rows [136 s, 136 s + 136) of its slot s; its first query sits at
    row 136 s + r, r = (first query position - first key of its first key block - extent) mod 8,
    which puts every bias tile of the block at a multiple of 8 values (see above). ``q_blocks``: the slots, where the
    host knows the requests' queries (``query_blocks``); None: enough for any."""
    nb = kv_pos0.numel()
    dev = kv_pos0.device
    mbs = cdiv(max_q_len, block_m)
    q0 = q_indptr[:nb].long()
    lens = q_indptr[1 : nb + 1].long() - q0
    qp, kp = q_pos0[:nb].long(), kv_pos0.long()
    nblk = (lens + block_m - 1) // block_m
    mb = torch.arange(mbs, device=dev)
    first = qp[:, None] + block_m * mb[None, :]  # [B, MB] the block's first query position
    k0 = kp[:, None] + (first - window + 1 - kp[:, None]).clamp(min=0) if window else kp[:, None].expand(nb, mbs)
    res = (first - k0 - extent) % 8
    cum = torch.cumsum(nblk, 0)
    slot = (cum - nblk)[:, None] + mb[None, :]  # blocks past a request's last are never read
    row_start = (STAG_SLOT * slot + res).flatten().int()
    tp = STAG_SLOT * (q_blocks or t // block_m + nb + 1)  # (enough for any split of t queries into nb requests)
    x = torch.arange(tp, device=dev)
    s_of_x = x // STAG_SLOT
    bx = torch.bucketize(s_of_x, cum, right=True).clamp_(max=nb - 1)
    mbx = (s_of_x - (cum[bx] - nblk[bx])).clamp_(min=0, max=mbs - 1)
    local = block_m * mbx + (x % STAG_SLOT - res[bx, mbx])  # the row's query within its request
    local = torch.minimum(local.clamp_(min=0), (lens[bx] - 1).clamp_(min=0))
    tok = (q0[bx] + local).clamp_(max=t - 1)
    need = (qp[bx] + local - kp[bx]).clamp_(min=0, max=extent - 1)
    return tok.int(), need.int(), row_start, tp


@triton.jit
def _stag_table_kernel(Rel, Tok, Need, Pd, Sd, s_rt, TP, ROWS,
                       NH: tl.constexpr, NDR: tl.constexpr, NCOLS: tl.constexpr, NEXT: tl.constexpr, BM: tl.constexpr,
                       BN: tl.constexpr, USE_PDL: tl.constexpr):
    """The staggered bias table: BM rows of residue p (program_id 0) of the row index, gathered
    once, then a loop over the column tiles: out[r, c] = bf16(rel[Tok[8 a + p], h] @ Stag[p][:, c])
    with r = h (TP / 8) + a, one MMA per tile (the Stag tile through TMA), stored through TMA at
    (p, r, c) of the view [8, rows, NCOLS]. The loop starts at the first tile that holds a
    distance one of the rows can use (Need[x]: the largest of row x's query; distance d sits in
    column p + NEXT - d): half the table of a fresh prompt as long as the extent is never read."""
    _pdl_wait(USE_PDL)
    p = tl.program_id(0)
    r0 = tl.program_id(1) * BM
    rc = tl.minimum(r0 + tl.arange(0, BM), ROWS - 1)  # rows past the table land in the buffer's tail
    hh = rc // (TP // 8)
    x = (rc % (TP // 8)) * 8 + p
    tok = tl.load(Tok + x)
    k = tl.arange(0, NDR)
    a = tl.load(Rel + tok[:, None].to(tl.int64) * s_rt + hh[:, None] * NDR + k[None, :])
    lo = ((p + NEXT - tl.max(tl.load(Need + x), 0)) // BN) * BN
    for c0 in range(lo, NCOLS, BN):
        b = Pd.load([p * NDR, c0])
        out = _round_to(tl.dot(a, b), tl.bfloat16).to(tl.bfloat16)
        Sd.store([p, r0, c0], tl.reshape(out, (1, BM, BN)))


@triton.jit
def _rel_attn_stag_kernel(
    Qd, Kd, Vd, Sd, O, Sinks, Gate, QIndptr, KvIndptr, KvPos0, QPos0, RowStart,
    s_ot, s_st, s_gt, scale, TP, MBS, extent,
    GROUP: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WINDOW: tl.constexpr,
    FRONT: tl.constexpr, PITCH: tl.constexpr, NEXT: tl.constexpr, EXT_MASK: tl.constexpr, USE_PDL: tl.constexpr,
    HEAVY_FIRST: tl.constexpr = False, BlockMap=None, FLAT: tl.constexpr = False, PARTIAL: tl.constexpr = False,
    Lse=None, s_lt=0,
):
    """``_rel_attn_tma_kernel`` with the bias tile of each key block through TMA, from the
    staggered table (see above): the same key blocks, the same operations in the same order.
    HEAVY_FIRST: grid (requests, heads, query blocks) with the last query blocks (the most key
    blocks) launched first, so the short programs fill the tail; the programs are the same.
    FLAT: grid (heads, blocks), each program's (request, query block) from ``BlockMap``
    (``block_map``: the last query blocks first as well); the programs are the same.
    PARTIAL: O is fp32 and gets the attention before the gate, ``Lse`` [T, heads] (row stride ``s_lt``) its
    log-sum-exp with the sink (``rel_bias_attention_prefill_far``); the loop is the same."""
    _pdl_wait(USE_PDL)
    if FLAT:
        h = tl.program_id(0)
        blk = tl.load(BlockMap + tl.program_id(1))
        if blk < 0:
            return
        b = blk // MBS
        mb = blk % MBS
    else:
        b = tl.program_id(0)
        if HEAVY_FIRST:
            h = tl.program_id(1)
            mb = tl.num_programs(2) - 1 - tl.program_id(2)
        else:
            mb = tl.program_id(1)
            h = tl.program_id(2)
    q0 = tl.load(QIndptr + b)
    q1 = tl.load(QIndptr + b + 1)
    m_start = q0 + mb * BLOCK_M
    if m_start >= q1:
        return
    kv0 = tl.load(KvIndptr + b)
    kv1 = tl.load(KvIndptr + b + 1)
    kpos0 = tl.load(KvPos0 + b)
    qpos0 = tl.load(QPos0 + b)
    kvh = h // GROUP
    offs_m = m_start + tl.arange(0, BLOCK_M)
    mm = offs_m < q1
    first_pos = qpos0 + (m_start - q0)
    pos_m = first_pos + tl.arange(0, BLOCK_M)
    last_pos = qpos0 + (tl.minimum(m_start + BLOCK_M, q1) - 1 - q0)
    q = Qd.load([m_start, h * D])
    m_i = tl.load(Sinks + offs_m.to(tl.int64) * s_st + h, mask=mm, other=0.0).to(tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)  # the sink: a zero-value logit, the initial running max
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    hi = tl.minimum(kv1, kv0 + (last_pos - kpos0) + 1)
    lo = kv0
    if WINDOW > 0:
        lo = tl.maximum(kv0, kv0 + (first_pos - WINDOW + 1 - kpos0))
    NS: tl.constexpr = PITCH - 1
    row0 = h * TP + tl.load(RowStart + b * MBS + mb)
    tab_base = FRONT + row0 * PITCH + NEXT - first_pos  # + the block's first key position
    # One loop, as ``_rel_attn_tma_kernel``. (A loop of their own for the blocks whose every distance
    # is past the extent, without the bias load, changed 2 of 25 M outputs at 8 x 1024: the second
    # loop's first MMA then accumulates onto zeros the compiler no longer knows to be zeros.)
    for start in range(lo, hi, BLOCK_N):
        k0pos = kpos0 + (start - kv0)
        base = tl.maximum(tab_base + k0pos, 0)
        if EXT_MASK:  # a block whose every distance is past the extent: its tile (all masked) from one place
            base = tl.where(first_pos - (k0pos + BLOCK_N - 1) >= extent, 0, base)
        tile = Sd.load([base // NS, base % NS])
        k = Kd.load([start, kvh * D])
        s = tl.dot(q, tl.trans(k)) * scale
        dist = pos_m[:, None] - (k0pos + tl.arange(0, BLOCK_N))[None, :]
        valid = dist >= 0
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        b32 = tile.to(tl.float32)
        if EXT_MASK:
            b32 = tl.where(dist < extent, b32, 0.0)
        s = tl.where(valid, s + b32, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = Vd.load([start, kvh * D])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    od = tl.arange(0, D)
    if PARTIAL:
        tl.store(O + offs_m[:, None].to(tl.int64) * s_ot + h * D + od[None, :], out, mask=mm[:, None])
        tl.store(Lse + offs_m.to(tl.int64) * s_lt + h, m_i + tl.log(l_i), mask=mm)
    else:
        gate = tl.load(Gate + offs_m[:, None].to(tl.int64) * s_gt + h * D + od[None, :], mask=mm[:, None], other=0.0)
        out = _round_to(out, O.dtype.element_ty) * tl.sigmoid(gate.to(tl.float32))
        tl.store(O + offs_m[:, None].to(tl.int64) * s_ot + h * D + od[None, :], out.to(O.dtype.element_ty),
                 mask=mm[:, None])


# the staggered kernel's programs with the most key blocks first (see _rel_attn_stag_kernel; B200, per call
# with the table and the K / V copies: 8 x 1024 358.6 -> 350.4 us, full attention 371.0 -> 361.8, 2 x 4096
# 785.7 -> 730.2)
STAG_HEAVY_FIRST = True
# compute capability major -> (num_stages, maxnreg) of the staggered kernel in place of TMA_PREFILL_TILES' stages:
# two pipeline stages (115 KB of shared memory instead of 164) and a cap of 128 registers per thread (192-215
# without it; ptxas spills ~50) fit two programs on an SM instead of one. The statements, warps and tiles are the
# same, so are the bits (one stage changes them). B200, kernel alone, us per call, one program per SM -> two:
# 8 x 1024 window 1024 236.4 -> 197.3, full attention 246.3 -> 206.1; 16 x 1024 459.1 -> 383.6 and 477.8 -> 396.7;
# 2 x 4096 336.8 -> 292.9 and 615.7 -> 523.9 (2 stages without the cap, still one per SM: 276.3 at 8 x 1024;
# caps of 136 / 168 registers: 310.5 / 271.6). Query tiles of 64 rows on 4 warps change bits (M = 64 MMAs).
# In the engine less is left (the forward's other kernels around it): 8 x 1024 243 -> 228 us per call, 16 x 1024
# 497 -> 457 (B200 profiles). Per call with the row map and the table, in CUDA graphs: 2 / 4 / 8 / 16 x 1024
# -3 / -7 / -9 / -10%, but one 1024-token prompt +10-16% (a grid of about one program per SM either way, and alone
# on its SM a program of the capped kernel is slower: spills, one stage fewer; B200 prefill at batch 1 56.8k ->
# 53.5k tok/s with it), so only from STAG_TWO_PER_SM_MIN_TOKENS query tokens per call (1 x 2048 -5 / -1%, 1 x 4096
# +0 / -5%); not in the far-key split (``partial``). SIMPLELOOP_STAG_TWO_PER_SM=0 keeps one program per SM.
STAG_TWO_PER_SM: dict = {10: (2, 128)} if os.environ.get("SIMPLELOOP_STAG_TWO_PER_SM", "1") != "0" else {}
STAG_TWO_PER_SM_MIN_TOKENS = 2048
# a fresh batch's keys from the attention prologue's copy in token order instead of two gathers (``kv_dense``);
# SIMPLELOOP_STAG_DENSE_KV=0 keeps the gathers
STAG_DENSE_KV = os.environ.get("SIMPLELOOP_STAG_DENSE_KV", "1") == "1"


def stag_dense_kv_ok(t: int, fresh: bool, device) -> bool:
    """Whether a forward of ``t`` tokens should have the attention prologue write its K / V in token order
    for ``rel_bias_attention_prefill_stag``'s ``kv_dense``: a batch without cached prefixes (``fresh``) that
    takes the staggered path (``stag_prefill_ok`` decides; if it then does not, the copy goes unused)."""
    return (fresh and STAG_DENSE_KV and t >= STAG_MIN_TOKENS and os.environ.get("SIMPLELOOP_STAG_BIAS", "1") != "0"
            and cuda_major(device) in STAG_ARCHS)


def stag_prefill_ok(q: torch.Tensor, k_buf: torch.Tensor, gate: torch.Tensor | None, max_q_len: int,
                    rel: torch.Tensor, stag: torch.Tensor | None, num_reqs: int = 1) -> bool:
    """``tma_prefill_ok`` on a GPU of ``STAG_ARCHS``, in bf16, from ``STAG_MIN_TOKENS`` query
    tokens on, with a relative state the table kernel's MMA takes (16 values, contiguous rows)
    and an extent that is a multiple of 8 (``stag``: its ``stag_proj``, None otherwise), while
    the table's offsets fit the kernels' int32 arithmetic (8192 tokens: 0.2 G values)."""
    if stag is None or os.environ.get("SIMPLELOOP_STAG_BIAS", "1") == "0" or not tma_prefill_ok(q, k_buf, gate, max_q_len):
        return False
    t, h = q.shape[0], q.shape[1]
    if t < STAG_MIN_TOKENS:
        return False
    tp = STAG_SLOT * (t // 128 + num_reqs + 1)
    if (h * tp + 8 * STAG_TABLE_TILE[0] + 2 * TMA_PREFILL_TILES[10][0] + 8) * (stag.shape[-1] + 1) >= 2**31:
        return False
    return (cuda_major(q.device) in STAG_ARCHS and q.dtype == torch.bfloat16
            and rel.dtype == torch.bfloat16 and rel.shape[-1] == 16 and rel.is_contiguous())


def stag_table(rel: torch.Tensor, stag: torch.Tensor, tok: torch.Tensor, need: torch.Tensor, tp: int, extent: int,
               tail_rows: int):
    """The staggered bias table of rel [T, heads, d_rel] for the rows ``tok`` (``stag_rows``):
    (buffer, front). Row x of head h starts at front + (h tp + x) * pitch and holds bias(dist)
    at start + extent - dist for the distances up to ``need[x]``, rounded up to the table
    kernel's column tile; before the rows a front pad (a tile may start before its row: distances
    past the extent), after them a tail for the last tiles (the table kernel's rows past the
    table and ``tail_rows`` of the reader). Everything else in the buffer is unspecified."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    t, h, dr = rel.shape
    ns = stag.shape[-1]
    pitch = ns + 1
    tbm, tbn, twarps, tstages = STAG_TABLE_TILE
    front = 2 * ns
    rows = h * tp // 8
    buf = torch.empty(front + (h * tp + 8 * tbm + tail_rows + 2) * pitch + 80, dtype=torch.bfloat16, device=rel.device)
    view = buf[front:]
    sd = TensorDescriptor(view, [8, (view.numel() - 8 * ns) // (8 * pitch), ns], [ns, 8 * pitch, 1], [1, tbm, tbn])
    pd = TensorDescriptor.from_tensor(stag.view(8 * dr, ns), [dr, tbn])
    rel2 = rel.view(t, h * dr)
    _stag_table_kernel[(8, cdiv(rows, tbm))](
        rel2, tok, need, pd, sd, rel2.stride(0), tp, rows, NH=h, NDR=dr, NCOLS=ns, NEXT=extent, BM=tbm, BN=tbn,
        num_warps=twarps, num_stages=tstages, **pdl(rel))
    return buf, front


def rel_bias_attention_prefill_stag(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, rel: torch.Tensor, stag: torch.Tensor,
    sinks: torch.Tensor, kv_indices: torch.Tensor, kv_indptr: torch.Tensor, kv_pos0: torch.Tensor,
    q_indptr: torch.Tensor, q_pos0: torch.Tensor, max_q_len: int, scale: float, window: int | None,
    gate: torch.Tensor, extent: int, cache: dict | None = None, cache_key=None, heavy_first: bool | None = None,
    kv_dense=None, kv_rows: int | None = None, partial: bool = False, kv_copy=None, q_blocks: int | None = None, **_,
):
    """``rel_bias_attention_prefill`` from the relative states instead of their bias table:
    rel [T, heads, 16] bf16 and ``stag_proj(rel_proj)``; the staggered table is written here.
    ``cache`` / ``cache_key``: the forward batch's scratch dict and a key for these tables (their
    window): the row map is computed once per batch and window. It must be that dict: a CUDA
    graph capture clears it, so the map is computed inside the graph and owned by it (cached
    in the tables' own dict it was freed with the capture's batch, and the graph read freed
    memory). ``kv_dense``: (k, v) [T, kv_heads, head_dim], the keys in token order, for a batch
    without cached prefixes (each request's keys are its tokens: the gathered copies, row for
    row; ``attn_prologue`` writes them); they replace the two gathers. ``kv_rows``: ``kv_indices``
    is a static table of that many entries (``gather_kv_rows``). ``q_blocks``: as in ``stag_rows``. ``kv_copy``: the gathered copies, made by the
    caller (``rel_bias_attention_prefill_far``). ``partial``: returns (attention before the gate, fp32 [T, heads,
    head_dim]; its log-sum-exp with the sink, fp32 [T, heads]). Timings: docs/design/inkling_kernels.md."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    t, h, d = q.shape
    hkv = k_buf.shape[1]
    cap = cuda_major(q.device)
    bm, bn, warps, stages = TMA_PREFILL_TILES[cap]
    pitch = stag.shape[-1] + 1
    ns = pitch - 1
    assert pitch == stag_pitch(extent) and extent % 8 == 0 and ns % bn == 0
    rows_key = ("stag_rows", cache_key)
    if cache is not None and rows_key in cache:
        tok, need, row_start, tp = cache[rows_key]
    else:
        tok, need, row_start, tp = stag_rows(q_indptr, q_pos0, kv_pos0, t, extent, window, max_q_len, bm,
                                              q_blocks)
        if cache is not None:
            cache[rows_key] = (tok, need, row_start, tp)
    buf, front = stag_table(rel, stag, tok, need, tp, extent, bm)
    out = torch.empty(q.shape, dtype=torch.float32 if partial else q.dtype, device=q.device)
    lse = torch.empty(t, h, dtype=torch.float32, device=q.device) if partial else None
    qd = TensorDescriptor.from_tensor(q.view(t, h * d), [bm, d])
    if kv_dense is not None:
        kc, vc = kv_dense
        assert kc.shape == vc.shape == (t, hkv, d) and kc.dtype == vc.dtype == k_buf.dtype
    elif kv_copy is not None:
        kc, vc = kv_copy
    else:
        kc, vc = _gathered_kv(k_buf, v_buf, kv_indices, kv_indptr, kv_rows)
    kd = TensorDescriptor.from_tensor(kc.view(-1, hkv * d), [bn, d])
    vd = TensorDescriptor.from_tensor(vc.view(-1, hkv * d), [bn, d])
    cols = ns + bn
    td = TensorDescriptor(buf, [(buf.numel() - cols) // ns, cols], [ns, 1], [bm, bn])
    heavy_first = STAG_HEAVY_FIRST if heavy_first is None else heavy_first
    nb, mbs = kv_pos0.numel(), cdiv(max_q_len, bm)
    flat = kv_rows is not None  # static tables: a block map (``block_map``), the last blocks first
    blocks = _block_map(cache, cache_key, q_indptr, nb, mbs, bm, t) if flat else row_start
    grid = (h, blocks.numel()) if flat else (nb, h, mbs) if heavy_first else (nb, mbs, h)
    _rel_attn_stag_kernel[grid](
        qd, kd, vd, td, out, sinks, gate, q_indptr, kv_indptr, kv_pos0, q_pos0, row_start,
        out.stride(0), sinks.stride(0), gate.stride(0), scale, tp, mbs, extent,
        GROUP=h // hkv, D=d, BLOCK_M=bm, BLOCK_N=bn, WINDOW=window or 0, FRONT=front, PITCH=pitch, NEXT=extent,
        EXT_MASK=window is None or window > extent, HEAVY_FIRST=heavy_first, BlockMap=blocks, FLAT=flat,
        **(dict(PARTIAL=True, Lse=lse, s_lt=lse.stride(0)) if partial else {}),
        num_warps=warps, **_stag_occupancy(cap, stages, t, partial), **pdl(q),
    )
    return (out, lse) if partial else out


def _stag_occupancy(cap: int, stages: int, t: int, partial: bool = False) -> dict:
    """The staggered kernel's num_stages and register cap (``STAG_TWO_PER_SM``) for ``t`` query tokens as launch
    options. Not for the far-key split's partial epilogue (``partial``): neither timed nor bit-checked there, and
    ``warm_up_far`` would not build it on every path."""
    two = STAG_TWO_PER_SM.get(cap) if t >= STAG_TWO_PER_SM_MIN_TOKENS and not partial else None
    return dict(num_stages=two[0], maxnreg=two[1]) if two else dict(num_stages=stages)


# ---------------------------------------------------------------- long prefixes: the keys past the extent on FA4
# A full-attention layer's query reads its last ``extent`` keys with the relative bias and every earlier key without
# it. Past a long prefix almost all of the work is the second kind: plain causal attention, which FlashAttention 4
# runs at ~3x our kernel's rate on B200 (``docs/design/inkling_kernels.md``). There the attention is computed in two
# parts, merged by their log-sum-exp (exact in exact arithmetic, as split-KV decoding): the band of the last
# ``extent`` keys with the bias and the sink on the staggered kernel, the rest on FA4 (causal with the keys shifted
# by the extent: a query at position p reads the keys at 0 .. p - extent), then the gate.
FAR_MIN_KEYS = int(os.environ.get("SIMPLELOOP_FAR_MIN_KEYS", "8192"))  # 0: never
# ... and a request of at least this many queries in the forward. FA4 builds a kernel per configuration, which it picks
# from the query bound among others (B200: 8192, 4096, 1000 queries share one, 64 and 1 build their own, 2.7-5 s
# each); a few queries behind a long prefix are little work for the one-kernel path.
FAR_MIN_QUERIES = 1024


@triton.jit
def _merge_far_kernel(On, Ln, Of, Lf, Gate, O, T, s_nt, s_ln, s_ft, s_lfh, s_gt, s_ot,
                      H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr, USE_PDL: tl.constexpr):
    """out[t, h] = bf16(merge) * sigmoid(gate): the band's attention (fp32, its log-sum-exp with the sink) and the
    far keys' (FA4: bf16, its natural-log log-sum-exp, -inf where a query has none), weighted by their sums."""
    _pdl_wait(USE_PDL)
    h = tl.program_id(1)
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    rm = rows < T
    r64 = rows.to(tl.int64)
    od = tl.arange(0, D)
    ln = tl.load(Ln + r64 * s_ln + h, mask=rm, other=0.0)
    lf = tl.load(Lf + h * s_lfh + r64, mask=rm, other=float("-inf"))
    m = tl.maximum(ln, lf)
    wn = tl.exp(ln - m)
    wf = tl.exp(lf - m)
    on = tl.load(On + r64[:, None] * s_nt + h * D + od[None, :], mask=rm[:, None], other=0.0)
    of = tl.load(Of + r64[:, None] * s_ft + h * D + od[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    # (a query without far keys: whatever FA4 left in its row does not enter, not even as 0 * NaN)
    o = (on * wn[:, None] + tl.where(wf[:, None] > 0, of * wf[:, None], 0.0)) / (wn + wf)[:, None]
    gate = tl.load(Gate + r64[:, None] * s_gt + h * D + od[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    out = _round_to(o, O.dtype.element_ty) * tl.sigmoid(gate)
    tl.store(O + r64[:, None] * s_ot + h * D + od[None, :], out.to(O.dtype.element_ty), mask=rm[:, None])


def _fa4():
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


def _fa4_dense():
    try:
        from flash_attn.cute import flash_attn_func
    except ImportError:
        return None
    return flash_attn_func


# FA4's packed GQA in the far-key calls. Inkling's 3 query heads per KV head do not divide FA4's 128-row tiles, and
# with them packed FA4 loads Q and stores O without TMA; one query head per tile (False) does neither: B200, 16k
# queries behind 16k / 128k keys, 3.66 / 21.1 -> 3.42 / 20.6 ms per call with the dense call below, the same bits
# (every row's operations are the same; the tiling decides only which rows a program computes).
FAR_PACK_GQA = os.environ.get("SIMPLELOOP_FAR_PACK_GQA", "0") == "1"
# A far-key call of one request (a long prompt's chunk: the whole batch, or a group of ``prefill_in_groups``) of at
# least ``FAR_DENSE_MIN_QUERIES`` queries on FA4's dense kernel (``flash_attn_func`` over the request's keys cut at the
# far length) instead of its varlen one: the dense causal kernel runs FA4's persistent CLC scheduler and TMA stores of
# O, which its varlen kernel does not, with the same bits. FA4 orders a dense call's tiles longest-first over the whole
# problem (``lpt_global``) below about 3500 queries, a kernel of its own: the bound keeps every dense call on one
# kernel, which ``warm_up_far`` builds.
FAR_DENSE = os.environ.get("SIMPLELOOP_FAR_DENSE", "1") == "1"
FAR_DENSE_MIN_QUERIES = 4096


_FA4_KW: dict | None = None


def _fa4_kwargs() -> dict:
    """FA4's arguments in every far-key call: its dynamic varlen scheduler off (``disable_scheduler_metadata``, where
    this FA4 has it). FA4 routes a varlen call there from the batch's shape (more request slots than query tiles: short
    requests beside a long one), a kernel of its own that ``warm_up_far`` does not build (4.9 s on B200, then built
    while serving), and a group of ``prefill_in_groups`` may route where its batch does not. Off, every call takes the
    warmed-up kernel; the route changes scheduling only (B200, five batch shapes: the same bits and time)."""
    global _FA4_KW
    if _FA4_KW is None:
        import inspect

        f = _fa4()
        ok = f is not None and "disable_scheduler_metadata" in inspect.signature(f).parameters
        _FA4_KW = {"disable_scheduler_metadata": True} if ok else {}
    return _FA4_KW


def _fa4_pack() -> dict:
    """FA4's ``pack_gqa`` in every far-key call (``FAR_PACK_GQA``)."""
    return {} if FAR_PACK_GQA else {"pack_gqa": False}


def _far_dense(t: int, kv_lens: list[int], extent: int) -> bool:
    """Whether a far-key call of ``t`` queries takes FA4's dense kernel (``FAR_DENSE``): one request of at least
    ``FAR_DENSE_MIN_QUERIES`` queries, each of which has far keys (at least ``t`` keys before the extent)."""
    return (FAR_DENSE and len(kv_lens) == 1 and t >= FAR_DENSE_MIN_QUERIES and kv_lens[0] - extent >= t
            and _fa4_dense() is not None)


def far_prefill_ok(q: torch.Tensor, window: int | None, kv_lens: list[int], kv_rows: int | None,
                   max_q_len: int) -> bool:
    """Whether a full-attention prefill forward is split at the extent (``rel_bias_attention_prefill_far``): sm_100,
    bf16, an eager forward (not a chunk graph's static tables), FA4 installed, a request with at least
    ``FAR_MIN_KEYS`` keys (below that the band is a large share of the work and our kernel keeps it) and one of at
    least ``FAR_MIN_QUERIES`` queries."""
    return (window is None and kv_rows is None and FAR_MIN_KEYS > 0 and max(kv_lens, default=0) >= FAR_MIN_KEYS
            and max_q_len >= FAR_MIN_QUERIES and q.dtype == torch.bfloat16 and q.shape[-1] in (64, 128) and q.is_cuda
            and cuda_major(q.device) == 10 and not torch.cuda.is_current_stream_capturing()
            and _fa4() is not None)


def warm_up_far(device: torch.device, heads: int, kv_heads: int, head_dim: int, extent: int, d_rel: int) -> bool:
    """Build the far-key split's kernels now (FA4's first build takes about 5 s on B200; the staggered kernel's partial
    epilogue and the merge), on one request of ``FAR_MIN_QUERIES`` queries behind ``FAR_MIN_KEYS`` keys, so that the
    first long prompt does not wait for them. Returns whether it ran (the split can run here)."""
    q = torch.zeros(FAR_MIN_QUERIES, heads, head_dim, dtype=torch.bfloat16, device=device)
    n = max(FAR_MIN_KEYS, FAR_MIN_QUERIES + extent)
    if not far_prefill_ok(q, None, [n], None, FAR_MIN_QUERIES) or extent % 8 or d_rel != 16:
        return False
    t = FAR_MIN_QUERIES
    g = torch.Generator(device=device).manual_seed(0)
    k_buf = torch.randn(n + 1, kv_heads, head_dim, generator=g, device=device).bfloat16()
    v_buf = torch.randn(n + 1, kv_heads, head_dim, generator=g, device=device).bfloat16()
    q.normal_(generator=g)
    rel = torch.randn(t, heads, d_rel, generator=g, device=device).bfloat16()
    stag = stag_proj(torch.randn(d_rel, extent, generator=g, device=device).bfloat16())
    yq = torch.randn(t, heads * (1 + head_dim), generator=g, device=device).bfloat16()
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=device)  # noqa: E731
    tables = dict(kv_indices=torch.arange(1, n + 1, dtype=torch.int32, device=device), kv_indptr=i32([0, n]),
                  kv_pos0=i32([0]), q_indptr=i32([0, t]), q_pos0=i32([n - t]), max_q_len=t)
    if not stag_prefill_ok(q, k_buf, yq[:, heads:], t, rel, stag):
        return False
    rel_bias_attention_prefill_far(q, k_buf, v_buf, rel, stag, yq[:, :heads], scale=head_dim**-0.5, gate=yq[:, heads:],
                                   extent=extent, kv_lens=[n], cache={}, **tables)
    td = FAR_DENSE_MIN_QUERIES
    nd = max(n, td + extent)
    if _far_dense(td, [nd], extent):  # (and FA4's dense kernel: one request of FAR_DENSE_MIN_QUERIES+ queries)
        kd = torch.randn(nd + 1, kv_heads, head_dim, generator=g, device=device).bfloat16()
        qd = torch.randn(td, heads, head_dim, generator=g, device=device).bfloat16()
        reld = torch.randn(td, heads, d_rel, generator=g, device=device).bfloat16()
        yqd = torch.randn(td, heads * (1 + head_dim), generator=g, device=device).bfloat16()
        tabd = dict(kv_indices=torch.arange(1, nd + 1, dtype=torch.int32, device=device), kv_indptr=i32([0, nd]),
                    kv_pos0=i32([0]), q_indptr=i32([0, td]), q_pos0=i32([nd - td]), max_q_len=td)
        rel_bias_attention_prefill_far(qd, kd, kd, reld, stag, yqd[:, :heads], scale=head_dim**-0.5,
                                       gate=yqd[:, heads:], extent=extent, kv_lens=[nd], cache={}, **tabd)
    torch.cuda.synchronize(device)
    return True


def warm_up_pointer(device: torch.device, heads: int, kv_heads: int, head_dim: int, extent: int, window: int | None,
                    yq_cols: int, gate_col: int, sink_col: int) -> None:
    """Build the pointer kernel (``rel_bias_attention_fwd``) of a layer's layout now: an eager prefill batch whose
    longest request has fewer than ``TMA_PREFILL_MIN_QUERIES`` queries takes it (prompts behind prefix-cache hits that
    no graph replays), which no other start-up run does, so its first such batch while serving compiled it (0.9 s on
    B200 with an empty Triton cache). Both tile configurations, on a request of 8 and of 63 queries; the sinks and the
    gate are columns of a [T, ``yq_cols``] tensor as in the model (their row stride and alignment specialize the
    kernel)."""
    dt = torch.bfloat16
    for m in (8, TMA_PREFILL_MIN_QUERIES - 1):
        n = m + 16
        q = torch.zeros(m, heads, head_dim, dtype=dt, device=device)
        kv = torch.zeros(n + 1, kv_heads, head_dim, dtype=dt, device=device)
        tab = torch.zeros(m, heads, extent, dtype=dt, device=device)
        yq = torch.zeros(m, yq_cols, dtype=dt, device=device)
        i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device=device)  # noqa: E731
        # (the tables by keyword, as the model passes them)
        rel_bias_attention_fwd(q, kv, kv, tab, yq[:, sink_col : sink_col + heads], scale=head_dim**-0.5,
                               window=window, gate=yq[:, gate_col : gate_col + heads * head_dim],
                               kv_indices=torch.arange(1, n + 1, dtype=torch.int32, device=device),
                               kv_indptr=i32([0, n]), kv_pos0=i32([0]), q_indptr=i32([0, m]), q_pos0=i32([n - m]),
                               max_q_len=m)
    torch.cuda.synchronize(device)


def rel_bias_attention_prefill_far(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, rel: torch.Tensor, stag: torch.Tensor,
    sinks: torch.Tensor, kv_indices: torch.Tensor, kv_indptr: torch.Tensor, kv_pos0: torch.Tensor,
    q_indptr: torch.Tensor, q_pos0: torch.Tensor, max_q_len: int, scale: float, gate: torch.Tensor, extent: int,
    kv_lens: list[int], cache: dict | None = None, max_kv_len: int | None = None, q_blocks: int | None = None, **_,
) -> torch.Tensor:
    """``rel_bias_attention_prefill_stag`` of a full-attention layer (``window`` None), in two parts (see above):
    the same arguments, plus ``kv_lens``, every request's key count (host side). ``max_kv_len``: FA4's key bound
    (default the longest of ``kv_lens``; a group of a batch's requests, ``prefill_in_groups``, passes the batch's, as it
    passes its query bound). Returns [T, heads, head_dim]."""
    t, h, d = q.shape
    kc, vc = _gathered_kv(k_buf, v_buf, kv_indices, kv_indptr, None)
    near, lse_near = rel_bias_attention_prefill_stag(
        q, k_buf, v_buf, rel, stag, sinks, kv_indices, kv_indptr, kv_pos0, q_indptr, q_pos0, max_q_len, scale,
        extent, gate, extent, cache=cache, cache_key=("far", extent), partial=True, kv_copy=(kc, vc),
        q_blocks=q_blocks)
    if _far_dense(t, kv_lens, extent):
        nf = kv_lens[0] - extent
        far, lse_far = _fa4_dense()(q[None], kc[None, :nf], vc[None, :nf], softmax_scale=scale, causal=True,
                                    return_lse=True, **_fa4_pack())
        far, lse_far = far[0], lse_far[0]
    else:
        far_key = ("far_lens", extent)
        if cache is not None and far_key in cache:
            used = cache[far_key]
        else:
            used = torch.tensor([max(0, n - extent) for n in kv_lens], dtype=torch.int32).to(q.device,
                                                                                               non_blocking=True)
            if cache is not None:
                cache[far_key] = used
        far, lse_far = _fa4()(q, kc, vc, cu_seqlens_q=q_indptr, cu_seqlens_k=kv_indptr, seqused_k=used,
                              max_seqlen_q=max_q_len, max_seqlen_k=max_kv_len or max(kv_lens), softmax_scale=scale,
                              causal=True, return_lse=True, **_fa4_kwargs(), **_fa4_pack())
    out = torch.empty_like(q)
    bt = 16
    _merge_far_kernel[(cdiv(t, bt), h)](
        near, lse_near, far, lse_far, gate, out, t, near.stride(0), lse_near.stride(0), far.stride(0),
        lse_far.stride(0), gate.stride(0), out.stride(0), H=h, D=d, BT=bt, num_warps=4, **pdl(q))
    return out
