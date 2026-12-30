"""FlashInfer trtllm-gen attention (sm100) over the paged KV pool.

* Needs the paged allocator (``page_size`` 16/32/64/128; 64 by default, as vLLM and SGLang
  use on Blackwell). The token-major pool ``[tokens, Hkv, D]`` is viewed as
  ``[pages, P, Hkv, D]`` (NHD) without a copy, and a request's page table is its
  ``req_to_token`` row sampled at every P-th position, divided by P. One table per batch
  serves every (layer, loop) visit; sliding windows are a kernel argument.
* Decode: ``trtllm_batch_decode_with_kv_cache`` (split-KV across CTAs inside one kernel,
  PDL). Prefill, chunked prefill and verify: ``trtllm_batch_context_with_kv_cache``.
* Decode CUDA graphs: page table and KV lengths live in static buffers rewritten before
  each replay; the kernels' ``max_seq_len`` bound is fixed per graph (``graph_max_seq_len``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import torch

from simpleloop.attention.base import AttentionBackend, mixed_attn_mode
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.kernels import has_triton
from simpleloop.utils.device import copy_h2d, h2d, pad_rows

_WORKSPACE_BYTES = 512 << 20
# The KV bound the CUDA graphs' kernels are captured with (``max_seq_len``): trtllm-gen picks its decode kernel's
# configuration from it (KV splits, tile, reduction), so it is kept at 131072 when the context is longer (round 8:
# Dory's 262144 cost its short decode 0.5-1%). A decode step with a request past it replays a graph of its own, bound
# by the context length and captured on first use (``long_graph``); eagerly it took 20x the time (Dory, 256k: 98.6
# against 5.4 ms). Prefill, mixed and chunk graphs keep the bound (a longer request's forward is eager).
GRAPH_MAX_SEQ_LEN = 1 << 17
# Query rows one CTA of the context kernels takes, counted from each request's first query (the Q256 kernels: two
# tiles of 128); the kept-row calls of a pruned final layer run each request's last such block (``forward_kept``).
CONTEXT_Q_STEP = 256


@dataclass(eq=False)
class _Meta:
    decode: bool
    block_tables: list  # per KV family: [B, pages] int32
    seq_lens: torch.Tensor  # [B] int32, KV length including this forward
    max_kv: int
    cu_q: torch.Tensor | None = None  # [B + 1] int32 (extend)
    cu_kv: torch.Tensor | None = None  # [B + 1] int32 (extend)
    max_q: int = 1
    # a prefill graph that may replay beside decode graphs: scratch memory and split-KV
    # semaphores of its own (None: the backend's)
    workspace: torch.Tensor | None = None
    counters: torch.Tensor | None = None
@dataclass(eq=False)
class _Mixed:
    """A mixed step run as two calls: the fresh prompt's first ``n`` rows on the context
    kernel, the one-token rows after them on the decode kernel."""

    n: int
    prefill: _Meta
    decode: _Meta


class TrtllmAttnBackend(AttentionBackend):
    supports_cuda_graph = True
    supports_prefill_graph = True
    supports_extend_graph = True
    supports_mixed_graph = True
    # the context kernel pays 0.1-0.2 ms per one-token sequence: at 24 decode rows one ragged call costs a
    # 1000-token prompt 3.0-4.7 ms over its prefill (B200, Dory / Nanbeige), two calls 1.4-1.8; at 96, 11-18 against 3-4
    mixed_attn = "split"
    # the pruned final layer attends for the kept rows' query blocks alone (``forward_kept``): set by the engine's
    # start-up check (``kept_rows_exact``, ``ModelRunner._check_prune_attention``)
    kept_rows_attention = False

    def __init__(self, runner):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache

        self._decode = trtllm_batch_decode_with_kv_cache
        self._context = trtllm_batch_context_with_kv_cache
        self.device = runner.device
        self.page = runner.page_size
        self.req_to_token = runner.req_to_token_pool.req_to_token
        pool = runner.kv_pool

        def paged(b: torch.Tensor) -> torch.Tensor:  # pools of different KV families differ in size
            assert b.shape[0] % self.page == 0, "pool rows must be whole pages"
            return b.view(b.shape[0] // self.page, self.page, *b.shape[1:])

        self.k_cache = [paged(b) for b in pool.k_buffers]
        self.v_cache = [paged(b) for b in pool.v_buffers]
        self.windows = [s.sliding_window for s in runner.cache_layout.slots]
        # one page table per KV family (a windowed family's pages live in its own pool)
        self.tables = runner.req_to_token_pool.tables
        self.slot_family = [runner.slot_family.get(i, 0) for i in range(runner.cache_layout.num_slots)]
        self.workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
        # Multi-CTA split-KV semaphores, zeroed once: the kernels reset them after each launch.
        # Without it FlashInfer allocates and zeroes a fresh buffer per call (a memset node per
        # visit inside the decode graphs, which also breaks the PDL chain between kernels).
        from simpleloop.layers.attention import LoopAttention

        self.heads = max((m.num_heads for m in runner.model.modules() if isinstance(m, LoopAttention)), default=1)
        max_reqs = getattr(getattr(runner, "args", None), "max_running_requests", 256)
        self.counters = self._counters(max_reqs + 1)
        # (the graphs' KV bound, which also picks trtllm-gen's kernel configuration: see GRAPH_MAX_SEQ_LEN)
        self.graph_max_seq_len = min(runner.max_context_len, GRAPH_MAX_SEQ_LEN)
        # decode graphs of the requests past it: bound by the context length, captured on first use (``long_graph``)
        self.long_graph_seq_len = runner.max_context_len if runner.max_context_len > self.graph_max_seq_len else None
        self.capturing_long = False

    def _counters(self, batch: int) -> torch.Tensor:
        """Zeroed split-KV semaphores for forwards of up to ``batch`` requests (a counter per
        request and head, at least one per SM)."""
        sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        n_sem = max(batch * self.heads, sms)
        return torch.zeros(-(-n_sem // 8) * 8 * 4, dtype=torch.uint8, device=self.device)

    # ------------------------------------------------------------- metadata
    def _block_tables(self, req_idx: list[int], max_len: int, out: list | None = None) -> list:
        width = -(-max_len // self.page)
        rows = h2d(req_idx, torch.int64, self.device)
        result = []
        for g, table in enumerate(self.tables):
            pages = (table[rows, : width * self.page : self.page] // self.page).to(torch.int32)
            if out is None:
                result.append(pages)
            else:
                out[g][: len(req_idx), :width].copy_(pages)
                result.append(out[g])
        return result

    def init_forward_metadata(self, fb) -> None:
        dev = self.device
        md = _Meta(
            decode=fb.forward_mode == ForwardMode.DECODE,
            block_tables=self._block_tables(fb.req_pool_indices, max(fb.seq_lens)),
            seq_lens=h2d(fb.seq_lens, torch.int32, dev),
            max_kv=max(fb.seq_lens),
        )
        if not md.decode:
            md.cu_q = h2d([0, *accumulate(fb.extend_lens)], torch.int32, dev)
            md.cu_kv = h2d([0, *accumulate(fb.seq_lens)], torch.int32, dev)
            md.max_q = max(fb.extend_lens)
        fb.attn_metadata = md

    # -------------------------------------------------------------- forward
    def forward(self, q, k, v, layer, fb, slot, save_kv):
        if save_kv:
            fb.kv_pool.set_kv(
                slot, fb.loc_of_slot(slot),
                k.view(-1, layer.num_kv_heads, layer.head_dim), v.view(-1, layer.num_kv_heads, layer.v_head_dim),
            )
        md = fb.attn_metadata
        qh = q.view(-1, layer.num_heads, layer.head_dim)
        if isinstance(md, _Mixed):
            out = torch.cat([self._attend(qh[: md.n], md.prefill, 1, layer, slot),
                             self._attend(qh[md.n :], md.decode, fb.batch_size - 1, layer, slot)])
        else:
            out = self._attend(qh, md, fb.batch_size, layer, slot)
        return out.reshape(-1, layer.num_heads * layer.v_head_dim)

    def _attend(self, qh, md: _Meta, batch_size: int, layer, slot: int) -> torch.Tensor:
        w = self.windows[slot]
        window_left = -1 if w is None else w - 1
        kv = (self.k_cache[slot], self.v_cache[slot])
        block_tables = md.block_tables[self.slot_family[slot]]
        if md.decode:
            return self._decode(
                qh, kv, self.workspace, block_tables, md.seq_lens, md.max_kv,
                bmm1_scale=layer.scaling, bmm2_scale=1.0, window_left=window_left, kv_layout="NHD",
                multi_ctas_kv_counter_buffer=self.counters,
            )
        return self._context(
            qh, kv, self.workspace if md.workspace is None else md.workspace, block_tables, md.seq_lens,
            md.max_q, md.max_kv, layer.scaling, 1.0,
            batch_size, md.cu_q, md.cu_kv, window_left=window_left, kv_layout="NHD",
            multi_ctas_kv_counter_buffer=self.counters if md.counters is None else md.counters,
        )

    # ------------------------------------------------ kept rows (prune.py)
    def forward_kept(self, q, k, v, layer, fb, slot, save_kv):
        """The pruned final layer's attention (``fb.keep_rows``: each request's last row, ``ModelRunner.forward``):
        every row's K/V is written, and the context kernel runs on each request's last block of
        ``CONTEXT_Q_STEP`` queries alone (counted from its first query: the rows one CTA of the whole forward's
        call takes, with the same KV lengths and pages); the last row of each block is returned. A query row's
        bits do not depend on the call's other queries (``kept_rows_exact``, checked at start-up). B200,
        Nanbeige's heads, 16,384 queries behind 114,688 cached tokens: 39.0 ms for the whole call, 2.0 for the
        block."""
        md = fb.attn_metadata
        # (causal full attention only: the start-up check covers that kernel, not the windowed ones)
        if not (self.kept_rows_attention and isinstance(md, _Meta) and not md.decode and self.windows[slot] is None
                and fb.keep_rows.shape[0] == fb.batch_size):
            return super().forward_kept(q, k, v, layer, fb, slot, save_kv)
        if save_kv:
            fb.kv_pool.set_kv(
                slot, fb.loc_of_slot(slot),
                k.view(-1, layer.num_kv_heads, layer.head_dim), v.view(-1, layer.num_kv_heads, layer.v_head_dim),
            )
        sub, rows, pick = self._kept_meta(fb, md)
        qh = q.view(-1, layer.num_heads, layer.head_dim).index_select(0, rows)
        out = self._attend(qh, sub, fb.batch_size, layer, slot)
        return out.index_select(0, pick).reshape(-1, layer.num_heads * layer.v_head_dim)

    def _kept_meta(self, fb, md: _Meta):
        """(metadata, query rows, the kept row's index among them per request) of ``forward_kept``, once per
        forward: the same page tables, KV lengths and KV bound as the forward's own calls."""
        got = fb.scratch.get("trtllm_kept")
        if got is None:
            step = CONTEXT_Q_STEP
            firsts = [(n - 1) // step * step for n in fb.extend_lens]
            lens = [n - f for n, f in zip(fb.extend_lens, firsts)]
            rows = [s + i for s, f, n in zip(fb.extend_start_loc, firsts, fb.extend_lens) for i in range(f, n)]
            cu = [0, *accumulate(lens)]
            idx = h2d(rows + cu[1:], torch.int64, self.device)  # (one copy: the rows, then each block's end)
            sub = _Meta(decode=False, block_tables=md.block_tables, seq_lens=md.seq_lens, max_kv=md.max_kv,
                        cu_q=h2d(cu, torch.int32, self.device), cu_kv=md.cu_kv, max_q=max(lens),
                        workspace=md.workspace, counters=md.counters)
            got = fb.scratch["trtllm_kept"] = (sub, idx[: len(rows)], idx[len(rows):] - 1)
        return got

    # ----------------------------------------------------------- CUDA graph
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        width = -(-max_context_len // self.page)
        self.cg_block_tables = [torch.zeros(max_bs, width, dtype=torch.int32, device=self.device) for _ in self.tables]
        self.cg_seq_lens = torch.ones(max_bs, dtype=torch.int32, device=self.device)
        # an extend graph can have more slots than requests run (a prompt of several slots in a
        # verification forward): the kernels want a counter per slot and head. Before any capture.
        need = self._counters(max_bs + 1)
        if need.numel() > self.counters.numel():
            self.counters = need

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        return max(seq_lens) <= min(self.graph_max_seq_len, self.cg_block_tables[0].shape[1] * self.page)

    def long_graph(self, seq_lens: list[int]) -> bool:
        """Whether a decode batch past the graphs' KV bound fits the long-context decode graphs (``CudaGraphRunner``
        captures them on first use, with ``capturing_long`` set): their kernels are bound by the context length."""
        return (self.long_graph_seq_len is not None and self.graph_max_seq_len < max(seq_lens)
                <= min(self.long_graph_seq_len, self.cg_block_tables[0].shape[1] * self.page))

    def init_forward_metadata_capture_cuda_graph(self, fb) -> None:
        assert fb.forward_mode == ForwardMode.DECODE
        bs = fb.batch_size
        self.init_forward_metadata_replay_cuda_graph(bs, fb.req_pool_indices, fb.seq_lens)
        bound = self.long_graph_seq_len if self.capturing_long else self.graph_max_seq_len
        fb.attn_metadata = _Meta(True, [t[:bs] for t in self.cg_block_tables], self.cg_seq_lens[:bs], bound)

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        if self.device.type == "cuda" and has_triton():
            from simpleloop.kernels import decode_tables

            if decode_tables.ON:
                # the rows and lengths in one copy (rows of an even length: the second starts 16-byte aligned), the
                # tables and lengths by one kernel per KV family (``kernels/decode_tables.py``)
                packed = h2d(pad_rows([req_pool_indices, seq_lens], 2), torch.int64, self.device)
                decode_tables.write_decode_tables(packed[0, :bs], packed[1, :bs], self.tables, self.page,
                                                  -(-max(seq_lens) // self.page), self.cg_block_tables, self.cg_seq_lens)
                return
        self._block_tables(req_pool_indices, max(seq_lens), out=self.cg_block_tables)
        copy_h2d(self.cg_seq_lens[:bs], seq_lens, torch.int32)

    # ------------------- depth graphs (decode batches that mix depths, model_executor/depth_graph.py)
    # The decode graphs' tables; for every loop after the first, KV lengths of its own, in which a
    # row whose request has stopped reads one key: it runs on, masked, and its attention costs
    # nothing much (what the eager prefix views leave out).
    depth_graph_warm_free = True  # (the per-loop metadata are rows of one tensor: nothing to set up at a first run)

    def init_depth_graph_state(self, max_bs: int, max_depth: int) -> None:
        stride = -(-max_bs // 16) * 16  # (rows 16-byte aligned, as DepthGraphs' own buffers)
        self.dg_seq_lens = torch.ones(max_depth, stride, dtype=torch.int32, device=self.device)

    def init_forward_metadata_capture_depth_graph(self, fb, depth: int) -> list:
        """Sets the loop-0 metadata on ``fb`` (the decode graph's) and returns that of loops 1 .. depth - 1."""
        self.init_forward_metadata_capture_cuda_graph(fb)
        md = fb.attn_metadata
        return [_Meta(True, md.block_tables, self.dg_seq_lens[r, : fb.batch_size], md.max_kv) for r in range(1, depth)]

    def init_forward_metadata_replay_depth_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int],
                                                 depths: list[int], depth: int) -> None:
        """``depth``: the graph's, which may be deeper than every row's (``DepthGraphs.stand_in``: its later loops read one
        key for every row)."""
        self.init_forward_metadata_replay_cuda_graph(bs, req_pool_indices, seq_lens)
        rows = [[s if d > r else 1 for s, d in zip(seq_lens, depths)] for r in range(1, depth)]
        copy_h2d(self.dg_seq_lens[1 : 1 + len(rows), :bs], rows, torch.int32)

    # ------------------------------------------------ single-request prefill graphs
    def init_prefill_graph_state(self, max_tokens: int) -> None:
        dev = self.device
        self.pg_block_tables = [torch.zeros(1, -(-max_tokens // self.page), dtype=torch.int32, device=dev) for _ in self.tables]
        self.pg_seq_lens = torch.ones(1, dtype=torch.int32, device=dev)
        self.pg_cu = torch.zeros(2, 2, dtype=torch.int32, device=dev)  # rows: cu_seq_lens_q, cu_seq_lens_kv
        # side-stream prefill: a prefill graph may replay beside a decode graph, which must not
        # share the kernels' scratch buffer or their split-KV semaphores
        self.pg_workspace = self.pg_counters = None
        if getattr(self, "prefill_graph_own_workspace", False):
            self.pg_workspace = torch.zeros(_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
            self.pg_counters = torch.zeros_like(self.counters)

    def init_forward_metadata_capture_prefill_graph(self, fb) -> None:
        n = fb.num_tokens
        self.init_forward_metadata_replay_prefill_graph(n, fb.req_pool_indices[0])
        fb.attn_metadata = _Meta(
            decode=False, block_tables=[t[:, : -(-n // self.page)] for t in self.pg_block_tables], seq_lens=self.pg_seq_lens,
            max_kv=n, cu_q=self.pg_cu[0], cu_kv=self.pg_cu[1], max_q=n,
            workspace=self.pg_workspace, counters=self.pg_counters,
        )

    def init_forward_metadata_replay_prefill_graph(self, n: int, row: int) -> None:
        self._block_tables([row], n, out=self.pg_block_tables)
        copy_h2d(self.pg_seq_lens, [n], torch.int32)
        copy_h2d(self.pg_cu, [[0, n], [0, n]], torch.int32)

    # ------------------------------------------- extend graphs (bs requests x n tokens)
    def extend_graph_fits(self, bs: int, seq_lens: list[int]) -> bool:
        return bs <= self.cg_seq_lens.shape[0] and self.cuda_graph_fits(seq_lens)

    def init_forward_metadata_capture_extend_graph(self, fb) -> None:
        """Page tables and KV lengths live in the decode graphs' buffers; the cumulative
        query / KV lengths of (bs, n) get buffers of their own."""
        bs, n = fb.batch_size, fb.extend_lens[0]
        if not hasattr(self, "eg_cu"):
            self.eg_cu: dict[tuple[int, int], torch.Tensor] = {}
        if (bs, n) not in self.eg_cu:
            self.eg_cu[(bs, n)] = torch.zeros(2, bs + 1, dtype=torch.int32, device=self.device)
        self.init_forward_metadata_replay_extend_graph(bs, n, fb.req_pool_indices, fb.seq_lens)
        cu = self.eg_cu[(bs, n)]
        fb.attn_metadata = _Meta(
            decode=False, block_tables=[t[:bs] for t in self.cg_block_tables], seq_lens=self.cg_seq_lens[:bs],
            max_kv=self.graph_max_seq_len, cu_q=cu[0], cu_kv=cu[1], max_q=n,
        )

    def init_forward_metadata_replay_extend_graph(self, bs: int, n: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        self._block_tables(req_pool_indices, max(seq_lens), out=self.cg_block_tables)
        copy_h2d(self.cg_seq_lens[:bs], seq_lens, torch.int32)
        copy_h2d(self.eg_cu[(bs, n)], [list(range(0, (bs + 1) * n, n)), [0, *accumulate(seq_lens)]], torch.int32)

    # ------------------------- mixed graphs (a fresh prompt of n tokens + m one-token rows)
    # Static state of their own for the prompt (a side-stream prefill graph may replay on the
    # prefill graphs' buffers meanwhile); the decode rows use the decode graphs' buffers.
    def mixed_graph_fits(self, n: int, seq_lens: list[int], prefix: int = 0) -> bool:
        return self.cuda_graph_fits([prefix + n, *seq_lens])

    def init_mixed_graph_state(self, max_tokens: int) -> None:
        self.mx_mode = mixed_attn_mode(self.mixed_attn)
        self.mx_cu: dict[tuple[int, int], torch.Tensor] = {}
        dev, width = self.device, self.cg_block_tables[0].shape[1]
        # split: the prompt's row (the whole table: its chunk may sit behind a prefix);
        # one call: a table for the prompt's row and the decode rows
        rows = 1 if self.mx_mode == "split" else self.cg_block_tables[0].shape[0] + 1
        self.mx_block_tables = [torch.zeros(rows, width, dtype=torch.int32, device=dev) for _ in self.tables]
        self.mx_seq_lens = torch.ones(rows, dtype=torch.int32, device=dev)

    def _mixed_state(self, n: int, m: int) -> None:
        if (n, m) not in self.mx_cu:
            cols = 2 if self.mx_mode == "split" else m + 2
            self.mx_cu[(n, m)] = torch.zeros(2, cols, dtype=torch.int32, device=self.device)

    def init_forward_metadata_capture_mixed_graph(self, fb) -> None:
        n, m = fb.mixed_split
        self._mixed_state(n, m)
        self.init_forward_metadata_replay_mixed_graph(n, fb.req_pool_indices[0], m, fb.req_pool_indices[1:], fb.seq_lens[1:])
        cu = self.mx_cu[(n, m)]
        if self.mx_mode == "split":
            # (the whole table and the graphs' KV bound: the prompt's chunk may sit behind a prefix)
            pre = _Meta(decode=False, block_tables=self.mx_block_tables, seq_lens=self.mx_seq_lens,
                        max_kv=self.graph_max_seq_len, cu_q=cu[0], cu_kv=cu[1], max_q=n)
            dec = _Meta(True, [t[:m] for t in self.cg_block_tables], self.cg_seq_lens[:m], self.graph_max_seq_len)
            fb.attn_metadata = _Mixed(n, pre, dec)
        else:
            fb.attn_metadata = _Meta(
                decode=False, block_tables=[t[: m + 1] for t in self.mx_block_tables], seq_lens=self.mx_seq_lens[: m + 1],
                max_kv=self.graph_max_seq_len, cu_q=cu[0], cu_kv=cu[1], max_q=n,
            )

    # ------------------- chunk graphs (b requests, n tokens in all, any prefixes; model_executor/chunk_graph.py)
    # The context kernel's request count and query bound are the graph's (b, and n: the longest request is
    # not known when it is captured); unused requests have no query and no KV. Measured at IQuest's TP=4 heads,
    # 8 requests of 1024 tokens: 37 us exact against 52 us so (empty CTAs of the larger grid), equal outputs.
    supports_chunk_graph = True

    def init_chunk_graph_state(self, max_tokens: int, max_reqs: int) -> None:
        dev, width = self.device, self.cg_block_tables[0].shape[1]
        self.ch_block_tables = [torch.zeros(max_reqs, width, dtype=torch.int32, device=dev) for _ in self.tables]
        self.ch_seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=dev)
        self.ch_cu: dict[int, torch.Tensor] = {}  # per request count: cumulative query / KV lengths

    def chunk_graph_fits(self, seq_lens: list[int], extend_lens: list[int] | None = None, n: int | None = None) -> bool:
        return max(seq_lens) <= min(self.graph_max_seq_len, self.ch_block_tables[0].shape[1] * self.page)

    def init_forward_metadata_capture_chunk_graph(self, fb) -> None:
        n, b = fb.num_tokens, fb.batch_size
        if b not in self.ch_cu:
            self.ch_cu[b] = torch.zeros(2, b + 1, dtype=torch.int32, device=self.device)
        self.init_forward_metadata_replay_chunk_graph(n, b, fb.req_pool_indices, fb.seq_lens, fb.extend_lens)
        cu = self.ch_cu[b]
        fb.attn_metadata = _Meta(decode=False, block_tables=[t[:b] for t in self.ch_block_tables], seq_lens=self.ch_seq_lens[:b],
                                 max_kv=self.graph_max_seq_len, cu_q=cu[0], cu_kv=cu[1], max_q=n)

    def init_forward_metadata_replay_chunk_graph(self, n: int, b: int, req_pool_indices: list[int], seq_lens: list[int],
                                                 extend_lens: list[int]) -> None:
        """The (n, b) chunk graph's tables: ``req_pool_indices`` / ``seq_lens`` (KV after the forward) /
        ``extend_lens`` of its requests, then ``b`` less as many empty ones (the reserved row, no query, no KV)."""
        k = len(req_pool_indices)
        pad = b - k
        self._block_tables(list(req_pool_indices) + [req_pool_indices[0]] * pad, max(seq_lens), out=self.ch_block_tables)
        copy_h2d(self.ch_seq_lens[:b], list(seq_lens) + [0] * pad, torch.int32)
        cu_q, cu_kv = [0, *accumulate(extend_lens)], [0, *accumulate(seq_lens)]
        copy_h2d(self.ch_cu[b], [cu_q + [cu_q[-1]] * pad, cu_kv + [cu_kv[-1]] * pad], torch.int32)

    def init_forward_metadata_replay_mixed_graph(self, n: int, row: int, m: int, req_pool_indices: list[int],
                                                 seq_lens: list[int], prefix: int = 0) -> None:
        if self.mx_mode == "split":
            self._block_tables([row], prefix + n, out=self.mx_block_tables)
            copy_h2d(self.mx_seq_lens, [prefix + n], torch.int32)
            copy_h2d(self.mx_cu[(n, m)], [[0, n], [0, prefix + n]], torch.int32)
            self.init_forward_metadata_replay_cuda_graph(m, req_pool_indices, seq_lens)
        else:
            lens = [prefix + n, *seq_lens]
            self._block_tables([row, *req_pool_indices], max(lens), out=self.mx_block_tables)
            copy_h2d(self.mx_seq_lens[: m + 1], lens, torch.int32)
            copy_h2d(self.mx_cu[(n, m)], [[0, *range(n, n + m + 1)], [0, *accumulate(lens)]], torch.int32)


def kept_rows_exact(num_heads: int, num_kv_heads: int, head_dim: int, page: int, device,
                    lens: tuple = ((0, 4096), (8192, 3001), (300, 129), (0, 257), (1000, 1))) -> tuple[bool, str]:
    """Whether ``forward_kept``'s calls give each request's last query row the bits of the whole call on
    ``device`` (random queries, keys and values in pages of ``page`` tokens in shuffled order; requests of
    (cached prefix, new tokens) ``lens``, all in one call and each alone). Returns (ok, why not)."""
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache as context

    gen = torch.Generator(device=device).manual_seed(4321)
    bf16 = torch.bfloat16
    try:
        for cases in (list(lens), *[[c] for c in lens[:2]]):
            seq = [p + n for p, n in cases]
            pages = [-(-s // page) for s in seq]
            total = sum(pages) + 1
            kc = torch.randn(total, page, num_kv_heads, head_dim, generator=gen, device=device).to(bf16)
            vc = torch.randn(total, page, num_kv_heads, head_dim, generator=gen, device=device).to(bf16)
            order = torch.randperm(total, generator=gen, device=device).to(torch.int32)
            table = torch.zeros(len(cases), max(pages), dtype=torch.int32, device=device)
            at = 0
            for i, n in enumerate(pages):
                table[i, :n] = order[at : at + n]
                at += n
            q = torch.randn(sum(n for _, n in cases), num_heads, head_dim, generator=gen, device=device).to(bf16)
            ws = torch.zeros(_WORKSPACE_BYTES >> 2, dtype=torch.uint8, device=device)
            counters = torch.zeros(1 << 16, dtype=torch.uint8, device=device)
            seq_t = torch.tensor(seq, dtype=torch.int32, device=device)
            cu_kv = torch.tensor([0, *accumulate(seq)], dtype=torch.int32, device=device)
            extend = [n for _, n in cases]
            starts = [0, *accumulate(extend)]

            def call(qq, cu_q, max_q):
                return context(qq, (kc, vc), ws, table, seq_t, max_q, max(seq), head_dim**-0.5, 1.0, len(cases),
                               torch.tensor(cu_q, dtype=torch.int32, device=device), cu_kv, window_left=-1,
                               kv_layout="NHD", multi_ctas_kv_counter_buffer=counters)

            full = call(q, starts, max(extend))
            firsts = [(n - 1) // CONTEXT_Q_STEP * CONTEXT_Q_STEP for n in extend]
            blocks = [n - f for n, f in zip(extend, firsts)]
            rows = torch.tensor([s + i for s, f, n in zip(starts, firsts, extend) for i in range(f, n)], device=device)
            part = call(q.index_select(0, rows), [0, *accumulate(blocks)], max(blocks))
            last = torch.tensor([s - 1 for s in starts[1:]], device=device)
            pick = torch.tensor([c - 1 for c in accumulate(blocks)], device=device)
            if not torch.equal(full.index_select(0, last), part.index_select(0, pick)):
                return False, f"trtllm context kernel: the last rows of {cases} differ from the whole call's"
    except Exception as e:  # noqa: BLE001 - attend for every row where anything is missing
        return False, f"{type(e).__name__}: {e}"
    finally:
        torch.cuda.synchronize(device)
    return True, ""
