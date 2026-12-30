"""Backend for models whose attention is ``rel_bias_attention`` (Inkling 2).

The attention math lives in the op (``attention/rel_bias_attention.py``); this backend
owns its per-batch index tables, one per window size in the layout, shared by every
(layer, loop) visit. Eager batches build them in ``init_forward_metadata``; decode
CUDA graphs and single-request prefill graphs keep them in static buffers rewritten
before each replay; a mixed graph (a prompt's rows, then one-token rows) has the prompt's
tables in buffers of its own and the one-token rows' in the decode graphs'; chunk graphs
(several requests, any prefixes) have buffers of their own too. Without the Triton path
(CPU, reference ops) the op needs no tables and none are built.
"""

from __future__ import annotations

import functools
from itertools import accumulate

import torch

from simpleloop.attention.base import AttentionBackend, graph_index_capacity
from simpleloop.kernels import has_triton, fused_kernels_enabled
from simpleloop.utils.device import _ceil4, pad_rows


def triton_block(n: int) -> int:
    """The least power of 2 of at least ``n`` and 16 (a Triton block)."""
    return max(16, 1 << max(0, n - 1).bit_length())

# A chunk graph of n tokens keeps n + CHUNK_KV_PREFIX rows of KV indices per window: what its requests have
# cached before this forward (a prefix-cache hit, the earlier chunks of a long prompt: two of 8192 tokens), on
# top of its own tokens. The prefill kernels copy only the rows a replay uses (``gather_kv_rows``): the
# capacity costs memory (16 MB per 8192 rows for K and V), not time.
CHUNK_KV_PREFIX = 16384


class RelBiasAttnBackend(AttentionBackend):
    supports_cuda_graph = True
    supports_prefill_graph = True
    supports_mixed_graph = True  # (the prefill kernel on the prompt's rows, the decode kernel on the others)

    def __init__(self, runner):
        self.device = runner.device
        self.dummy_row = runner.req_to_token_pool.dummy_row
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.windows = sorted({s.sliding_window for s in runner.cache_layout.slots}, key=lambda w: (w is not None, w or 0))
        self.tables = {w: runner.table_for_window(w) for w in self.windows}
        self.runner = runner  # (a mixed-stage forward's pass offsets: ``window_family``)
        self.enabled = runner.device.type == "cuda" and has_triton()

    @functools.cached_property
    def window_family(self) -> dict:
        """The KV family of each window: a mixed-stage forward's pass offsets (``_build``'s passes)."""
        return {w: self.runner.family_of_window(w) for w in self.windows}

    # A table build's small arrays (per window: request rows, key starts, key counts, index offsets, query positions,
    # then the key and query offsets, bs + 1 each) go to the device as one block, ``TABLE_ROWS`` rows per window of
    # ``_ceil4(bs + 1)`` entries (16-byte aligned rows: the kernels reading them specialize on pointer alignment), one
    # pinned host tensor and one copy. A copy per array into a slice of a static buffer is an H2D copy and a strided
    # copy kernel each: Inkling 2 Mini's two windows made eight small GPU operations before every decode replay, and
    # as many host-side tensor builds (B200, 8 x 32k decode: 10 operations before the fills -> 1). A build with
    # passes (a mixed-stage forward) has one row more per window: the requests' pass offsets (``PASS_ROW``).
    TABLE_ROWS = 7
    PASS_ROW = TABLE_ROWS

    def _staged(self, bs: int, rows: int = TABLE_ROWS) -> int:
        """Entries of the staged block of a ``bs``-request build (``_build``) of ``rows`` rows per window."""
        return len(self.windows) * rows * _ceil4(bs + 1)

    def _build(self, req_idx, seq_lens, ext_lens, out: dict | None = None, passes: list[int] | None = None) -> dict:
        """The index tables of every window. ``passes``: each request's loop pass in a mixed-stage forward, whose
        keys are then read from that pass's block of the stacked slots (``ForwardBatch.pass_offsets``)."""
        from simpleloop.kernels.triton_ops import fill_kv_indices

        bs = len(seq_lens)
        prefix = [s - e for s, e in zip(seq_lens, ext_lens)]
        q_indptr = [0, *accumulate(ext_lens)]
        k = self.TABLE_ROWS + (passes is not None)
        rows, max_lens, totals = [], [], []
        for w in self.windows:
            starts = [0] * bs if w is None else [max(0, p - w + 1) for p in prefix]
            lens = [s - st for s, st in zip(seq_lens, starts)]
            kv_indptr = [0, *accumulate(lens)]
            rows += [req_idx, starts, lens, kv_indptr[:-1], prefix, kv_indptr, q_indptr]  # (TABLE_ROWS)
            if passes is not None:  # (row PASS_ROW)
                rows.append([self.runner.kv_pool.pass_offset(p, self.window_family[w]) for p in passes])
            max_lens.append(max(lens, default=0))
            totals.append(kv_indptr[-1])
        width = _ceil4(bs + 1)
        host = torch.tensor(pad_rows(rows, 4), dtype=torch.int32, pin_memory=self.device.type == "cuda")
        if out is None:
            staged = host.to(self.device, non_blocking=True)
        else:  # (the views depend on bs only: a graph's replays rewrite what its capture read)
            staged = out["staged"][: self._staged(bs, k)].view(len(rows), width)
            staged.copy_(host, non_blocking=True)
        tables = {}
        for i, w in enumerate(self.windows):
            m = staged[i * k : (i + 1) * k]
            kv_indices = (torch.empty(totals[i], dtype=torch.int32, device=self.device) if out is None
                          else out["indices"][w])
            fill_kv_indices(self.tables[w], m[0, :bs], m[1, :bs], m[2, :bs], m[3, :bs], kv_indices, max_len=max_lens[i],
                            offsets=m[self.PASS_ROW, :bs] if passes is not None else None)
            tables[w] = dict(kv_indices=kv_indices, kv_indptr=m[5, : bs + 1], kv_pos0=m[1, :bs], q_indptr=m[6, : bs + 1],
                             q_pos0=m[4, :bs], max_q_len=max(ext_lens))
        return tables

    def _table_state(self, max_bs: int, rows: dict) -> dict:
        """Static tables for builds of up to ``max_bs`` requests (with passes or not): the staged block and ``rows[w]``
        index entries."""
        return {"staged": torch.zeros(self._staged(max_bs, self.TABLE_ROWS + 1), dtype=torch.int32, device=self.device),
                "indices": {w: torch.zeros(rows[w], dtype=torch.int32, device=self.device) for w in self.windows}}

    def init_forward_metadata(self, fb) -> None:
        if self.enabled and fused_kernels_enabled():
            fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, passes=fb.passes)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("models on this backend call rel_bias_attention directly")

    # ------------------------------------------------------------- CUDA graph
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        self.cg_capacity = {w: graph_index_capacity(max_bs, max_context_len, w) for w in self.windows}
        self.cg_max_bs = max_bs
        self.cg_max_len = {w: max_context_len if w is None else min(w, max_context_len) for w in self.windows}
        self.cg = self._table_state(max_bs, {w: self.cg_capacity[w] + max_bs for w in self.windows})

    def device_decode_tables(self, rows: torch.Tensor, positions: torch.Tensor, passes: torch.Tensor | None = None,
                             tables: dict | None = None) -> dict:
        """The tables of a graph of one-token rows built by kernels inside it (``triton_ops.decode_index_tables``), from
        its static inputs (device: request rows, positions, loop passes), into the static tables ``tables`` (None: the
        decode graphs'): the values ``_build`` writes for the same rows (``init_forward_metadata_replay_cuda_graph``),
        with nothing built on the host before a replay. A stage step replays a graph per part of each pass (about 11 in
        a step of 5 passes): the host build of each was most of the step's launch (B200, TML: 0.16-0.36 ms of a replay's
        0.22-0.50 at 4-256 requests; a stage step's launch 4.0 -> 2.1 ms of host time at 4). Returns the attention
        metadata, as the capture's (``init_forward_metadata_capture_cuda_graph``)."""
        from simpleloop.kernels.triton_ops import decode_index_tables

        out = tables or self.cg
        bs = rows.shape[0]
        k = self.TABLE_ROWS + (passes is not None)
        staged = out["staged"][: self._staged(bs, k)].view(len(self.windows) * k, _ceil4(bs + 1))
        block_b = triton_block(self.cg_max_bs)
        res = {}
        for i, w in enumerate(self.windows):
            decode_index_tables(self.tables[w], rows, positions, passes, staged, out["indices"][w], i * k, w,
                                self.runner.kv_pool.pass_rows[self.window_family[w]] if passes is not None else 0,
                                self.cg_max_len[w], block_b)
            m = staged[i * k : (i + 1) * k]
            res[w] = dict(kv_indices=out["indices"][w], kv_indptr=m[5, : bs + 1], kv_pos0=m[1, :bs],
                          q_indptr=m[6, : bs + 1], q_pos0=m[4, :bs], max_q_len=1)
        return res

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        return None not in self.cg_capacity or sum(seq_lens) <= self.cg_capacity[None]

    def init_forward_metadata_capture_cuda_graph(self, fb, tables: dict | None = None) -> None:
        """``tables``: static tables of another graph family (``stage_side_tables``) in place of the decode graphs'."""
        fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=tables or self.cg,
                                       passes=fb.passes)

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int],
                                                passes: list[int] | None = None, tables: dict | None = None) -> None:
        """``passes``: a stage graph's loop pass (``model_executor/stage_graph.py``), captured with passes too;
        ``tables``: as in the capture."""
        self._build(req_pool_indices, seq_lens, [1] * bs, out=tables or self.cg, passes=passes)

    def stage_side_tables(self) -> dict:
        """Static tables of the decode graphs' capacity for the stage graphs of the side stream, which run beside
        the decode graphs' family (``model_executor/stage_graph.py``)."""
        return self._table_state(self.cg_max_bs, {w: self.cg_capacity[w] + self.cg_max_bs for w in self.windows})

    # ------------------------------------------------ single-request prefill graphs
    def init_prefill_graph_state(self, max_tokens: int) -> None:
        # a fresh prompt has no prefix: every window's table is the prompt's n slots
        self.pg = self._table_state(1, {w: max_tokens for w in self.windows})

    def init_forward_metadata_capture_prefill_graph(self, fb) -> None:
        fb.attn_metadata = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=self.pg)

    def init_forward_metadata_replay_prefill_graph(self, n: int, row: int) -> None:
        self._build([row], [n], [n], out=self.pg)

    # ------------------------------------------------------------ mixed graphs
    def init_mixed_graph_state(self, max_tokens: int) -> None:
        """The prompt part's tables of the mixed graphs: buffers of their own (a prefill graph
        may be rewritten for another prompt meanwhile), for a chunk of up to ``max_tokens``
        tokens behind as many of the prompt's earlier ones (a windowed table holds less)."""
        self.mx_capacity = 2 * max_tokens  # (a prefix of up to max_tokens, then a chunk padded to its bucket)
        self.mx = self._table_state(1, {w: self.mx_capacity for w in self.windows})

    def mixed_graph_fits(self, n: int, seq_lens: list[int], prefix: int = 0) -> bool:
        return prefix + n <= self.mx_capacity and self.cuda_graph_fits(seq_lens)

    def init_forward_metadata_capture_mixed_graph(self, fb) -> None:
        """Per window ``{"mixed": (n, prefill tables, decode tables)}``: the model runs the
        prefill kernel on the prompt's n rows and the decode kernel on the rest."""
        n, m = fb.mixed_split
        pre = self._build(fb.req_pool_indices[:1], [n], [n], out=self.mx)
        dec = self._build(fb.req_pool_indices[1:], fb.seq_lens[1:], [1] * m, out=self.cg)
        fb.attn_metadata = {w: {"mixed": (n, pre[w], dec[w])} for w in self.windows}

    def init_forward_metadata_replay_mixed_graph(self, n: int, row: int, m: int, req_pool_indices: list[int],
                                                 seq_lens: list[int], prefix: int = 0) -> None:
        self._build([row], [prefix + n], [n], out=self.mx)
        self._build(req_pool_indices, seq_lens, [1] * m, out=self.cg)

    # ------------------- chunk graphs (b requests, n tokens in all, any prefixes; model_executor/chunk_graph.py)
    # The tables hold b + 1 requests: the batch's, empty ones up to b, then the padding tokens as a request of
    # their own on the reserved row (positions 0, 1, ...; KV in the reserved slot), so that every row of the forward
    # is a query of some request and holds finite values. The prefill kernels' request count (b + 1) and query
    # bound (n) are the graph's; programs of empty requests and query blocks past a request's last return at once.
    # Each window's index table has a static capacity (``chunk_kv_rows``); ``kv_rows`` in the tables tells the
    # kernels so (they copy only the rows the replay's requests have).
    supports_chunk_graph = True
    chunk_graph_pad_request = True

    @staticmethod
    def chunk_kv_rows(n: int) -> int:
        return n + CHUNK_KV_PREFIX

    def init_chunk_graph_state(self, max_tokens: int, max_reqs: int) -> None:
        self.ch = self._table_state(max_reqs + 1, {w: self.chunk_kv_rows(max_tokens) for w in self.windows})  # (+ the padding request)

    def chunk_graph_fits(self, seq_lens: list[int], extend_lens: list[int], n: int) -> bool:
        """The batch's KV rows, the padding request's included, fit the index tables of the n-token graph."""
        pad, cap = n - sum(extend_lens), self.chunk_kv_rows(n)
        for w in self.windows:
            rows = pad + sum(s if w is None else s - max(0, s - e - w + 1) for s, e in zip(seq_lens, extend_lens))
            if rows > cap:
                return False
        return True

    def init_forward_metadata_capture_chunk_graph(self, fb) -> None:
        """``fb``: the capture batch, its b + 1 requests (the padding request included)."""
        n = fb.num_tokens
        tables = self._build(fb.req_pool_indices, fb.seq_lens, fb.extend_lens, out=self.ch)
        rows = self.chunk_kv_rows(n)
        fb.attn_metadata = {w: dict(t, kv_indices=self.ch["indices"][w][:rows], max_q_len=n, kv_rows=rows)
                            for w, t in tables.items()}

    def init_forward_metadata_replay_chunk_graph(self, n: int, b: int, req_pool_indices: list[int], seq_lens: list[int],
                                                 extend_lens: list[int]) -> None:
        """The (n, b) chunk graph's tables: the k requests (``req_pool_indices`` / ``seq_lens``, KV after the forward /
        ``extend_lens``), b - k empty ones, then the padding request of the n - sum(extend_lens) padding tokens."""
        k, pad = len(req_pool_indices), n - sum(extend_lens)
        self._build(list(req_pool_indices) + [self.dummy_row] * (b - k + 1), list(seq_lens) + [0] * (b - k) + [pad],
                    list(extend_lens) + [0] * (b - k) + [pad], out=self.ch)
