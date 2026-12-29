"""FlashInfer backend: batched paged attention over the page_size=1 KV pool (SGLang's
default backend design, adapted to loop slots).

* Every (layer, loop) visit belongs to a *group*: (q heads, kv heads, head dims,
  window, softmax scale). A batch plans each group once and every visit of that group
  reuses the plan, so a looped model plans once per batch however deep it runs.
* Slots with a sliding window get their own index table, trimmed to the window.
* Decode batches can run inside CUDA graphs: per graph batch size there is one wrapper
  per group whose index buffers are static; ``init_forward_metadata_replay_cuda_graph``
  rewrites them (outside the graph) before each replay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate

import torch

from simpleloop.attention.base import AttentionBackend, graph_index_capacity, mixed_attn_mode
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.utils.device import h2d, pinned

_WORKSPACE_BYTES = 256 << 20
# Depth graphs' per-loop decode wrappers: a decode plan takes three arrays of its padded batch size and a mask (FlashInfer's
# DecodePlan; its allocator raises if the buffer is short), far less than the 8 MB a wrapper allocates by default, and
# ``reset_workspace_buffer`` pins a host buffer of this size for each wrapper (35 batch sizes x later loops x groups:
# with 8 MB, 0.84 GB of pinned host memory for Ouro and 1.68 GB for Dory at max_loops 4)
_INT_WORKSPACE_BYTES = 1 << 20


@dataclass(frozen=True)
class _Group:
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    v_dim: int
    window: int | None  # visible tokens including self; None = full
    scale: float

    @property
    def window_left(self) -> int:
        return -1 if self.window is None else self.window - 1

    @property
    def use_tensor_cores(self) -> bool:
        return self.num_qo_heads // self.num_kv_heads >= 4


@dataclass
class _Table:
    indptr: torch.Tensor  # CPU int32 [bs + 1]
    indices: torch.Tensor  # GPU int32 [nnz] token slots


@dataclass(eq=False)
class _Meta:
    decode: bool
    tables: dict
    last_page_len: torch.Tensor  # CPU int32 ones [bs]
    qo_indptr: torch.Tensor | None = None  # CPU int32 [bs + 1]
    wrappers: dict = field(default_factory=dict)  # group -> planned wrapper
    graph: bool = False


@dataclass(eq=False)
class _Mixed:
    """A mixed step run as two calls: the fresh prompt's first ``n`` rows on a prefill
    wrapper, the one-token rows after them on the decode wrapper of their count."""

    n: int
    prefill: _Meta
    decode: _Meta


class FlashInferAttnBackend(AttentionBackend):
    supports_cuda_graph = True
    supports_prefill_graph = True
    supports_extend_graph = True
    supports_mixed_graph = True
    # by GPU (``init_mixed_graph_state``). Compute capability 10 (B200): one prefill-wrapper call over the
    # prompt and the one-token rows; a mixed step costs Dory's prompt 0.2-1.3 ms over its prefill at 8-24
    # decode rows there, against 1.4-2.5 as two calls. Below (H200) the prefill kernel pays for every
    # one-token sequence with a long context: 4.2-5.8 ms at 24 rows of 600 tokens and 18-27 ms at 72-96,
    # against 2.3-2.4 ms at 24 rows with the decode kernel on those rows.
    mixed_attn = "split"
    # the wrappers take contiguous queries: for a caller that gives its q away (``q_owned``) the
    # fused rope writes q that way (LoopAttention), which saves the copy kernel of
    # ``q.contiguous()`` on every attention visit of two or more tokens (H200, Ouro-2.6B: 2.4-2.6 us
    # of the 66 us of a layer visit over 16 rows)
    contiguous_q = True

    def __init__(self, runner):
        import flashinfer

        from simpleloop.layers.attention import LoopAttention

        self._fi = flashinfer
        self.device = runner.device
        self.dtype = runner.dtype
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)

        layout = runner.cache_layout
        self.groups: list[_Group] = []
        self.group_of: dict[tuple[int, int], int] = {}
        for m in runner.model.modules():
            if not isinstance(m, LoopAttention):
                continue
            for layer, _loop, slot in layout.visits():
                if layer != m.layer_id:
                    continue
                spec = layout.slots[slot]
                if spec.num_kv_heads != m.num_kv_heads or spec.head_dim != m.head_dim:
                    raise ValueError(f"layer {layer}: attention shape does not match KV slot {slot}")
                g = _Group(m.num_heads, spec.num_kv_heads, spec.head_dim, spec.v_dim, spec.sliding_window, m.scaling)
                if g not in self.groups:
                    self.groups.append(g)
                self.group_of[(layer, slot)] = self.groups.index(g)
        self.windows = sorted({g.window for g in self.groups}, key=lambda w: (w is not None, w or 0))
        self.tables = {w: runner.table_for_window(w) for w in self.windows}
        pool = runner.kv_pool
        self.k_cache = [b.unsqueeze(1) for b in pool.k_buffers]  # [tokens, page=1, Hkv, D]
        self.v_cache = [b.unsqueeze(1) for b in pool.v_buffers]
        self._eager: dict[tuple[bool, int], object] = {}
        self._ones_cache: dict[int, torch.Tensor] = {}
        self.cg_wrappers: dict[int, dict[int, object]] = {}
        self._graph_planned: dict[int, torch.cuda.Event] = {}  # (id of a graph's wrappers -> their last plan: _plan_graph)

    # ----------------------------------------------------------------- tables
    def _ones(self, n: int) -> torch.Tensor:
        """Pinned int32 ones (last_page_len of 1-token pages), cached per length."""
        t = self._ones_cache.get(n)
        if t is None:
            t = self._ones_cache[n] = pinned(torch.ones(n, dtype=torch.int32), torch.int32)
        return t

    def _tables(self, req_idx: list[int], seq_lens: list[int], q_starts: list[int], out: dict | None = None):
        from simpleloop.kernels.triton_ops import fill_kv_indices

        tables = {}
        for w in self.windows:
            starts = [0] * len(seq_lens) if w is None else [max(0, p - w + 1) for p in q_starts]
            lens = [s - st for s, st in zip(seq_lens, starts)]
            indptr = [0, *accumulate(lens)]
            meta = h2d([req_idx, starts, lens, indptr[:-1]], torch.int32, self.device)
            assert out is None or indptr[-1] <= out[w].numel(), (w, indptr[-1], out[w].numel())  # (the kernel writes them all)
            dst = torch.empty(indptr[-1], dtype=torch.int32, device=self.device) if out is None else out[w][: indptr[-1]]
            fill_kv_indices(self.tables[w], meta[0], meta[1], meta[2], meta[3], dst, max_len=max(lens, default=0))
            tables[w] = _Table(pinned(indptr, torch.int32), dst)
        return tables

    def init_forward_metadata(self, fb) -> None:
        fb.attn_metadata = _Meta(
            decode=fb.forward_mode == ForwardMode.DECODE,
            tables=self._tables(fb.req_pool_indices, fb.seq_lens, fb.prefix_lens),
            last_page_len=self._ones(fb.batch_size),
            qo_indptr=pinned([0, *accumulate(fb.extend_lens)], torch.int32),
        )

    # --------------------------------------------------------------- planning
    def _plan(self, wrapper, md: _Meta, gi: int) -> None:
        g, t = self.groups[gi], md.tables[self.groups[gi].window]
        common = dict(window_left=g.window_left, sm_scale=g.scale, q_data_type=self.dtype, kv_data_type=self.dtype)
        if isinstance(wrapper, self._fi.BatchDecodeWithPagedKVCacheWrapper):
            wrapper.plan(t.indptr, t.indices, md.last_page_len, g.num_qo_heads, g.num_kv_heads, g.head_dim, 1, **common)
        else:
            wrapper.plan(
                md.qo_indptr, t.indptr, t.indices, md.last_page_len, g.num_qo_heads, g.num_kv_heads, g.head_dim, 1,
                head_dim_vo=g.v_dim, causal=True, **common,
            )

    def _wrapper(self, md: _Meta, gi: int):
        """The wrapper planned for this batch; eager wrappers are shared and re-planned
        when another batch (or a depth-prefix view of one) used them in between."""
        w = md.wrappers.get(gi)
        if w is not None and (md.graph or getattr(w, "_sgl_owner", None) is md):
            return w
        g = self.groups[gi]
        as_decode = md.decode and g.v_dim == g.head_dim  # decode kernels need equal q/v dims
        w = self._eager.get((as_decode, gi))
        if w is None:
            if as_decode:
                w = self._fi.BatchDecodeWithPagedKVCacheWrapper(self.workspace, "NHD", use_tensor_cores=g.use_tensor_cores)
            else:
                w = self._fi.BatchPrefillWithPagedKVCacheWrapper(self.workspace, "NHD")
            self._eager[(as_decode, gi)] = w
        # A plan reaches the device by an asynchronous copy from a pinned buffer of the wrapper's, which the next plan
        # rewrites: wait until the device has made the previous plan's copy. Within one forward of several depths the
        # prefix views re-plan the same wrapper several times; with the device behind the host (a forward launched
        # behind another in flight) the earlier views' kernels ran on a later view's schedule (H200, base-r8, online
        # with depths 1-4: illegal memory accesses).
        if getattr(w, "_sgl_planned", None) is not None:
            w._sgl_planned.synchronize()
        self._plan(w, md, gi)
        if self.device.type == "cuda":
            w._sgl_planned = torch.cuda.Event()
            w._sgl_planned.record()
        w._sgl_owner = md
        md.wrappers[gi] = w
        return w

    # ---------------------------------------------------------------- forward
    def forward(self, q, k, v, layer, fb, slot, save_kv):
        if save_kv:
            fb.kv_pool.set_kv(
                slot,
                fb.loc_of_slot(slot),
                k.view(-1, layer.num_kv_heads, layer.head_dim),
                v.view(-1, layer.num_kv_heads, layer.v_head_dim),
            )
        md, gi = fb.attn_metadata, self.group_of[(layer.layer_id, slot)]
        qh = q.contiguous().view(-1, layer.num_heads, layer.head_dim)
        kv = (self.k_cache[slot], self.v_cache[slot])
        # The output buffer is ours, uninitialised: without one, the prefill wrapper allocates it with torch.zeros, a
        # memset of the whole output per call (H200, IQuest 16 x 1024: 480 of 84 MB, 10.9 ms on the critical path).
        # Every plan covers every row of q (eager: the extend lengths; graphs: the captured rows), and each row
        # attends to at least itself, so the kernels write all of it.
        o = qh.new_empty(qh.shape[0], layer.num_heads, layer.v_head_dim)
        if isinstance(md, _Mixed):  # (one buffer for both parts: no concatenation)
            self._wrapper(md.prefill, gi).run(qh[: md.n], kv, out=o[: md.n])
            self._wrapper(md.decode, gi).run(qh[md.n :], kv, out=o[md.n :])
        else:
            self._wrapper(md, gi).run(qh, kv, out=o)
        return o.view(-1, layer.num_heads * layer.v_head_dim)

    # ------------------------------------------------------------- CUDA graph
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        self.cg_max_bs = max_bs
        self.cg_per_request = {w: max_context_len if w is None else min(w, max_context_len) for w in self.windows}
        cap = {w: graph_index_capacity(max_bs, max_context_len, w) for w in self.windows}
        self.cg_capacity = cap
        self.cg_indices = {w: torch.zeros(cap[w] + max_bs, dtype=torch.int32, device=self.device) for w in self.windows}
        self.cg_indptr = {w: torch.zeros(max_bs + 1, dtype=torch.int32, device=self.device) for w in self.windows}
        self.cg_last_page_len = torch.ones(max_bs, dtype=torch.int32, device=self.device)

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        """Windowed tables are bounded by bs * window; the full table by its capacity."""
        return None not in self.cg_capacity or sum(seq_lens) <= self.cg_capacity[None]

    def _graph_meta(self, bs: int, req_idx: list[int], seq_lens: list[int]) -> _Meta:
        md = _Meta(
            decode=True,
            tables=self._tables(req_idx, seq_lens, [s - 1 for s in seq_lens], out=self.cg_indices),
            last_page_len=self._ones(bs),
            wrappers=self.cg_wrappers[bs],
            graph=True,
        )
        self._plan_graph(md)
        return md

    def _plan_graph(self, md: _Meta) -> None:
        """Plans a graph's wrappers (before its capture and every replay). As for the eager ones (``_wrapper``): a
        plan reaches the device by an asynchronous copy from a pinned buffer of the wrapper's, which the next plan
        rewrites, so wait until the device has made these wrappers' previous plan copies (with the device a step
        behind the host: a decode step queued behind a side-stream prefill)."""
        live = self.device.type == "cuda" and not torch.cuda.is_current_stream_capturing()
        ev = self._graph_planned.get(id(md.wrappers)) if live else None
        if ev is not None:
            ev.synchronize()
        for gi, w in md.wrappers.items():
            self._plan(w, md, gi)
        if live:
            if ev is None:
                ev = self._graph_planned[id(md.wrappers)] = torch.cuda.Event()
            ev.record()

    def init_forward_metadata_capture_cuda_graph(self, fb) -> None:
        self._decode_graph_wrappers(fb.batch_size)
        fb.attn_metadata = self._graph_meta(fb.batch_size, fb.req_pool_indices, fb.seq_lens)

    def _decode_graph_wrappers(self, bs: int) -> None:
        if bs not in self.cg_wrappers:
            wrappers = {}
            for gi, g in enumerate(self.groups):
                if g.v_dim != g.head_dim:
                    raise NotImplementedError("CUDA graphs need head_dim == v_head_dim")
                wrappers[gi] = self._fi.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace,
                    "NHD",
                    use_cuda_graph=True,
                    use_tensor_cores=g.use_tensor_cores,
                    paged_kv_indptr_buffer=self.cg_indptr[g.window][: bs + 1],
                    paged_kv_indices_buffer=self.cg_indices[g.window],
                    paged_kv_last_page_len_buffer=self.cg_last_page_len[:bs],
                )
            self.cg_wrappers[bs] = wrappers

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        self._graph_meta(bs, req_pool_indices, seq_lens)

    # ------------------- depth graphs (decode batches that mix depths, model_executor/depth_graph.py)
    # Loop 0 plans the decode graph's wrappers. Every later loop has decode wrappers planned on index
    # pointers of their own, in which a row whose request has stopped reads one key (the batch's rows are
    # sorted by depth: those rows are the last ones, and the key is one the row after the running ones
    # owns; the row's output is masked). They read the decode graphs' index tables. One int workspace per
    # (loop, KV group) for every batch size: a graph's wrappers are planned before each of its replays.
    def init_depth_graph_state(self, max_bs: int, max_depth: int) -> None:
        dev = self.device
        self.dg_indptr = [{w: torch.zeros(max_bs + 1, dtype=torch.int32, device=dev) for w in self.windows}
                          for _ in range(max_depth)]
        self.dg_int_ws: dict[tuple[int, int], torch.Tensor] = {}
        self.dg_wrappers: dict[tuple[int, int], dict[int, object]] = {}

    def _depth_graph_wrappers(self, bs: int, r: int) -> dict:
        if (bs, r) not in self.dg_wrappers:
            wrappers = {}
            for gi, g in enumerate(self.groups):
                w = self._fi.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace, "NHD", use_cuda_graph=True, use_tensor_cores=g.use_tensor_cores,
                    paged_kv_indptr_buffer=self.dg_indptr[r][g.window][: bs + 1],
                    paged_kv_indices_buffer=self.cg_indices[g.window],
                    paged_kv_last_page_len_buffer=self.cg_last_page_len[:bs],
                )
                if (r, gi) not in self.dg_int_ws:
                    self.dg_int_ws[(r, gi)] = torch.empty(_INT_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
                w.reset_workspace_buffer(self.workspace, self.dg_int_ws[(r, gi)])
                wrappers[gi] = w
            self.dg_wrappers[(bs, r)] = wrappers
        return self.dg_wrappers[(bs, r)]

    def _depth_graph_meta(self, bs: int, req_idx: list[int], seq_lens: list[int], depths: list[int], depth: int):
        md = self._graph_meta(bs, req_idx, seq_lens)
        later = []
        for r in range(1, depth):
            k = sum(1 for d in depths if d > r)  # (sorted: the rows that run loop r come first)
            tables = {}
            for w, t in md.tables.items():
                ptr = t.indptr[: k + 1].tolist()
                tables[w] = _Table(pinned(ptr + [ptr[-1] + j for j in range(1, bs - k + 1)], torch.int32), t.indices)
            m = _Meta(decode=True, tables=tables, last_page_len=self._ones(bs), wrappers=self._depth_graph_wrappers(bs, r),
                      graph=True)
            self._plan_graph(m)
            later.append(m)
        return md, later

    def init_forward_metadata_capture_depth_graph(self, fb, depth: int) -> list:
        """Sets the loop-0 metadata on ``fb`` (the decode graph's) and returns that of loops 1 .. depth - 1."""
        self._decode_graph_wrappers(fb.batch_size)
        fb.attn_metadata, later = self._depth_graph_meta(fb.batch_size, fb.req_pool_indices, fb.seq_lens,
                                                         list(fb.num_loops), depth)
        return later

    def init_forward_metadata_replay_depth_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int],
                                                 depths: list[int], depth: int) -> None:
        """``depth``: the graph's, which may be deeper than every row's (``DepthGraphs.stand_in``: its later loops read one
        key for every row)."""
        self._depth_graph_meta(bs, req_pool_indices, seq_lens, depths, depth)

    # ------------------------------------------------ single-request prefill graphs
    def init_prefill_graph_state(self, max_tokens: int) -> None:
        # side-stream prefill: a prefill graph may replay beside a decode graph, so the wrappers
        # of the two must not share FlashInfer's scratch buffer (partial outputs of split KV)
        self.pg_workspace = self.workspace
        if getattr(self, "prefill_graph_own_workspace", False):
            self.pg_workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
        self.pg_indices = {w: torch.zeros(max_tokens, dtype=torch.int32, device=self.device) for w in self.windows}
        self.pg_indptr = {w: torch.zeros(2, dtype=torch.int32, device=self.device) for w in self.windows}
        self.pg_qo_indptr = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.pg_last_page_len = torch.ones(1, dtype=torch.int32, device=self.device)
        self.pg_wrappers: dict[int, dict[int, object]] = {}

    def _prefill_graph_meta(self, n: int, row: int) -> _Meta:
        md = _Meta(
            decode=False,
            tables=self._tables([row], [n], [0], out=self.pg_indices),
            last_page_len=self._ones(1),
            qo_indptr=pinned([0, n], torch.int32),
            wrappers=self.pg_wrappers[n],
            graph=True,
        )
        self._plan_graph(md)
        return md

    def init_forward_metadata_capture_prefill_graph(self, fb) -> None:
        n = fb.num_tokens
        if n not in self.pg_wrappers:
            self.pg_wrappers[n] = {
                gi: self._fi.BatchPrefillWithPagedKVCacheWrapper(
                    self.pg_workspace, "NHD", use_cuda_graph=True,
                    qo_indptr_buf=self.pg_qo_indptr, paged_kv_indptr_buf=self.pg_indptr[g.window],
                    paged_kv_indices_buf=self.pg_indices[g.window], paged_kv_last_page_len_buf=self.pg_last_page_len,
                )
                for gi, g in enumerate(self.groups)
            }
        fb.attn_metadata = self._prefill_graph_meta(n, fb.req_pool_indices[0])

    def init_forward_metadata_replay_prefill_graph(self, n: int, row: int) -> None:
        self._prefill_graph_meta(n, row)

    # ------------------------------------------- extend graphs (bs requests x n tokens)
    def _extend_graph_meta(self, bs: int, n: int, req_idx: list[int], seq_lens: list[int]) -> _Meta:
        """The index tables go into the decode graphs' buffers (rewritten before every replay
        of either kind); the prefill wrappers of (bs, n) are planned on them."""
        md = _Meta(
            decode=False,
            tables=self._tables(req_idx, seq_lens, [s - n for s in seq_lens], out=self.cg_indices),
            last_page_len=self._ones(bs),
            qo_indptr=pinned(list(range(0, (bs + 1) * n, n)), torch.int32),
            wrappers=self.eg_wrappers[(bs, n)],
            graph=True,
        )
        self._plan_graph(md)
        return md

    def extend_graph_fits(self, bs: int, seq_lens: list[int]) -> bool:
        return bs <= self.cg_max_bs and self.cuda_graph_fits(seq_lens)

    def init_forward_metadata_capture_extend_graph(self, fb) -> None:
        bs, n = fb.batch_size, fb.extend_lens[0]
        if not hasattr(self, "eg_wrappers"):
            self.eg_wrappers: dict[tuple[int, int], dict[int, object]] = {}
            self.eg_buffers: dict[tuple[int, int], tuple] = {}
        if (bs, n) not in self.eg_wrappers:
            dev = self.device
            bufs = (torch.zeros(bs + 1, dtype=torch.int32, device=dev),
                    {w: torch.zeros(bs + 1, dtype=torch.int32, device=dev) for w in self.windows},
                    torch.ones(bs, dtype=torch.int32, device=dev))
            self.eg_buffers[(bs, n)] = bufs
            self.eg_wrappers[(bs, n)] = {
                gi: self._fi.BatchPrefillWithPagedKVCacheWrapper(
                    self.workspace, "NHD", use_cuda_graph=True,
                    qo_indptr_buf=bufs[0], paged_kv_indptr_buf=bufs[1][g.window],
                    paged_kv_indices_buf=self.cg_indices[g.window], paged_kv_last_page_len_buf=bufs[2],
                )
                for gi, g in enumerate(self.groups)
            }
        fb.attn_metadata = self._extend_graph_meta(bs, n, fb.req_pool_indices, fb.seq_lens)

    def init_forward_metadata_replay_extend_graph(self, bs: int, n: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        self._extend_graph_meta(bs, n, req_pool_indices, seq_lens)

    # ------------------------- mixed graphs (a fresh prompt of n tokens + m one-token rows)
    # Static state of their own for the prompt's part: a side-stream prefill graph may replay
    # (on the prefill graphs' buffers) while a mixed graph replays on the main stream. The
    # decode rows' tables go into the decode graphs' buffers, as an extend graph's do.
    def init_mixed_graph_state(self, max_tokens: int) -> None:
        """Index tables of the mixed graphs, per window: a prompt's chunk of up to
        ``max_tokens`` tokens behind what it reads of its prefix (a request's worth) and,
        with one attention call, the one-token rows' tables behind it."""
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 10:
            self.mixed_attn = "ragged"
        self.mx_mode = mixed_attn_mode(self.mixed_attn)
        self.mx_prompt_rows = {w: self.cg_per_request[w] + max_tokens for w in self.windows}  # (checked: mixed_graph_fits)
        cap = {w: self.mx_prompt_rows[w] + (0 if self.mx_mode == "split" else self.cg_capacity[w] + self.cg_max_bs)
               for w in self.windows}
        self.mx_indices = {w: torch.zeros(cap[w], dtype=torch.int32, device=self.device) for w in self.windows}
        self.mx_wrappers: dict[tuple[int, int], dict[int, object]] = {}
        self.mx_bufs: dict[tuple[int, int], tuple] = {}

    def _mixed_state(self, n: int, m: int) -> None:
        if (n, m) in self.mx_wrappers:
            return
        dev = self.device
        if self.mx_mode == "split":
            bufs = (torch.zeros(2, dtype=torch.int32, device=dev), {w: torch.zeros(2, dtype=torch.int32, device=dev) for w in self.windows},
                    torch.ones(1, dtype=torch.int32, device=dev))
            self._decode_graph_wrappers(m)
        else:
            bufs = (torch.zeros(m + 2, dtype=torch.int32, device=dev),
                    {w: torch.zeros(m + 2, dtype=torch.int32, device=dev) for w in self.windows},
                    torch.ones(m + 1, dtype=torch.int32, device=dev))
        self.mx_bufs[(n, m)] = bufs
        self.mx_wrappers[(n, m)] = {
            gi: self._fi.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, "NHD", use_cuda_graph=True,
                qo_indptr_buf=bufs[0], paged_kv_indptr_buf=bufs[1][g.window],
                paged_kv_indices_buf=self.mx_indices[g.window], paged_kv_last_page_len_buf=bufs[2],
            )
            for gi, g in enumerate(self.groups)
        }

    def _mixed_meta(self, n: int, row: int, m: int, req_idx: list[int], seq_lens: list[int], prefix: int = 0):
        wrappers = self.mx_wrappers[(n, m)]
        if self.mx_mode == "split":
            pre = _Meta(decode=False, tables=self._tables([row], [prefix + n], [prefix], out=self.mx_indices),
                        last_page_len=self._ones(1), qo_indptr=pinned([0, n], torch.int32), wrappers=wrappers, graph=True)
            self._plan_graph(pre)
            return _Mixed(n, pre, self._graph_meta(m, req_idx, seq_lens))
        md = _Meta(
            decode=False,
            tables=self._tables([row, *req_idx], [prefix + n, *seq_lens], [prefix, *[s - 1 for s in seq_lens]], out=self.mx_indices),
            last_page_len=self._ones(m + 1),
            qo_indptr=pinned([0, *range(n, n + m + 1)], torch.int32),
            wrappers=wrappers,
            graph=True,
        )
        self._plan_graph(md)
        return md

    def mixed_graph_fits(self, n: int, seq_lens: list[int], prefix: int = 0) -> bool:
        # (the prompt's part has room of its own in every table: a request's worth and a chunk, what it reads of
        # its prefix and the chunk at most)
        rows = {w: (prefix if w is None else min(prefix, w - 1)) + n for w in self.windows}
        return all(rows[w] <= self.mx_prompt_rows[w] for w in self.windows) and self.cuda_graph_fits(seq_lens)

    def init_forward_metadata_capture_mixed_graph(self, fb) -> None:
        n, m = fb.mixed_split
        self._mixed_state(n, m)
        fb.attn_metadata = self._mixed_meta(n, fb.req_pool_indices[0], m, fb.req_pool_indices[1:], fb.seq_lens[1:])

    def init_forward_metadata_replay_mixed_graph(self, n: int, row: int, m: int, req_pool_indices: list[int],
                                                 seq_lens: list[int], prefix: int = 0) -> None:
        self._mixed_meta(n, row, m, req_pool_indices, seq_lens, prefix)
