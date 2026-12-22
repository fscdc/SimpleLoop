"""CUDA graphs for decode batches that mix depths ("depth graphs").

A decode batch is sorted by non-increasing depth, so the requests that run loop r are a prefix of
it. Eagerly, ``LoopRunner.run`` runs loop r on that prefix only (``ForwardBatch.prefix_view``). A
graph has one shape, so a depth graph runs every loop over every row and masks the rows whose
request has stopped (``LoopRunner.run_masked``):

* the state of such a row is kept (``torch.where``): the coda reads each request's state after its
  own depth, as eagerly;
* the KV it would write in a later loop goes to the dummy row (static KV rows per loop: the step's
  rows times the loop's mask, inside the graph), so a slot that the loops share (``last_loop``)
  keeps the request's own KV;
* where the attention backend has metadata per loop (trtllm: KV lengths; flashinfer: plans of their
  own), its query in a later loop reads one key instead of its context, so a later loop's attention
  costs what the eager prefix view's does. Elsewhere it reads its context (correct, and as costly as
  in a uniform batch of the deepest depth).

What a masked row still costs is its share of the GEMMs and elementwise kernels: at decode batch
sizes a GEMM reads its weights whatever its row count. Every GEMM runs at the padded batch size, as
in the decode graph of that size and depth, so a depth graph meets no GEMM shape that a decode graph of
its size and two loops or more has not timed (``CudaGraphRunner.warmups_for``), while an eager mixed step
meets the row counts of its prefixes (timed at first use beside a full KV pool, they ran out of memory:
B200, Ouro-1.4B, online with depths 1-4; now ``ModelRunner.eager_gemms``).

One graph per (padded batch size, deepest depth), captured into the decode graphs' pool and replayed
on the decode graphs' static inputs, into one logits buffer shared by all of them: at start-up for
every depth above the shallowest a request may run where ``startup_other_depths`` holds (by default
for a trained range of at most ``OTHER_DEPTHS_AUTO_MAX`` depths), else for the default depth and
``max_loops``, other depths on first use. A batch of one depth without a decode graph of its
size and depth replays the depth graph of both where one exists (``CudaGraphRunner.replay``).
Not with several devices (a layer split, tensor parallelism: their batches of mixed depths run
eagerly). ``SIMPLELOOP_DEPTH_GRAPHS=0`` turns them off.
"""

from __future__ import annotations

import bisect
import logging
import os
import time

import torch

from simpleloop.model_executor.forward_batch import ForwardBatch
from simpleloop.utils.device import copy_h2d

logger = logging.getLogger(__name__)


# ``cuda_graph_other_depths=None``: start-up captures the graphs of the other depths for a trained range of at most this
# many depths (Ouro-1.4B and Dory with max_loops 4: depths 1-4, start-up +4-5 s on B200, +9-12 s on H200), not for
# untrained depths (``allow_untrained_loop_config``: any depth from 1) or a model whose graphs are costly to capture
# (``coarse_graph_buckets``: Inkling 2 Mini, about 0.25 s a graph)
OTHER_DEPTHS_AUTO_MAX = 4


def declared_depths(runner) -> list[int]:
    """The depths a request may run: the checkpoint's trained range (from 1 with ``allow_untrained_loop_config``) up to
    the server's ``max_loops``."""
    lo = 1 if runner.args.allow_untrained_loop_config else runner.loop_spec.min_loops
    return list(range(lo, runner.max_loops + 1))


def depth_graphs_blocker(runner) -> str | None:
    """What keeps depth graphs off whatever the depths: a layer split, tensor parallelism, ``SIMPLELOOP_DEPTH_GRAPHS=0``
    (None: nothing)."""
    if os.environ.get("SIMPLELOOP_DEPTH_GRAPHS", "1") == "0":
        return "SIMPLELOOP_DEPTH_GRAPHS=0"
    if getattr(runner, "split", None) is not None:
        return "a layer split"
    if getattr(runner, "tp", None) is not None:
        return "tensor parallelism"
    return None


def depth_graphs_enabled(runner) -> bool:
    """Depth graphs for this engine: a request depth below the deepest is possible, one device, and
    not turned off by ``SIMPLELOOP_DEPTH_GRAPHS=0``."""
    return depth_graphs_blocker(runner) is None and len(declared_depths(runner)) > 1


def startup_other_depths(runner) -> bool:
    """Whether start-up captures the graphs of the depths other than the default one: the prefill graphs of every
    declared depth and the depth graphs of every depth above the shallowest (``cuda_graph_all_depths``: their decode
    graphs too). Only with depth graphs and without speculative decoding; ``cuda_graph_other_depths`` None: for at most
    ``OTHER_DEPTHS_AUTO_MAX`` trained depths of a model whose graphs are cheap to capture. Logs why where it is off
    though asked for (a warning) or by the rule."""
    args = runner.args
    depths = declared_depths(runner)
    if len(depths) < 2:  # (every request runs one depth: nothing else to capture)
        return False
    asked = [n for n in ("cuda_graph_all_depths", "cuda_graph_other_depths") if getattr(args, n)]
    blocker = "speculative decoding" if args.speculative_algorithm else depth_graphs_blocker(runner)
    if blocker is not None:
        if asked:
            logger.warning("%s %s nothing with %s: the graphs of depths other than the default one (%d) are captured on "
                           "first use while serving", " and ".join(f"{n}=True" for n in asked),
                           "does" if len(asked) == 1 else "do", blocker, runner.default_loops)
        return False
    if args.cuda_graph_all_depths or args.cuda_graph_other_depths is not None:
        return bool(args.cuda_graph_all_depths or args.cuda_graph_other_depths)
    why = ("allow_untrained_loop_config" if args.allow_untrained_loop_config
           else f"{len(depths)} depths, more than {OTHER_DEPTHS_AUTO_MAX}" if len(depths) > OTHER_DEPTHS_AUTO_MAX
           else "graphs costly to capture (coarse_graph_buckets)" if getattr(runner.model, "coarse_graph_buckets", False)
           else None)
    if why is not None:
        logger.info("start-up captures the prefill graphs of depth %d only, and depth graphs of depth %d and max_loops only, "
                    "not those of the other depths %s (%s): those are captured on first use; "
                    "cuda_graph_other_depths=True captures them at start-up", runner.default_loops, runner.default_loops,
                    [d for d in depths if d != runner.default_loops], why)
    return why is None


class DepthGraphs:
    def __init__(self, gr) -> None:
        self.gr = gr
        r = gr.runner
        dev = r.device
        self.max_depth = r.max_loops
        # (rows of a whole number of 16 entries: every loop's row starts 16-byte aligned, as the decode graphs' buffers
        # do, so a Triton kernel that reads it is the decode graphs' specialization, not one compiled in a capture)
        stride = -(-gr.max_bs // 16) * 16
        # active[r, i]: row i runs loop r (its request's depth > r); padding rows run loop 0 only
        self.active = torch.zeros(self.max_depth, stride, dtype=torch.bool, device=dev)
        # per KV family: the rows loop r writes (the dummy row 0 for a request that has stopped)
        self.locs = [torch.zeros(self.max_depth, stride, dtype=torch.int64, device=dev) for _ in range(gr.n_fam)]
        self.logits = None  # [max_bs, vocab] float32, at the first capture (an engine without mixed batches pays nothing)
        self.per_loop_attn = hasattr(gr.backend, "init_forward_metadata_capture_depth_graph")
        if self.per_loop_attn:
            gr.backend.init_depth_graph_state(gr.max_bs, self.max_depth)
        self.sizes = list(gr.batch_sizes)  # padded batch sizes of the depth graphs: the decode graphs'
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.replays = 0
        self.capture_seconds = 0.0
        # At start-up: those of every depth above the shallowest where ``startup_other_depths`` holds (``gr.other_depths``),
        # else of the default depth and of max_loops (round 8), wherever a request may run shallower. Every mixed batch
        # whose deepest request runs at one of them then replays a graph from its first step on (Ouro: depths 2-4; Dory
        # with max_loops 4 and its default depth 2: depths 2-4, or 2 and 4). Without warm-up runs they cost about a third
        # of a capture on first use (B200, Ouro-1.4B: 40-130 ms each): the decode graph of the same batch size ran the
        # same kernels (at a depth of two or more: ``CudaGraphRunner.warmups_for``), and they leave the
        # outputs bit-identical. Not with speculative decoding (its decode steps verify drafts, at one depth for LFlash).
        shallowest = declared_depths(r)[0]
        if not r.args.speculative_algorithm:
            every = gr.other_depths
            for depth in (range(shallowest + 1, r.max_loops + 1) if every else sorted({r.default_loops, r.max_loops})):
                if depth <= shallowest:
                    continue
                t = time.perf_counter()
                for bs in reversed(self.sizes):  # largest first, as the decode graphs
                    self.capture(bs, depth)
                logger.info("captured %d depth graphs (depth %d) in %.1fs", len(self.sizes), depth, time.perf_counter() - t)

    # ---------------------------------------------------------------- capture
    def _views(self, fb: ForwardBatch, depth: int) -> list[ForwardBatch]:
        """The batch as each loop sees it: loop 0 the decode graph's static batch itself, a later loop
        the same rows with its own KV rows (and attention metadata where the backend has it)."""
        backend = self.gr.backend
        if self.per_loop_attn:
            metas = backend.init_forward_metadata_capture_depth_graph(fb, depth)
        else:
            backend.init_forward_metadata_capture_cuda_graph(fb)
            metas = [fb.attn_metadata] * (depth - 1)
        bs = fb.batch_size
        views = [fb]
        for r in range(1, depth):
            locs = [t[r, :bs] for t in self.locs]
            v = ForwardBatch(
                forward_mode=fb.forward_mode, input_ids=fb.input_ids, positions=fb.positions,
                out_cache_loc=locs[0], out_cache_locs=None if fb.out_cache_locs is None else locs, kv_map=fb.kv_map,
                req_pool_indices=fb.req_pool_indices, seq_lens=fb.seq_lens, extend_lens=fb.extend_lens,
                num_loops=fb.num_loops, req_to_token_pool=fb.req_to_token_pool, kv_pool=fb.kv_pool,
                attn_backend=fb.attn_backend, cache_layout=fb.cache_layout, logits_mode=fb.logits_mode,
                token_rows=fb.token_rows,
                scratch=fb.scratch,  # (rotary tables and token windows: the rows' positions are the same)
            )
            v.attn_metadata = metas[r - 1]
            views.append(v)
        return views

    def _body(self, fb: ForwardBatch, views: list[ForwardBatch], depth: int) -> None:
        bs = fb.batch_size
        for g, src in enumerate(self.gr.out_cache_locs):
            torch.mul(src[:bs], self.active[1:depth, :bs], out=self.locs[g][1:depth, :bs])
        runner = self.gr.runner
        hidden = runner.loop_runner.run_masked(runner.model, fb, views, self.active[:depth, :bs])
        self.logits[:bs].copy_(runner.model.compute_logits(hidden))

    @torch.no_grad()
    def capture(self, bs: int, depth: int) -> None:
        """Behind the eager runs of ``CudaGraphRunner.warmups_for``, at least one if the backend's per-loop metadata have
        objects of their own to set up at a first run (FlashInfer's per-loop wrappers)."""
        from simpleloop.model_executor.cuda_graph_runner import _gc_frozen

        gr = self.gr
        warm_free = not self.per_loop_attn or getattr(gr.backend, "depth_graph_warm_free", False)
        captured = [k[1] for k in gr.graphs if k[0] == bs and not k[2]] + [k[1] for k in self.graphs if k[0] == bs]
        warmups = max(gr.warmups_for(depth, captured), 0 if warm_free else 1)
        t = time.perf_counter()
        if self.logits is None:
            self.logits = torch.empty(gr.max_bs, gr.runner.vocab_size, dtype=torch.float32, device=gr.runner.device)
        gr._reset_static_inputs()
        self.active.zero_()
        fb = gr._static_batch(bs, depth)
        views = self._views(fb, depth)
        torch.cuda.synchronize()
        for _ in range(warmups):  # (on the current stream, as every warm-up here: see CudaGraphRunner._capture_mixed)
            self._body(fb, views, depth)
        torch.cuda.synchronize()
        fb.scratch.clear()  # (the views share it)
        graph = gr._new_graph()
        with _gc_frozen(), gr._capturing(graph, gr.pool, gr.stream):
            self._body(fb, views, depth)
        gr.pool = graph.pool()
        self.graphs[(bs, depth)] = graph
        self.capture_seconds += time.perf_counter() - t

    # ----------------------------------------------------------------- replay
    def replay(self, fb: ForwardBatch) -> torch.Tensor:
        """Logits [B, V] of a decode batch whose depths differ (sorted, non-increasing). A view of the
        depth graphs' shared buffer: valid until the next depth-graph replay."""
        gr = self.gr
        n = fb.batch_size
        bs = self.sizes[bisect.bisect_left(self.sizes, n)]
        depth = fb.num_loops[0]
        if (bs, depth) not in self.graphs:
            t = time.perf_counter()
            torch.cuda.synchronize()  # (a side-stream prefill may still read the static inputs a capture resets)
            self.capture(bs, depth)
            logger.info("captured depth graph (batch %d, depth %d) on first use in %.2fs", bs, depth, time.perf_counter() - t)
        gr.input_ids[:n].copy_(fb.input_ids)
        gr.positions[:n].copy_(fb.positions)
        for g, dst in enumerate(gr.out_cache_locs):
            dst[:n].copy_(fb.out_cache_loc if fb.out_cache_locs is None else fb.out_cache_locs[g])
        if fb.token_rows is not None:
            gr.token_rows[:n].copy_(fb.token_rows)
        pad = bs - n
        if pad:
            gr.input_ids[n:bs].zero_()
            gr.positions[n:bs].zero_()
            for dst in gr.out_cache_locs:
                dst[n:bs].zero_()
            gr.token_rows[n:bs].fill_(gr.dummy_row)
        depths = list(fb.num_loops) + [0] * pad
        copy_h2d(self.active[:depth, :bs], [[d > r for d in depths] for r in range(depth)], torch.bool)
        rows, lens = fb.req_pool_indices + [gr.dummy_row] * pad, fb.seq_lens + [1] * pad
        if self.per_loop_attn:
            gr.backend.init_forward_metadata_replay_depth_graph(bs, rows, lens, depths)
        else:
            gr.backend.init_forward_metadata_replay_cuda_graph(bs, rows, lens)
        self.graphs[(bs, depth)].replay()
        self.replays += 1
        return self.logits[:n]
