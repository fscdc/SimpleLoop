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
  in a uniform batch of the deepest depth), unless the model skips it (below).

What a masked row still costs is its share of the GEMMs and elementwise kernels: at decode batch
sizes a GEMM reads its weights whatever its row count. With ``skip_unused_rows`` (the default) each view
carries its running rows (``ForwardBatch.active_rows``: loop 0 and the stages around the loops
the batch's rows, without its padding), and a model skips what it can for the others (Inkling 2
Mini: the programs of their rows return at once in its Triton kernels, the rel-bias decode
attention's included, and its TRT-LLM-gen MoE gives them no expert rows, so the experts only they
chose are not read). Every GEMM runs at the padded batch size, as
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
A batch whose graph is missing first replays the next deeper graph of its size, its later loops
masked for every row (``DepthGraphs.stand_in``), and captures its own only once those masked
passes have cost what the capture would.
Not with several devices (a layer split, tensor parallelism: their batches of mixed depths run
eagerly). ``SIMPLELOOP_DEPTH_GRAPHS=0`` turns them off.
"""

from __future__ import annotations

import bisect
import logging
import os
import time

import torch

from simpleloop.model_executor.forward_batch import ForwardBatch, skip_unused_rows
from simpleloop.utils.device import copy_h2d

logger = logging.getLogger(__name__)


# ``cuda_graph_other_depths=None``: start-up captures the graphs of the other depths for a trained range of at most this
# many depths (Ouro-1.4B and Dory with max_loops 4: depths 1-4, start-up +4-5 s on B200, +9-12 s on H200), not for
# untrained depths (``allow_untrained_loop_config``: any depth from 1) or a model whose graphs are costly to capture
# (``coarse_graph_buckets``: Inkling 2 Mini, about 0.25 s a graph)
OTHER_DEPTHS_AUTO_MAX = 4
# A decode batch whose (padded size, deepest depth) has no graph replays the next deeper graph of its size, its later loops
# masked for every row, instead of capturing its own at once (``DepthGraphs.stand_in``): the same outputs bit for bit (its
# rows' loops run the same kernels at the same padded size; the masked loops write their KV to the dummy row and leave the
# states as they were), each step one masked pass per depth more, until those passes have cost what the capture would (ski
# rental: never more than twice the cheaper of the two). A capture while serving stalls every running request: TML on B200
# 40-180 ms each (the host launches the whole forward), against 0.6-1.0 ms of GPU per masked pass at 1-64 rows; a fresh
# process's first offline load of 512 requests at depths 1-5 captured 5-8 graphs at its tail (depth 4 at 8-24 rows, depth 2
# at 2 and 4, depth-1 decode graphs), each then replayed 6-41 times: 19.03 / 18.96 -> 18.47 / 18.47 s; the three loads
# after it pay the stand-ins not yet worth a capture (-0.3..+1.6% each), four loads in all 69.46 / 69.21 -> 68.95 /
# 69.21 s, the same tokens. (A module switch for tests.)
STAND_IN = True
# A batch stands in only on a graph at most this many times its own depth (``DepthGraphs.stand_in``), else it captures its
# own at once: a stand-in's steps take that many times as long meanwhile, for every request it runs, which online makes
# for longer gaps than the stall of a capture. TML on B200 (depth graphs of depths 3 and 5), online at 8 requests/s of
# depths 1,1,1,1,5: with uniform batches of depth 1 standing in on the depth-3 graph (three passes a step for one) the
# depth-1 requests' end-to-end p50 was 787-814 ms in 6 of 11 runs (763-768 in the others), 760-768 in all 8 runs without
# them, the other metrics within 1% either way; the stand-ins of depth 2 on 3 and 4 on 5, most of what stand-ins save a
# first load, stay.
STAND_IN_MAX_RATIO = 2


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
        # active[r, i]: row i runs loop r (its request's depth > r). A padding row (depth 0) is used in no loop: every
        # loop runs over it (its KV to the dummy row, its outputs unused), and with ``skip_unused_rows`` the stages
        # around the loops and loop 0 skip it as the later loops do (``ForwardBatch.active_rows``)
        self.active = torch.zeros(self.max_depth, stride, dtype=torch.bool, device=dev)
        # per KV family: the rows loop r writes (the dummy row 0 for a request that has stopped)
        self.locs = [torch.zeros(self.max_depth, stride, dtype=torch.int64, device=dev) for _ in range(gr.n_fam)]
        self.logits = None  # [max_bs, vocab] float32, at the first capture (an engine without mixed batches pays nothing)
        self.skip = skip_unused_rows()  # (the views carry their running rows)
        self.per_loop_attn = hasattr(gr.backend, "init_forward_metadata_capture_depth_graph")
        if self.per_loop_attn:
            gr.backend.init_depth_graph_state(gr.max_bs, self.max_depth)
        self.sizes = list(gr.batch_sizes)  # padded batch sizes of the depth graphs: the decode graphs'
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.replays = 0
        self.capture_seconds = 0.0
        # seconds each graph's capture took, its warm-up runs not counted (``capture_cost``)
        self.capture_times: dict[tuple[int, int], float] = {}
        # replays of a deeper graph for a batch without its own graph: (size, depth, uniform) (``stand_in``)
        self.stand_ins: dict[tuple[int, int, bool], int] = {}
        # GPU milliseconds of a deeper graph's replay as a stand-in (a pair of CUDA events until the replay has ended)
        self.stand_in_ms: dict[tuple[int, int], float | tuple] = {}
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
        skip = self.skip
        if skip:  # (embed + prelude, loop 0 and the coda: the batch's rows, not its padding)
            fb.active_rows = self.active[0, :bs]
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
            if skip:
                v.active_rows = self.active[r, :bs]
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
        warmups = self._warmups(bs, depth)
        t = time.perf_counter()
        if self.logits is None:
            self.logits = torch.empty(gr.max_bs, gr.runner.vocab_size, dtype=torch.float32, device=gr.runner.device)
        gr._reset_static_inputs()
        self.active.zero_()
        self.active[:, 0] = True  # (row 0 runs every loop, as a batch's deepest row: a launch needs a used row)
        fb = gr._static_batch(bs, depth)
        views = self._views(fb, depth)
        torch.cuda.synchronize()
        for _ in range(warmups):  # (on the current stream, as every warm-up here: see CudaGraphRunner._capture_mixed)
            self._body(fb, views, depth)
        torch.cuda.synchronize()
        fb.scratch.clear()  # (the views share it)
        graph = gr._new_graph()
        c = time.perf_counter()
        with _gc_frozen(), gr._capturing(graph, gr.pool, gr.stream):
            self._body(fb, views, depth)
        gr.pool = graph.pool()
        self.graphs[(bs, depth)] = graph
        end = time.perf_counter()
        self.capture_times[(bs, depth)] = end - c
        self.capture_seconds += end - t

    def _warmups(self, bs: int, depth: int, uniform: bool = False) -> int:
        """The eager runs before a capture at (``bs``, ``depth``) now: a depth graph's (``capture``: at least one where the
        backend's per-loop metadata have objects of their own to set up at a first run), or with ``uniform`` a decode
        graph's (``CudaGraphRunner._capture_one``), both ``CudaGraphRunner.warmups_for`` over the graphs of that size."""
        gr = self.gr
        captured = [k[1] for k in gr.graphs if k[0] == bs and not k[2]] + [d for b, d in self.graphs if b == bs]
        w = gr.warmups_for(depth, captured)
        warm_free = uniform or not self.per_loop_attn or getattr(gr.backend, "depth_graph_warm_free", False)
        return w if warm_free else max(w, 1)

    def capture_cost(self, bs: int, depth: int, uniform: bool = False) -> float | None:
        """Seconds that capturing a graph of ``bs`` rows and ``depth`` loops would take now, its warm-up runs (``_warmups``)
        too: per loop, the cheapest capture of a graph of that size so far (decode graphs and depth graphs, each timed
        without its warm-ups: ``capture_times``); None: none of that size. A capture is the host launching the forward,
        loop by loop, and its instantiation; the cheapest per loop, as the first captures of a size may also hold the first
        uses of their kernels, which a later capture of the same kernels does not pay (Triton compiles in a cold process:
        TML's depth graphs of depth 3, which start-up captures without warm-up runs, took 2.8-7.4 s each at 1-64 rows
        there, against 0.14-0.19 s warm, its depth-5 ones 0.11-0.21 s either way, and a depth-1 decode graph captured while
        serving 0.06 s; timed so, a uniform batch of depth 1 stood in for the depth-3 graph's three passes for good). Per loop
        prices a capture's fixed part (instantiation, the host's work around the loops) low where it comes from a deeper
        graph: at least ``depth / d`` of the true price, ``d`` the depth of the graph that set it (TML: warm depth-5 graphs
        took 0.11-0.21 s, depth-3 ones 0.13-0.19 s, a depth-1 decode graph 0.04-0.11 s, so a depth-2 stand-in is priced at
        about 0.04-0.08 s). A stand-in then captures no later than at the true price, and in the worst case (its batch never
        comes back) pays at most ``1 + d / depth`` times the best in hindsight, against 2 at the true price."""
        per = [t / d for (b, d), t in (*self.capture_times.items(), *self.gr.capture_times.items()) if b == bs]
        return depth * min(per) * (1 + self._warmups(bs, depth, uniform)) if per else None

    # ----------------------------------------------------------------- replay
    def stand_in(self, bs: int, depth: int, uniform: bool = False) -> int | None:
        """The depth of the graph that a batch of ``bs`` padded rows, ``depth`` its deepest, replays while it has no graph
        of its own (``STAND_IN``): the next deeper one of its size, its loops from ``depth`` on masked for every row; None:
        capture its own now (no deeper graph of its size, the next one more than ``STAND_IN_MAX_RATIO`` times as deep, or
        the masked passes of its replays so far have cost what the capture would, ``capture_cost``, against the masked
        loops' share of the deeper graph's replay time, an upper bound of their cost, as the masked rows' programs return
        at once; its first replay is timed by ``replay``). ``uniform``: a batch of one depth (``CudaGraphRunner.replay``),
        whose capture is a decode graph, not a depth graph: each kind of batch pays for its own capture (a depth graph
        bought with what a uniform batch's replays had paid would cost a capture at a mixed batch's first step)."""
        if not STAND_IN:
            return None
        deeper = min((d for b, d in self.graphs if b == bs and d > depth), default=None)
        if deeper is None or deeper > STAND_IN_MAX_RATIO * depth:
            return None
        ms = self.stand_in_ms.get((bs, deeper))
        if isinstance(ms, tuple):  # (the timed replay's events: not waited for)
            ms = ms[0].elapsed_time(ms[1]) if ms[1].query() else None
            if ms is not None:
                self.stand_in_ms[(bs, deeper)] = ms
        key = bs, depth, uniform
        n = self.stand_ins.get(key, 0)
        if ms is not None and n * ms * (deeper - depth) >= 1e3 * deeper * self.capture_cost(bs, depth, uniform):
            return None
        self.stand_ins[key] = n + 1
        return deeper

    def replay(self, fb: ForwardBatch, depth: int | None = None) -> torch.Tensor:
        """Logits [B, V] of a decode batch whose depths differ (sorted, non-increasing). A view of the
        depth graphs' shared buffer: valid until the next depth-graph replay. ``depth``: of the graph to replay (a
        ``stand_in`` the caller chose); None: the batch's deepest, its stand-in, or captured now."""
        gr = self.gr
        n = fb.batch_size
        bs = self.sizes[bisect.bisect_left(self.sizes, n)]
        own = fb.num_loops[0]
        if depth is None:
            depth = own if (bs, own) in self.graphs else self.stand_in(bs, own)
        if depth is None:
            depth = own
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
            gr.backend.init_forward_metadata_replay_depth_graph(bs, rows, lens, depths, depth)
        else:
            gr.backend.init_forward_metadata_replay_cuda_graph(bs, rows, lens)
        timed = depth != own and (bs, depth) not in self.stand_in_ms  # (a stand-in's first replay: its time, for stand_in)
        if timed:
            ends = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ends[0].record()
        self.graphs[(bs, depth)].replay()
        if timed:
            ends[1].record()
            self.stand_in_ms[(bs, depth)] = ends
        self.replays += 1
        return self.logits[:n]
