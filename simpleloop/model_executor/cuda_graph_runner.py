"""Decode-step CUDA graphs (cf. SGLang ``cuda_graph_runner.py``).

A looped model launches ``layers x loops`` times more kernels per token than a plain
one, so decode is launch-bound without graphs. One graph per (padded batch size,
depth) replays the whole step: embed, every loop iteration, coda and LM head.

* uniform-depth decode batches replay a graph; batches mixing depths replay a depth graph
  (``model_executor/depth_graph.py``); prefill and speculative verification run eagerly
* graphs for the server's default depth are captured at start-up, other depths on
  first use (without warm-up runs where a graph of the same size ran the same kernels, ``warmups_for``; the
  decode graphs' logits into the default depth's output of their size; a batch of one depth replays
  the depth graph of its size and depth where one exists) or, with ``cuda_graph_all_depths``, at
  start-up too; all graphs share one memory pool. Where requests may run several depths
  (``depth_graph.startup_other_depths``: ``cuda_graph_other_depths``, by default for a trained range of at
  most 4 depths), start-up also captures the other depths' prefill and depth graphs
* padded rows point at the reserved request row / dummy token 0, so they read and
  write only the dummy KV slot and their logits are dropped

Single-request prefill graphs (backends with ``supports_prefill_graph``): a fresh prompt
of up to ``PREFILL_BUCKETS[-1]`` tokens (no cached prefix, one chunk) is padded to the
next bucket and replayed as one graph per (bucket, depth); eager prefill of a short
prompt is bound by the host launching ``layers x loops`` visits of kernels. The buckets
of the default depth are captured at start-up, of the other depths a request may run too where
``startup_other_depths`` holds, else on first use. Padding
tokens come after the prompt, so causal attention keeps them invisible to it; they
write KV only into the dummy slot and only the last prompt token reaches the LM head.
With ``prefill_side_stream`` they live in a memory pool of their own and are captured on
a stream of their own (``side_stream``, whose cuBLAS workspace is then theirs too): the
scheduler replays one on that stream while decode graphs replay on the main one.

Split prefill graphs (``prefill_split_loops``, where no side stream takes fresh prompts): the prefill
graph of a bucket of at least ``SPLIT_MIN_TOKENS`` tokens at the default depth also as two graphs cut at
the loop boundary half way through the depth: the embeddings and the first loops, which leave the loop
state in a static buffer per device (``split_state``), then the other loops from it and the coda. The
same kernels on the same shapes as the one graph, bit for bit; the scheduler runs the decode step the
running requests are owed between the two (``Scheduler``, loop-split slots). Captured at start-up on the
decode graphs' stream and pool: nothing but that buffer lives from one piece to the other, and the second
piece writes its output into the bucket's prefill graph's (no second prompt-sized output per bucket).

Mixed graphs (backends with ``supports_mixed_graph``): a decode step that carries a fresh
prompt. One graph per (prefill bucket up to ``MIXED_MAX_TOKENS``, decode size in
``MIXED_BATCH_SIZES``, depth): the prompt's padded tokens first, then the padded one-token
rows of the decoding requests; the LM head runs inside the graph on the prompt's last token
and the decode rows (a fixed row count: outside it every new number of decoding requests
would be a new GEMM shape, whose first use costs 0.2-0.4 s on B200). The scheduler replays
one in place of a decode step when a prompt arrives while requests decode
(``Scheduler``, mixed steps): the decoding requests then wait for one forward, not for a
prefill and a decode step. Captured at start-up for the default depth, on the decode
graphs' stream and pool (a mixed step is a step of the decode pipeline).

Image rows (a model that takes images, ``LoopCausalLM.image_spec``): prefill and mixed graphs read a
static ``ImageOverlay`` in the model's embed, ``where(mask, vals, embeddings)``; a replay whose batch has
image rows (``fb.mm``) encodes its images (eagerly, before the replay) and writes their rows there, and
the first replay without clears the mask. Text rows are the embeddings, bit for bit.

Extend graphs (backends with ``supports_extend_graph``; models whose loop ranges cover
the whole program): ``bs`` requests x ``n`` tokens each behind any cached prefix, for a
range of loops ``[start, stop)``, one graph per (bs, n, start, stop). They carry
speculative verification: a drafted block at full depth, or split by depth (the first
loop alone, then the rest resumed from kept states, ``LoopRunner.run_loops``). Requests
with fewer tokens and missing requests are padded as in the other graphs.

A request with more than ``n`` tokens can take several of a graph's slots (``extend_shape``
with ``slot``): slot k of such a request holds its tokens ``[k * n, (k + 1) * n)`` behind the
prefix and the slots before it. Every layer visit stores the K/V of all its tokens before
its attention runs, and each slot's queries see the keys up to their own position, so the
slots of one request read each other's keys of the same forward as one long entry would.
That is how a prompt rides in a verification forward of 16-token blocks (LFlash folds the
prefill of a request admitted between two rounds into the next round's verification).
"""

from __future__ import annotations

import bisect
import contextlib
import gc
import logging
import time

import torch

from simpleloop.kernels import scratch_lane
from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode
from simpleloop.multimodal import PAD_BASE, ImageOverlay
from simpleloop.utils.device import CAPTURE_MODE, h2d, make_blas_handles

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _gc_frozen():
    """No garbage collection during capture: a collected object whose destructor makes a
    CUDA call (frees, module unloads in JIT kernel libraries) invalidates the capture.

    Before it, the young generations are collected (what the warm-up runs left behind), not the
    whole heap: a full collection walks every object of the process (the model's modules, the
    kernel libraries' Python and IR objects) and took 0.15 s per capture on B200, 46 captures and
    7 s of Ouro-1.4B's start-up. ``CudaGraphRunner`` collects in full once, before its first
    capture."""
    gc.collect(1)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


# Eager runs before the capture of a graph whose shapes no graph captured before ran (``warmups_for``, mixed and extend
# graphs). Every first-use decision is made at an eager run and read inside the capture: the GEMM choices of a new shape
# (``kernels/gemm.py``: timed, or taken from the cache, and checked bit for bit against cuBLAS's default; inside a capture
# a shape not decided yet keeps cuBLAS's default for the graph's life), Triton compiles and binary loads, scratch
# allocated at a kernel's first use, FlashInfer's per-loop wrappers. A second run decided nothing new: the same kernels
# and outputs bit for bit (round 21, B200, TML and Nanbeige; the chunk and stage graphs had one already). It cost 6-10 s
# of TML's 51 s of captures (12 s of 60 with stage steps), 1.4 s of Nanbeige's 12.6 s: host-bound Python forwards.
CAPTURE_WARMUPS = 1
# Decode graphs go up to the running bound by default (``graph_max_bs``): a step of more rows than the largest graph runs
# eagerly, and a looped model pays layers x loops launches for it (B200, TML-d24-varloop at a bound of 512 with graphs
# up to 256, an offline load of up to 288-294 running requests: 1.9x (sync) and 2.6-3.2x (stage steps) the time with
# graphs up to the bound, whose 32 graphs above 256 cost 12-20 s of start-up and 1.4-2.2 GiB). With speculative decoding
# the default largest graph stays at this size: every graph keeps a logits output of its own there (``own_logits``),
# memory that grows with the square of the limit.
DEFAULT_MAX_BS = 256
# Decode graphs of the default depth up to this batch size keep logits outputs of their own (a graph of another depth
# copies its logits into the output of its size, ``_shared_out``); a larger one writes them into the largest graph's
# output (``own_logits``). Outputs of their own add up to the sum of the captured sizes times the vocabulary, the
# square of the bound: TML-d24-varloop (200,058 float32 logits a row) kept 3.15 GiB at the default bound and 12.4 GiB
# at 512, where only 20 GiB were left beside the KV pool, and an engine with graphs up to 512 ran out of memory at
# start-up. The copy a shared output costs (bs x vocabulary values per step) is left to the sizes beyond the default.
# Speculative decoding keeps outputs of its own: one graph's logits may still be read while another replays.
OWN_LOGITS_MAX_BS = DEFAULT_MAX_BS
# Every 64 tokens up to 1024: a prompt of 65-1024 tokens pads by at most 63. (640 and 896 since round 4: H200, prompts of
# 256-1024 tokens at 16 requests/s with mixed steps, TTFT p99 68.7 -> 65.5 ms for Dory and 77 -> 69.4 for Nanbeige; the
# other 64-token steps since round 9: Nanbeige there, padding 9.2% -> 5.3% of the prompts' graph tokens, TTFT p99
# 67.4 -> 63.8-64.6 ms, ITL p99 22.8 -> 22.1, end to end -1%.)
PREFILL_BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1536, 2048, 3072, 4096)
# the scratch lane (``kernels.scratch_lane``) of prefill graphs that replay on the side stream, beside the decode graphs' (0)
# and the stage steps' side stream (1)
PREFILL_LANE = 2
# split prefill graphs (``prefill_split_loops``): buckets of at least this many tokens. Below, half a prefill graph is
# not much longer than a decode step, and splitting would cost a prompt's first token a decode step for little
# (IQuest-40B on two B200: 512 tokens take about 40 ms, a decode step beside ~11 running requests 19 ms).
SPLIT_MIN_TOKENS = 512
# mixed graphs: decode rows are padded to these (with dummy rows), prompts to the prefill
# buckets up to MIXED_MAX_TOKENS
MIXED_BATCH_SIZES = (8, 16, 24, 32, 48, 64, 96, 128)
MIXED_MAX_TOKENS = 1024
# a model that takes images: prompts with images ride in decode steps beside up to this many decoding requests
# (``Scheduler._mixed_pays``), whatever ``prefill_mixed_max_running`` is, so its mixed graphs go up to it (H200,
# COCO photos at 16 requests/s, ~60 decoding: end to end p50 3.64 -> 3.13 s, TTFT p99 103 -> 84 ms)
MIXED_IMAGE_MAX_RUNNING = 128
# The round-4 buckets below 1024 tokens: mixed graphs of more decode rows than ``prefill_mixed_max_running`` (only
# prompts with images, and a launch-bound model's prompts behind a cache hit, ride beside so many) take only these, and
# so does every prefill and mixed graph of a model whose graphs are costly to capture (``coarse_graph_buckets``).
COARSE_BUCKETS = (64, 128, 256, 384, 512, 640, 768, 896, 1024)
# A batch of one depth without a decode graph of its size and depth replays the depth graph of that size and depth
# where one exists (every row active: the decode graph's kernels, bit for bit) instead of capturing a decode graph while
# serving. B200, Dory with max_loops 4, every request at depth 4 (512 at 16/s): TTFT p99 1.25 s -> 0.11 s, ITL p99
# 163 -> 33 ms, end to end -16%, for +0.6-1.1% per step against a decode graph (the state copies, the masks, the logits
# copy). (A module switch for tests.)
UNIFORM_ON_DEPTH_GRAPHS = True


# extend graphs: requests and tokens per request are padded to these
EXTEND_REQS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
EXTEND_TOKENS = (16, 32, 48, 64, 96, 128, 192, 256)
EXTEND_MAX_TOKENS = 4096  # bs x n of the largest extend graph
EXTEND_EXTRA_SLOTS = 48  # slots beyond the running requests (48 x 16 tokens of prompts in a verification forward)


def default_batch_sizes(max_bs: int) -> list[int]:
    sizes = {1, 2, 4, 8, *range(16, max_bs + 1, 8), max_bs}
    return sorted(b for b in sizes if b <= max_bs)


def graph_max_bs(args) -> int:
    """The largest decode graph's batch size: ``cuda_graph_max_bs``, by default ``max_running_requests`` (with
    speculative decoding ``DEFAULT_MAX_BS``), never more than the running bound. Read by the graph runner and by
    whatever is sized for its largest graph (the tensor-parallel all-reduce buffers)."""
    limit = args.cuda_graph_max_bs or (DEFAULT_MAX_BS if args.speculative_algorithm else args.max_running_requests)
    return min(limit, args.max_running_requests)


def own_logits(bs: int, max_bs: int, shared_ok: bool) -> bool:
    """Whether the default depth's decode graph of ``bs`` rows keeps a logits output of its own (``OWN_LOGITS_MAX_BS``),
    else writes them into the largest graph's (``max_bs`` rows). ``shared_ok``: graphs may share outputs (not with
    speculative decoding, whose worker may hold one graph's logits while it replays another)."""
    return not shared_ok or bs <= OWN_LOGITS_MAX_BS or bs == max_bs


class CudaGraphRunner:
    def __init__(self, runner):
        self.runner = runner
        args = runner.args
        self.backend = runner.attn_backend
        self.batch_sizes = default_batch_sizes(graph_max_bs(args))
        self.max_bs = self.batch_sizes[-1]
        dev = runner.device
        self.input_ids = torch.zeros(self.max_bs, dtype=torch.int64, device=dev)
        self.positions = torch.zeros(self.max_bs, dtype=torch.int64, device=dev)
        # one row buffer per KV family (0 = the dummy row of each family)
        self.n_fam = len(runner.req_to_token_pool.tables)
        self.out_cache_locs = [torch.zeros(self.max_bs, dtype=torch.int64, device=dev) for _ in range(self.n_fam)]
        self.out_cache_loc = self.out_cache_locs[0]
        self.dummy_row = runner.req_to_token_pool.dummy_row
        self.token_rows = torch.full((self.max_bs,), self.dummy_row, dtype=torch.int64, device=dev)
        self.extend_ok = (getattr(self.backend, "supports_extend_graph", False) and self.n_fam == 1
                          and getattr(runner.model, "loop_range_graphs", False))
        # the backend's static tables hold a row per graph slot: an extend graph can have more
        # slots than requests run (prompts folded into a verification forward)
        self.extend_max_bs = max(self.max_bs, self._bucket(EXTEND_REQS, self.max_bs + EXTEND_EXTRA_SLOTS)
                                 or EXTEND_REQS[-1]) if self.extend_ok else self.max_bs
        self.backend.init_cuda_graph_state(self.extend_max_bs, runner.max_context_len)
        # decode graphs by (batch, depth, long context: ``_long``)
        self.graphs: dict[tuple[int, int, bool], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        # seconds the capture of each decode graph (batch, depth; not the long-context ones) took, its warm-up runs not
        # counted (``DepthGraphs.capture_cost``)
        self.capture_times: dict[tuple[int, int], float] = {}
        self.pool = None
        self.stream = torch.cuda.Stream(device=dev)
        self.prefill_ok = getattr(self.backend, "supports_prefill_graph", False) and not args.disable_prefill_graph
        # the prompt buckets of prefill and mixed graphs (``prefill_buckets`` keeps those a prompt can reach)
        coarse = bool(getattr(runner.model, "coarse_graph_buckets", False))
        self.p_buckets = tuple(b for b in PREFILL_BUCKETS if not coarse or b > COARSE_BUCKETS[-1] or b in COARSE_BUCKETS)
        # prefill graphs that may replay beside decode graphs (Scheduler, side-stream prefill).
        # Not with serial decoding (speculative decoding, no overlap scheduling): nothing replays
        # beside anything there, and every graph keeps the one pool. Nor with split prefill graphs, which replay on the
        # decode graphs' stream: they are on only where the scheduler would not use a side stream (``split_loops_blocker``).
        side = (self.prefill_ok and runner.prefill_side_stream and not args.speculative_algorithm
                and not args.disable_overlap_schedule and not getattr(runner, "prefill_split_loops", False))
        self.side_stream = torch.cuda.Stream(device=dev) if side else None
        self.prefill_pool = None
        if self.prefill_ok:
            n = PREFILL_BUCKETS[-1]
            self.p_input_ids = torch.zeros(n, dtype=torch.int64, device=dev)
            self.p_positions = torch.zeros(n, dtype=torch.int64, device=dev)
            self.p_out_cache_locs = [torch.zeros(n, dtype=torch.int64, device=dev) for _ in range(self.n_fam)]
            self.p_out_cache_loc = self.p_out_cache_locs[0]
            self.p_token_rows = torch.full((n,), self.dummy_row, dtype=torch.int64, device=dev)
            self.p_arange = torch.arange(n, dtype=torch.int64, device=dev)
            # (beside decode graphs the prefill graphs' attention needs scratch memory of its own)
            self.backend.prefill_graph_own_workspace = self.side_stream is not None
            self.backend.init_prefill_graph_state(n)
            self.prefill_graphs: dict[tuple[int, int], tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
            self.prefill_replays = 0
        # image rows of prefill / mixed graphs (a model that takes images): see the module docstring
        spec = getattr(runner.model, "image_spec", None)
        self.p_overlay = self._overlay(PREFILL_BUCKETS[-1], spec) if self.prefill_ok else None
        self.x_overlay = None
        # text prompts behind a prefix-cache hit replay mixed graphs too (``can_run_prefix``)
        self.prefix_text = bool(getattr(runner.model, "prefill_launch_bound", False))
        # (decode sizes beyond the scheduler's bound for mixed steps are never replayed)
        cap = args.prefill_mixed_max_running
        if spec is not None:  # (prompts with images ride beside more decoding requests: MIXED_IMAGE_MAX_RUNNING)
            cap = max(cap, MIXED_IMAGE_MAX_RUNNING)
        bound = next((m for m in MIXED_BATCH_SIZES if m >= cap), MIXED_BATCH_SIZES[-1])
        self.mixed_sizes = [m for m in MIXED_BATCH_SIZES if m <= min(self.max_bs, bound)]
        self.mixed_buckets = [b for b in self.prefill_buckets() if b <= MIXED_MAX_TOKENS] if self.prefill_ok else []
        single = next((m for m in MIXED_BATCH_SIZES if m >= args.prefill_mixed_max_running), MIXED_BATCH_SIZES[-1])
        # the prompt buckets of each decode size's mixed graphs
        self.mixed_n = {m: [b for b in self.mixed_buckets if m <= single or b in COARSE_BUCKETS] for m in self.mixed_sizes}
        self.mixed_ok = bool(self.prefill_ok and self.mixed_sizes and self.mixed_buckets and runner.mixed_graphs
                             and getattr(self.backend, "supports_mixed_graph", False))
        self.mixed_graphs: dict[tuple[int, int, int], torch.cuda.CUDAGraph] = {}
        self.mixed_replays = 0
        self.extend_graphs: dict[tuple[int, int, int, int], tuple] = {}
        self.extend_replays = 0
        self.eager_over_bound = 0  # decode steps eager for the graphs' KV bounds (can_run; logged the first time)
        if self.extend_ok:
            n = EXTEND_MAX_TOKENS
            self.e_input_ids = torch.zeros(n, dtype=torch.int64, device=dev)
            self.e_positions = torch.zeros(n, dtype=torch.int64, device=dev)
            self.e_out_cache_loc = torch.zeros(n, dtype=torch.int64, device=dev)
            self.e_token_rows = torch.full((n,), self.dummy_row, dtype=torch.int64, device=dev)
            self.e_state: dict[str, torch.Tensor] = {}
        t = time.perf_counter()
        gc.collect()  # once in full (what loading left behind); before each capture the young generations only
        self.capture(runner.default_loops)
        logger.info("captured %d decode graphs (depth %d) in %.1fs", len(self.graphs), runner.default_loops, time.perf_counter() - t)
        if self.prefill_ok:
            # at start-up too: a first-use capture would stall every running request
            # (Inkling 2 Mini, 1024 tokens: 0.4-0.5 s)
            t = time.perf_counter()
            buckets = self.prefill_buckets()
            for n in reversed(buckets):
                self._capture_prefill(n, runner.default_loops)
            logger.info("captured %d prefill graphs (depth %d) in %.1fs", len(buckets), runner.default_loops,
                        time.perf_counter() - t)
        from simpleloop.model_executor.depth_graph import startup_other_depths

        # the other depths a request may run, now (``startup_other_depths``: ``cuda_graph_other_depths``): their prefill
        # graphs (a prompt of another depth replays one; with the side stream it can only start there with one; their
        # depth graphs: ``DepthGraphs``), and with ``cuda_graph_all_depths`` their decode graphs too (decode logits into
        # the default depth's outputs of the same size). Mostly without warm-up runs (``warmups_for``: the graphs of the
        # same sizes at the default depth ran the same kernels)
        self.other_depths = startup_other_depths(runner)
        if self.other_depths:
            for d in self.declared_depths():
                if d == runner.default_loops:
                    continue
                t = time.perf_counter()
                if args.cuda_graph_all_depths:
                    for bs in reversed(self.batch_sizes):
                        self._capture_one(bs, d, into=self._shared_out(bs))
                for n in reversed(self.prefill_buckets() if self.prefill_ok else []):
                    self._capture_prefill(n, d)
                logger.info("captured the graphs of depth %d in %.1fs", d, time.perf_counter() - t)
        # split prefill graphs (``prefill_split_loops``): the default depth's buckets from SPLIT_MIN_TOKENS on
        self.split_graphs: dict[tuple[int, int, int], tuple] = {}  # (bucket, depth, piece) -> (graph, output)
        self.split_state: dict[int, dict[str, torch.Tensor]] = {}  # id(a rank's model) -> the state between pieces
        self.split_replays = 0
        self.split_at = runner.default_loops // 2
        split = [n for n in self.prefill_buckets() if n >= SPLIT_MIN_TOKENS] if self.split_ok() else []
        if split:
            t = time.perf_counter()
            for n in reversed(split):
                self._capture_split(n, runner.default_loops)
            logger.info("captured %d split prefill graphs (depth %d, loops %d + %d) in %.1fs", 2 * len(split),
                        runner.default_loops, self.split_at, runner.default_loops - self.split_at,
                        time.perf_counter() - t)
        if self.mixed_ok:
            # (their buffers only now: allocated before the decode and prefill graphs they would
            # move those graphs' memory, which is then laid out as without mixed graphs)
            n = self.mixed_buckets[-1] + self.mixed_sizes[-1]
            self.x_input_ids = torch.zeros(n, dtype=torch.int64, device=dev)
            self.x_positions = torch.zeros(n, dtype=torch.int64, device=dev)
            self.x_out_cache_locs = [torch.zeros(n, dtype=torch.int64, device=dev) for _ in range(self.n_fam)]
            self.x_token_rows = torch.full((n,), self.dummy_row, dtype=torch.int64, device=dev)
            self.x_last = torch.zeros(1, dtype=torch.int64, device=dev)  # row of the prompt's last token
            # one logits buffer for every mixed graph: an output per graph would keep
            # (1 + size) x vocabulary floats alive for each of them (gigabytes in all)
            self.x_logits = torch.empty(1 + self.mixed_sizes[-1], runner.vocab_size, dtype=torch.float32, device=dev)
            self.x_overlay = self._overlay(n, spec)
            self.backend.init_mixed_graph_state(self.mixed_buckets[-1])
            t = time.perf_counter()
            for n in reversed(self.mixed_buckets):
                for m in reversed(self.mixed_sizes):
                    if n in self.mixed_n[m]:
                        self._capture_mixed(n, m, runner.default_loops)
            logger.info("captured %d mixed graphs (depth %d) in %.1fs", len(self.mixed_graphs), runner.default_loops,
                        time.perf_counter() - t)
        # multi-request prefill graphs (model_executor/chunk_graph.py), after every other graph
        from simpleloop.model_executor.chunk_graph import ChunkGraphs, resolve_chunk_graphs

        self.chunk = ChunkGraphs(self) if resolve_chunk_graphs(runner, self.backend) else None
        self.cost: dict[tuple, float] = {}
        if self.prefill_ok and (self.mixed_ok or self.side_stream is not None):  # (what reads the timing)
            self.calibrate(runner.default_loops)
        # decode batches that mix depths (model_executor/depth_graph.py): the default depth's now, after every other graph
        from simpleloop.model_executor.depth_graph import DepthGraphs, depth_graphs_enabled

        self.depth = DepthGraphs(self) if depth_graphs_enabled(runner) else None
        # stage steps' passes (``depth_schedule``, model_executor/stage_graph.py), last: ``StageRunner.graphs``
        if runner.stage is not None:
            from simpleloop.model_executor.stage_graph import StageGraphs

            runner.stage.graphs = StageGraphs(self)

    # ---------------------------------------------------------------- capture
    def _new_graph(self):
        """A CUDA graph; with a layer split the chain of graphs over its devices
        (``distributed/layer_split.SegmentedGraph``), with tensor parallelism a graph per rank
        (``distributed/tensor_parallel.ParallelGraph``): the same ``replay`` / ``pool``."""
        several = getattr(self.runner, "split", None) or getattr(self.runner, "tp", None)
        return torch.cuda.CUDAGraph() if several is None else several.new_graph()

    @staticmethod
    def _capturing(graph, pool, stream):
        if isinstance(graph, torch.cuda.CUDAGraph):
            make_blas_handles([torch.device("cuda", torch.cuda.current_device())])
            return torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode=CAPTURE_MODE)
        return graph.capturing(pool, stream)  # (several devices: each one's handle made there)

    def _static_batch(self, bs: int, depth: int) -> ForwardBatch:
        r = self.runner
        return ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            input_ids=self.input_ids[:bs],
            positions=self.positions[:bs],
            out_cache_loc=self.out_cache_loc[:bs],
            out_cache_locs=None if r.kv_map is None else [t[:bs] for t in self.out_cache_locs],
            kv_map=r.kv_map,
            req_pool_indices=[self.dummy_row] * bs,
            seq_lens=[1] * bs,
            extend_lens=[1] * bs,
            num_loops=[depth] * bs,
            req_to_token_pool=r.req_to_token_pool,
            kv_pool=r.kv_pool,
            attn_backend=self.backend,
            cache_layout=r.cache_layout,
            logits_mode="last",
            token_rows=self.token_rows[:bs],
        )

    def capture(self, depth: int) -> None:
        shared_ok = not self.runner.args.speculative_algorithm
        for bs in reversed(self.batch_sizes):  # largest first so smaller graphs reuse its pool (and its logits: own_logits)
            into = None if own_logits(bs, self.max_bs, shared_ok) else self.graphs[(self.max_bs, depth, False)][1][:bs]
            self._capture_one(bs, depth, into=into)

    def declared_depths(self) -> list[int]:
        """The depths a request may run (``depth_graph.declared_depths``)."""
        from simpleloop.model_executor.depth_graph import declared_depths

        return declared_depths(self.runner)

    def _shared_out(self, bs: int):
        """The logits output of the default depth's decode graph of ``bs`` rows (a graph of another depth writes its
        logits there: its own output would keep bs x vocabulary floats alive per graph), or None."""
        g = self.graphs.get((bs, self.runner.default_loops, False))
        return None if g is None else g[1]

    _resets = 0  # how often the static inputs were reset

    def _reset_static_inputs(self) -> None:
        """Point every static input at the dummy row / slot before a capture: capture
        (and its warm-up) run the model on these buffers, and after earlier replays they
        still hold live requests' KV slots, which a warm-up would overwrite."""
        self._resets += 1  # (``replay_split``)
        self.input_ids.zero_()
        self.positions.zero_()
        for t in self.out_cache_locs:
            t.zero_()
        self.token_rows.fill_(self.dummy_row)
        if self.prefill_ok:
            self.p_input_ids.zero_()
            for t in self.p_out_cache_locs:
                t.zero_()
            self.p_token_rows.fill_(self.dummy_row)
        if self.extend_ok:
            self.e_input_ids.zero_()
            self.e_out_cache_loc.zero_()
            self.e_token_rows.fill_(self.dummy_row)
        if getattr(self, "x_input_ids", None) is not None:  # (allocated once the other graphs are captured)
            self.x_input_ids.zero_()
            self.x_positions.zero_()
            for t in self.x_out_cache_locs:
                t.zero_()
            self.x_token_rows.fill_(self.dummy_row)
        for ov in (getattr(self, "p_overlay", None), getattr(self, "x_overlay", None)):
            if ov is not None:
                ov.mask.zero_()
                ov.dirty = False

    @staticmethod
    def warmups_for(depth: int, captured) -> int:
        """Eager runs before the capture of a graph at ``depth``, ``captured`` the depths of the graphs of its size: none
        where one of them ran every kernel and GEMM shape of this one's, else ``CAPTURE_WARMUPS``. The passes after the
        first are alike, but the first one lacks what they add (Inkling's messages from the pass before, whose k / v GEMMs
        have shapes of their own): a graph of depth 1 warms no deeper one. A shape first met inside a capture is not timed
        and runs cuBLAS for the graph's life (``gemm.linear``), slower, and with other bits than an engine that timed it."""
        return 0 if any(d >= min(depth, 2) for d in captured) else CAPTURE_WARMUPS

    @torch.no_grad()
    def _capture_one(self, bs: int, depth: int, long: bool = False, into=None) -> None:
        """``long``: a long-context decode graph (``_long``), its kernels bound by the context length. The backend's
        ``capturing_long`` stays set until the graph is captured: the other devices of a layer split or of tensor
        parallelism make their metadata when a layer on them first sees the batch (warm-ups, capture). ``into``: a
        tensor the graph copies its logits into (its output then)."""
        self._reset_static_inputs()
        fb = self._static_batch(bs, depth)
        if long:
            self.backend.capturing_long = True
        try:
            self.backend.init_forward_metadata_capture_cuda_graph(fb)
            torch.cuda.synchronize()
            # warm up kernels, autotuners and lazily built tables, on the current stream: see _capture_mixed
            # (a decode graph of another depth is captured on first use, while serving)
            captured = [k[1] for k in self.graphs if k[0] == bs and k[2] == long]
            depth_graphs = getattr(self, "depth", None)  # (made after the default depth's decode graphs)
            if depth_graphs is not None and not long:
                captured += [k[1] for k in depth_graphs.graphs if k[0] == bs]
            for _ in range(self.warmups_for(depth, captured)):
                self.runner.run_decode_step(fb)
            torch.cuda.synchronize()
            # Per-batch caches filled during warm-up (e.g. conv token windows) must be
            # recomputed inside the graph, not baked in from tensors that die with ``fb``.
            fb.scratch.clear()
            graph = self._new_graph()
            t = time.perf_counter()
            with _gc_frozen(), self._capturing(graph, self.pool, self.stream):
                out = self.runner.run_decode_step(fb)
                if into is not None:
                    into.copy_(out)
                    out = into
            if not long:
                self.capture_times[(bs, depth)] = time.perf_counter() - t
        finally:
            if long:
                self.backend.capturing_long = False
        self.pool = graph.pool()
        self.graphs[(bs, depth, long)] = (graph, out)

    # ---------------------------------------------------------- prefill graphs
    def prefill_buckets(self) -> list[int]:
        """The buckets a fresh one-chunk prompt can be padded to."""
        chunk = self.runner.args.chunked_prefill_size
        chunk = chunk if chunk and chunk > 0 else self.p_buckets[-1]
        out, prev = [], 0
        for b in self.p_buckets:
            if b > self.runner.max_context_len or prev >= chunk:
                break
            out.append(b)
            prev = b
        return out

    def can_run_prefill(self, fb: ForwardBatch) -> bool:
        return (
            self.prefill_ok
            and self._images_ok(fb, self.p_overlay)
            and fb.forward_mode == ForwardMode.EXTEND
            and fb.logits_mode == "last"
            and fb.batch_size == 1
            and fb.seq_lens[0] == fb.extend_lens[0]  # no cached prefix, the whole prompt
            and fb.extend_lens[0] <= self.p_buckets[-1]
            and self._p_bucket(fb.extend_lens[0]) <= self.runner.max_context_len
        )

    def _prefill_batch(self, n: int, depth: int, row: int) -> ForwardBatch:
        r = self.runner
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            input_ids=self.p_input_ids[:n],
            positions=self.p_positions[:n],
            out_cache_loc=self.p_out_cache_loc[:n],
            out_cache_locs=None if r.kv_map is None else [t[:n] for t in self.p_out_cache_locs],
            kv_map=r.kv_map,
            req_pool_indices=[row],
            seq_lens=[n],
            extend_lens=[n],
            num_loops=[depth],
            req_to_token_pool=r.req_to_token_pool,
            kv_pool=r.kv_pool,
            attn_backend=self.backend,
            cache_layout=r.cache_layout,
            logits_mode="all",
            token_rows=self.p_token_rows[:n],
            mm=self.p_overlay,
        )

    @torch.no_grad()
    def _capture_prefill(self, n: int, depth: int) -> None:
        self._reset_static_inputs()
        self.p_positions[:n].copy_(self.p_arange[:n])
        fb = self._prefill_batch(n, depth, self.dummy_row)
        self.backend.init_forward_metadata_capture_prefill_graph(fb)
        own = self.side_stream is not None  # a pool and a capture stream apart from the decode graphs'
        stream, pool = (self.side_stream, self.prefill_pool) if own else (self.stream, self.pool)
        # beside decode graphs the kernels' scratch (``kernels.lane_scratch``: the MoE routing's counters) is a lane of
        # its own, as the stage steps' side stream's (lane 1); wherever the runner has a side stream, also for a model
        # with state slots whose scheduler leaves it unused (B200 by rule, ``settings.state_slots_keep_side_off``): the
        # same values
        lane = (lambda: scratch_lane(PREFILL_LANE)) if own else contextlib.nullcontext
        torch.cuda.synchronize()
        with lane():
            for _ in range(self.warmups_for(depth, [k[1] for k in self.prefill_graphs if k[0] == n])):
                self.runner.loop_runner.run(self.runner.model, fb)  # (on the current stream: see _capture_mixed)
        torch.cuda.synchronize()
        fb.scratch.clear()
        graph = self._new_graph()
        with _gc_frozen(), lane(), self._capturing(graph, pool, stream):
            hidden = self.runner.loop_runner.run(self.runner.model, fb)
        if own:
            self.prefill_pool = graph.pool()
        else:
            self.pool = graph.pool()
        self.prefill_graphs[(n, depth)] = (graph, hidden)

    def prefill_graph_ready(self, tokens: int, depth: int) -> bool:
        """A captured prefill graph takes a fresh prompt of ``tokens`` tokens at ``depth``."""
        if not self.prefill_ok or not 0 < tokens <= self.p_buckets[-1]:
            return False
        return (self._p_bucket(tokens), depth) in self.prefill_graphs

    def _p_bucket(self, tokens: int) -> int:
        """The prompt bucket that ``tokens`` (at most the largest) pad to."""
        return self.p_buckets[bisect.bisect_left(self.p_buckets, tokens)]

    _prefill_replay = None  # with a side stream: the last replay's (stream, event behind it)

    def replay_prefill(self, fb: ForwardBatch) -> torch.Tensor:
        t = fb.num_tokens
        n = self._p_bucket(t)
        depth = fb.num_loops[0]
        if (n, depth) not in self.prefill_graphs:
            t0 = time.perf_counter()
            torch.cuda.synchronize()  # (a side-stream prefill may still read the static inputs a capture resets)
            self._capture_prefill(n, depth)
            logger.info("captured prefill graph (%d tokens, depth %d) on first use in %.2fs", n, depth, time.perf_counter() - t0)
        stream = last = None
        if self.side_stream is not None:
            # the inputs, the pool and the workspaces are one replay's at a time. Beside one on the side stream runs a prompt
            # that takes a slot on the main one: a long prompt's chunk, or any while many requests decode.
            stream, last = torch.cuda.current_stream(self.side_stream.device), self._prefill_replay
            if last is not None and last[0] != stream:
                stream.wait_event(last[1])
        self._write_prefill(fb, t, n)
        graph, hidden = self.prefill_graphs[(n, depth)]
        graph.replay()
        self.prefill_replays += 1
        logits = self.runner.model.compute_logits(hidden[t - 1 : t]).float()
        if stream is not None:
            self._prefill_replay = stream, stream.record_event()
        return logits

    def _write_prefill(self, fb: ForwardBatch, t: int, n: int) -> None:
        """A prefill graph's static inputs and attention metadata for ``fb`` (``t`` tokens padded to ``n``)."""
        row = fb.req_pool_indices[0]
        self.p_input_ids[:t].copy_(self._write_images(self.p_overlay, fb))
        self.p_positions[:n].copy_(self.p_arange[:n])
        for g, dst in enumerate(self.p_out_cache_locs):
            dst[:t].copy_(fb.out_cache_loc if fb.out_cache_locs is None else fb.out_cache_locs[g])
        self.p_token_rows[:n].fill_(row)
        if n > t:
            self.p_input_ids[t:n].zero_()
            for dst in self.p_out_cache_locs:
                dst[t:n].zero_()  # padding writes only the dummy slot
            for table in self.runner.req_to_token_pool.tables:
                table[row, t:n] = 0  # and reads only it
        self.backend.init_forward_metadata_replay_prefill_graph(n, row)

    # ------------------------------------------------------ split prefill graphs
    def split_ok(self) -> bool:
        """Whether this engine has split prefill graphs: on (``ModelRunner.prefill_split_loops``), prefill graphs on the decode graphs' stream (no
        side stream), one device or tensor-parallel ranks (a layer split replays chains of graphs), text only, two
        loops or more."""
        r = self.runner
        return bool(getattr(r, "prefill_split_loops", False) and self.prefill_ok and self.side_stream is None
                    and r.default_loops >= 2 and getattr(r, "split", None) is None and self.p_overlay is None)

    def _split_program(self, piece: int, n: int):
        """``piece`` of the loop program over a prompt of ``n`` (padded) tokens, as a function of (a rank's model, its
        view of the batch): 0, the embeddings and loops [0, split_at), whose state it leaves in that model's buffers;
        1, the other loops from those buffers and the coda (``LoopRunner.run_loops`` / ``run_from``: a rank's program is
        the plain loop program, which ``TensorParallel.run`` runs on each rank)."""
        from simpleloop.loop.runner import LoopRunner

        lr, at = LoopRunner(), self.split_at

        def first(model, fb):
            state = lr.run_loops(model, fb, 0, at)
            bufs = self.split_state.get(id(model))
            if bufs is None:  # (the eager run before the first capture: outside any graph's pool)
                rows = self.p_buckets[-1]
                bufs = self.split_state[id(model)] = {
                    k: torch.empty((rows, *v.shape[1:]), dtype=v.dtype, device=v.device) for k, v in state.items()}
            for k, v in state.items():
                bufs[k][:n].copy_(v)

        def second(model, fb):
            bufs = self.split_state[id(model)]
            return lr.run_from(model, fb, {k: v[:n] for k, v in bufs.items()}, at)

        return first if piece == 0 else second

    def _run_split(self, piece: int, n: int, fb: ForwardBatch):
        program = self._split_program(piece, n)
        tp = getattr(self.runner, "tp", None)
        return tp.run(program, fb) if tp is not None else program(self.runner.model, fb)

    @torch.no_grad()
    def _capture_split(self, n: int, depth: int) -> None:
        """Both pieces of bucket ``n``'s prefill graph, without warm-up runs (the prefill graph of the bucket ran the
        same kernels) but one eager run of the first piece before the first capture, which allocates the state
        buffers. The second piece copies its output into the bucket's prefill graph's (rank 0's, which computes
        the logits), so that the graphs keep no second prompt-sized output per bucket (IQuest-40B, 13 buckets
        from 512 to 4096 tokens: 181 MB on rank 0): its own is pool memory that later captures reuse, as the
        other ranks' outputs are. (The two graphs replay one after the other on one stream, and a replay's logits
        are computed before the next one: the shared output is never read late.)"""
        self._reset_static_inputs()
        self.p_positions[:n].copy_(self.p_arange[:n])
        fb = self._prefill_batch(n, depth, self.dummy_row)
        self.backend.init_forward_metadata_capture_prefill_graph(fb)
        torch.cuda.synchronize()
        if not self.split_state:
            self._run_split(0, n, fb)
            torch.cuda.synchronize()
        into = self.prefill_graphs.get((n, depth))
        for piece in (0, 1):
            fb.scratch.clear()  # (each graph registers the static inputs it reads: its mirrors on the other ranks)
            graph = self._new_graph()
            with _gc_frozen(), self._capturing(graph, self.pool, self.stream):
                out = self._run_split(piece, n, fb)
                if piece == 1 and into is not None:
                    into[1].copy_(out)
                    out = into[1]
            self.pool = graph.pool()
            self.split_graphs[(n, depth, piece)] = (graph, out)

    def split_ready(self, tokens: int, depth: int) -> bool:
        """A fresh prompt of ``tokens`` tokens at ``depth`` has split prefill graphs."""
        return bool(self.split_graphs) and 0 < tokens <= self.p_buckets[-1] and (
            self._p_bucket(tokens), depth, 0) in self.split_graphs

    @torch.no_grad()
    def replay_split(self, fb: ForwardBatch, piece: int) -> torch.Tensor | None:
        """Replay ``piece`` of ``fb``'s split prefill graph (``split_ready``): 0 writes the static inputs, which the
        decode graphs replayed before piece 1 do not touch, but a graph captured on first use does: 1 writes them again
        then (else the prompt's later loops would go to the dummy KV row, and its own rows, never written, to the prefix
        cache). 1 returns the logits of the prompt's last token, as ``replay_prefill`` does. (Without autograd, as ``ModelRunner.forward`` calls ``replay_prefill``: the LM head's
        kernel is the small-M chooser's only then, ``kernels/gemm.py``.)"""
        t = fb.num_tokens
        n = self._p_bucket(t)
        if piece == 0 or self._resets != self._split_resets:
            self._split_resets = self._resets
            self._write_prefill(fb, t, n)
        graph, out = self.split_graphs[(n, fb.num_loops[0], piece)]
        graph.replay()
        if piece == 0:
            return None
        self.split_replays += 1
        return self.runner.model.compute_logits(out[t - 1 : t]).float()

    # -------------------------------------------------------------- image rows
    def _overlay(self, rows: int, spec) -> ImageOverlay | None:
        if spec is None:
            return None
        dev = self.runner.device
        return ImageOverlay(torch.zeros(rows, dtype=torch.bool, device=dev),
                            torch.zeros(rows, spec.hidden_size, dtype=self.runner.dtype, device=dev))

    def _write_images(self, ov: ImageOverlay | None, fb: ForwardBatch) -> torch.Tensor:
        """Before a replay: the batch's image rows into ``ov`` (or the mask cleared after a replay that
        had some); returns the batch's token ids with the placeholders' pseudo ids mapped to 0."""
        if ov is None:
            return fb.input_ids
        if ov.dirty:
            ov.mask.zero_()
            ov.dirty = False
        if fb.mm is None:
            return fb.input_ids
        model = self.runner.model
        rows, vals = model.image_rows(fb.mm)
        ov.dirty = True  # (first: a call interrupted behind the mask's write must not leave these rows to later prompts)
        ov.vals.index_copy_(0, rows, vals)
        ov.mask.index_fill_(0, rows, True)
        model.release_images(fb.mm)
        return torch.where(fb.input_ids >= PAD_BASE, 0, fb.input_ids)

    @staticmethod
    def _images_ok(fb: ForwardBatch, ov: ImageOverlay | None) -> bool:
        return fb.mm is None or (ov is not None and not isinstance(fb.mm, ImageOverlay))

    def can_run_prefix(self, fb: ForwardBatch) -> bool:
        """A prompt behind KV already in the cache (the chat template's opening, which every chat prompt
        shares; a later chunk): the mixed graph of its tokens with no decode rows (its decode rows all
        padding) instead of an eager forward, which costs Inkling 2 Mini about 60 ms of launches on
        B200. A prompt with image rows; on a model whose eager prefill is launch-bound
        (``LoopCausalLM.prefill_launch_bound``) a text prompt too. Sets ``fb.mixed_split`` to
        (tokens, 0) when it does."""
        if ((fb.mm is None and not self.prefix_text) or fb.mixed_split is not None or fb.batch_size != 1
                or fb.forward_mode != ForwardMode.EXTEND or fb.logits_mode != "last" or not self.mixed_ok):
            return False
        fb.mixed_split = (fb.extend_lens[0], 0)
        if self.can_run_mixed(fb):
            return True
        fb.mixed_split = None
        return False

    # ------------------------------------------------------------ mixed graphs
    def _mixed_batch(self, n: int, m: int, depth: int) -> ForwardBatch:
        r = self.runner
        t = n + m
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            input_ids=self.x_input_ids[:t],
            positions=self.x_positions[:t],
            out_cache_loc=self.x_out_cache_locs[0][:t],
            out_cache_locs=None if r.kv_map is None else [x[:t] for x in self.x_out_cache_locs],
            kv_map=r.kv_map,
            req_pool_indices=[self.dummy_row] * (1 + m),
            seq_lens=[n] + [1] * m,
            extend_lens=[n] + [1] * m,
            num_loops=[depth] * (1 + m),
            req_to_token_pool=r.req_to_token_pool,
            kv_pool=r.kv_pool,
            attn_backend=self.backend,
            cache_layout=r.cache_layout,
            logits_mode="all",
            token_rows=self.x_token_rows[:t],
            mixed_split=(n, m),
            mm=self.x_overlay,
        )

    def _run_mixed_step(self, fb: ForwardBatch) -> None:
        """The mixed graph's body: it leaves in ``x_logits[: 1 + m]`` the logits of the prompt's
        last token (its row is in ``x_last``) and of the one-token rows."""
        n, m = fb.mixed_split
        hidden = self.runner.loop_runner.run(self.runner.model, fb)
        if getattr(self.runner, "split", None) is not None:  # (the last layer's device: the rows are picked at home)
            hidden = self.runner.split.home(hidden)
        rows = torch.cat([hidden.index_select(0, self.x_last), hidden[n : n + m]])
        self.x_logits[: 1 + m].copy_(self.runner.model.compute_logits(rows))

    @torch.no_grad()
    def _capture_mixed(self, n: int, m: int, depth: int) -> None:
        self._reset_static_inputs()
        self.x_positions[:n].copy_(self.p_arange[:n])
        self.x_last.fill_(n - 1)
        fb = self._mixed_batch(n, m, depth)
        self.backend.init_forward_metadata_capture_mixed_graph(fb)
        torch.cuda.synchronize()
        # The warm-up runs on the current stream, not on the capture stream (as every capture's here).
        # On H200 an eager kernel on a stream other than the default one, at this point of start-up
        # or later, puts the CUDA context into a state where every later kernel launch, on any stream
        # and inside graphs too, starts ~0.2 us later: ~800 launches make a Dory decode step
        # 0.25-0.3 ms (3-5%) slower for the rest of the process. That is what capturing mixed graphs
        # cost the decode steps there (measured: fork online-h200, 2026-12-03; the decode and prefill
        # graphs' warm-ups, earlier in start-up, left the context as it was on the capture stream
        # too; the first-use tuning of the LM head's new row counts, 9 / 17 / 25 ..., warms up on the
        # current stream as well: ``kernels/gemm.py``).
        for _ in range(CAPTURE_WARMUPS):
            self._run_mixed_step(fb)
        torch.cuda.synchronize()
        fb.scratch.clear()
        graph = self._new_graph()  # (several devices: a chain of graphs, or a graph per rank)
        with _gc_frozen(), self._capturing(graph, self.pool, self.stream):
            self._run_mixed_step(fb)
        self.pool = graph.pool()
        self.mixed_graphs[(n, m, depth)] = graph

    @torch.no_grad()
    def calibrate(self, depth: int) -> None:
        """Time the captured graphs once at start-up, on the static buffers' dummy rows:
        ``cost[("d", m)]`` a decode step of m rows, ``("p", n)`` a prefill of bucket n,
        ``("m", n, m)`` the mixed step of both, in seconds (the best of three replays). The
        scheduler decides from them, and from the step times it measures while serving,
        whether a prompt rides in a decode step (``Scheduler._mixed_pays``: what the prompt
        pays for carrying the decoding requests is ``m - p``, what they save ``p + d - m``),
        in how many chunks (``_chunk_tokens``), and whether a decode step waits for a
        side-stream prefill or runs beside it (``_overlaps_more``)."""
        t0 = time.perf_counter()
        self._reset_static_inputs()
        dummy = self.dummy_row

        def best(graph, stream) -> float:
            out = float("inf")
            for _ in range(3):
                torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.cuda.stream(stream):
                    graph.replay()
                torch.cuda.synchronize()
                out = min(out, time.perf_counter() - t)
            return out

        self.cost: dict[tuple, float] = {}
        for m in self.batch_sizes:
            if (m, depth, False) in self.graphs:
                self.backend.init_forward_metadata_replay_cuda_graph(m, [dummy] * m, [1] * m)
                self.cost[("d", m)] = best(self.graphs[(m, depth, False)][0], self.stream)
        for n in self.prefill_buckets() if self.prefill_ok else []:
            if (n, depth) not in self.prefill_graphs:
                continue
            self.p_positions[:n].copy_(self.p_arange[:n])
            self.backend.init_forward_metadata_replay_prefill_graph(n, dummy)
            self.cost[("p", n)] = best(self.prefill_graphs[(n, depth)][0], self.side_stream or self.stream)
        for n in self.mixed_buckets if self.mixed_ok else []:
            for m in self.mixed_sizes:
                if (n, m, depth) not in self.mixed_graphs:
                    continue
                self.x_positions[:n].copy_(self.p_arange[:n])
                self.x_last.fill_(n - 1)
                self.backend.init_forward_metadata_replay_mixed_graph(n, dummy, m, [dummy] * m, [1] * m)
                self.cost[("m", n, m)] = best(self.mixed_graphs[(n, m, depth)], self.stream)
        self._reset_static_inputs()
        ms = lambda *key: f"{1000 * self.cost[key]:.2f}"  # noqa: E731
        logger.info("timed %d graphs in %.1fs; ms decode %s; prefill %s%s", len(self.cost), time.perf_counter() - t0,
                    " ".join(f"{m}:{ms('d', m)}" for m in self.batch_sizes if ("d", m) in self.cost and (m <= 8 or m % 32 == 0)),
                    " ".join(f"{n}:{ms('p', n)}" for n in self.prefill_buckets() if ("p", n) in self.cost),
                    "; mixed " + " ".join(f"{n}x{m}:{ms('m', n, m)}" for n in self.mixed_buckets
                                          for m in (self.mixed_sizes[0], self.mixed_sizes[-1]) if ("m", n, m) in self.cost)
                    if self.mixed_ok else "")

    def prefill_cost(self, tokens: int) -> float | None:
        """The start-up timing of the prefill graph a fresh prompt of ``tokens`` tokens replays
        (seconds, alone on the device), if it was timed."""
        if not 0 < tokens <= self.p_buckets[-1]:
            return None
        return self.cost.get(("p", self._p_bucket(tokens)))

    def mixed_size(self, tokens: int, rows: int, depth: int) -> tuple[int, int] | None:
        """The captured (prefill bucket, decode size) that a prompt (chunk) of ``tokens`` tokens
        and ``rows`` one-token requests of ``depth`` replay, or None. No rows: the smallest
        size, all of its rows padding (a prompt that goes on after the decoding requests ended)."""
        if not self.mixed_ok or not 0 <= rows <= self.mixed_sizes[-1] or not 0 < tokens <= self.mixed_buckets[-1]:
            return None
        m = self.mixed_sizes[bisect.bisect_left(self.mixed_sizes, rows)]
        ns = self.mixed_n[m]
        if not ns or tokens > ns[-1]:
            return None
        n = ns[bisect.bisect_left(ns, tokens)]
        return (n, m) if (n, m, depth) in self.mixed_graphs else None

    def decode_bucket(self, n: int) -> int:
        """The padded size of the decode graph that takes ``n`` requests (``n`` beyond the largest)."""
        i = bisect.bisect_left(self.batch_sizes, n)
        return self.batch_sizes[i] if i < len(self.batch_sizes) else n

    def can_carry(self, tokens: int, reqs: list, new) -> bool:
        """A mixed graph takes the next ``tokens`` prompt tokens of request ``new`` with the
        decoding requests ``reqs`` (scheduler requests: depth, KV length after their step)."""
        size = self.mixed_size(tokens, len(reqs), new.num_loops)
        return (size is not None and all(r.num_loops == new.num_loops for r in reqs)
                and new.kv_committed_len + size[0] <= self.runner.max_context_len
                and self.backend.mixed_graph_fits(size[0], [r.kv_committed_len + 1 for r in reqs], new.kv_committed_len))

    def can_run_mixed(self, fb: ForwardBatch) -> bool:
        if (fb.mixed_split is None or fb.forward_mode != ForwardMode.EXTEND or fb.logits_mode != "last"
                or not self._images_ok(fb, self.x_overlay)):
            return False
        t, b = fb.mixed_split
        size = self.mixed_size(t, b, fb.num_loops[0])
        prefix = fb.seq_lens[0] - fb.extend_lens[0]
        return (
            size is not None
            and fb.batch_size == 1 + b
            and fb.extend_lens[0] == t
            and prefix + size[0] <= self.runner.max_context_len  # (the bucket's padding has positions too)
            and fb.num_loops[0] == fb.num_loops[-1]
            and self.backend.mixed_graph_fits(size[0], fb.seq_lens[1:], prefix)
        )

    def replay_mixed(self, fb: ForwardBatch) -> torch.Tensor:
        """Logits [1 + b, V]: the prompt's last token, then the one-token requests. A view of
        the graphs' shared buffer: valid until the next mixed replay."""
        t, b = fb.mixed_split
        n, m = self.mixed_size(t, b, fb.num_loops[0])
        row, prefix = fb.req_pool_indices[0], fb.seq_lens[0] - fb.extend_lens[0]
        ids = self._write_images(self.x_overlay, fb)  # (the prompt's rows come first: the graph's rows too)
        self.x_input_ids[:t].copy_(ids[:t])
        self.x_input_ids[n : n + b].copy_(ids[t:])
        if prefix:  # a later chunk of the prompt (or one behind a cached prefix)
            torch.add(self.p_arange[:n], prefix, out=self.x_positions[:n])
        else:
            self.x_positions[:n].copy_(self.p_arange[:n])
        self.x_positions[n : n + b].copy_(fb.positions[t:])
        for g, dst in enumerate(self.x_out_cache_locs):
            src = fb.out_cache_loc if fb.out_cache_locs is None else fb.out_cache_locs[g]
            dst[:t].copy_(src[:t])
            dst[n : n + b].copy_(src[t:])
        self.x_token_rows[:n].fill_(row)
        self.x_token_rows[n : n + b].copy_(fb.token_rows[t:])
        self.x_last.fill_(t - 1)
        if n > t:  # prompt padding: writes only the dummy slot, and reads only it
            self.x_input_ids[t:n].zero_()
            for dst in self.x_out_cache_locs:
                dst[t:n].zero_()
            for table in self.runner.req_to_token_pool.tables:
                table[row, prefix + t : prefix + n] = 0
        if m > b:  # padded rows: the reserved request row at position 0
            self.x_input_ids[n + b : n + m].zero_()
            self.x_positions[n + b : n + m].zero_()
            for dst in self.x_out_cache_locs:
                dst[n + b : n + m].zero_()
            self.x_token_rows[n + b : n + m].fill_(self.dummy_row)
        pad = m - b
        self.backend.init_forward_metadata_replay_mixed_graph(
            n, row, m, fb.req_pool_indices[1:] + [self.dummy_row] * pad, fb.seq_lens[1:] + [1] * pad, prefix)
        self.mixed_graphs[(n, m, fb.num_loops[0])].replay()
        self.mixed_replays += 1
        return self.x_logits[: 1 + b]

    # ---------------------------------------------------------- extend graphs
    @torch.no_grad()
    def capture_fn(self, fn):
        """Warm ``fn`` up (``CAPTURE_WARMUPS`` runs, on the current stream: see ``_capture_mixed``), then capture it
        into a graph that shares this runner's pool and stream (with autograd off: under
        autograd the fused kernels fall back to reference ops). Returns (graph, fn's outputs)."""
        torch.cuda.synchronize()
        for _ in range(CAPTURE_WARMUPS):
            fn()
        torch.cuda.synchronize()
        graph = self._new_graph()
        with _gc_frozen(), self._capturing(graph, self.pool, self.stream):
            out = fn()
        self.pool = graph.pool()
        return graph, out

    @staticmethod
    def _bucket(sizes: tuple, n: int) -> int | None:
        i = bisect.bisect_left(sizes, n)
        return sizes[i] if i < len(sizes) else None

    def extend_shape(self, fb: ForwardBatch, slot: int | None = None) -> tuple[int, int] | None:
        """The (slots, tokens per slot) graph ``fb`` pads to, if any: a slot per request, of the
        longest request's bucket; with ``slot`` (a token bucket), slots of that many tokens
        and as many per request as its tokens need."""
        if not self.extend_ok or not fb.forward_mode.is_extend() or fb.out_cache_locs is not None:
            return None
        lens = fb.extend_lens
        n = self._bucket(EXTEND_TOKENS, max(lens)) if slot is None else slot
        if n is None or n not in EXTEND_TOKENS:
            return None
        slots = [max(1, -(-m // n)) for m in lens]
        bs = self._bucket(EXTEND_REQS, sum(slots))
        if bs is None or bs * n > EXTEND_MAX_TOKENS:
            return None
        ctx = self.runner.max_context_len
        prefix = fb.prefix_lens
        ends = [p + (j + 1) * n for p, k in zip(prefix, slots) for j in range(k)]  # KV length behind each slot
        if max(ends) > ctx or not self.backend.extend_graph_fits(bs, ends + [n] * (bs - len(ends))):
            return None
        return bs, n

    def _extend_batch(self, bs: int, n: int, depth: int, rows: list[int], seq_lens: list[int]) -> ForwardBatch:
        r = self.runner
        t = bs * n
        return ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            input_ids=self.e_input_ids[:t],
            positions=self.e_positions[:t],
            out_cache_loc=self.e_out_cache_loc[:t],
            req_pool_indices=rows,
            seq_lens=seq_lens,
            extend_lens=[n] * bs,
            num_loops=[depth] * bs,
            req_to_token_pool=r.req_to_token_pool,
            kv_pool=r.kv_pool,
            attn_backend=self.backend,
            cache_layout=r.cache_layout,
            logits_mode="all",
            token_rows=self.e_token_rows[:t],
        )

    @torch.no_grad()
    def _capture_extend(self, bs: int, n: int, start: int, stop: int, state) -> None:
        self._reset_static_inputs()
        t = bs * n
        self.e_positions[:t].copy_(torch.arange(n, device=self.e_positions.device).repeat(bs))
        if start > 0:
            for k, v in state.items():  # static inputs of a resumed range, one buffer per state tensor
                if k not in self.e_state:
                    self.e_state[k] = torch.zeros((EXTEND_MAX_TOKENS, *v.shape[1:]), dtype=v.dtype, device=v.device)
                self.e_state[k][:t].zero_()
        fb = self._extend_batch(bs, n, stop, [self.dummy_row] * bs, [n] * bs)
        self.backend.init_forward_metadata_capture_extend_graph(fb)
        model, loops = self.runner.model, self.runner.loop_runner

        def body():
            fb.scratch.clear()  # per-batch caches belong inside the graph
            st = None if start == 0 else {k: v[:t] for k, v in self.e_state.items()}
            return loops.run_loops(model, fb, start, stop, st)

        self.extend_graphs[(bs, n, start, stop)] = self.capture_fn(body)

    def extend_shapes(self, max_bs: int, tokens: tuple[int, ...]) -> list[tuple[int, int]]:
        """(requests, tokens per request) graph shapes up to ``max_bs`` requests."""
        return [(bs, n) for bs in EXTEND_REQS if bs <= max_bs for n in tokens if bs * n <= EXTEND_MAX_TOKENS]

    @torch.no_grad()
    def capture_extend_graphs(self, shapes: list[tuple[int, int]], start: int, stop: int, state=None) -> int:
        """Capture the extend graphs of ``shapes`` for loops ``[start, stop)`` now (start-up), so that
        no first-use capture stalls a running batch; largest first, as the decode graphs."""
        n_new = 0
        for bs, n in sorted(shapes, key=lambda x: -x[0] * x[1]):
            if (bs, n, start, stop) not in self.extend_graphs:
                self._capture_extend(bs, n, start, stop, state)
                n_new += 1
        return n_new

    def replay_extend(self, fb: ForwardBatch, start: int, stop: int, state=None, shape: tuple[int, int] | None = None):
        """Loops ``[start, stop)`` over ``fb`` (``LoopRunner.run_loops``) from a graph; returns
        the state of ``fb``'s tokens (copies: the graph's outputs are rewritten by its next
        replay)."""

        bs, n = shape or self.extend_shape(fb)
        key = (bs, n, start, stop)
        if key not in self.extend_graphs:
            t0 = time.perf_counter()
            self._capture_extend(bs, n, start, stop, state)
            logger.info("captured extend graph (%d x %d tokens, loops %d-%d) on first use in %.2fs", bs, n, start + 1,
                        stop, time.perf_counter() - t0)
        real, lens, prefix = fb.batch_size, fb.extend_lens, fb.prefix_lens
        total, t = fb.num_tokens, bs * n
        dev = self.e_input_ids.device
        # request i takes slots[i] consecutive slots (one unless its tokens need more, see the
        # module docstring); rows / ends: the request row and the KV length behind every slot
        slots = [max(1, -(-m // n)) for m in lens]
        rows = [r for r, k in zip(fb.req_pool_indices, slots) for _ in range(k)]
        ends = [p + (j + 1) * n for p, k in zip(prefix, slots) for j in range(k)]
        used = len(rows)
        rows += [self.dummy_row] * (bs - used)
        ends += [n] * (bs - used)
        uniform = used == bs and all(m == k * n for m, k in zip(lens, slots))
        if uniform:
            dst = None
            self.e_input_ids[:t].copy_(fb.input_ids)
            self.e_positions[:t].copy_(fb.positions)
            self.e_out_cache_loc[:t].copy_(fb.out_cache_loc)
            self.e_token_rows[:t].copy_(fb.token_rows)
        else:
            # request i occupies rows [s * n, s * n + lens[i]) from its first slot s on; the rest
            # is padding: later positions of the same request (causal attention hides them
            # from the real ones), written to and read from the dummy slot
            ctx = self.runner.max_context_len
            pos, tok_rows, dst_host, pad_r, pad_c = [], [], [], [], []
            s = 0
            for i in range(real):
                p, m, row, k = prefix[i], lens[i], fb.req_pool_indices[i], slots[i]
                pos.extend(range(p, p + k * n))
                tok_rows.extend([row] * (k * n))
                dst_host.extend(range(s * n, s * n + m))
                if m < k * n:
                    pad_r.extend([row] * (k * n - m))
                    pad_c.extend(range(p + m, p + k * n))
                s += k
            for _ in range(bs - used):
                pos.extend(range(n))
                tok_rows.extend([self.dummy_row] * n)
            meta = h2d([pos, tok_rows], torch.int64, dev)
            dst = h2d(dst_host, torch.int64, dev)
            self.e_positions[:t].copy_(meta[0])
            self.e_token_rows[:t].copy_(meta[1])
            self.e_input_ids[:t].zero_()
            self.e_out_cache_loc[:t].zero_()
            self.e_input_ids[dst] = fb.input_ids
            self.e_out_cache_loc[dst] = fb.out_cache_loc
            if pad_r:
                pad = h2d([pad_r, pad_c], torch.int64, dev)
                self.runner.req_to_token_pool.req_to_token[pad[0], pad[1]] = 0
            assert max(pos) < ctx
        if start > 0:
            for k, v in state.items():
                if dst is None:
                    self.e_state[k][:t].copy_(v)
                else:
                    self.e_state[k][:t].zero_()
                    self.e_state[k][dst] = v
        self.backend.init_forward_metadata_replay_extend_graph(bs, n, rows, ends)
        graph, out = self.extend_graphs[key]
        graph.replay()
        self.extend_replays += 1
        return {k: (v[:total].clone() if dst is None else v[dst]) for k, v in out.items()}

    # ----------------------------------------------------------------- replay
    def _long(self, fb: ForwardBatch) -> bool:
        """A decode batch past the backend's graph KV bound that its long-context graphs take (trtllm)."""
        long_graph = getattr(self.backend, "long_graph", None)
        return long_graph is not None and long_graph(fb.seq_lens)

    def can_run(self, fb: ForwardBatch) -> bool:
        if not (fb.forward_mode == ForwardMode.DECODE and fb.logits_mode == "last" and fb.batch_size <= self.max_bs):
            return False
        # depths sorted: a uniform depth takes the decode graphs (past their KV bound, the long-context ones);
        # mixed depths take the depth graphs, which are captured at the decode graphs' bound only
        uniform = fb.num_loops[0] == fb.num_loops[-1]
        if not (uniform or self.depth is not None):
            return False
        if self.backend.cuda_graph_fits(fb.seq_lens) or (uniform and self._long(fb)):
            return True
        self.eager_over_bound += 1
        if self.eager_over_bound == 1:
            logger.warning("a decode batch of %d requests (%d KV entries, the longest %d) is past the CUDA graphs' KV "
                           "bounds and runs eagerly (CudaGraphRunner.eager_over_bound counts such steps)",
                           fb.batch_size, sum(fb.seq_lens), max(fb.seq_lens))
        return False

    def replay(self, fb: ForwardBatch) -> torch.Tensor:
        if fb.num_loops[0] != fb.num_loops[-1]:  # depths differ (sorted): a depth graph
            return self.depth.replay(fb)
        n = fb.batch_size
        bs = self.batch_sizes[bisect.bisect_left(self.batch_sizes, n)]
        depth = fb.num_loops[0]
        long = self._long(fb)
        if (bs, depth, long) not in self.graphs:
            if UNIFORM_ON_DEPTH_GRAPHS and not long and self.depth is not None:
                # the depth graph of its size and depth (every row active), else a deeper one as a stand-in (its later
                # loops masked: ``DepthGraphs.stand_in``) until its own decode graph is worth capturing
                g = depth if (bs, depth) in self.depth.graphs else self.depth.stand_in(bs, depth, uniform=True)
                if g is not None:
                    return self.depth.replay(fb, g)
            t = time.perf_counter()
            torch.cuda.synchronize()  # (a side-stream prefill may still read the static inputs a capture resets)
            # the logits into the default depth's output of this size (an output of its own keeps bs x vocabulary floats
            # alive), not with speculative decoding (a worker may hold one graph's logits while it replays another)
            shared = None if long or self.runner.args.speculative_algorithm else self._shared_out(bs)
            self._capture_one(bs, depth, long, into=shared)
            logger.info("captured decode graph (batch %d, depth %d%s) on first use in %.2fs", bs, depth,
                        ", long context" if long else "", time.perf_counter() - t)
        self.input_ids[:n].copy_(fb.input_ids)
        self.positions[:n].copy_(fb.positions)
        for g, dst in enumerate(self.out_cache_locs):
            dst[:n].copy_(fb.out_cache_loc if fb.out_cache_locs is None else fb.out_cache_locs[g])
        if fb.token_rows is not None:
            self.token_rows[:n].copy_(fb.token_rows)
        if bs > n:
            self.input_ids[n:bs].zero_()
            self.positions[n:bs].zero_()
            for dst in self.out_cache_locs:
                dst[n:bs].zero_()
            self.token_rows[n:bs].fill_(self.dummy_row)
        pad = bs - n
        self.backend.init_forward_metadata_replay_cuda_graph(
            bs, fb.req_pool_indices + [self.dummy_row] * pad, fb.seq_lens + [1] * pad
        )
        graph, out = self.graphs[(bs, depth, long)]
        graph.replay()
        return out[:n]
