"""CUDA graphs of the parts of a stage pass (``loop/stage.py``, ``depth_schedule="carry"``).

A stage pass is three parts over three sets of rows: embed + prelude on the rows that start a token (``pre``), one
loop pass on every row with a token in progress, each at its own pass (of three kinds, ``loop_kind``: ``plain`` where
every row is at its first pass, ``later`` where none is, ``mixed`` where some are), coda + LM head on the rows that end
one (``coda``). Each part is a graph per padded batch size (the decode graphs' sizes, ``CudaGraphRunner.batch_sizes``)
of what the eager part runs (``loop/stage.py`` ``run_part``): its rows (request-pool rows), positions and passes in
static inputs, read from the loop-state store of ``StageRunner`` by row and written back.
The KV rows come from the request tables inside the graph (plus each row's pass offset in the stacked slots); the
attention tables are the decode graphs' static ones (``RelBiasAttnBackend.cg``), which each graph builds from its static
inputs by kernels of its own (``device_decode_tables``; on the host before each replay where the backend has none): the
parts run one after another on one stream, as decode graphs do, so one set serves them all. Padding rows point at the
dummy request row (KV row 0, the store's dummy row) and, with ``skip_unused_rows`` (the default), are not used rows
(``ForwardBatch.active_rows``, a static input too). Sampling runs between the graphs, eagerly (``StageRunner``).

With ``stage_side_stream`` (by default on with these graphs) a second set of ``pre`` and ``coda`` graphs replays on a
second stream beside the loop passes (``StageRunner.step``, ``plan_step``'s lag; the step's first preludes and last
codas, beside no pass, replay the main stream's): they have static inputs, attention tables, a memory pool and a capture
stream of their own, and their kernels take scratch lane 1 (``kernels.scratch_lane``: the MoE routing's counters);
cuBLASLt plans that need a workspace are off on the device (``cublaslt.streams_overlap``). The two streams touch
disjoint rows: a row idles at the pass in which its coda and next prelude run. The two streams' kernels contend for the
SMs (measured in docs/user_guide/loop_depth.md, mixed-stage steps): ``stage_side_sms`` captures the side graphs on a green
context of that many SMs, which leaves the others to the loop pass (the same values; scratch lane 1 knows its SMs, so
that a cooperative launch that does not fit them takes its kernels' non-cooperative path: the TRT-LLM-gen MoE's fused
routing of more tokens than the context holds at once runs as three launches, ``triton_ops.cooperative_fits``).

Captured at start-up after the decode and depth graphs, every size; the GEMMs run at the decode graphs' row counts
(timed already), so one warm-up run per graph compiles what is new (the mixed pass's kernels)."""

from __future__ import annotations

import bisect
import contextlib
import logging
import os
import time

import torch

from simpleloop.kernels import scratch_lane
from simpleloop.loop.stage import CODA, LOOP_KINDS, PRE, loop_kind, run_part, seq_lens, stage_batch
from simpleloop.model_executor.forward_batch import skip_unused_rows
from simpleloop.utils.device import copy_h2d

logger = logging.getLogger(__name__)

# The stage graphs build their attention tables inside the graph (``RelBiasAttnBackend.device_decode_tables``) where the
# backend can; 0 builds them on the host before each replay, as the decode graphs do.
DEVICE_TABLES = os.environ.get("SIMPLELOOP_STAGE_DEVICE_TABLES", "1") == "1"

# ``stage_side_sms`` None: the side graphs' share of the SMs, in whole groups of 8 (measured on B200:
# docs/user_guide/loop_depth.md, mixed-stage steps)
SIDE_SMS_SHARE = 0.65


def side_sms(arg: int | None, sm_count: int) -> int:
    """The SMs of the side graphs' green context for ``stage_side_sms`` = ``arg`` (at most ``sm_count``, checked at
    start-up: ``settings.resolve_depth_schedule``) on a GPU of ``sm_count`` SMs; 0: no green context (every SM)."""
    if arg is not None:
        return 0 if arg == sm_count else arg
    return int(sm_count * SIDE_SMS_SHARE) // 8 * 8


# eight bytes of 1: eight used rows in one int64 entry of a lane's fourth input row (``used_words``)
_EIGHT_USED = 0x0101010101010101


def used_words(n: int, bs: int) -> list[int]:
    """The fourth input row of a part of ``n`` requests padded to ``bs`` rows (``_Lane``): ``bs`` int64 entries whose
    bytes, read as bool, mark the first ``n`` rows used (row 8k + j: byte j of entry k, little-endian)."""
    full, part = divmod(n, 8)
    words = [_EIGHT_USED] * full + ([_EIGHT_USED & ((1 << 8 * part) - 1)] if part else [])
    return words + [0] * (bs - len(words))


class _Lane:
    """What the graphs of one stream share: the batch's static inputs, the attention tables (None: the decode
    graphs'), the capture stream and pool. The inputs are one block written by one H2D copy before each replay, rows
    of 16 entries (16-byte aligned views, see DepthGraphs): request-pool rows, positions, loop passes, and ``used``,
    the used rows (``ForwardBatch.active_rows``: a part's requests, not its padding) as the bytes of the fourth row,
    written before the forward as ``inkling_triton.active_rows`` requires."""

    def __init__(self, max_bs: int, device, tables, stream, lane: int, sms: int | None = None) -> None:
        self.inputs = torch.zeros(4, -(-max_bs // 16) * 16, dtype=torch.int64, device=device)
        self.used = self.inputs[3].view(torch.bool)  # (entry k holds rows 8k .. 8k + 7: ``used_words``)
        self.tables, self.stream, self.lane = tables, stream, lane
        self.sms = sms  # (the SMs of its stream's green context; None: every SM)
        self.pool = None


class StageGraphs:
    def __init__(self, gr) -> None:
        self.gr = gr
        r = gr.runner
        self.stage = r.stage
        self.model = r.model
        self.sizes = list(gr.batch_sizes)
        # the padding rows skip what the model can skip for them (``ForwardBatch.active_rows``), as a depth graph's
        # stopped rows do
        self.skip_padding = skip_unused_rows()
        # the attention tables built inside each graph from its static inputs (``device_decode_tables``), else on the
        # host before each replay
        self.device_tables = DEVICE_TABLES and hasattr(gr.backend, "device_decode_tables")
        self.main = _Lane(gr.max_bs, r.device, None, gr.stream, 0)
        # (the side graphs are captured on the stream they replay on: its cuBLAS workspace is theirs, and with
        # ``stage_side_sms`` its green context's SMs, which a graph's kernels keep wherever it is replayed)
        self.side = self.green = None
        if r.args.stage_side_stream:
            stream = torch.cuda.Stream(device=r.device)
            sms = side_sms(r.args.stage_side_sms, torch.cuda.get_device_properties(r.device).multi_processor_count)
            if sms:
                try:
                    from torch.cuda.green_contexts import GreenContext

                    self.green = GreenContext(num_sms=sms, device_id=r.device.index or 0)
                    stream = self.green.Stream()
                except Exception as e:  # noqa: BLE001 - no green contexts here (driver, cuda-bindings)
                    if r.args.stage_side_sms is not None:
                        raise
                    self.green = None
                    logger.warning("stage side stream on every SM: no green context (%s)", e)
            if self.green is not None and self.green.sm_count != sms and r.args.stage_side_sms is not None:
                raise ValueError(f"stage_side_sms={sms}: green contexts on this GPU come in groups of SMs, and this "
                                 f"one would have {self.green.sm_count}: ask for a count it gives exactly")
            self.side = _Lane(gr.max_bs, r.device, gr.backend.stage_side_tables(), stream, 1,
                              self.green.sm_count if self.green is not None else None)
        self.on_side = False  # (``on_side_stream``: the parts queued now run on the side stream)
        self.events: dict = {}
        self.logits: dict[int, torch.Tensor] = {}  # padded size -> the coda graphs' output (the decode graphs')
        self.graphs: dict[tuple[str, int, int], torch.cuda.CUDAGraph] = {}  # (kind, padded size, lane)
        self.replays = 0
        t = time.perf_counter()
        for bs in reversed(self.sizes):  # largest first, as the decode graphs
            for kind in (PRE, *LOOP_KINDS, CODA):
                self.capture(kind, bs, self.main)
            if self.side is not None:  # (the main lane's: a step's first preludes and last codas, beside no pass)
                for kind in (PRE, CODA):
                    self.capture(kind, bs, self.side)
        logger.info("captured %d stage graphs in %.1fs%s", len(self.graphs), time.perf_counter() - t,
                    "" if self.side is None else " (pre / coda on the side stream too" + (
                        f", a green context of {self.green.sm_count} SMs)" if self.green else ")"))

    def _batch(self, kind: str, bs: int, lane: _Lane):
        passes = lane.inputs[2, :bs] if kind in LOOP_KINDS else None
        rows, pos = lane.inputs[0, :bs], lane.inputs[1, :bs]
        fb = stage_batch(self.gr.runner, self.stage.ids, rows, pos, passes, [self.gr.dummy_row] * bs, [0] * bs,
                         [0] * bs if passes is not None else None)
        if self.skip_padding:
            fb.active_rows = lane.used[:bs]
        return fb

    def _body(self, kind: str, bs: int, lane: _Lane, metadata: dict | None) -> None:
        """The part ``kind`` (``run_part``) over the first ``bs`` rows of the lane's static inputs; ``metadata``: the
        attention tables (static ones; None: built here, ``device_tables``). The batch is built here, inside the graph:
        its KV rows follow the replay's inputs."""
        fb = self._batch(kind, bs, lane)
        if metadata is None:
            metadata = self.gr.backend.device_decode_tables(lane.inputs[0, :bs], lane.inputs[1, :bs],
                                                            lane.inputs[2, :bs] if kind in LOOP_KINDS else None,
                                                            lane.tables)
        fb.attn_metadata = metadata
        logits = run_part(self.stage, kind, fb, lane.inputs[2, :bs] if kind in LOOP_KINDS else None)
        if kind == CODA:
            self.logits[bs].copy_(logits)

    @torch.no_grad()
    def capture(self, kind: str, bs: int, lane: _Lane) -> None:
        from simpleloop.model_executor.cuda_graph_runner import _gc_frozen

        gr = self.gr
        if kind == CODA and bs not in self.logits:
            out = gr._shared_out(bs)
            self.logits[bs] = out if out is not None else torch.empty(
                bs, gr.runner.vocab_size, dtype=torch.float32, device=gr.runner.device)
        lane.inputs[0].fill_(gr.dummy_row)
        lane.inputs[1:].zero_()
        lane.used[0] = True  # (the warm-up's launches need a used row: ``active_rows``)
        if self.device_tables:
            metadata = None
        else:
            fb = self._batch(kind, bs, lane)
            gr.backend.init_forward_metadata_capture_cuda_graph(fb, lane.tables)
            metadata = fb.attn_metadata
        # (the warm-up and the capture in the lane: its scratch, and its SMs, which a cooperative launch must fit, so a
        # launch the side stream's green context cannot hold takes its kernels' other path in both)
        with scratch_lane(lane.lane, lane.sms):
            torch.cuda.synchronize()
            # one warm-up, on the current stream (eager kernels on another stream slow every later launch on H200,
            # gemm._graph_us): what is new to the mixed pass compiles here
            self._body(kind, bs, lane, metadata)
            torch.cuda.synchronize()
            graph = gr._new_graph()
            pool = gr.pool if lane is self.main else lane.pool
            with _gc_frozen(), gr._capturing(graph, pool, lane.stream):
                self._body(kind, bs, lane, metadata)
        if lane is self.main:
            gr.pool = graph.pool()
        else:
            lane.pool = graph.pool()
        self.graphs[(kind, bs, lane.lane)] = graph

    # ---------------------------------------------------------------------------- streams
    @contextlib.contextmanager
    def on_side_stream(self):
        """Queue the parts (and eager work) of the block on the side stream."""
        prev = self.on_side
        self.on_side = True
        try:
            with torch.cuda.stream(self.side.stream):
                yield
        finally:
            self.on_side = prev

    def leave_side_stream(self) -> None:
        """The parts are queued on the main stream again, wherever a step was stopped (``Scheduler.recover``)."""
        self.on_side = False

    def record(self, key) -> None:
        ev = self.events.get(key)
        if ev is None:
            ev = self.events[key] = torch.cuda.Event()
        ev.record()

    def wait(self, key) -> None:
        torch.cuda.current_stream().wait_event(self.events[key])

    # ---------------------------------------------------------------------------- replay
    def fits(self, rows: int, seq_lens: list[int]) -> bool:
        """Whether a step of ``rows`` requests whose KV lengths reach ``seq_lens`` fits the graphs (their row count,
        the attention tables' capacity)."""
        return rows <= self.sizes[-1] and self.gr.backend.cuda_graph_fits(seq_lens)

    def _replay(self, kind: str, req_rows: list[int], positions: list[int], passes: list[int] | None = None) -> int:
        lane = self.side if self.on_side else self.main
        n = len(req_rows)
        assert n >= 1, "a part needs a used row (inkling_triton.active_rows)"
        bs = self.sizes[bisect.bisect_left(self.sizes, n)]
        pad = bs - n
        rows = list(req_rows) + [self.gr.dummy_row] * pad
        pos = list(positions) + [0] * pad
        p = None if passes is None else list(passes) + [0] * pad
        copy_h2d(lane.inputs[:, :bs], [rows, pos, p or [0] * bs, used_words(n, bs)], torch.int64)
        if not self.device_tables:
            self.gr.backend.init_forward_metadata_replay_cuda_graph(bs, rows, seq_lens(pos), p, lane.tables)
        self.graphs[(kind, bs, lane.lane)].replay()
        self.replays += 1
        return bs

    def prelude(self, req_rows: list[int], positions: list[int]) -> None:
        self._replay(PRE, req_rows, positions)

    def core(self, req_rows: list[int], positions: list[int], passes: list[int]) -> None:
        self._replay(loop_kind(passes), req_rows, positions, passes)

    def coda(self, req_rows: list[int], positions: list[int]) -> torch.Tensor:
        bs = self._replay(CODA, req_rows, positions)
        return self.logits[bs][: len(req_rows)]
