"""Tensor parallelism: one model on several devices of one node, in one process.

Every device (rank) holds a replica of the model with its share of the attention heads and
MLP columns (``layers/linear.py``: a column-parallel projection keeps ``1/N`` of its outputs,
a row-parallel one ``1/N`` of its inputs) and the K/V of its heads. A rank computes a
partial of every row-parallel projection's output; the sum of the partials (all-reduce) is
the hidden state, which every rank then holds: two all-reduces per layer visit. Unlike a
layer split this adds speed where the weights' memory traffic is what a step waits for,
and costs the all-reduces where it is not.

The ranks run the same program side by side:

* The all-reduce on CUDA (bf16, devices that can write each other's memory) is one kernel
  per rank (``kernels/tp_allreduce.py``): the ranks' kernels find each other through device
  memory that peers write over the peer mapping, so nothing on the host has to order them.
* At decode sizes the all-reduce runs together with the residual add and RMSNorm that take its
  sum (``RowParallelLinear`` hands on a ``PendingSum``, the norm fuses it: one kernel instead of
  two, 320 times a step for IQuest-40B).
* CUDA graphs: a graph per rank and step (``ParallelGraph``), replayed together.
* Eager forwards: a thread per rank (``_Worker``), one running at a time (``_Turns``). A rank runs until its next
  all-reduce, leaves its partial there and passes the turn on; the last rank of the round
  launches every rank's kernel, one after the other with nothing in between, and each rank
  goes on with its sum when its turn comes. A kernel waits on its device for its peers'
  kernels, so nothing may happen on the host between their launches: a JIT library that is
  loaded to every device, or a copy from that device, would wait for the kernel that waits
  for a launch behind it. (Launched by each rank at its own turn, the first forwards of a
  fresh process hung exactly there: FlashInfer's CuTe-DSL GEMM kernels load to all devices.)
* Large partials of eager forwards (prefill chunks) take another way (``row_parallel``): the
  row-parallel projection is computed in pieces of tokens, and each finished piece goes to the
  peer's inbox on a copy stream (the copy engine, over the peer mapping) while the next piece
  is computed; the last rank of the round adds each rank's partial and its inbox. Ordered by
  events, which eager forwards may wait on across devices: only the last piece's copy and the
  add are not hidden behind the projection (IQuest-40B, 8192 tokens: the all-reduce kernel
  takes 203 us a call, the copy engine 133 us for the whole partial).
* Without the kernel (CPU, other dtypes, no peer access, ranks on one GPU) the last rank adds
  the partials up on the host's behalf (rank order, fp32 for the 16-bit types, rounded once:
  the kernel's arithmetic) and hands every rank its copy.

The scheduler, the allocators and the request tables stay on rank 0. KV slots are indices,
the same on every rank; the tables have a replica per device and each rank has its own
attention backend, as the devices of a layer split have (``layer_split.DeviceSet``).
Embeddings and norms are replicated; logits are computed on rank 0.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import queue
import threading
import weakref

import torch

from simpleloop.distributed import parallel_state
from simpleloop.distributed.layer_split import DeviceSet, _move
from simpleloop.layers.linear import PendingSum
from simpleloop.loop.runner import LoopRunner
from simpleloop.model_executor.forward_batch import ForwardBatch
from simpleloop.utils.device import CAPTURE_MODE, make_blas_handles

logger = logging.getLogger(__name__)

# Eager forwards overlap the all-reduce of a row-parallel projection with the projection itself
# from partials of this many bytes on (``TensorParallel.row_parallel``), in pieces (``overlap_pieces``).
OVERLAP_MIN_BYTES = 16 << 20
# ... and from projections of at least this many FLOPs: the pieces cost host work (a launch, two events
# and a copy each) that only a long projection pays back. Ouro-2.6B's eager prefill (34 and 94 GFLOP per
# projection at 8192 tokens, already host-bound) fell from 38.1k to 19.9k tok/s with the pieces;
# IQuest-40B's o_proj (215 GFLOP) gains with them: without it the prefill gained 1.1-1.9% instead
# of 3.1-3.4%.
OVERLAP_MIN_FLOP = 128e9
OVERLAP_PIECE_ROWS = 512  # the last (smallest) piece: its copy and the add are what the projection does not hide


def overlap_pieces(rows: int, smallest: int = OVERLAP_PIECE_ROWS) -> list[int]:
    """Rows of the pieces of an overlapped projection: halving from the first (8192 rows: 4096,
    2048, 1024, 512, 512), so the copies of the large pieces hide behind the projection of the next
    ones and the copy that does not (the last piece's) is short. Equal pieces of 2048 rows left
    about 100 us of the 203 us all-reduce exposed (IQuest-40B)."""
    out, rest = [], rows
    while rest >= 2 * smallest:
        take = rest // 2
        out.append(take)
        rest -= take
    out.append(rest)
    return out
# Partials of up to this many tokens (decode batches) are all-reduced together with the residual add
# and the RMSNorm that take their sum: one kernel instead of two (kernels/tp_allreduce.py,
# ``reduce_add_norm``). (FlashInfer's TRT-LLM all-reduce fusion, which vLLM uses, with its workspace
# made in one process: its first call did not return.)
FUSE_MAX_TOKENS = 256 if os.environ.get("SIMPLELOOP_TP_FUSE", "1") == "1" else 0
# ... with more than four ranks, from this many rows on: fewer rows take the plain one-shot kernel and then the norm,
# which is faster there. IQuest-40B TP=8 decode, the same tree with and without the fusion (one node,
# twice each), unfused / fused tok/s: 103.1 / 98.4-98.5 at batch 1, 1357-1358 / 1352-1355 at 16, 2486 /
# 2453-2457 at 32, 3203-3228 / 3083-3111 at 48 (6 CTAs a row), 3669-3713 / 3788-3791 at 56, 4243-4255 / 4323-4398 at 64.
FUSE_MIN_ROWS_MANY_RANKS = int(os.environ.get("SIMPLELOOP_TP_FUSE_MIN_ROWS", "56"))
# Two ranks: partials of up to this many tokens take the one-shot Lamport all-reduce (kernels/tp_allreduce.py).
LAMPORT_ROWS = 2048

# Models built from the sharded layers alone (class names; a model may also set
# ``supports_tensor_parallel = True``): attention heads and MLP columns per rank, everything
# else replicated.
TP_MODELS = ("OuroForCausalLM", "IQuestLoopCoderForCausalLM", "NanbeigeForCausalLM")


def parse_tp_devices(spec: str | None, size: int, device: torch.device) -> list[torch.device]:
    """The ranks' devices: ``spec`` ("cuda:0,cuda:1"; a device may repeat: ranks of a test on
    one device), else the first ``size`` CUDA devices, else ``device`` for every rank."""
    if spec:
        devices = [torch.device(x.strip()) for x in spec.split(",")]
        devices = [torch.device("cuda:0") if d.type == "cuda" and d.index is None else d for d in devices]
        if len(devices) != size:
            raise ValueError(f"tp_devices={spec!r} names {len(devices)} devices for tp_size={size}")
        return devices
    if device.type != "cuda":
        return [device] * size
    if torch.cuda.device_count() < size:
        raise ValueError(f"tp_size={size}: {torch.cuda.device_count()} CUDA devices are visible")
    return [torch.device(f"cuda:{i}") for i in range(size)]


class _Stopped(Exception):
    """Another rank's thread failed."""


class _Worker:
    """A rank's thread for eager forwards. The calling thread, the only one a Ctrl-C reaches, shares a C queue and plain locks
    with it and takes those by their own ``with``: an interrupt leaves none of them held (one inside a method of
    ``threading.Condition`` or ``ThreadPoolExecutor``, which are Python code, kept their lock: the next forward hung)."""

    def __init__(self, name: str):
        self.jobs = queue.SimpleQueue()
        threading.Thread(target=self._work, args=(self.jobs,), name=name, daemon=True).start()
        weakref.finalize(self, self.jobs.put, None)

    @staticmethod
    def _work(jobs) -> None:
        while (job := jobs.get()) is not None:
            call, running = job
            try:
                call()
            finally:
                del job, call  # (nothing of a forward stays with an idle thread)
                running.release()

    def start(self, call):
        """Run ``call`` (which raises nothing) behind the thread's earlier ones; returns a lock that is held until it has ended."""
        running = threading.Lock()
        running.acquire()
        self.jobs.put((call, running))
        return running


class _Turns:
    """Whose turn it is among the rank threads of one eager forward, and what they exchange."""

    def __init__(self, n: int):
        self.n = n
        self.go = [threading.Lock() for _ in range(n)]  # held: not this rank's turn
        for lock in self.go[1:]:
            lock.acquire()
        self.done = [False] * n
        self.failed = False
        self.partials: list = [None] * n
        self.copied: list = [None] * n  # overlapped all-reduce: each rank's partial and the event of its last copy
        self.sums: list = [None] * n
        self.calls = [0] * n  # all-reduces per rank: the ranks must run the same program

    def wait(self, rank: int) -> None:
        self.go[rank].acquire()
        if self.failed:
            raise _Stopped

    def _let(self, rank: int) -> None:
        with contextlib.suppress(RuntimeError):  # (it may go already: another rank failed)
            self.go[rank].release()

    def pass_on(self, rank: int, finished: bool = False) -> None:
        """The next unfinished rank's turn."""
        if finished:
            self.done[rank] = True
        turn = next((q for q in ((rank + k) % self.n for k in range(1, self.n + 1)) if not self.done[q]), None)
        if turn is not None:
            self._let(turn)

    def fail(self) -> None:
        self.failed = True
        for rank in range(self.n):
            self._let(rank)


class ParallelGraph:
    """A captured step as one CUDA graph per rank. Same interface as ``torch.cuda.CUDAGraph``
    where the graph runner uses it (``replay``, ``pool``).

    Capture: rank 0's graph holds what the runner captures (the program and the LM head); the
    programs run inside (``TensorParallel.run``) are captured for the other ranks afterwards,
    each on its device. Replay: the static inputs' copies to the ranks (one kernel on rank 0,
    ``TensorParallel.send_mirrors``), then every rank's graph; the all-reduce kernels inside pair
    the ranks up."""

    def __init__(self, tp: "TensorParallel"):
        self.tp = tp
        self.graphs: list = []
        self.mirrors: list[tuple[torch.Tensor, torch.Tensor]] = []  # static inputs, home -> rank
        self._mirrored: set = set()
        self.table = None  # the mirrors' (source, destination, bytes) on rank 0's device (send_mirrors)
        self.programs: list = []
        self._pools: list = [None] * tp.size

    @contextlib.contextmanager
    def capturing(self, pool=None, stream=None):
        tp = self.tp
        assert tp.capture is None, "nested graph capture"
        pools = list(pool) if pool is not None else [None] * tp.size
        make_blas_handles(tp.devices)  # (every rank's graph is captured by this thread)
        for dev in tp.devices:
            torch.cuda.synchronize(dev)
        tp.capture = self
        try:
            graph = torch.cuda.CUDAGraph()
            with tp._on(0), torch.cuda.graph(graph, pool=pools[0], stream=stream or tp.streams[0],
                                             capture_error_mode=CAPTURE_MODE):
                yield self
            self.graphs, pools[0] = [graph], graph.pool()
            for r in range(1, tp.size):
                # outside a capture: the rank's views of the batches (their static mirrors, the
                # rank's attention metadata)
                views = [tp.view(fb, r) for _program, fb in self.programs]
                torch.cuda.synchronize(tp.devices[r])
                graph = torch.cuda.CUDAGraph()
                with tp._on(r), torch.cuda.graph(graph, pool=pools[r], stream=tp.streams[r],
                                                 capture_error_mode=CAPTURE_MODE):
                    for (program, _fb), view in zip(self.programs, views):
                        program(tp.models[r], view)
                self.graphs.append(graph)
                pools[r] = graph.pool()
            self._pools = pools
        finally:
            tp.capture = None
            self.programs = []

    def pool(self):
        return tuple(self._pools)

    def replay(self) -> None:
        tp = self.tp
        tp.send_mirrors(self)
        try:
            for r, graph in enumerate(self.graphs):
                graph.replay()
                tp.replayed(r)
        except BaseException:  # a rank's graph is out, another's may not be: let its kernels go
            tp.release()
            raise


class TPLoopRunner:
    """The engine's loop runner with tensor parallelism: a whole forward's loop program (``LoopRunner.run``) on every
    rank (``TensorParallel.run``), rank 0's result returned. Its other entry points would run on rank 0 alone, so
    they raise; a rank's program is the plain one (``rank``), which ``TensorParallel.run`` runs on each rank."""

    def __init__(self, tp: "TensorParallel"):
        self.tp = tp
        self.rank = LoopRunner()

    def run(self, model, fb):
        return self.tp.run(self.rank.run, fb)

    def run_loops(self, model, fb, start, stop, state=None):
        raise NotImplementedError("loop ranges (speculative verification by depth) are not tensor-parallel")

    def run_range(self, model, fb, state, start, stop):
        raise NotImplementedError("a forward a loop at a time (prefill pieces) is not tensor-parallel")

    def run_from(self, model, fb, state, start):
        raise NotImplementedError("resuming a forward after its first loops (automatic depth) is not tensor-parallel")

    def run_masked(self, model, fb, views, active):
        raise NotImplementedError("depth graphs are not tensor-parallel")


class TensorParallel(DeviceSet):
    """The ranks of one model: their devices, model replicas, KV pools and the all-reduce."""

    def __init__(self, devices: list[torch.device]):
        super().__init__(devices)
        self.size = len(devices)
        self.models: list = []
        self.kv_pools: list = []
        self.kernel = None  # the all-reduce inside graphs (kernels/tp_allreduce.AllReduce)
        self.same_gpu = self._cuda and self._logical()
        if self._cuda:
            home = torch.cuda.current_device()
            self._warm_streams()
            torch.cuda.set_device(home)
        self._turns: _Turns | None = None
        self._workers: list | None = None
        self.eager_runs = 0  # forwards run by rank threads (tests, statistics)
        self.overlapped = 0  # all-reduces of eager forwards overlapped with their projection (statistics)
        self.overlap_min_bytes = OVERLAP_MIN_BYTES
        self.overlap_min_flop = OVERLAP_MIN_FLOP
        self.fuse_max_tokens = 0  # all-reduce + add + norm in one kernel up to this many tokens (create_fusion)
        self.hidden = 0
        self.fused = 0  # eager calls of it (statistics)
        self._sent = self._done = self._recorded = None  # graph replays: the mirrors' events (send_mirrors)

    @classmethod
    def from_args(cls, args, device: torch.device) -> "TensorParallel":
        if args.device_map:
            raise NotImplementedError("tensor parallelism over a layer split (tp_size with device_map)")
        if args.speculative_algorithm:
            raise NotImplementedError("speculative decoding with tensor parallelism: drafter passes and loop-range "
                                      "graphs are single-device")
        return cls(parse_tp_devices(args.tp_devices, args.tp_size, device))

    # --------------------------------------------------------------- building
    def check_model(self, model_cls) -> None:
        if model_cls.__name__ not in TP_MODELS and not getattr(model_cls, "supports_tensor_parallel", False):
            raise NotImplementedError(f"{model_cls.__name__} does not support tensor parallelism "
                                      "(see distributed/tensor_parallel.py)")

    def building(self, rank: int):
        """Modules constructed inside are ``rank``'s: its share of heads and columns."""
        return parallel_state.building_rank(rank, self.size, self)

    def build_replicas(self, runner, model_cls) -> None:
        """The other ranks' models (rank 0's is the runner's), each on its device with its
        shard of the weights."""
        self.models = [runner.model]
        prev = torch.get_default_dtype()
        torch.set_default_dtype(runner.dtype)
        try:
            for r in range(1, self.size):
                with self.building(r), torch.device(self.devices[r]):
                    model = model_cls(runner.hf_config, runner.runtime)
                self.models.append(model.eval())
        finally:
            torch.set_default_dtype(prev)
        for model in self.models[1:]:
            runner._load_weights(model)
        # weights loaded through the runner's model later (tests, tools) reach every rank
        for name in ("load_weights", "init_dummy_weights"):
            setattr(runner.model, name, self._on_every_rank(name))

    def _on_every_rank(self, name: str):
        fns = [getattr(m, name) for m in self.models]

        def call(*args, **kwargs):
            if name == "load_weights" and args and iter(args[0]) is args[0]:
                raise TypeError("load_weights with tensor parallelism: every rank reads the weights, pass "
                                "something that can be iterated again")
            return [fn(*args, **kwargs) for fn in fns][0]

        return call

    def free_memory(self) -> float:
        """Free bytes a rank can count on: the smallest device's, shared by the ranks on it."""
        return min(torch.cuda.mem_get_info(d)[0] / sum(d == e for e in self.devices) for d in self.devices)

    def create_pools(self, runner, rows: list[int]) -> None:
        """A KV pool per rank: the same slots and rows, its heads."""
        from simpleloop.mem_cache.memory_pool import LoopKVPool

        self.kv_pools = [runner.kv_pool] + [
            LoopKVPool(self.models[r].cache_layout, rows[0], runner.dtype, self.devices[r], families=runner.families,
                       family_sizes=rows)
            for r in range(1, self.size)
        ]

    def create_rank_backends(self, runner, name: str):
        return self.create_backends(runner, name, own=lambda r: dict(
            model=self.models[r], kv_pool=self.kv_pools[r], cache_layout=self.models[r].cache_layout))

    def _view_fields(self, fb: ForwardBatch, d: int) -> dict:
        return dict(input_ids=self._local(fb.input_ids, d), kv_pool=self.kv_pools[d],
                    cache_layout=self.models[d].cache_layout)

    def create_kernel(self, runner) -> bool:
        """The all-reduce kernel, where it can run: bf16 partials, every rank's device writing
        its peers' memory. Its inboxes hold the largest partial of a forward (a prefill chunk,
        the largest graph). Without it all-reduces go through the host and there are no CUDA
        graphs (a graph belongs to one device)."""
        if not self._cuda:
            return False
        why = None
        if runner.dtype != torch.bfloat16:
            why = f"the all-reduce kernel takes bf16 partials, not {runner.dtype}"
        elif self.same_gpu:
            # (tests) the ranks' kernels would spin on one GPU for each other beside the other kernels
            # of the step, some of which need all their CTAs resident at once
            why = "the ranks share a GPU"
        elif not all(torch.cuda.can_device_access_peer(a.index, b.index)
                     for a in self.devices for b in self.devices if a != b):
            why = "the devices cannot access each other's memory"
        if why is not None:
            logger.warning("tensor parallelism without the all-reduce kernel and without CUDA graphs: %s", why)
            return False
        from simpleloop.kernels.tp_allreduce import AllReduce
        from simpleloop.model_executor.cuda_graph_runner import PREFILL_BUCKETS, graph_max_bs

        args = runner.args
        hidden = int(runner.hf_config.hidden_size)
        graph_rows = graph_max_bs(args)  # (the largest decode graph's rows)
        tokens = max(graph_rows, PREFILL_BUCKETS[-1], args.chunked_prefill_size or 0)
        # The one-shot Lamport protocol takes decode batches and, with two ranks, partials of up to
        # LAMPORT_ROWS tokens (prefill graphs, mixed steps), where it beats the push kernel; more ranks send
        # partials from TWO_SHOT_MIN_ELEMENTS on through the two-shot kernel.
        rows = max(graph_rows, FUSE_MAX_TOKENS, LAMPORT_ROWS if self.size == 2 else 0)
        # the multicast two-shot kernel: decode batches only (two ranks' prefill graphs keep the one-shot kernel)
        mc_rows = max(graph_rows, FUSE_MAX_TOKENS)
        self.kernel = AllReduce(self.devices, tokens * hidden, lamport_elements=rows * hidden, mc_elements=mc_rows * hidden)
        if self.size == 2 and not self.same_gpu:
            # the overlapped all-reduce of eager forwards: an inbox per rank for its peer's partial
            # (two, for even and odd calls), a copy stream per rank, and per rank and inbox the
            # event after which the rank has read it
            cap = self.kernel.cap
            self.overlap_inbox = [torch.empty(2, cap, dtype=torch.bfloat16, device=d) for d in self.devices]
            self.copy_streams = [torch.cuda.Stream(device=d) for d in self.devices]
            self.inbox_read = [[torch.cuda.Event() for _ in range(2)] for _ in self.devices]
            self._overlap_calls = 0
        # the first launch loads the kernel: before any capture, on every rank
        xs = [torch.zeros(1, 16, dtype=torch.bfloat16, device=d) for d in self.devices]
        self._meet(lambda r: self.kernel.reduce(r, xs[r]))
        return True

    def _meet(self, launch) -> None:
        """``launch(rank)`` on every rank's stream at start-up: a kernel each, which waits for its peers'. Not on every rank
        (an interrupt in between): they are let go, or the next engine on these devices would wait for them."""
        try:
            for r in range(self.size):
                with torch.cuda.stream(self.streams[r]):
                    launch(r)
            for d in self.devices:
                torch.cuda.synchronize(d)
        except BaseException:
            self.kernel.release()
            raise
        torch.cuda.set_device(self.devices[0])

    def loop_runner(self) -> TPLoopRunner:
        return TPLoopRunner(self)

    # ---------------------------------------------------------------- running
    def run(self, program, fb: ForwardBatch):
        """``program(model, fb)`` on every rank; rank 0's result."""
        cap = self.capture
        if cap is not None:  # rank 0 now, inside the runner's capture; the other ranks after it
            cap.programs.append((program, fb))
            return program(self.models[0], fb)
        views = [self.view(fb, r) for r in range(self.size)]
        self.eager_runs += 1
        return self._in_turns([functools.partial(program, self.models[r], views[r]) for r in range(self.size)])[0]

    def _in_turns(self, fns: list) -> list:
        """Every rank's function in a thread of its own, one running at a time: a rank runs until its next all-reduce,
        or to its end. (Rank 0's too: a Ctrl-C reaches this thread only, never a rank between its launches.)"""
        turns = self._turns = _Turns(self.size)
        out, errors = [None] * self.size, []
        # every thread works on the streams that are current here, so that a device's work
        # stays in one order whoever launches it
        streams = [torch.cuda.current_stream(d) for d in self.devices] if self._cuda else []

        def work(rank: int) -> None:
            try:
                turns.wait(rank)
                with contextlib.ExitStack() as stack, torch.no_grad():
                    for s in streams:
                        stack.enter_context(torch.cuda.stream(s))
                    stack.enter_context(self._on(rank))
                    out[rank] = fns[rank]()
            except _Stopped:
                pass
            except BaseException as e:  # noqa: BLE001 - reported by the calling thread
                errors.append(e)
                turns.fail()
            finally:
                turns.pass_on(rank, finished=True)

        if self._workers is None:
            self._workers = [_Worker(f"tp-rank{r}") for r in range(self.size)]
        try:
            for running in [w.start(functools.partial(work, r)) for r, w in enumerate(self._workers)]:
                with running:
                    pass
        except BaseException:  # (an interrupt; an engine's recovery releases once more)
            self.release()
            raise
        self._turns = None
        if not errors and len(set(turns.calls)) > 1:
            errors.append(RuntimeError(f"tensor-parallel ranks ran different programs: {turns.calls} all-reduces"))
        if errors:
            # all-reduce kernels of this forward may be waiting for peers that will not come
            self.release()
            raise errors[0]
        return out

    def release(self) -> None:
        """After a forward that did not end on every rank: the ranks' threads stop at their next turn and are waited for (one
        that waits for a turn that never comes would keep the next forward from starting), and the all-reduce kernels that
        wait for a peer's go (``AllReduce.release``)."""
        if self._turns is not None:
            self._turns.fail()  # (forgotten after it: an interrupt here leaves it to the next release)
        for w in self._workers or ():
            with w.start(int):  # (behind what is left of the forward)
                pass
        self._turns = None
        if self.kernel is not None:
            self.kernel.release()

    # ------------------------------------------------- all-reduce + residual + RMSNorm
    def create_fusion(self, runner) -> bool:
        """The all-reduce fused with the residual add and RMSNorm that take its sum, for decode-size
        partials (the all-reduce kernel's buffers and call sequence)."""
        from simpleloop.kernels.tp_allreduce import AllReduce

        hidden = self.hidden = int(runner.hf_config.hidden_size)
        if self.kernel is None or runner.dtype != torch.bfloat16 or FUSE_MAX_TOKENS <= 0 or hidden % 8 \
                or hidden > AllReduce.MAX_HIDDEN:
            return False
        self.fuse_max_tokens = min(FUSE_MAX_TOKENS, self.kernel.max_fused_rows)
        self.kernel.prepare_mc(hidden)  # (host queries: before any capture)
        # its first launch on every rank now, together (module loading; see AllReduce.__init__)
        xs = [torch.zeros(1, hidden, dtype=torch.bfloat16, device=d) for d in self.devices]
        w = [torch.ones(hidden, dtype=torch.bfloat16, device=d) for d in self.devices]
        self._meet(lambda r: self.kernel.reduce_add_norm(r, xs[r], xs[r], w[r], 1e-6))
        return True

    def defers(self, x: torch.Tensor) -> bool:
        """Whether a row-parallel projection of ``x`` hands its partial on unsummed (``PendingSum``):
        the all-reduce then runs with the RMSNorm that takes it. Partials the multicast two-shot kernel takes
        (``AllReduce.mc_takes``): always. Otherwise the one-shot kernel's: with more than two ranks, not the partials
        that the two-shot kernel takes faster than the one-shot one does; with more than four, not those of fewer
        than ``FUSE_MIN_ROWS_MANY_RANKS`` rows (the same for every rank: by the shape)."""
        rows = x.shape[0]
        if not (0 < rows <= self.fuse_max_tokens and x.dim() == 2 and x.dtype == torch.bfloat16):
            return False
        kernel = getattr(self, "kernel", None)
        if kernel is not None and kernel.mc_takes(rows, self.hidden):
            return True
        return ((self.size == 2 or rows * self.hidden < self._two_shot_min())
                and (self.size <= 4 or rows >= FUSE_MIN_ROWS_MANY_RANKS))

    @staticmethod
    def _two_shot_min() -> int:
        from simpleloop.kernels import tp_allreduce

        return tp_allreduce.TWO_SHOT_MIN_ELEMENTS

    def all_reduce_add_norm(self, rank: int, x: torch.Tensor, residual: torch.Tensor, norm) -> tuple[torch.Tensor, torch.Tensor]:
        """``norm(sum, residual)`` where sum is every rank's ``x`` summed: (rmsnorm(sum + residual),
        sum + residual). One kernel per rank inside graphs; in eager forwards the last rank of the
        round launches every rank's, as for the all-reduce (ranks on one GPU: the host's sum, then
        the norm)."""
        if self.capture is not None:
            return self.kernel.reduce_add_norm(rank, x.contiguous(), residual.contiguous(), norm.weight, norm.eps)
        if self.same_gpu:
            return norm(self.all_reduce(rank, x), residual)
        turns = self._turns
        if turns is None:
            raise RuntimeError("a tensor-parallel layer ran outside TensorParallel.run")
        turns.calls[rank] += 1
        if any(turns.done):
            turns.fail()
            raise RuntimeError("tensor-parallel ranks ran different programs")
        turns.partials[rank] = (x.contiguous(), residual.contiguous(), norm.weight, norm.eps)
        if all(p is not None for p in turns.partials):  # the last rank of the round
            turns.sums = [self.kernel.reduce_add_norm(r, *args) for r, args in enumerate(turns.partials)]
            turns.partials = [None] * self.size
            self.fused += 1
        turns.pass_on(rank)
        turns.wait(rank)
        return turns.sums[rank]

    def all_reduce_add_norm2(self, rank: int, x: torch.Tensor, residual: torch.Tensor, first, second):
        """``second(first(sum), residual)`` (a sandwich norm, ``layers/basic.norm_add_norm``) where sum is every
        rank's ``x`` summed: one kernel per rank where the Lamport protocol takes it, as
        ``all_reduce_add_norm`` (in eager forwards the last rank of the round launches every rank's)."""
        from simpleloop.layers.basic import norm_add_norm

        x, residual = x.contiguous(), residual.contiguous()
        kernel = self.kernel
        ok = (kernel is not None and not self.same_gpu and x.dtype == torch.bfloat16
              and kernel.fuses_sandwich(x))
        if self.capture is not None:
            if ok:
                return kernel.reduce_add_norm2(rank, x, residual, first.weight, first.eps, second.weight, second.eps)
            return norm_add_norm(self.all_reduce(rank, x), residual, first, second)
        turns = self._turns
        if turns is None:
            raise RuntimeError("a tensor-parallel layer ran outside TensorParallel.run")
        if not ok:  # (the sum, then the usual kernels)
            return norm_add_norm(self.all_reduce(rank, x), residual, first, second)
        turns.calls[rank] += 1
        if any(turns.done):
            turns.fail()
            raise RuntimeError("tensor-parallel ranks ran different programs")
        turns.partials[rank] = (x, residual, first.weight, first.eps, second.weight, second.eps)
        if all(p is not None for p in turns.partials):  # the last rank of the round
            turns.sums = [kernel.reduce_add_norm2(r, *args) for r, args in enumerate(turns.partials)]
            turns.partials = [None] * self.size
            self.fused += 1
        turns.pass_on(rank)
        turns.wait(rank)
        return turns.sums[rank]

    def row_parallel(self, rank: int, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """A row-parallel projection of rank ``rank``: ``x @ weight.T`` summed over the ranks."""
        from simpleloop.kernels.gemm import linear

        rows, out_dim = x.shape[0], weight.shape[0]
        if (self.capture is None and self._turns is not None and getattr(self, "overlap_inbox", None) is not None
                and x.dim() == 2 and x.dtype == torch.bfloat16 and rows * out_dim * 2 >= self.overlap_min_bytes
                and 2 * rows * weight.shape[1] * out_dim >= self.overlap_min_flop and rows * out_dim <= self.kernel.cap):
            return self._row_parallel_overlapped(rank, x, weight)
        return self.all_reduce(rank, linear(x, weight))

    def _row_parallel_overlapped(self, rank: int, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The projection in pieces of tokens; each finished piece goes to the peer's inbox on this
        rank's copy stream while the next one is computed. The last rank of the round makes every
        rank's stream wait for its peer's copies and adds (``TensorParallel`` docstring)."""
        turns = self._turns
        turns.calls[rank] += 1
        if any(turns.done):
            turns.fail()
            raise RuntimeError("tensor-parallel ranks ran different programs")
        rows, out_dim = x.shape[0], weight.shape[0]
        peer, parity = 1 - rank, self._overlap_calls % 2
        dev = self.devices[rank]
        main, copy = torch.cuda.current_stream(dev), self.copy_streams[rank]
        out = torch.empty(rows, out_dim, dtype=x.dtype, device=dev)
        out.record_stream(copy)  # read by the copy stream: not reused before its copies are done
        dst = self.overlap_inbox[peer][parity, : rows * out_dim].view(rows, out_dim)
        # the peer has read what this inbox held two calls ago (never recorded: nothing to wait for)
        copy.wait_event(self.inbox_read[peer][parity])
        wt = weight.t()
        a = 0
        for size in overlap_pieces(rows):
            b = a + size
            torch.mm(x[a:b], wt, out=out[a:b])
            computed = torch.cuda.Event()
            computed.record(main)
            copy.wait_event(computed)
            self.kernel.peer_copy(dst[a:b], out[a:b], copy)
            a = b
        sent = torch.cuda.Event()
        sent.record(copy)
        turns.copied[rank] = (out, sent)
        if all(c is not None for c in turns.copied):  # the last rank of the round: every copy is queued
            # each rank finishes its sum where it is taken (overlap_sum / overlap_add_norm): with the
            # residual add and the RMSNorm after it, the add is no pass of its own
            turns.sums = [
                PendingSum(self, q, own, copied=(self.overlap_inbox[q][parity, : rows * out_dim].view(rows, out_dim),
                                                 turns.copied[1 - q][1], parity))
                for q, (own, _) in enumerate(turns.copied)
            ]
            turns.copied = [None] * self.size
            self._overlap_calls += 1
            self.overlapped += 1
        turns.pass_on(rank)
        turns.wait(rank)
        return turns.sums[rank]

    def _overlap_inbox(self, rank: int, copied):
        """The peer's partial in this rank's inbox, once the current stream has waited for its copy."""
        inbox, sent, parity = copied
        stream = torch.cuda.current_stream(self.devices[rank])
        stream.wait_event(sent)
        return inbox, parity, stream

    def overlap_sum(self, rank: int, own: torch.Tensor, copied) -> torch.Tensor:
        """An overlapped all-reduce's sum: rank 0 + rank 1 in fp32, rounded once (fp32 addition
        commutes: every rank the same bits, the kernel's)."""
        inbox, parity, stream = self._overlap_inbox(rank, copied)
        out = torch.add(own, inbox)
        self.inbox_read[rank][parity].record(stream)  # the peer may copy into this inbox again
        return out

    def overlap_add_norm(self, rank: int, own: torch.Tensor, copied, residual: torch.Tensor, norm):
        """``norm(overlapped sum, residual)`` in one kernel: own + inbox, + residual, RMSNorm."""
        inbox, parity, stream = self._overlap_inbox(rank, copied)
        out = self.kernel.add_add_norm(own, inbox, rank == 0, residual.contiguous(), norm.weight, norm.eps)
        self.inbox_read[rank][parity].record(stream)
        return out

    def all_reduce(self, rank: int, x: torch.Tensor) -> torch.Tensor:
        """The sum of every rank's ``x`` at this point of the program (``RowParallelLinear``)."""
        if self.capture is not None:
            return self.kernel.reduce(rank, x)
        turns = self._turns
        if turns is None:
            raise RuntimeError("a tensor-parallel layer ran outside TensorParallel.run")
        turns.calls[rank] += 1  # (only the thread whose turn it is gets here)
        if any(turns.done):
            turns.fail()
            raise RuntimeError("tensor-parallel ranks ran different programs")
        turns.partials[rank] = x
        if all(p is not None for p in turns.partials):  # the last rank of the round
            parts = turns.partials
            if (self.kernel is not None and not self.same_gpu and x.dtype == torch.bfloat16
                    and x.numel() <= self.kernel.cap and all(p.is_contiguous() for p in parts)):
                # Every rank's kernel, one launch after the other with nothing in between: a
                # kernel waits on its device for its peers' kernels, and whatever the host does
                # meanwhile that needs that device (a JIT library loaded to every device, a
                # copy from it) would wait for the kernel. (Ranks on one GPU work on one stream
                # here, where a kernel cannot wait for one queued behind it: they add on the host.)
                turns.sums = [self.kernel.reduce(r, p) for r, p in enumerate(parts)]
            else:
                turns.sums = self._reduce(parts)
            turns.partials = [None] * self.size
        turns.pass_on(rank)
        turns.wait(rank)
        return turns.sums[rank]

    def _reduce(self, parts: list[torch.Tensor]) -> list[torch.Tensor]:
        """The partials' sum on every rank's device: added in rank order on rank 0's, in fp32
        for the 16-bit types and rounded once (the all-reduce kernel's arithmetic), then
        copied out, so every rank holds the same bits."""
        home = self.devices[0]
        first = parts[0]
        if first.dtype in (torch.bfloat16, torch.float16):
            acc = first.float()
            for p in parts[1:]:
                acc = acc + _move(p, home).float()
            total = acc.to(first.dtype)
        else:
            total = first
            for p in parts[1:]:
                total = total + _move(p, home)
        logical = self._logical()
        return [total] + [_move(total, d, copy=logical) for d in self.devices[1:]]

    # ----------------------------------------------------------------- graphs
    def new_graph(self) -> ParallelGraph:
        return ParallelGraph(self)

    def send_mirrors(self, graph: ParallelGraph) -> None:
        """The static inputs of ``graph`` from rank 0 to their mirrors on every rank, in one kernel on rank 0's stream
        (``AllReduce.multi_copy``): after every rank's previous graph, which read the mirrors, and before every rank's
        graph. (A copy per input and rank took ~3 us each of rank 0's stream, each with PyTorch's two-way wait between
        the devices' streams: IQuest-40B, eight ranks: 35 copies a decode step.)"""
        if not graph.mirrors:
            return
        if graph.table is None:
            graph.table = torch.tensor([[s.data_ptr(), d.data_ptr(), s.numel() * s.element_size()] for s, d in graph.mirrors],
                                       dtype=torch.int64, device=self.devices[0])
        streams = [torch.cuda.current_stream(d) for d in self.devices]
        if self._sent is None:
            self._sent = torch.cuda.Event()
            self._done = [torch.cuda.Event() for _ in self.devices]
            self._recorded = [False] * self.size
        for r in range(1, self.size):
            if self._recorded[r]:
                streams[0].wait_event(self._done[r])
        self.kernel.multi_copy(graph.table, streams[0])
        self._sent.record(streams[0])
        for r in range(1, self.size):
            streams[r].wait_event(self._sent)

    def replayed(self, rank: int) -> None:
        """A rank's graph is queued: what comes after it on its stream (the next mirrors) waits for it."""
        if self._done is not None and rank:
            self._done[rank].record(torch.cuda.current_stream(self.devices[rank]))
            self._recorded[rank] = True

    def describe(self) -> str:
        return f"{self.size} ranks on " + ", ".join(str(d) for d in self.devices)
