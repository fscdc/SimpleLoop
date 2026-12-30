"""The engine side of the HTTP server: the scheduler loop on a thread of its own.

The front (HTTP, tokenizer, detokenizer: ``http_server.py``) and this loop exchange plain,
picklable data only, so the boundary between them can become a process boundary without
changing either side:

    front -> engine   submit([GenerateRequest, ...])   requests, kept together (the samples
                                                       of one prompt share its KV)
                      abort([rid, ...])                clients that went away, stop strings
    engine -> front   sink([StepOutput, ...])          once per scheduler step

``StepOutput`` is ``(rid, token_ids, logprobs, finish)``: the tokens the request gained since
its last output (several per step with speculative decoding), their log-probabilities when
the request asked for them (else ``None``), and ``finish``: ``None`` while it runs, else
``(reason, meta)`` with reason ``"stop"`` / ``"length"`` / ``"abort"`` / ``"error"`` and the
request's counts (for ``"error"``: ``{"message": ..., "kind": "invalid_request" | "engine"}``:
a request the scheduler refuses or can never admit, or a failure of the engine itself). Token
ids cross the boundary, text does not: tokenizing and detokenizing are the front's work.

One call of ``sink`` per step carries every running request's token, so 256 concurrent
streams cost the front one wake-up per step, not one per token.
"""

from __future__ import annotations

import gc
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

StepOutput = tuple  # (rid, token_ids, logprobs | None, None | (reason, meta))


class GcWatch:
    """Time this process spends in garbage collections.

    A full collection walks every container object of the process: with the engine's heap that
    is a pause of the whole scheduler step (and, on a thread of the server's process, of the
    HTTP front too), at a moment the allocation history picks. ``freeze`` moves everything
    alive now (modules, the model, the captured graphs) out of the collector's sight, so the
    collections that follow walk only what requests allocate."""

    _shared: "GcWatch | None" = None

    def __init__(self):
        self.seconds = 0.0  # all collections
        self.longest = 0.0
        self.frozen = 0  # objects moved to the permanent generation by freeze()
        self.startup_collect_seconds = 0.0  # the full collection before the freeze: what a pause would cost
        self._t = 0.0
        gc.callbacks.append(self._on)

    @classmethod
    def get(cls) -> "GcWatch":  # one per process: gc.callbacks is process-wide
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    def _on(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._t = time.perf_counter()
        else:
            d = time.perf_counter() - self._t
            self.seconds += d
            if d > self.longest:
                self.longest = d

    def freeze(self) -> None:
        t = time.perf_counter()
        gc.collect()
        self.startup_collect_seconds = time.perf_counter() - t
        gc.freeze()
        self.frozen = gc.get_freeze_count()
        self.seconds = self.longest = 0.0  # count what happens while serving


def burst_queue_of(args: Any, burst_queue: int | None = None) -> int:
    """The queue depth past which an arriving request belongs to a burst (``EngineLoop``'s ``burst_queue``; None: a
    quarter of the running bound; 0: never)."""
    return burst_queue if burst_queue is not None else args.max_running_requests // 4


def mark_burst(sch: Any, req: Any, burst: int) -> bool:
    """Mark ``req``, just queued, as part of a backlog if it found more than ``burst`` requests waiting (see
    ``EngineLoop._loop``); whether it did. The settings search's online driver queues its arrivals the same way."""
    if burst and len(sch.waiting) + len(sch.auto_waiting) > burst:
        req.backlog = True
        return True
    return False


@dataclass
class GenerateRequest:
    rid: str
    input_ids: list[int]
    # fields of ``SamplingParams`` (``n`` is the front's: it submits n requests together)
    sampling: dict = field(default_factory=dict)
    # wall-clock time of ``submit`` (set there): the loop counts how long requests take to reach it
    t: float = 0.0
    # the prompt's images (``multimodal.ImageItem``, decoded and placed by the front), or None
    images: list | None = None


class EngineLoop:
    """Owns the ``Engine`` (model, KV pool, scheduler) and the thread that steps it.

    ``engine``: an ``Engine``, or a callable that builds one on the loop's thread (the CUDA
    context, the weights and the start-up CUDA graphs are then created there, while the
    front already answers ``/health`` with "starting"). ``sink``: called on the loop's
    thread with a step's outputs; set it before ``start``.
    """

    def __init__(self, engine: Any, sink: Callable[[list], None] | None = None, burst_queue: int | None = None,
                 gc_freeze: bool = False):
        self._make = engine if callable(engine) else (lambda: engine)
        self.sink = sink
        # After the engine is built: collect once, then keep everything alive at that point out of
        # later garbage collections (GcWatch). Process-wide, so it is the caller's choice.
        self.gc_freeze = gc_freeze
        self._gc = GcWatch.get()
        # A request that finds at least this many requests waiting belongs to a burst: see _loop.
        # None: max_running_requests // 4; 0: never.
        self.burst_queue = burst_queue
        # Called on the loop's thread once each time it runs out of work after running steps:
        # the counters are final until new work arrives.
        self.on_idle: Callable[[], None] | None = None
        self.engine = None
        self.info: dict = {}
        self.ready = threading.Event()  # set when the engine is built, or failed to build
        self.error: BaseException | None = None  # the loop is dead
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._active: dict[str, list] = {}  # rid -> [Req, tokens already handed over]
        # the entries of ``_active`` that may have tokens to hand over or have ended: those that took a request row
        # (``Scheduler.admit_hook``) or that the loop ended itself; the others wait in the queue
        self._live: dict[str, list] = {}
        self._cut: set[str] = set()  # requests being ended by a cut budget (see _abort)
        self._out: list = []  # outputs of the step being run (and of requests refused at intake)
        self._aborts: list = []  # requests to stop at the next turn of the loop
        self._stop = False
        self._held = None  # the engine's GPUs, while the loop has work (``Engine.hold_devices``)
        self._added = 0  # requests that joined the scheduler
        self._stats = dict(requests=0, finished=0, aborted=0, errors=0, prompt_tokens=0, completion_tokens=0,
                           cached_tokens=0, steps=0, running=0, waiting=0, retractions=0, kv_truncations=0,
                           kv_free_tokens=0, kv_cached_tokens=0, busy_seconds=0.0, burst_requests=0,
                           engine_cpu_seconds=0.0, gc_seconds=0.0, gc_longest_pause_seconds=0.0,
                           # the longest Scheduler.step() and the step count at which it ran (a graph
                           # captured or a kernel loaded on first use shows here); the longest
                           # hand-over (intake of requests, a step's outputs to the front)
                           longest_step_seconds=0.0, longest_step_at=0, longest_handover_seconds=0.0,
                           # summed over requests: from submit() on the front to the loop's intake
                           # (the wait for the step in flight, plus the pipe when the front is
                           # another process)
                           intake_delay_seconds=0.0)
        self._started = time.time()

    # ------------------------------------------------------------- front side
    def start(self) -> "EngineLoop":
        self._thread = threading.Thread(target=self._run, name="simpleloop-engine", daemon=True)
        self._thread.start()
        return self

    def submit(self, requests: list[GenerateRequest]) -> None:
        now = time.time()
        for r in requests:
            r.t = now
        self._inbox.put(("generate", requests))

    def abort(self, rids: list[str]) -> None:
        self._inbox.put(("abort", rids))

    def stats(self) -> dict:
        return {**self._stats, "uptime_seconds": time.time() - self._started}

    def shutdown(self, timeout: float | None = 30.0) -> None:
        """Stop the loop; requests still running are aborted (their fronts get "abort")."""
        if self._thread is None:
            return
        self._inbox.put(("stop", None))
        self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self.error is None and self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------ engine side
    def _describe(self) -> dict:
        e, r = self.engine, self.engine.runner
        spec, a = r.loop_spec, self.engine.args
        gr = r.graph_runner
        startup = getattr(r, "startup", {})
        return dict(
            model_class=type(r.model).__name__, vocab_size=r.vocab_size, input_vocab_size=r.input_vocab_size,
            max_context_len=r.max_context_len,
            max_total_tokens=r.max_total_tokens, default_loops=r.default_loops, max_loops=r.max_loops,
            trained_loops=[spec.min_loops, spec.max_loops], kv_policy=r.runtime.kv_policy,
            kv_policies=list(spec.kv_policies), eos_token_ids=sorted(e.scheduler.eos_token_ids),
            max_running_requests=a.max_running_requests, attention_backend=r.attn_backend_name,
            cuda_graphs=gr is not None, device=str(r.device), dtype=str(r.dtype).replace("torch.", ""),
            speculative_algorithm=a.speculative_algorithm, allow_untrained_loop_config=a.allow_untrained_loop_config,
            image=self._image_info(r),
            depth_head=None if r.depth_head is None else {**r.depth_head.cfg.to_dict(), "default": r.default_auto},
            # the LM head's kernels chosen at start-up, where eager forwards time new shapes (``ModelRunner._warm_logits``)
            logits_kernels_tuned=int(startup.get("lm_head_shapes", 0)), logits_warm_seconds=round(startup.get("lm_head", 0.0), 3),
        )

    @staticmethod
    def _image_info(runner) -> dict | None:
        """The model's ``ImageSpec`` as plain fields (None: it takes no images): the front expands
        image placeholders with it."""
        spec = runner.model.image_spec
        if spec is None:
            return None
        return {"cell": spec.cell, "image_token_id": spec.image_token_id, "hidden_size": spec.hidden_size}

    def _run(self) -> None:
        try:
            self.engine = self._make()
            self.info = self._describe()
            self._count_kv()
            if self.gc_freeze:
                self._gc.freeze()
                self.info.update(gc_frozen_objects=self._gc.frozen,
                                 gc_startup_collect_seconds=round(self._gc.startup_collect_seconds, 4))
        except BaseException as e:  # noqa: BLE001 - reported through /health
            logger.exception("the engine failed to start")
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        try:
            bind = getattr(getattr(self.engine, "runner", None), "bind_device", None)
            if bind is not None:  # (an engine built in another thread: this one steps it, on its device)
                bind()
            self._loop()
        except BaseException as e:  # noqa: BLE001 - every request gets an answer, then the loop is dead
            logger.exception("the scheduler loop failed")
            self.error = e
            left = [entry[0] for entry in self._active.values()]
            out = [(rid, [], None, ("error", {"message": f"engine failure: {type(e).__name__}: {e}", "kind": "engine"}))
                   for rid in self._active]
            self._active.clear()
            self._live.clear()
            try:
                if out and self.sink is not None:
                    self.sink(out)
            finally:
                try:  # (they leave the scheduler too, wherever the loop died: another loop or call may use the engine)
                    self.engine.scheduler.abort(left)
                except Exception:  # noqa: BLE001 - the device may be gone: ``Engine.release_call`` tries again
                    logger.exception("could not release the requests of a failed loop")
        finally:
            if hasattr(self.engine.scheduler, "arrival_hook"):
                self.engine.scheduler.arrival_hook = None
            self.engine.scheduler.admit_hook = None
            if self._held is not None:
                self._held.close()

    def _count_kv(self) -> None:
        cache = self.engine.scheduler.tree_cache
        self._stats["kv_free_tokens"] = self.engine.runner.token_allocator.available_size()
        self._stats["kv_cached_tokens"] = cache.total_size() if hasattr(cache, "total_size") else 0

    def _loop(self) -> None:
        from simpleloop.managers.scheduler import CannotSchedule

        sch, runner = self.engine.scheduler, self.engine.runner
        self._sch, self._runner, self._policy = sch, runner, runner.runtime.kv_policy
        self._held = self.engine.hold_devices()
        self.engine.release_call()  # (an engine whose last ``generate`` call or loop stopped in the middle of a step)
        active, stats = self._active, self._stats
        # The scheduler treats a request queued while others decode as an arrival: its prefill is
        # interleaved with their decode steps, one prompt at a time, which keeps their inter-token
        # gaps short. A burst over HTTP (an offline batch sent as a thousand requests) arrives
        # over tens of milliseconds, so all but its first requests would be scheduled that way and
        # the batch would fill a few prompts per decode step. A request that finds a deep queue
        # is therefore marked as part of a backlog, which the scheduler prefills first and in
        # full batches, as it does for requests queued while nothing decodes.
        self._burst = burst_queue_of(self.engine.args, self.burst_queue)
        if hasattr(sch, "arrival_hook"):
            # a scheduler that polls for arrivals while a decode step is in flight takes them
            # through the same intake (requests only: aborts and a stop wait for the loop)
            sch.arrival_hook = self._arrivals
        sch.admit_hook = self._watch
        live = self._live
        idle_at = 0  # the step count when the loop last went idle
        clock = time.perf_counter
        while True:
            # ---- intake: block only when there is nothing to step (and no stop that the arrival hook took in the last one)
            block = not sch.has_work() and not self._stop
            if block and idle_at != stats["steps"]:
                idle_at = stats["steps"]
                if self.on_idle is not None:
                    self.on_idle()
            if block:  # (another engine of the process may run on these GPUs while this one waits for requests)
                self._held.close()
            t_in = self._take(block)
            if block and sch.has_work():  # (else: no wait for another engine's requests to answer, or to stop)
                self._held = self.engine.hold_devices()
            stop, aborts = self._stop, self._aborts
            self._aborts = []
            if stop:
                sch.abort([entry[0] for entry in active.values()])
            elif aborts:
                self._abort(sch, aborts)
            # ---- one forward
            handover = clock() - t_in
            if sch.has_work():
                t = clock()
                try:
                    sch.step()
                except CannotSchedule as e:
                    blocked = sch.drop_blocked()  # (it needs more KV than the pools hold: answer it and go on)
                    if blocked is None:
                        raise
                    blocked.finished_reason = "error"
                    stats["errors"] += 1
                    active.pop(blocked.rid, None)
                    live.pop(blocked.rid, None)
                    self._out.append((blocked.rid, [], None, ("error", {"message": str(e), "kind": "invalid_request"})))
                stats["steps"] += 1
                d = clock() - t
                stats["busy_seconds"] += d
                if d > stats["longest_step_seconds"]:
                    stats["longest_step_seconds"], stats["longest_step_at"] = d, stats["steps"]
                stats["engine_cpu_seconds"] = time.thread_time()
            t_out = clock()
            # ---- hand over what the step produced, in one call
            out = self._out
            done = None
            for rid, entry in (active if stop else live).items():  # (a stop ended every request)
                req, sent = entry
                n = len(req.output_ids)
                if n == sent and req.finished_reason is None:
                    continue
                ids = req.output_ids[sent:n]
                lps = req.output_logprobs[sent:n] if req.sampling_params.return_logprob else None
                entry[1] = n
                finish = None
                if req.finished_reason is not None:
                    if rid in self._cut:  # ended by _abort's cut of its budget, not by itself
                        self._cut.discard(rid)
                        req.finished_reason = "abort"
                    finish = (req.finished_reason, self._meta(req))
                    (done := done or []).append(rid)
                out.append((rid, ids, lps, finish))
            if done:
                for rid in done:
                    req = active.pop(rid)[0]
                    live.pop(rid, None)
                    if req.finished_reason == "abort":
                        stats["aborted"] += 1
                    else:
                        stats["finished"] += 1
                    stats["prompt_tokens"] += len(req.origin_input_ids)
                    stats["completion_tokens"] += len(req.output_ids)
                    stats["cached_tokens"] += req.cached_prefix_len
            stats["running"], stats["waiting"] = len(sch.running), len(sch.waiting) + len(sch.auto_waiting)
            stats["retractions"] = sch.num_retractions
            stats["kv_truncations"] = sch.num_kv_truncations
            stats["gc_seconds"], stats["gc_longest_pause_seconds"] = self._gc.seconds, self._gc.longest
            if out or not sch.has_work():  # (the last step may hand over nothing and still free rows)
                self._count_kv()
            if out:
                self._out = []
                if self.sink is not None:
                    self.sink(out)
            handover += clock() - t_out
            if handover > stats["longest_handover_seconds"]:
                stats["longest_handover_seconds"] = handover
            if stop:
                return

    def _take(self, block: bool) -> float:
        """Drain the inbox (waiting for its first item when ``block``): requests join the
        scheduler at once; aborts and a stop are kept for the loop. Returns the time the intake
        work started (after the wait)."""
        inbox = self._inbox
        start = time.perf_counter()
        while True:
            try:
                kind, payload = inbox.get() if block else inbox.get_nowait()
            except queue.Empty:
                return start
            if block:
                block = False
                start = time.perf_counter()
            if kind == "generate":
                self._admit(payload)
            elif kind == "abort":
                active = self._active
                self._aborts += [active[rid][0] for rid in payload if rid in active]
            elif kind == "stop":
                self._stop = True

    def _watch(self, req) -> None:
        """One of the loop's requests may produce tokens from now on, or has ended: look at it after every step
        (``Scheduler.admit_hook``; another caller's requests, such as an ``Engine.generate`` call's between the loop's
        turns, are not the loop's)."""
        entry = self._active.get(req.rid)
        if entry is not None and entry[0] is req:
            self._live[req.rid] = entry

    def _arrivals(self) -> int:
        """``Scheduler.arrival_hook``: hand over the requests that have arrived, without
        blocking; returns how many joined the scheduler."""
        before = self._added
        self._take(False)
        return self._added - before

    def _admit(self, requests: list) -> None:
        from simpleloop.managers.io_struct import SamplingParams
        from simpleloop.managers.schedule_batch import Req, request_depth

        sch, runner, stats = self._sch, self._runner, self._stats
        now = time.time()
        for g in requests:
            stats["requests"] += 1
            if g.t:
                stats["intake_delay_seconds"] += max(0.0, now - g.t)
            try:
                sp = SamplingParams.from_dict(g.sampling)
                self._check_ids(g.input_ids, runner.input_vocab_size, g.images)
                if len(g.input_ids) + 1 > runner.max_total_tokens:
                    raise ValueError(f"the prompt ({len(g.input_ids)} tokens) does not fit the KV pool "
                                     f"({runner.max_total_tokens} tokens)")
                depth, auto = request_depth(runner, sp.num_loops)
                req = Req(rid=g.rid, origin_input_ids=list(g.input_ids), sampling_params=sp,
                          num_loops=depth, kv_policy=self._policy, mm_items=g.images or None, auto_depth=auto)
                sch.add_request(req)
            except (ValueError, TypeError) as e:
                stats["errors"] += 1
                self._out.append((g.rid, [], None, ("error", {"message": str(e), "kind": "invalid_request"})))
                continue
            if mark_burst(sch, req, self._burst):  # it found at least burst_queue waiting
                stats["burst_requests"] += 1
            self._active[g.rid] = [req, 0]
            self._added += 1

    @staticmethod
    def _check_ids(ids: list[int], vocab: int, images: list | None) -> None:
        """The prompt's ids must index the input embedding (the front checks them before it submits; this keeps a
        caller that does not from reading past the table on the device), except the pseudo ids its images' expanded
        placeholders carry (``multimodal.expand_prompt``), which the model maps back before the lookup."""
        if not ids or (min(ids) >= 0 and max(ids) < vocab):
            return
        outside = set(ids) - {it.pad_id for it in images or ()}
        if outside and (min(outside) < 0 or max(outside) >= vocab):
            raise ValueError(f"the prompt holds a token id outside the model's input vocabulary [0, {vocab})")

    def _abort(self, sch, reqs: list) -> None:
        """Stop requests whose clients are gone (or whose stop string matched on the front).

        ``Scheduler.abort`` first commits what is in flight, which costs the next decode step
        its overlap with the previous one: fine for the odd request, not for a workload whose
        every request ends by a stop string. So while steps overlap, a request that is
        decoding or being prefilled is not torn out: its output budget is cut to end at its
        next token (``Scheduler.cut``: the token in flight, or with stage steps the one in
        progress), and the scheduler ends it when that token is committed, the way it ends any
        request that reaches its budget, releasing its memory on the usual path. A waiting
        request just leaves the queue (it holds nothing). What ``Scheduler.cut`` refuses (serial
        decoding, a prompt mid-way through a chunked prefill) goes through ``Scheduler.abort``."""
        hard = []
        queued = {id(r) for r in sch.dequeue([r for r in reqs if r.finished_reason is None])}
        for req in reqs:
            if req.finished_reason is not None:
                continue
            if id(req) in queued:  # (also one whose depth is not decided yet: it holds nothing either)
                req.finished_reason = "abort"
                self._watch(req)  # (its end is handed over after the step)
            else:
                cut = sch.cut(req)  # (its budget cut, or False: torn out by ``Scheduler.abort``)
                if cut:
                    self._cut.add(req.rid)
                else:
                    hard.append(req)
        if hard:
            sch.abort(hard)

    @staticmethod
    def _meta(req) -> dict:
        meta = {
            "prompt_tokens": len(req.origin_input_ids),
            "completion_tokens": len(req.output_ids),
            "cached_tokens": req.cached_prefix_len,
            "loop_schedule": req.loop_schedule(),
        }
        if req.spec_verify_steps:
            meta["spec_verify_steps"] = req.spec_verify_steps
            meta["spec_accepted_tokens"] = req.spec_accepted_tokens
        return meta


class RemoteEngine:
    """``EngineLoop``'s interface for an engine in a process of its own.

    The front (this process: HTTP, tokenizer, detokenizer) then shares no interpreter lock with
    the scheduler: detokenizing and writing 256 streams' events does not take time from the
    scheduler's host work between two launches, nor the reverse. The messages are the ones
    ``EngineLoop`` documents, pickled over a pipe; a step's outputs carry the engine's counters.
    ``server_args``: the engine's ``ServerArgs`` (the child builds the ``Engine`` from it).

    The engine process ends when it is told to (``shutdown``), when its scheduler loop fails,
    and when this process goes away (the pipe closes). It is not a daemon process, so that an
    engine may start worker processes of its own.
    """

    def __init__(self, server_args: Any, sink: Callable[[list], None] | None = None, burst_queue: int | None = None,
                 log_level: str = "info", gc_freeze: bool = True):
        self._args, self._burst, self._log_level, self._gc_freeze = server_args, burst_queue, log_level, gc_freeze
        self.sink = sink
        self.info: dict = {}
        self.ready = threading.Event()
        self.error: BaseException | None = None
        self._stats: dict = {}
        self._started = time.time()
        self._proc = None
        self._conn = None
        self._thread: threading.Thread | None = None
        self._closing = False
        # a step's outputs: from the engine's send to this process's receive (summed, and the longest)
        self._pipe = [0.0, 0, 0.0]
        # One message per submit / abort, written at once. (Coalescing the messages of one turn
        # of the event loop delayed the first requests of a burst: B200, Dory, 2026-12-02.)
        # The event loop's thread writes; shutdown() may from another: hence the lock.
        self._wlock = threading.Lock()
        self.writes = 0
        self.idles = 0  # times the engine reported going idle (its counters were final then)

    def start(self) -> "RemoteEngine":
        import atexit
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")  # never fork a process that may hold a CUDA context
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_engine_process,
                                 args=(child, self._args, self._burst, self._log_level, self._gc_freeze),
                                 name="simpleloop-engine")
        self._proc.start()
        child.close()
        # registered after multiprocessing's own exit handler, so it runs before that one waits
        # for the child: an interpreter that exits without shutdown() does not hang
        atexit.register(self._kill)
        self._thread = threading.Thread(target=self._receive, name="simpleloop-engine-pipe", daemon=True)
        self._thread.start()
        return self

    def _receive(self) -> None:
        conn = self._conn
        try:
            while True:
                kind, payload = conn.recv()
                if kind == "out":
                    batch, self._stats, sent = payload
                    d = time.time() - sent
                    pipe = self._pipe
                    pipe[0] += d
                    pipe[1] += 1
                    if d > pipe[2]:
                        pipe[2] = d
                    if self.sink is not None:
                        self.sink(batch)
                elif kind == "stats":
                    self._stats = payload
                    self.idles += 1
                elif kind == "ready":
                    self.info, self._stats = payload
                    self.ready.set()
                elif kind == "error":
                    self.error = RuntimeError(payload)
                    self.ready.set()
                elif kind == "stopped":
                    self._stats = payload
                    break
        except (EOFError, OSError):
            pass
        if not self._closing and self.error is None:
            self.error = RuntimeError("the engine process exited")
        self.ready.set()

    def submit(self, requests: list[GenerateRequest]) -> None:
        now = time.time()
        for r in requests:
            r.t = now
        self._write(("generate", requests))

    def abort(self, rids: list[str]) -> None:
        self._write(("abort", rids))

    def _write(self, msg: tuple) -> None:
        try:
            with self._wlock:
                self._conn.send(msg)
            self.writes += 1
        except (OSError, ValueError):  # the engine is gone: the front fails its requests (Server._watch_engine)
            if self.error is None and not self._closing:
                self.error = RuntimeError("the engine process exited")

    def stats(self) -> dict:
        pipe = self._pipe
        return {**self._stats, "uptime_seconds": time.time() - self._started, "pipe_delay_seconds": pipe[0],
                "pipe_messages": pipe[1], "pipe_longest_delay_seconds": pipe[2]}

    def shutdown(self, timeout: float | None = 30.0) -> None:
        if self._proc is None:
            return
        self._closing = True
        self._write(("stop", None))
        self._proc.join(timeout)
        self._kill()
        if self._thread is not None:  # until it has read the engine's last message ("stopped")
            self._thread.join(max(5.0, timeout or 0.0))

    def _kill(self) -> None:
        proc = self._proc
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(5)
            if proc.is_alive():
                proc.kill()
                proc.join(5)

    @property
    def alive(self) -> bool:
        return self.error is None and self._proc is not None and self._proc.is_alive()


def _engine_process(conn, server_args, burst_queue, log_level="info", gc_freeze=True) -> None:
    """The engine process: an ``EngineLoop`` whose sink is the pipe, and the pipe's reader."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the front decides when to stop (and says so over the pipe)
    logging.basicConfig(level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from simpleloop.entrypoints.engine import Engine

    lock = threading.Lock()  # the loop's thread and this one both write

    def send(msg) -> None:
        with lock:
            conn.send(msg)

    loop = EngineLoop(lambda: Engine(server_args), burst_queue=burst_queue, gc_freeze=gc_freeze)
    loop.sink = lambda batch: send(("out", (batch, loop._stats, time.time())))
    loop.on_idle = lambda: send(("stats", loop._stats))
    loop.start()
    while not loop.ready.wait(0.2):
        # Before "ready" the front submits nothing, so a message can only be "stop" (and a closed
        # pipe means the front is gone): leave at once instead of finishing the start-up first.
        try:
            stop = conn.poll(0) and conn.recv()[0] == "stop"
        except (EOFError, OSError):
            stop = True
        if stop:
            os._exit(0)
    try:
        if loop.error is None:
            send(("ready", (loop.info, loop._stats)))
        while loop.error is None:  # the scheduler loop may die while this thread waits for the front
            if not conn.poll(0.5):
                continue
            kind, payload = conn.recv()
            if kind == "stop":
                break
            loop._inbox.put((kind, payload))
        if loop.error is not None:
            send(("error", f"{type(loop.error).__name__}: {loop.error}"))
            return
    except (EOFError, OSError):  # the front is gone
        pass
    loop.shutdown()
    try:
        send(("stopped", loop.stats()))
    except (OSError, ValueError):
        pass
