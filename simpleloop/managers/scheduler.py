"""Continuous-batching scheduler (cf. SGLang ``scheduler.py``, single process).

Each ``step()`` runs one forward: a prefill batch if any request can be admitted
(prefill has priority, as in SGLang), otherwise one decode step for all running
requests. Supports chunked prefill (one chunked request at a time), radix prefix
caching, retraction when KV runs out, per-request depth and speculative decoding.

Interleaved prefill (``prefill_interleave_waiting``): a prefill step stalls every decoding
request, so while requests decode and only a few others have arrived, a prefill step takes
one request, the tokens of the decode step in flight are handed back before it runs and a
decode step follows it: an inter-token gap spans one prompt and one decode step, not a
chain of prefills. The device runs them back to back without waiting for the host: the
prefill is launched behind the decode step in flight before that step's tokens are read
back, and the decode step after it is launched before the prefill's tokens are. With a
deeper queue (a burst) the slot between two decode steps takes several requests
(``prefill_drain_tokens``), still one forward each and launched back to back: each prompt
replays its prefill graph and gets its first token when its own forward ends, and the
decoding requests wait for one slot, not for the whole queue. Requests queued while
nothing decoded (an offline batch, to its last request) keep prefill's priority and full
batches. Refills (``prefill_refill_min``): with prefill first while requests decode, slots
that requests free one by one are refilled in batches, not by a small prefill step each.

Side-stream prefill (``prefill_side_stream``): a fresh prompt that a prefill graph takes
does not wait for a slot at all. It is launched at once on a CUDA stream of its own, beside
the decode step in flight on the main stream instead of behind it, and its token is handed
back as soon as its forward ends. The next decode step waits for it on the device (a
stream that waits for an event), so every prompt overlaps one decode step and every decode
step waits for one prompt; the prompts of a burst run back to back on the side stream.
When more requests wait for their first token than ``prefill_interleave_waiting``, the
next decode step waits for all the prompts in flight (``prefill_drain_tokens`` at most), so
that the side stream drains the queue at full speed. Slots remain for what the side
stream does not take: cache hits, prompts longer than the largest prefill graph, models
with state slots, serial decoding, and every prompt while more requests decode than
``prefill_side_max_running`` (two forwards that are both bound by computation only take
turns).

What the two streams share, and who waits; a launch added to either keeps to it:

* table rows and token slots given back on the main stream: ``_settle`` before each launch on the side stream; pages: the
  allocator waits by itself (``PagedTokenToKVPoolAllocator``). Both need ``track_releases``;
* a prompt's table row, KV and first token, written on the side stream: the main stream waits (``_decode_gate``, or the host for
  ``_finish_prefill``) before it is given anything that reads, frees or caches them;
* the prefill graphs' inputs, memory pool and workspaces: a replay waits for the last one on the other stream
  (``CudaGraphRunner.replay_prefill``), a capture on first use for the device;
* a tensor made on one stream that a launch on the other reads, to copy it included: ``record_stream``, or the caching allocator
  hands its storage out again before that launch has run (``TokenToKVPoolAllocator.alloc``: the free list);
* a GPU's one workspace of the split-K and cuBLASLt GEMMs: no wait. Kernels that need it are refused where two streams run
  (``cublaslt.streams_overlap``);
* the kernels' scratch (``kernels._SCRATCH``): no wait either. The models whose kernels use it do not use the
  side stream.

Loop-split slots (``prefill_split_loops``; where no side stream takes fresh prompts): a slot's
one fresh prompt, with nothing else waiting, runs as the two halves of its prefill graph, cut at
a loop boundary (``CudaGraphRunner``, split prefill graphs), and the decode step the running
requests are owed runs between them: the device runs decode step, first half, decode step,
second half, decode step, so the decoding requests' longest gap is half a prefill and a step,
not a whole prefill and a step, and the prompt's first token comes a decode step later. The
forwards hold the same requests as in a slot of one graph, stop tokens and EOS included: the
decode step between the halves is read back while the second half runs, the decode step after
the second half is launched once the prompt's first token is read back (it decides whether its
request decodes there), and a request that a stop ended between the halves rides in it, its
token dropped, as if that decode step were still in flight (``_advance_split``, ``_riding``); a sampled
prompt draws from the generator state kept at the first half's launch (``_launch_split``).

Backlog prefill, pipelined: while requests of a backlog wait, its forwards run back to
back and the next one is launched before the one in flight is read back, so the host's
part of a forward (admission, batch assembly, queueing the kernels) overlaps the device's
work on the previous one (``_advance_backlog_prefill``).

Mixed steps (``prefill_mixed_step``): a fresh prompt that a mixed CUDA graph covers rides in
the next decode step, one forward for its tokens and one token of every decoding request
(``CudaGraphRunner``, mixed graphs). The step stays in the decode pipeline (launched before
the step in flight is read back; the prompt's request joins the following step with its
first token still on the device), so the decoding requests wait for that one forward and
the prompt for no decode step of its own. A long prompt rides in several consecutive
steps, in equal chunks (each behind the chunks before it), while a further chunk shortens
the decoding requests' gap by more than it delays first tokens (``prefill_mixed_split``,
from measured step times; less readily while other prompts wait behind it).

Late commit (``decode_late_commit``): with overlap scheduling the next decode step is
launched before the one in flight is read back, and a prompt arriving meanwhile can only
follow both. With an ``arrival_hook`` (the caller's way to hand over requests that arrive
while a step waits) the scheduler commits the next step only when the one in flight is
about to end, by its measured duration, and polls the hook until then: a prompt that
arrives during a decode step is launched right behind that step.

Requests of different depths share batches; ``ForwardBatch`` orders them by depth
and the ``LoopRunner`` stops shallow requests early.

Overlap scheduling (default, as in SGLang): a decode step is launched before the
previous one is read back. The sampled ids stay on the device and become the next
step's input; the CPU work of step N+1 (batch assembly, attention metadata, graph
launch) runs while the GPU executes step N, and step N's tokens are committed after
N+1 is queued. Finishing by length is known in advance; a request that stops on a
stop token is noticed one step late and its extra step is discarded. Prefill steps,
retraction and speculative decoding run on the serial path.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import time
import weakref
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass

import torch

from simpleloop.config.server_args import ServerArgs
from simpleloop.kernels import zero_scratch
from simpleloop.layers.sampler import SamplingBatchInfo
from simpleloop.loop.depth_head import decide
from simpleloop.managers.schedule_batch import (
    Req,
    build_forward_batch,
    free_rows_past,
    kv_needs,
    sort_by_depth,
    trim_windows,
)
from simpleloop.mem_cache.radix_cache import NoPrefixCache, RadixCache
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.model_executor.model_runner import ModelRunner
from simpleloop.speculative.base import create_spec_worker
from simpleloop.speculative.verify import verify_chain
from simpleloop.utils.device import h2d

logger = logging.getLogger(__name__)

# A waiting request is held back one round when it shares at least this many uncached
# leading tokens with a request admitted in the same round (SGLang uses 32 as well).
IN_BATCH_PREFIX_MIN = 32
_PREFIX_BLOCK = 32
# Interleaved prefill (prefill_interleave_waiting): a prefill step takes one request, plus
# further cache hits while the step stays this small (the reuses of a cached prompt: a few
# tokens each, one eager forward for all of them costs less than a step per request).
PREFILL_INTERLEAVE_SMALL = 512
# Refills (prefill_refill_min): the smallest bound whose freed slots are refilled in batches.
REFILL_GATE_MIN_BOUND = 128
# Side-stream prefill: prompts launched ahead on the side stream (they run one after the
# other; a later arrival is admitted with what is known then), and per scheduler step.
SIDE_PREFILLS_AHEAD = 4
SIDE_PREFILLS_PER_STEP = 4
# Late commit: the next decode step is launched this long before the step in flight is
# expected to end: the host time of a launch (measured, times LEAD_FACTOR) plus a margin of
# LEAD_MARGIN seconds and LEAD_SHARE of the step. A step that ended before its successor's
# launch was done left the GPU idle: its estimate shrinks by LATE_SHRINK.
LEAD_FACTOR = 1.5
LEAD_MARGIN = 2e-4
LEAD_SHARE = 0.03
LATE_SHRINK = 0.9
HOLD_POLL = 2e-5  # seconds between polls of the arrival hook while a commit is held
MIXED_CHUNKS_MAX = 4  # a prompt rides in at most this many mixed steps (prefill_mixed_split)
# A launch-bound model's text prompt behind a prefix-cache hit (``_hits_ride``) rides while carrying the decode rows costs
# it at most this share of a decode step (``_mixed_pays``), not ``prefill_mixed_share``: 1 = while the mixed step costs at
# most the slot it replaces and the decode step behind that slot together, so riding never adds device time. Its slot
# would be a forward of its own, mostly fixed cost. Inkling 2 Mini, Dolly chat prompts behind the template's opening, 32
# requests/s on B200: at 0.6, 85% of them took slots beside 55-85 decoding requests (shares 0.60-0.73).
HIT_RIDE_SHARE = 1.0
# num_loops="auto" (``Scheduler._run_auto``): a request whose prompt has at least this share of its decision
# window (and AUTO_PROBE_MIN_TOKENS) cached at some depth is probed (the first pass over the window decides, its
# KV is dropped, and the request is then admitted at its depth and reuses a prefix cached there) instead of being
# prefilled at once from its first token. Decisions are kept for AUTO_DECISIONS prompts (a repeated prompt, the n
# samples of one, is not decided again).
AUTO_PROBE_SHARE = 0.5
AUTO_PROBE_MIN_TOKENS = 64
AUTO_DECISIONS = 4096
# Side-stream prefill beside a decode step: the work of its own a prefill gets done per unit
# of decode work that runs beside it (two forwards on two streams finish about 1.2x the work
# of one, and a decode step beside a prefill takes about 1.75x its time: 1.2 * 1.75 - 1).
SIDE_PROGRESS = 1.1


def default_refill_min(max_running_requests: int) -> int:
    """``prefill_refill_min`` when unset: 1/8 of the bound from a bound of 128, else 1.

    A deferred refill leaves slots empty, and with a small bound each slot is a large share
    of the decode batch. Measured 2026-11-30 (B200, Ouro-2.6B, the seven-set mix of long
    reasoning outputs, 256 requests at a bound of 32): a gate of 2 cost 4.3% of plain
    decoding's throughput and 7.5% of LFlash's against refilling every freed slot, while at
    a bound of 256 a gate of 16 gained 3-36% offline with variable lengths and real text.
    1/8 from 2026-12-03 (B200, 1024 requests at a bound of 256, gates 8 to 64): fewer and
    larger refills won although the decode batch runs emptier (each refill costs the switch
    to prefill, a part-filled last forward, and the clock a prefill burst leaves throttled for
    the next decode steps): Dory with variable lengths 16 -> 32 +1.6-2.3%, with real text
    +2.5%, Nanbeige with variable lengths level; 48 and 64 no better than 32."""
    if max_running_requests < REFILL_GATE_MIN_BOUND:
        return 1
    return max_running_requests // 8
# Future-KV reservation at admission (SGLang's new_token_ratio): a running request is
# expected to still need ratio x its remaining max_new_tokens. The ratio decays from the
# initial to the minimum value over this many decode steps and rises after a retraction.
INIT_NEW_TOKEN_RATIO = 0.7
MIN_NEW_TOKEN_RATIO = 0.1
NEW_TOKEN_RATIO_DECAY_STEPS = 600
RETRACT_DECODE_STEPS = 20  # after a retraction, reserve at least this many more steps per request


class _PrefixBlocks:
    """Chained hashes of the leading ``_PREFIX_BLOCK``-token blocks of the prompts admitted
    in one scheduling round: ``shared_len`` is the longest block-aligned prefix a new
    prompt has in common with one of them."""

    def __init__(self) -> None:
        self.seen: set[int] = set()

    @staticmethod
    def _chain(req: Req) -> list[tuple[int, int]]:
        """(end, chained hash) of ``req``'s leading blocks, kept on the request: a waiting
        request is tested every round, and its tokens only ever grow."""
        n = len(req.origin_input_ids) + len(req.output_ids)
        cached = req.prefix_chain
        if cached is None or cached[0] != n:
            ids, out, h = req.fill_ids, [], 0
            for s in range(0, n - _PREFIX_BLOCK + 1, _PREFIX_BLOCK):
                h = hash((h, tuple(ids[s : s + _PREFIX_BLOCK])))
                out.append((s + _PREFIX_BLOCK, h))
            cached = req.prefix_chain = (n, out)
        return cached[1]

    def add(self, req: Req) -> None:
        self.seen.update(h for _, h in self._chain(req))

    def shared_len(self, req: Req) -> int:
        n = 0
        for end, h in self._chain(req):
            if h not in self.seen:
                break
            n = end
        return n

    @staticmethod
    def prompt_key(req: Req) -> tuple:
        """Chained hashes of the prompt's leading blocks (a short prompt: of all of it):
        sorting by it puts requests that share a prompt prefix next to each other, the
        longer the shared prefix the closer."""
        if req.prefix_key is None:
            ids, out, h = req.origin_input_ids, [], 0
            for s in range(0, max(len(ids) - _PREFIX_BLOCK + 1, 1), _PREFIX_BLOCK):
                h = hash((h, tuple(ids[s : s + _PREFIX_BLOCK])))
                out.append(h)
            req.prefix_key = tuple(out)
        return req.prefix_key


@dataclass(eq=False)
class _InflightDecode:
    """A launched decode step whose sampled tokens have not been committed yet."""

    reqs: list[Req]
    ids: torch.Tensor  # [B] sampled ids on the device (the next step's input)
    ids_host: torch.Tensor  # [B] host copy, valid once ``done`` completed
    lps_host: torch.Tensor  # [B]
    done: object  # torch.cuda.Event, or None on CPU
    info: SamplingBatchInfo
    fresh: Req | None = None  # mixed step: the request whose prompt (its last chunk) rode in it (row 0)
    partial: bool = False  # mixed step with an earlier chunk of a prompt: row 0 has no token
    joined: tuple = ()  # side-stream prefills whose requests decode in this step (it waits for them)
    work: float = 0.0  # the step's time alone on the device (estimate, s; 0: unknown)
    held: bool = False  # late commit held the launch of the step behind it
    key: tuple = ()  # what its duration is filed under (graph kind and padded sizes)
    start: float = 0.0  # host time at which the device started on it (estimated: launch, or the end of the work before it)


@dataclass(eq=False)
class _InflightPrefill:
    """A launched prefill whose sampled tokens have not been committed yet (interleaved
    prefill: launched behind the decode step in flight, read back one step later)."""

    reqs: list[Req]
    chunks: list[int]
    ids_host: torch.Tensor
    lps_host: torch.Tensor
    done: object  # torch.cuda.Event, or None on CPU
    gated: bool = False  # side-stream prefill: a decode step waits for it on the device
    ids: torch.Tensor | None = None  # the sampled tokens on the device
    joined: bool = False  # side-stream prefill: its request decodes in that step already
    left: float | None = None  # side-stream prefill: its work left when the newest decode step starts (estimate, s)
    split: object = None  # loop-split slot: the batch whose second half is still to be launched (the first is in flight)
    after: bool = False  # loop-split slot's second half, launched behind the decode step between the halves (``_riding``)
    gen: object = None  # loop-split slot of a sampled prompt: the sampler's generator state its first token draws from


class _EagerMixed:
    """What the scheduler asks of the mixed graphs (``CudaGraphRunner``), for an engine without
    CUDA graphs: every fresh prompt can ride in a decode step of the same depth, eagerly."""

    def __init__(self, runner):
        self.mixed_buckets = [runner.max_context_len]
        self.mixed_sizes = [runner.args.max_running_requests]

    def mixed_size(self, tokens: int, rows: int, depth: int):
        return (tokens, rows) if 0 < rows <= self.mixed_sizes[-1] and 0 < tokens <= self.mixed_buckets[-1] else None

    def can_carry(self, tokens: int, reqs: list, new) -> bool:
        # (no decode rows: None, the rest of the prompt is then a prefill forward)
        return self.mixed_size(tokens, len(reqs), new.num_loops) is not None and all(r.num_loops == new.num_loops for r in reqs)

    def decode_bucket(self, n: int) -> int:
        return n


# Backlog prefill, pipelined: while requests of a backlog wait, the next prefill forward is
# launched before the one in flight is read back (``Scheduler._advance_backlog_prefill``).
# False: every backlog forward is read back in the step that launched it.
BACKLOG_PIPELINE = True
# True: a prefill-first refill (a backlog's forward admitted while requests decode) is launched behind the decode step in
# flight before that step is read back, and the step's tokens are committed while the prefill runs
# (``Scheduler._launch_refill``); False: the step is read back first, the device idle meanwhile. The admission ran before
# the read-back either way, so every forward holds the same requests and tokens (KV rows from other pages, which no
# kernel's result depends on). B200, 1024 requests of 1024 + 64-512 tokens, offline: 23 refills, 2.1-2.4 ms of idle
# device each.
REFILL_BEHIND_DECODE = True
# True (default): a prompt longer than a forward is admitted only with room for all of it beside what the running
# requests are owed, and the rest of a prompt being chunked counts as owed (``Scheduler._get_prefill_batch``), as SGLang
# admits. False: room for its first chunk; its later chunks can take the decoding requests' rows, and a decode step
# that finds the pool empty retracts one. B200, IQuest-40B offline 32 x 8-32k: True avoids that run's retraction
# (131.6 against 135.7 s, same outputs). Under KV pressure it changes which forwards and decode steps requests share,
# and so their bits (Nanbeige offline 64 x 8-32k: 20 of 64 requests' outputs differ from their 67th-175th token on;
# fork long-dense, round 12); accepted for the default (2026-12-12). A prompt whose whole length beside
# its own reservation exceeds the pool even alone is admitted at its first chunk (it could never be admitted whole).
ADMIT_WHOLE_PROMPT = True
# A prompt rides in chunks of ``prefill_mixed_tokens`` only while fewer than this many other prompts wait behind it or
# are in the decode pipeline ahead of it; with more it rides whole (``Scheduler._chunk_tokens``). H200, prompts of
# 256-1024 tokens at 16 requests/s: 1 (whole beside any other prompt) took TTFT p99 lower but put the gaps of whole
# 1024-token mixed steps into the decoding requests' longest 1% (ITL p99 +0.7-1.8 ms, Dory's behind vLLM's on one
# node); 2 leaves ITL p99 where it was.
SPLIT_PENDING = 2


class CannotSchedule(RuntimeError):
    """There is pending work and nothing of it can be scheduled (``Scheduler.step``); the scheduler is as it was."""


def whole(method):
    """A method of ``Scheduler`` that launches forwards and commits them. One that raises on its way, or is interrupted,
    leaves requests whose rows are not known (taken and not recorded, or recorded and not written by any forward): the
    scheduler is torn, until ``Scheduler.recover``."""

    @functools.wraps(method)
    def run(self, *args, **kw):
        torn, self._torn = self._torn, True
        try:
            out = method(self, *args, **kw)
        except CannotSchedule:
            self._torn = torn
            raise
        self._torn = torn
        return out

    return run


class Scheduler:
    def __init__(self, args: ServerArgs, runner: ModelRunner, eos_token_ids: set[int]):
        self.args = args
        self.runner = runner
        self.eos_token_ids = eos_token_ids
        cache_cls = NoPrefixCache if args.disable_radix_cache else RadixCache
        self.tree_cache = cache_cls(runner.req_to_token_pool, runner.token_allocator, runner.allocators,
                                    [f.window for f in runner.families], state_ckpt=runner.state_ckpt)
        self.spec_worker = create_spec_worker(runner, args)
        self.num_retractions = 0
        self.num_kv_truncations = 0  # requests ended early because the KV pool held no more of them
        c = args.schedule_conservativeness
        self.init_new_token_ratio = min(1.0, INIT_NEW_TOKEN_RATIO * c)
        self.min_new_token_ratio = min(1.0, MIN_NEW_TOKEN_RATIO * c)
        self.new_token_ratio_decay = (self.init_new_token_ratio - self.min_new_token_ratio) / NEW_TOKEN_RATIO_DECAY_STEPS
        # a request that cannot stop early (ignore_eos, no stop tokens) generates all it may
        self.certain_ratio = min(1.0, c)
        self.overlap = not args.disable_overlap_schedule and self.spec_worker is None
        # side-stream prefill: its stream
        graphs = runner.graph_runner
        self._side = None
        if (self.overlap and graphs is not None and getattr(graphs, "side_stream", None) is not None
                and not any(f.state_slots for f in runner.families) and not args.enable_mixed_chunk):
            # (models with state slots, Inkling's convolution states: their kernels have not been
            # checked for two forwards at once)
            self._side = graphs.side_stream
            for pool in (runner.req_to_token_pool, *runner.allocators):
                pool.track_releases = True
        self.num_side_prefills = 0
        # mixed steps: where mixed graphs exist (the runner decided), in the decode pipeline
        self._mixed = graphs if (self.overlap and graphs is not None and getattr(graphs, "mixed_ok", False)) else None
        # a model whose eager prefill is launch-bound (Inkling 2 Mini): its text prompts behind a prefix-cache hit
        # ride in mixed steps as fresh ones do, and replay a graph in a slot of their own (``CudaGraphRunner.can_run_prefix``)
        self._hits_ride = bool(getattr(runner.model, "prefill_launch_bound", False))
        if self._mixed is None and self.overlap and graphs is None and args.prefill_mixed_step is True:
            self._mixed = _EagerMixed(runner)  # (without CUDA graphs: the same steps, run eagerly)
        self.num_mixed_steps = 0
        self.num_mixed_prompts = 0
        self.num_side_joins = 0
        self.num_side_overlaps = 0
        self.num_split_prefills = 0  # loop-split slots whose decode step ran between the halves (``_advance_split``)
        # late commit: requests that arrive while a step waits come through this hook (it adds
        # them with ``add_request`` and returns how many); durations of steps by key, the host
        # time of a launch, and the commits a step's end overtook
        self.arrival_hook = None
        self._late = self.overlap and args.decode_late_commit
        self._dur: dict[tuple, float] = {}
        self._launch_time = 0.0
        self.num_held = 0
        self.num_late = 0
        self.refill_min = (args.prefill_refill_min if args.prefill_refill_min is not None
                           else default_refill_min(args.max_running_requests))
        self.num_pipelined_prefills = 0  # backlog forwards launched behind one in flight
        self.num_refills_behind_decode = 0  # prefill-first forwards launched behind a decode step in flight
        # num_loops="auto": the continue-scores of prompts decided before (by the length and a digest of the decision
        # window)
        self._decisions: OrderedDict[tuple, list[float]] = OrderedDict()
        self.num_auto_forwards = 0  # automatic-depth prefill forwards
        self.num_auto_probes = 0  # requests decided by a probe (then admitted at their depth)
        self.num_auto_reused = 0  # requests decided by an earlier decision on the same prompt
        self._empty()

    def _empty(self) -> None:
        """The state of a scheduler without requests: nothing queued, running or in flight."""
        # every request added since, while something refers to it: the lists below miss one between its admission and
        # the launch of its forward (``recover`` ends them all)
        self._requests: weakref.WeakValueDictionary[int, Req] = weakref.WeakValueDictionary()
        self.waiting: deque[Req] = deque()
        self.running: list[Req] = []
        self.chunked_req: Req | None = None
        # requests whose depth the depth head has not chosen yet (``num_loops="auto"``, ``_run_auto``)
        self.auto_waiting: deque[Req] = deque()
        self.new_token_ratio = self.init_new_token_ratio
        self._inflight: _InflightDecode | None = None
        # interleaved prefill: the previous forward was a prefill and the decoding requests
        # have not been stepped since (an interleaved one: its batch was formed that way)
        self._prefilled_last = False
        self._last_interleaved = False
        self._inflight_prefill: _InflightPrefill | None = None
        self._slot_left = 0  # tokens further requests may add to the interleaved prefill slot being run
        self._prefill_full = False  # the last admission used its whole token budget
        # backlog prefill: the forward launched by the previous step and not read back yet
        self._inflight_backlog: _InflightPrefill | None = None
        # the prefills launched on the side stream (oldest first), and the two decode steps in flight when a step
        # returned a side prefill's token first
        self._side_prefills: deque[_InflightPrefill] = deque()
        self._early: tuple[_InflightDecode, _InflightDecode | None] | None = None
        # a loop-split slot's decode step between the halves, read back early: the requests that finished in it, which
        # stay running (and keep their memory) until the decode step after the second half is launched or the pipeline
        # is flushed, as they would with that step still in flight (``_advance_split``); None otherwise
        self._riding: dict[int, Req] | None = None
        self._first_pending: set[int] = set()  # requests decoding whose first token is not committed yet
        self._ride: Req | None = None  # a request whose prompt rides in mixed steps and has chunks left
        # a step (or a flush) has begun and not returned: it is running, or it raised or was interrupted, and what the
        # requests hold is then not known (``whole``, ``recover``). Last: until here a recovery is not done
        self._torn = False

    # ------------------------------------------------------------------ intake
    def check_request(self, req: Req) -> None:
        """Raise ValueError if ``req`` cannot run on this engine; changes nothing (``Engine.generate`` checks
        every request of a call before it queues any)."""
        spec = self.runner.loop_spec
        spec.check_loops(req.num_loops, self.args.allow_untrained_loop_config)
        if req.num_loops > self.runner.max_loops:
            raise ValueError(
                f"num_loops={req.num_loops} exceeds the server's max_loops={self.runner.max_loops}; "
                "restart with a larger --max-loops"
            )
        if not req.origin_input_ids:
            # (a prefill row of no tokens: its "last row" is the previous request's, or -1)
            raise ValueError("the prompt is empty: a request needs at least one input token")
        if len(req.origin_input_ids) >= self.runner.max_context_len:
            raise ValueError("prompt is longer than the context window")
        if req.mm_items and (self.spec_worker is not None or self.runner.model.image_spec is None):
            raise ValueError("image inputs are not supported with speculative decoding" if self.spec_worker is not None
                             else "this model takes no images")
        if req.depth_pending:
            r = self.runner
            if r.depth_head is None:
                raise ValueError("num_loops='auto' needs a depth head (the checkpoint's loop_config.depth_head, or "
                                 "--depth-head)")
            if r.split is not None or r.tp is not None:
                raise ValueError("num_loops='auto' is not supported with a layer split or tensor parallelism")
            if req.mm_items:
                raise ValueError("num_loops='auto' is not supported for prompts with images")

    def add_request(self, req: Req) -> None:
        self.check_request(req)
        self._requests[id(req)] = req
        # (a backlog forward in flight: its requests decode by the time it is read back)
        req.backlog = not self.running and self._inflight_backlog is None
        if req.depth_pending:
            self.auto_waiting.append(req)
            return
        self.waiting.append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.chunked_req or self._inflight is not None
                    or self._inflight_prefill is not None or self._side_prefills or self._ride is not None
                    or self._inflight_backlog is not None or self.auto_waiting)

    def _interleave_budget(self) -> int | None:
        """Requests are decoding and the others arrived meanwhile: a prefill stalls every
        decoding request, so prefills run in slots between two decode steps
        (``enable_mixed_chunk`` advances the decoding requests inside every prefill forward
        instead). Returns the tokens further requests may add to a slot after its first one:
        0 while at most ``prefill_interleave_waiting`` wait (one request per slot: an
        inter-token gap spans one prompt and one decode step), ``prefill_drain_tokens`` with
        a deeper queue (the slot drains it, see ``_advance_prefill``). None: prefill first
        with full batches. That is the case when nothing decodes, and for a request queued
        while nothing decoded, which belongs to a backlog: taking the last few of an offline
        batch one per step would only start them later."""
        limit = self.args.prefill_interleave_waiting
        if limit <= 0 or not self.running or self.args.enable_mixed_chunk:
            return None
        chunked = self.chunked_req
        if any(r.backlog for r in self.waiting) or (chunked is not None and chunked.backlog):
            return None
        burst = self.args.prefill_mixed_burst
        if (self._mixed is not None and burst > 0 and len(self.waiting) >= burst
                and len(self.running) <= self.args.prefill_mixed_max_running):
            # a burst while mixed steps carry single prompts: drained in a slot. Not beyond the mixed
            # steps' bound, where no prompt rides anyway: the queue's own rule holds there (H200,
            # Dory, 1024-token prompts: draining from two waiting took ITL p99 from 40 to 56-59 ms)
            limit = min(limit, burst - 1)
        if len(self.waiting) + (chunked is not None) <= limit:
            return 0
        return self.args.prefill_drain_tokens if self.args.prefill_drain_tokens > 0 else None

    def _prompt_ahead(self) -> int:
        """1 if another prompt is ahead in the pipeline (in a mixed step in flight, with chunks
        left to ride, or in a prefill slot in flight), else 0."""
        inf = self._inflight
        if self._ride is not None or self._inflight_prefill is not None:
            return 1
        return int(inf is not None and (inf.fresh is not None or inf.partial))

    def _defer_refill(self) -> bool:
        """Prefill first while requests decode: a prefill step stalls every decoding request,
        so slots freed by decode steps are refilled once at least ``refill_min`` of them (or
        as many as wait) can be, not by one small prefill step per slot as requests end one by
        one. B200, Dory, 1024 requests of variable lengths: 409 prefill steps of 1.6k tokens
        took half the run. A prefill step that ran out of token budget is followed by the
        next one (filling a wave, or a refill larger than one budget, goes on to the last
        free slot), and a request being chunked continues at once."""
        if not self.running or not self.waiting or self.chunked_req is not None or (
                self._prefilled_last and self._prefill_full):
            return False
        free = self.args.max_running_requests - len(self.running) - len(self._ahead())
        return free < min(len(self.waiting), self.refill_min)

    def _ahead(self) -> list[Req]:
        """Requests whose prefill is in flight (a slot's forward, the side stream): they run
        already, as far as the bound and the KV they will need are concerned."""
        out = [r for p in self._side_prefills if not p.joined for r in p.reqs]  # (joined: in the running list)
        if self._inflight_prefill is not None:
            out += self._inflight_prefill.reqs
        if self._inflight_backlog is not None:
            out += self._inflight_backlog.reqs
        return out

    # -------------------------------------------------------------------- step
    @whole
    def step(self) -> list[Req]:
        """Run one forward; return the requests that finished in it.

        Raises if there is pending work but nothing can be scheduled (e.g. a prompt
        larger than the whole KV pool), instead of spinning forever.
        """
        self.runner.check_fused_kernels()  # (not every step's forward goes through ``ModelRunner.forward``)
        if self._inflight_backlog is not None:
            return self._advance_backlog_prefill()
        if self._inflight_prefill is not None:
            return self._advance_prefill()
        if self._side_prefills:
            finished, n = self._poll_side()
            if n:  # first tokens: hand them back before anything else is waited for
                return finished
        if self._ride is not None:  # the next chunk of the prompt that rides in the decode steps
            self._prefilled_last = False
            return self._run_decode_overlap(self._ride_chunk(self._ride))
        if self.auto_waiting:
            # automatic depths are chosen first; after a prefill (of either kind) the decoding requests get a
            # step before the next one, unless every waiting request belongs to a backlog
            owed = self._prefilled_last and self.running and not all(r.backlog for r in self.auto_waiting)
            if not owed:
                done = self._run_auto()
                if done is not None:
                    return done
        self._hold()
        budget = self._interleave_budget()
        interleave = budget is not None
        # (serial decoding: the slot's next request is admitted here, one forward per step)
        continuing = interleave and self._prefilled_last and self._slot_left > 0
        prefill = None
        if interleave and not budget and not continuing and self._mixed_candidate():
            # a fresh prompt rides in the decode step being launched (a mixed step); what the
            # admission returns instead (a cache hit after all) takes a slot. Not with a deeper
            # queue (a budget): that is drained in slots, prompt after prompt, as before.
            prefill = self._get_prefill_batch(True)
            if prefill and self._mixed_fits(*prefill):
                self._last_interleaved, self._prefilled_last, self._slot_left = True, False, 0
                self.num_mixed_prompts += 1
                return self._run_decode_overlap(self._ride_chunk(prefill[0][0]))
        if prefill:
            pass
        elif interleave and self._side is not None and len(self.running) <= self.args.prefill_side_max_running:
            # fresh prompts start on the side stream now; what it does not take gets a slot
            prefill = self._feed_side()
        else:
            # after a prefill slot the decoding requests are owed a step: while interleaving,
            # and after an interleaved prefill whatever has arrived since. One request per
            # slot refills a freed slot at once; a slot that drains a deeper queue waits for
            # the refill gate, as a prefill-first batch does.
            owed = self._prefilled_last and self.running and (interleave or self._last_interleaved) and not continuing
            if not owed and ((interleave and not budget) or not self._defer_refill()):
                prefill = self._get_prefill_batch(interleave, self._slot_left if continuing else None)
        if prefill:
            self._last_interleaved = interleave
            if self.spec_worker is not None and self.running and self.spec_worker.folds_prefill(
                    self, sort_by_depth(self.running), *prefill):
                # the prompts ride in the round's verification forward (LFlash): no forward of
                # their own, no prefill slot, and the decoding requests do not wait for one
                self._prefilled_last = False
                self._slot_left = 0
                return self._run_decode(prefill)
            self._slot_left = ((self._slot_left if continuing else budget) - sum(prefill[1])) if interleave else 0
            if interleave and self.overlap:
                # behind the decode step in flight, whose tokens are read back now: they
                # would otherwise reach the caller only after the prefill. What follows the
                # prefill is launched in the next step, before its own tokens are read back.
                self._inflight_prefill = (self._launch_split(*prefill) if self._splits(*prefill)
                                          else self._launch_prefill(*prefill))
                if self._inflight is not None:
                    return self._flush_decode()
                return self._advance_prefill()
            if self._refill_behind_decode():
                # launched behind the decode step in flight, which is read back while it runs
                p = self._launch_refill(*prefill)
                finished = self.flush()
                self._prefilled_last = True
                # (decided with the forward's rows taken: as the step after the forward decides on the serial path,
                # which pipelines the next forward only if both decisions do)
                if self._backlog_follows(*prefill):
                    self._inflight_backlog = p
                    return finished
                return finished + self._run_prefill(*prefill, launched=p)
            finished = self.flush()
            self._prefilled_last = True
            if self.args.enable_mixed_chunk and self.spec_worker is None and self.running:
                return finished + self._run_mixed(*prefill)
            if self._backlog_follows(*prefill):
                # the backlog goes on after this forward: the next step launches its next
                # forward before this one is read back
                self._inflight_backlog = self._launch_prefill(*prefill)
                return finished
            return finished + self._run_prefill(*prefill)
        if self.running:
            self._prefilled_last = False
            return self._run_decode_overlap() if self.overlap else self._run_decode()
        if self._inflight is not None:
            return self._flush_decode()
        if self._side_prefills:  # nothing else runs: wait for the side stream's oldest prefill
            self._side_prefills[0].done.synchronize()
            return self._poll_side()[0]
        if self.has_work():
            raise CannotSchedule(
                "cannot schedule pending requests: KV pool or request slots exhausted "
                f"(free tokens={self.runner.token_allocator.available_size()})"
            )
        return []

    # ------------------------------------------------- late commit, mixed steps
    def _lead(self, dur: float) -> float:
        return LEAD_FACTOR * self._launch_time + LEAD_MARGIN + LEAD_SHARE * dur

    def _hold(self) -> None:
        """Late commit: a decode step is in flight and nothing waits. Do not launch what
        follows it yet: poll the arrival hook until the step is about to end (its measured
        duration, less the time a launch takes), so that a prompt arriving meanwhile goes
        right behind this step, as a slot, a mixed step or on the side stream."""
        step = self._inflight
        if (not self._late or step is None or step.done is None or self.arrival_hook is None or self.waiting
                or self.chunked_req is not None or self._side_prefills or self._early is not None
                or self._inflight_prefill is not None or not self.running or self._ride is not None):
            return
        dur = self._dur.get(step.key)
        if dur is None:
            return  # no step of this size has been timed yet
        commit = step.start + dur - self._lead(dur)
        hook, done = self.arrival_hook, step.done
        held = False
        while time.perf_counter() < commit:
            held = True
            if hook():
                break
            if done.query():  # it ended earlier than its estimate: the device is idle now
                self._dur[step.key] = dur * LATE_SHRINK
                self.num_late += 1
                break
            time.sleep(HOLD_POLL)
        step.held = held
        self.num_held += held

    def _timed(self, step: _InflightDecode, t_launch: float) -> _InflightDecode:
        """File a launched step: the host time its launch took, and when the device starts
        on it (now, unless work launched before it is still in flight)."""
        now = time.perf_counter()
        took = now - t_launch
        self._launch_time = took if not self._launch_time else 0.8 * self._launch_time + 0.2 * took
        step.start = now
        return step

    def _observe(self, step: _InflightDecode, waited: bool, nxt: _InflightDecode | None) -> None:
        """``step`` has just ended (``waited``: the host was waiting for it when it did, so
        the time is its end): file its duration, and the start of the step behind it."""
        now = time.perf_counter()
        if waited and step.key:
            dur = now - step.start
            old = self._dur.get(step.key)
            self._dur[step.key] = dur if old is None else 0.7 * old + 0.3 * dur
        elif step.held and step.key in self._dur:
            # the launch behind it was held and the step had ended by the time that launch was
            # done: the device waited for the host. Commit earlier next time.
            self._dur[step.key] *= LATE_SHRINK
            self.num_late += 1
        if nxt is not None:
            nxt.start = max(nxt.start, now) if waited else nxt.start

    def _mixed_candidate(self) -> bool:
        """The first waiting request is a fresh prompt that mixed steps could carry with the
        requests decoding now (checked again after its admission, ``_mixed_fits``)."""
        gr = self._mixed
        if gr is None or not self.waiting or self.chunked_req is not None or self._early is not None or self._side_prefills:
            return False
        req = self.waiting[0]
        n = req.fill_len
        hit = self.tree_cache.peek_prefix_len(req.cache_namespace, req.fill_ids[:-1]) if self.tree_cache.shares_prefixes else 0
        if hit and not (req.mm_items or self._hits_ride):
            return False  # a cache hit: a few tokens, a slot
        # (a prompt with images rides behind its hit, usually the chat template's opening: its own rows are many; so
        # does any prompt of a model whose eager prefill is launch-bound: a chat prompt behind the template's opening)
        n -= hit
        dec = [r for r in self.running if not r.finished]
        if not dec or n > gr.mixed_buckets[-1] or len(dec) > gr.mixed_sizes[-1]:
            return False
        chunk = self._chunk_tokens(n, len(dec), len(self.waiting) - 1)
        if any(r.num_loops != req.num_loops for r in dec) or gr.mixed_size(chunk, len(dec), req.num_loops) is None:
            return False
        # (a prompt with images, and a launch-bound model's prompt behind a hit: beside as many as the graphs take; the
        # latter's text prompt while the mixed step costs no more than its slot and a decode step, HIT_RIDE_SHARE)
        spare = bool(hit and self._hits_ride and not req.mm_items)
        return self._mixed_pays(chunk, len(dec), wide=bool(req.mm_items) or spare, share=HIT_RIDE_SHARE if spare else None)

    def _mixed_pays(self, tokens: int, rows: int, wide: bool = False, share: float | None = None) -> bool:
        """Whether a prompt (a chunk of ``tokens`` tokens per step) should ride in the decode
        steps of ``rows`` requests rather than take the side stream or a slot. Not where the
        side stream runs (unless ``prefill_mixed_step`` is True), not beside more than
        ``prefill_mixed_max_running`` decoding requests, and only while carrying the decoding
        requests costs the prompt at most ``prefill_mixed_share`` of a decode step
        (``_carry_cost``). Beyond that (many decoding requests, whose rows cost computation in
        either step) the decoding requests would save little and the prompt would pay for it.
        ``wide``: the prompt rides beside as many as the mixed graphs take (the cost rule still
        holds): a prompt with images, whose slot would cost the encoder and a graph of its own (H200,
        COCO photos, ~60 decoding: see MIXED_IMAGE_MAX_RUNNING), and a prompt of a model whose eager
        prefill is launch-bound behind a prefix-cache hit, whose slot would be a forward of its own
        between two decode steps (H200, Inkling 2 Mini, chat prompts of ~20 tokens behind the
        template's opening at 16 requests/s, ~55 decoding). ``share``: in place of ``prefill_mixed_share``
        (HIT_RIDE_SHARE)."""
        bound = self._mixed.mixed_sizes[-1] if wide else self.args.prefill_mixed_max_running
        if (self._side is not None and self.args.prefill_mixed_step is not True) or rows > bound:
            return False
        cost = self._carry_cost(tokens, rows)
        return cost is None or cost[0] <= (self.args.prefill_mixed_share if share is None else share) * cost[1]

    def _carry_cost(self, tokens: int, rows: int) -> tuple[float, float, float] | None:
        """What a mixed step of a ``tokens``-token prompt (chunk) and ``rows`` decoding requests
        takes, in seconds: (the step's time less the prefill's: what the prompt pays for the
        decode rows; a decode step of those rows; the mixed step), or None where nothing is
        timed. From the graphs' start-up timing, in which the decode rows have empty
        contexts, plus what their contexts cost in a decode step now (its time measured
        while serving, less its start-up timing): they cost that in a mixed step too."""
        gr = self._mixed
        cost = getattr(gr, "cost", None)
        size = gr.mixed_size(tokens, rows, self.runner.default_loops) if cost else None
        if size is None:
            return None
        n, m = size
        prefill, decode, mixed = cost.get(("p", n)), cost.get(("d", m)), cost.get(("m", n, m))
        if prefill is None or decode is None or mixed is None:
            return None
        context = max(0.0, self._dur.get(("d", gr.decode_bucket(max(rows, 1))), decode) - decode)
        return mixed - prefill + context, decode + context, mixed + context

    def _chunk_tokens(self, left: int, rows: int, behind: int = 0) -> int:
        """How many of a prompt's ``left`` tokens the next mixed step carries beside ``rows``
        decoding requests; ``behind``: the requests waiting behind the prompt. The prompt
        rides in k equal chunks, k steps: every further chunk shortens the decoding requests'
        longest gap (a step of fewer tokens) and delays the prompt's first token, and that of
        every request behind it, by a forward's fixed cost and the decode rows once more. k
        grows while the gap shrinks by at least ``prefill_mixed_split`` times that delay,
        (1 + behind) times over, by the mixed steps' times (``_carry_cost``). Buckets count:
        600 tokens pad to 640 in one step and to 320 in each of two (384 with ``coarse_graph_buckets``).
        ``prefill_mixed_tokens``: a fixed limit instead, except in a burst: with ``SPLIT_PENDING`` or
        more other prompts waiting behind it or ahead of it in the pipeline it rides whole."""
        gr, args = self._mixed, self.args
        cap = gr.mixed_buckets[-1]
        k = -(-left // cap)
        cost = getattr(gr, "cost", None)
        rate = args.prefill_mixed_split
        if args.prefill_mixed_tokens:
            # (a ride goes on in the chunks it started with; a new one is not split in a burst: every further chunk
            # costs whoever waits behind it, or comes in behind the prompt ahead, a forward and the decode rows
            # once more)
            if self._ride is not None or behind + self._prompt_ahead() < SPLIT_PENDING:
                k = -(-left // min(cap, args.prefill_mixed_tokens))
        elif cost and rate and rows <= gr.mixed_sizes[-1]:  # (None or 0: whole prompts)
            def step(tokens: int) -> float | None:
                c = self._carry_cost(tokens, rows)
                return None if c is None else c[2]

            a = step(-(-left // k))
            while a is not None and k < MIXED_CHUNKS_MAX and left >= 2 * (k + 1) * gr.mixed_buckets[0]:
                b = step(-(-left // (k + 1)))
                if b is None or a - b < rate * (1 + behind) * ((k + 1) * b - k * a):
                    break
                k, a = k + 1, b
        return -(-left // k)

    def _ride_chunk(self, req: Req):
        """The prefill batch of ``req``'s next chunk for a mixed step: (requests, tokens)."""
        left = req.fill_len - req.kv_committed_len
        rows = sum(1 for r in self.running if not r.finished)
        return [req], [self._chunk_tokens(left, max(rows, 1), len(self.waiting))]

    def _mixed_fits(self, reqs: list[Req], chunks: list[int]) -> bool:
        """An admitted prefill batch is one fresh prompt, whole (what a mixed step carries); a prompt
        with images, or of a model whose eager prefill is launch-bound, also behind a cached prefix (its
        uncached part, whole)."""
        r = reqs[0]
        return len(reqs) == 1 and (r.kv_committed_len == 0 or bool(r.mm_items) or self._hits_ride) and (
            chunks[0] == r.fill_len - r.kv_committed_len)

    # ----------------------------------------------------------------- memory
    def _ensure(self, needs: list[int]) -> bool:
        """Free rows (evicting from the prefix cache) until every KV family has ``needs``."""
        allocs = self.runner.allocators
        for g, n in enumerate(needs):
            if allocs[g].available_size() < n:
                if g == 0:
                    self.tree_cache.evict(n - allocs[0].available_size())
                else:
                    self.tree_cache.evict_window(g, n - allocs[g].available_size())
        return all(a.available_size() >= n for a, n in zip(allocs, needs))

    def _ensure_tokens(self, n: int) -> bool:
        return self._ensure([n])

    def _init_req_memory(self, req: Req) -> bool:
        idx = self.runner.req_to_token_pool.alloc()
        if idx is None:
            return False
        req.req_pool_idx = idx
        # Keep at least one token to compute so the last position yields logits.
        self.tree_cache.assign_prefix(req, req.fill_ids[:-1])
        n = len(req.prefix_indices)
        req.kv_committed_len = n
        if not req.output_ids:  # (retracted and admitted again: its own earlier KV, not a cache hit of its prompt)
            req.cached_prefix_len = max(req.cached_prefix_len, min(n, len(req.origin_input_ids)))
        return True

    def _drop_stale_window_locks(self, reqs: list[Req]) -> None:
        """A request whose first query of this step lies a whole window past its cached
        prefix reads only its own windowed rows: unlock the cached ones. A whole page past it, where a window is
        shorter: until then the step may end in the page behind the prefix, and ``cache_unfinished_req`` locks the same
        rows again, which an eviction in between would have freed."""
        fams, allocs = self.runner.families, self.runner.allocators
        for r in reqs:
            if r.win_locks:
                for g in range(1, len(fams)):
                    past = r.kv_committed_len - max(fams[g].window, allocs[g].page_size) + 1
                    if r.win_locks[g] is not None and past >= len(r.prefix_indices):
                        self.tree_cache.release_window_lock(r, g)

    def _remaining(self, req: Req) -> int:
        """Tokens ``req`` may still generate."""
        return max(0, min(req.sampling_params.max_new_tokens - len(req.output_ids),
                          self.runner.max_context_len - req.fill_len))

    def _reserved(self, reqs) -> int:
        """KV slots kept free for the expected future tokens of ``reqs``: ``new_token_ratio``
        of what a request may still generate, all of it for a request that cannot stop early
        (``ignore_eos`` without stop tokens; both scaled by ``schedule_conservativeness``).
        Reserving less for those only admits requests that are retracted later (IQuest-40B on
        H200, 256 requests of 1024 + 256 tokens: 123 running, 10 retractions, 4.6% slower than
        a bound of 96)."""
        total = 0.0
        for r in reqs:
            p = r.sampling_params
            total += (self.certain_ratio if p.ignore_eos and not p.stop_token_ids else self.new_token_ratio) * self._remaining(r)
        return int(total)

    def _reusable(self, req: Req, shared: int) -> int:
        """Of ``shared`` leading tokens that a request admitted in this round computes, how
        many ``req`` could take from the prefix cache next round: a hit leaves the last
        token to compute and covers whole pages only (a reuse of a 1024-token prompt with
        64-token pages recomputes 64 tokens whenever it runs: no reason to wait for those)."""
        n = min(shared, len(req.origin_input_ids) + len(req.output_ids) - 1)
        if n < len(req.origin_input_ids) + len(req.output_ids) - 1 and getattr(self.runner.model, "sparse_state_rows_only",
                                                                                False):
            return 0  # (state rows only where a forward ended: a prompt sharing part of another's gets no hit)
        return n - n % self.runner.token_allocator.page_size

    def _order_running(self) -> None:
        """Requests that share a prompt prefix sit next to each other in the decode batch, so
        the attention kernels read their shared KV at the same time: once from HBM, then
        from the GPU's L2. B200, Dory, 32 groups of 8 requests over 1024 shared tokens: a
        decode step 12.8 ms in round-robin order, 11.6 shuffled, 10.0 grouped."""
        if self.tree_cache.shares_prefixes and len(self.running) > 1:
            self.running.sort(key=_PrefixBlocks.prompt_key)

    def _release_unscheduled(self, req: Req) -> None:
        self.tree_cache.release_prefix(req)
        self.runner.req_to_token_pool.free(req.req_pool_idx)
        req.reset_memory_state()

    def _release(self, *reqs: Req) -> None:
        """Give the KV of requests that leave the engine (finished, aborted) or are retracted back: to the prefix cache when
        caching, with a row per token of their prompt and output. A request may own a row past those, of a step launched
        behind the one that ended it (one that joined from the side stream and stops at its first token is in two steps by
        then): it goes back first (a cached node of more rows than tokens broke the next prompt that went on from it).
        Called once per request, by the last step that holds it."""
        for req in reqs:
            if req.kv_committed_len > req.fill_len:
                free_rows_past(self.runner, req, req.fill_len)
        self.tree_cache.cache_finished_reqs(list(reqs))

    def _retract(self, req: Req) -> None:
        """Give a running request's KV back (to the tree when caching) and requeue it."""
        self._release(req)
        req.reset_memory_state()
        self.waiting.appendleft(req)
        self.num_retractions += 1

    # ---------------------------------------------------------------- prefill
    def _get_prefill_batch(self, interleave: bool = False, max_tokens: int | None = None):
        """Admit waiting requests for one prefill forward: (requests, tokens of each) or
        None. ``interleave``: one request, and more only if they are all cache hits and the
        forward stays within ``PREFILL_INTERLEAVE_SMALL`` tokens (interleaved prefill).
        ``max_tokens``: the forward continues a prefill slot that has this many tokens left;
        a request that needs more starts the next slot."""
        if max_tokens is not None and self.chunked_req is not None:
            return None  # the next chunk of a long prompt is a slot of its own
        budget = self.args.chunked_prefill_size
        alloc = self.runner.token_allocator
        reqs, chunks = [], []
        if self.chunked_req is not None:
            req = self.chunked_req
            n = min(req.fill_len - req.kv_committed_len, budget)
            if not self._ensure(kv_needs(self.runner, [req], [n], sparse=True)):
                return None
            reqs.append(req)
            chunks.append(n)
            budget -= n
        # In-batch prefix sharing: a waiting request whose uncached part starts with what a
        # request admitted in this round will compute waits one round, then hits the prefix
        # cache (prompts are inserted right after their prefill). This is what makes n
        # samples of one prompt, or many requests with one system prompt, compute it once.
        sharing = _PrefixBlocks() if self.tree_cache.shares_prefixes else None
        if sharing is not None and self.chunked_req is not None:
            sharing.add(self.chunked_req)
        ahead = self._ahead()
        if sharing is not None:
            for r in ahead:  # prefills in flight: computed, not cached yet
                sharing.add(r)
        admitted: set[int] = set()
        n_running = len(self.running) + len(ahead)
        reserved = self._reserved([*self.running, *ahead]) if self.waiting else 0
        cont = self.chunked_req
        if self.waiting and cont is not None and ADMIT_WHOLE_PROMPT:
            # the prompt being chunked holds the rest of its prompt (its later forwards) and, unless counted above,
            # its own future tokens: it was admitted with room for all of it (below)
            rest = cont.fill_len - cont.kv_committed_len - (chunks[0] if reqs and reqs[0] is cont else 0)
            reserved += max(0, rest) + (0 if any(r is cont for r in ahead) else self._reserved([cont]))
        # ``prefill_pack_tokens``: no more prompts behind prompts computed whole in this forward (their first tokens
        # wait for it) once they hold that many tokens; a long prompt's last chunk does not count (a backlog's forwards
        # stay full). Not while every prompt of the forward returns with the others (``Req.returns_together``: no
        # first token is handed out early, and a full forward costs less per token); past the pack such prompts join
        # only whole, so the prompts the pack rule computes whole keep their bits
        pack, whole = self.args.prefill_pack_tokens or self.args.chunked_prefill_size, 0
        together = all(r.returns_together for r in reqs)
        for i, req in enumerate(self.waiting):
            if budget <= 0 or n_running + len(reqs) >= self.args.max_running_requests:
                break
            if whole >= pack and not (together and req.returns_together):
                break
            if interleave and reqs:
                # only cache hits share an interleaved step (a few tokens each); a fresh prompt
                # replays a prefill graph on its own, faster than an eager step with others; so
                # does a prompt with images behind a hit (the template's opening: its rows are many)
                cached = self.tree_cache.peek_prefix_len(req.cache_namespace, req.fill_ids[:-1])
                if not cached or not reqs[0].kv_committed_len or req.mm_items or reqs[0].mm_items or (
                        sum(chunks) + req.fill_len - cached > PREFILL_INTERLEAVE_SMALL):
                    break  # (peek: what the cache holds at most)
            shared = self._reusable(req, sharing.shared_len(req)) if sharing is not None else 0
            if shared >= IN_BATCH_PREFIX_MIN and (
                    shared - self.tree_cache.peek_prefix_len(req.cache_namespace, req.fill_ids[:-1]) >= IN_BATCH_PREFIX_MIN):
                continue  # held back without touching memory: the cache has less than is being computed
            if not self._init_req_memory(req):
                break
            if shared - req.kv_committed_len >= IN_BATCH_PREFIX_MIN:  # (the usable cached prefix can be shorter)
                self._release_unscheduled(req)
                continue
            remaining = req.fill_len - req.kv_committed_len
            if interleave and reqs and (not req.kv_committed_len or sum(chunks) + remaining > PREFILL_INTERLEAVE_SMALL):
                self._release_unscheduled(req)
                break
            if max_tokens is not None and not reqs and remaining > max_tokens:
                self._release_unscheduled(req)
                break
            n = min(remaining, budget)
            if n < remaining and whole >= pack:
                # past the pack (prompts returning together) a prompt joins only whole: a prompt the pack rule computes
                # whole is never split here (where a prompt is chunked changes its bits); it starts the next forward
                self._release_unscheduled(req)
                break
            if n < remaining and self.chunked_req is not None and self.chunked_req not in reqs:
                self._release_unscheduled(req)  # only one request is chunked at a time
                break
            # Everything admitted so far, one decode step of headroom (a whole page each when
            # paged) and the expected future tokens of every request running afterwards
            # (windowed families: their rows per step stay flat once a window is full). A prompt
            # chunked here is admitted with room for the rest of it too (SGLang admits whole prompts
            # alike): its later chunks took the reserved rows before, and the decode step that found
            # the pool empty retracted a request and computed its prompt again (B200, IQuest-40B,
            # offline 32 x 8-32k: a 16,337-token prompt admitted at its first 6,969 tokens, then a
            # 27,200-token request retracted: 3.8% of the run's prompt tokens computed twice).
            needs = kv_needs(self.runner, [*reqs, req], [*chunks, n], sparse=True)
            heads = n_running + len(reqs) + 1
            needs = [x + a.page_size * heads for x, a in zip(needs, self.runner.allocators)]
            mine = self._reserved([req])
            later = remaining - n if ADMIT_WHOLE_PROMPT else 0
            if later and (kv_needs(self.runner, [req], [n], sparse=True)[0] + self.runner.allocators[0].page_size
                          + mine + later + req.kv_committed_len > self.runner.allocators[0].size):
                # all of it beside what it is owed would not fit the pool even alone: it would never be admitted
                # (a pool smaller than the context, a chat request's budget up to the context), so it is admitted
                # at its first chunk, as before ADMIT_WHOLE_PROMPT
                later = 0
            if not reqs and not n_running and (
                    kv_needs(self.runner, [req], [n], sparse=True)[0] + self.runner.allocators[0].page_size + mine
                    + later + req.kv_committed_len > self.runner.allocators[0].size):
                # Alone in the engine, it does not fit the pool beside the tokens it is owed: it would never be
                # admitted (nothing runs that could free rows or lower what it is owed) and the step would raise.
                # That is a budget larger than the pool, or a prompt whose own cached prefix is locked beside it (the
                # same prompt uncached is admitted at its first chunk, which counts no more of it). It is admitted
                # without its future tokens: the decode step ends it as "length" where the pool holds no more of it
                # (``_run_decode``). A request that fits beside them is admitted, or waits, as before.
                mine = 0
            needs[0] += reserved + mine + later
            if not self._ensure(needs):
                self._release_unscheduled(req)
                break
            admitted.add(i)
            reqs.append(req)
            chunks.append(n)
            budget -= n
            whole += n if n == remaining else 0
            together = together and req.returns_together
            reserved += self._reserved([req])
            if sharing is not None:
                sharing.add(req)
            if n < remaining:
                self.chunked_req = req
        if admitted:
            self.waiting = deque(r for i, r in enumerate(self.waiting) if i not in admitted)
        self._prefill_full = budget <= 0 or whole >= pack
        return (reqs, chunks) if reqs else None

    def _run_prefill(self, reqs: list[Req], chunks: list[int], launched: _InflightPrefill | None = None) -> list[Req]:
        """One prefill forward, read back in the same step (``launched``: by ``_launch_refill`` already)."""
        return self._finish_prefill(launched if launched is not None else self._launch_prefill(reqs, chunks))

    # ------------------------------------------------------ num_loops="auto"
    def _decision_key(self, req: Req, n: int) -> tuple:
        """The decision window's length and a 128-bit digest of its tokens (not Python's ``hash``, under which
        different windows can collide: an int hashes modulo 2**61 - 1)."""
        return n, hashlib.blake2b(array("q", req.origin_input_ids[:n]).tobytes(), digest_size=16).digest()

    def _set_depth(self, req: Req, scores: list[float]) -> None:
        head = self.runner.depth_head
        req.depth_scores = list(scores)
        req.num_loops = decide(scores, head.cfg, cap=self.runner.max_loops)

    def _admit_auto(self):
        """Admit requests of ``auto_waiting`` for an automatic-depth prefill forward: (requests, tokens of
        each, whether each is prefilled (else probed)), or None. A request decided before (the same prompt)
        takes its depth and joins ``waiting`` without a forward. The decision reads the prompt's first
        ``chunked_prefill_size`` tokens (its decision window), whole, and only its own rows. (Not bit for bit
        independent of what shares the forward: pass 1's GEMM and attention kernels may round differently with
        the batch's size, so a score within float noise of tau can choose another depth; a repeated prompt
        takes its first decision.) A request is probed when the prefix cache holds a large part of its window at some
        depth (``AUTO_PROBE_SHARE``): its depth is then decided first and it is admitted at that depth,
        where it may reuse the cached prefix; otherwise its window is prefilled in the same forward."""
        runner, head = self.runner, self.runner.depth_head
        window = self.args.chunked_prefill_size
        budget = window
        sharing = _PrefixBlocks() if self.tree_cache.shares_prefixes else None
        ahead = self._ahead()
        if sharing is not None:
            for r in [*ahead, *([self.chunked_req] if self.chunked_req is not None else [])]:
                sharing.add(r)
        n_running = len(self.running) + len(ahead)
        reserved = self._reserved([*self.running, *ahead])
        chunking = self.chunked_req is not None
        depths = range(head.cfg.k_min, min(head.cfg.max_loops, runner.max_loops) + 1)
        reqs, chunks, fill, taken, decided = [], [], [], set(), []
        for i, req in enumerate(self.auto_waiting):
            n = min(req.fill_len, window)
            scores = self._decisions.get(self._decision_key(req, n))
            if scores is not None:  # decided before: no forward
                self._decisions.move_to_end(self._decision_key(req, n))
                self._set_depth(req, scores)
                decided.append(req)
                taken.add(i)
                self.num_auto_reused += 1
                continue
            if budget < n or n_running + sum(fill) >= self.args.max_running_requests:
                break
            hit = 0
            if self.tree_cache.shares_prefixes:
                key = req.fill_ids[:-1]
                hit = max((self.tree_cache.peek_prefix_len((req.kv_policy, d), key) for d in depths), default=0)
            probe = hit >= max(AUTO_PROBE_MIN_TOKENS, AUTO_PROBE_SHARE * n)
            # A prompt that starts as one prefilled in this forward waits for the next round, where its prefix
            # is cached (it is probed then). A probe keeps no KV: prompts that share a prefix are probed together.
            if not probe and sharing is not None and self._reusable(req, sharing.shared_len(req)) >= IN_BATCH_PREFIX_MIN:
                continue
            if not probe and n < req.fill_len and (chunking or self.chunked_req is not None):
                break  # only one request is chunked at a time
            idx = runner.req_to_token_pool.alloc()
            if idx is None:
                break
            req.req_pool_idx = idx
            self.tree_cache.assign_prefix(req, [])  # (no prefix: the decision reads the window from its first token)
            req.kv_committed_len = 0
            needs = kv_needs(runner, [*reqs, req], [*chunks, n])
            needs = [x + a.page_size * (n_running + len(reqs) + 1) for x, a in zip(needs, runner.allocators)]
            if not probe:
                mine = self._reserved([req])
                if (not reqs and not n_running and self.chunked_req is None
                        and needs[0] + mine > runner.allocators[0].size):
                    mine = 0  # alone, it would never be admitted beside its future tokens (``_get_prefill_batch``)
                needs[0] += reserved + mine
            if not self._ensure(needs):
                self._release_unscheduled(req)
                break
            reqs.append(req)
            chunks.append(n)
            fill.append(not probe)
            taken.add(i)
            budget -= n
            if not probe:
                reserved += self._reserved([req])
                if n < req.fill_len:
                    chunking = True
                if sharing is not None:
                    sharing.add(req)
        if taken:
            self.auto_waiting = deque(r for i, r in enumerate(self.auto_waiting) if i not in taken)
            self.waiting.extend(decided)
        return (reqs, chunks, fill) if reqs else None

    def _release_probe(self, req: Req, fb, start: int, n: int) -> None:
        """Give back what a probed request held for its forward: its rows, its KV of the first pass."""
        runner = self.runner
        if fb.sparse_rows:  # a sparse family's per-token rows hold the dummy row 0 for most tokens
            raise NotImplementedError("a probe of a sparse forward (checkpointed state rows): the automatic-depth "
                                      "path builds dense forwards")
        for g, alloc in enumerate(runner.allocators):
            if alloc.page_size == 1:
                loc = fb.out_cache_loc if g == 0 else fb.out_cache_locs[g]
                alloc.free(loc[start : start + n])
            elif g == 0:
                alloc.free_pages(req.kv_pages)
            else:
                alloc.free_pages(req.win_pages[g])
        self._release_unscheduled(req)

    def _run_auto(self) -> list[Req] | None:
        """One automatic-depth prefill forward (``num_loops="auto"``), or None if no request could be admitted.

        The forward runs the embeddings, the prelude and the loop block's first pass over each admitted
        request's decision window, then the depth head on each one's rows (one read-back): k* = the first
        depth t >= k_min whose continue-score is below tau, else K. The requests that are prefilled go on
        from pass 2 to their own k* (sorted by depth, as every batch) and the coda, and sample their first
        token: their KV of deeper passes is never written, and they decode at k*. A long prompt goes on in
        chunks at k* (the request being chunked). A probed request's KV of the first pass is dropped; it
        joins ``waiting`` at its depth, where the prefix cache is looked up. Runs on the serial path: what is
        in flight is committed first."""
        batch = self._admit_auto()
        if batch is None:
            return None
        reqs, chunks, fill = batch
        finished = self.flush()
        decoding = bool(self.running)
        runner, head = self.runner, self.runner.depth_head
        tokens = [r.fill_ids[:n] for r, n in zip(reqs, chunks)]
        fb = build_forward_batch(runner, ForwardMode.EXTEND, reqs, tokens)
        assert fb is not None, "admission already reserved the tokens"
        state, scores = runner.forward_decide(fb)
        self.num_auto_forwards += 1
        # a prefill, as the regular path's: the requests decoding meanwhile are owed the next step (``step``)
        self._prefilled_last, self._last_interleaved, self._slot_left, self._prefill_full = True, decoding, 0, False
        for i, (req, n) in enumerate(zip(reqs, chunks)):
            self._set_depth(req, scores[i].tolist())
            key = self._decision_key(req, n)
            self._decisions[key] = req.depth_scores
            self._decisions.move_to_end(key)
        while len(self._decisions) > AUTO_DECISIONS:
            self._decisions.popitem(last=False)
        rows = sorted((i for i in range(len(reqs)) if fill[i]), key=lambda i: -reqs[i].num_loops)
        p = None
        if rows:
            for i in rows:
                if chunks[i] < reqs[i].fill_len:
                    self.chunked_req = reqs[i]
            sub = [reqs[i] for i in rows]
            logits = runner.forward_resume(fb, state, rows, [r.num_loops for r in sub])
            info = SamplingBatchInfo.from_params([r.sampling_params for r in sub], runner.vocab_size, runner.device)
            ids, lps = runner.sampler.sample(logits, info)
            p = _InflightPrefill(sub, [chunks[i] for i in rows], *self._to_host(ids, lps), ids=ids)
        starts = fb.extend_start_loc
        for i, req in enumerate(reqs):
            if not fill[i]:
                self._release_probe(req, fb, starts[i], chunks[i])
                self.waiting.append(req)
                self.num_auto_probes += 1
        if p is not None:
            finished += self._finish_prefill(p)
        return finished

    # ------------------------------------------------ backlog prefill, pipelined
    def _refill_behind_decode(self) -> bool:
        """Whether the prefill-first forward just admitted is launched before the decode step in flight is read back
        (``REFILL_BEHIND_DECODE``): only on the plain path, a decode step and nothing else in flight."""
        return (REFILL_BEHIND_DECODE and self.overlap and self._inflight is not None and self._early is None
                and self._inflight_prefill is None and self._inflight_backlog is None and not self._side_prefills
                and self.spec_worker is None and not self.args.enable_mixed_chunk)

    def _launch_refill(self, reqs: list[Req], chunks: list[int]) -> _InflightPrefill:
        """Launch a prefill-first forward behind the decode step in flight, before that step is read back: the host
        commits the step's tokens (and frees what its finished requests held) while the device runs the forward, instead
        of the device waiting for the commit, the forward's tensors and its launches (B200: 2.1-2.4 ms per refill). The
        admission ran before the read-back on the serial path too: the forward is the same."""
        self.num_refills_behind_decode += 1
        return self._launch_prefill(reqs, chunks)

    def _backlog_follows(self, reqs: list[Req], chunks: list[int]) -> bool:
        """Whether the step after a backlog prefill forward of ``reqs`` / ``chunks`` prefills
        again whatever that forward yields, so that the next forward can be launched before
        this one is read back (``_advance_backlog_prefill``). That is certain when
        * the forward used its whole token budget or leaves a prompt unfinished (the refill
          gate never defers the next prefill then),
        * requests of the backlog still wait (no interleaving while they do, with or without
          requests decoding), and
        * every KV family has room for a whole forward, a page per request and the
          reservations: the early admission then neither evicts nor fails where the
          admission after the read-back would not.
        Never with a speculative worker, ``enable_mixed_chunk`` or side-stream prefills in
        flight: those paths stay as they are."""
        if not (BACKLOG_PIPELINE and self.overlap) or self.args.enable_mixed_chunk or self._side_prefills:
            return False
        cont = self.chunked_req  # the request that has prompt tokens left after this forward
        if cont is not None:
            i = next((i for i, r in enumerate(reqs) if r is cont), None)
            if i is None:
                return False
            if cont.kv_committed_len + chunks[i] >= len(cont.origin_input_ids) + len(cont.output_ids):
                cont = None
        if cont is None and not (self.waiting and self._prefill_full):
            return False
        if self.args.prefill_interleave_waiting > 0 and not (
                any(r.backlog for r in self.waiting) or (cont is not None and cont.backlog)):
            return False  # requests that arrived while others decoded: the next step may interleave
        held = [*self.running, *reqs]
        m = max(0, min(self.args.max_running_requests - len(held), len(self.waiting)))
        if m == 0 and cont is None:
            return False
        reserved = self._reserved([*held, *itertools.islice(self.waiting, m)])
        budget = self.args.chunked_prefill_size
        rows = [self.runner.forward_rows(g, budget, m + 1) for g in range(len(self.runner.allocators))]
        return all(a.available_size() >= rows[g] + a.page_size * (len(held) + 2 * m + 2) + (reserved if g == 0 else 0)
                   for g, a in enumerate(self.runner.allocators))

    def _advance_backlog_prefill(self) -> list[Req]:
        """A backlog prefill forward is in flight: launched by the previous step, not read
        back. Launch the backlog's next forward behind it, then read it back. The host's
        part of a forward (admission, the batch's tensors, queueing its kernels) then runs
        while the device computes the previous one, instead of with the device empty: B200,
        Nanbeige, 64 prompts of 1024 tokens in 8 forwards: 1.2 ms of every 93 ms.

        The admission sees the state it would find after the read-back as far as it can be
        known: the requests in flight count as running (``_ahead``); a prompt that goes on
        in the next forward has this forward's chunk committed first, in the order of
        ``_finish_prefill`` (its length, then the prefix cache: the device runs the two
        forwards in launch order, so the next one reads KV that is written by then); a
        prompt that ends in this forward is no longer being chunked. What it cannot know:
        a request sharing a prompt prefix with one in flight is held back one more forward
        (it hits the prefix cache once that forward is read back), and a slot of the
        running bound that a request frees by ending at its first token is refilled one
        forward later. Each forward is still read back by a step of its own, so first
        tokens are handed back as their forward ends."""
        p = self._inflight_backlog
        nxt = keep = None
        if self._backlog_follows(p.reqs, p.chunks):
            req, full = self.chunked_req, self._prefill_full
            if req is not None:
                i = next(i for i, r in enumerate(p.reqs) if r is req)
                if req.kv_committed_len + p.chunks[i] >= len(req.origin_input_ids) + len(req.output_ids):
                    self.chunked_req = None  # its prompt ends in ``p``: committed with its first token
                else:
                    # its prompt goes on: commit this chunk now, and take it out of the forward in
                    # flight, so that the admission counts it once, as the request being chunked
                    req.kv_committed_len += p.chunks[i]
                    self.tree_cache.cache_unfinished_req(req)
                    keep = [j for j in range(len(p.reqs)) if j != i]
                    p = self._inflight_backlog = _InflightPrefill(
                        [p.reqs[j] for j in keep], [p.chunks[j] for j in keep], p.ids_host, p.lps_host, p.done)
            batch = self._get_prefill_batch()
            if batch:
                self._last_interleaved, self._slot_left, self._prefilled_last = False, 0, True
                nxt = self._launch_prefill(*batch)
                self.num_pipelined_prefills += 1
            else:  # nothing admitted early: the next step decides as it would have
                self._prefill_full = full
        self._inflight_backlog = nxt
        if keep is None:
            return self._finish_prefill(p)
        if p.done is not None:
            p.done.synchronize()
        return self._finish_prefill(_InflightPrefill(p.reqs, p.chunks, p.ids_host[keep], p.lps_host[keep], None))

    def _advance_prefill(self) -> list[Req]:
        """An interleaved prefill is in flight. Launch what follows it, then read it back
        (waiting for it, not for what was launched behind it): the slot's next request while
        the slot has tokens left and requests wait, else the decode step the running
        requests are owed. A slot takes more than one request only for a deeper queue
        (``prefill_drain_tokens``): its prompts then run back to back, one forward each, so
        each replays its prefill graph and gets its first token when its own forward ends.
        One eager forward for all of them would be no faster where prefill is bound by
        computation, would pay for every new batch shape once, and would hand out every first
        token at its end."""
        p = self._inflight_prefill
        if p.split is not None:
            return self._advance_split(p)
        if p.after:
            # a loop-split slot's second half: the decode step owed ran between the halves. Commit the prefill, then
            # launch the decode step after it, as the step after a slot of one graph launches it with nothing waiting
            # (``_advance_split``): what arrived during the second half comes after it, as it would have arrived later
            self._inflight_prefill, self._slot_left, self._prefilled_last = None, 0, False
            finished = self._finish_prefill(p)
            return finished + self._run_decode_overlap() if self.running else finished
        more = None
        if self._slot_left > 0 and not self.waiting:
            self._hold_slot(p)
        if self._slot_left > 0 and self.waiting and self._interleave_budget() is not None:
            more = self._get_prefill_batch(True, self._slot_left)
        self._prefilled_last = True
        if more:
            self._slot_left -= sum(more[1])
            self._inflight_prefill = self._launch_prefill(*more)
        else:
            self._inflight_prefill, self._slot_left = None, 0
            self._chain_decode()
        return self._finish_prefill(p)

    # ------------------------------------------------------------- loop-split slots
    def _splits(self, reqs: list[Req], chunks: list[int]) -> bool:
        """Whether a slot's prefill runs in two halves (``prefill_split_loops``): one fresh prompt that the split
        prefill graphs take, alone in its slot with nothing else waiting (a first token behind it would wait for the
        decode step between the halves too), while requests decode."""
        gr = self.runner.graph_runner
        if (gr is None or not gr.split_graphs or len(reqs) != 1 or self._slot_left > 0 or self.waiting
                or self.auto_waiting or not self.running):
            return False  # (automatic-depth requests waiting: the step after a slot of one graph may run them first)
        req = reqs[0]
        return (req.kv_committed_len == 0 and chunks[0] == req.fill_len and not req.mm_items
                and gr.split_ready(chunks[0], req.num_loops))

    def _launch_split(self, reqs: list[Req], chunks: list[int]) -> _InflightPrefill:
        """Launch the first half of a slot's prefill (``_splits``); ``_advance_split`` launches the second."""
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, ForwardMode.EXTEND, reqs, [reqs[0].fill_ids[: chunks[0]]], sparse=True)
        assert fb is not None, "admission already reserved the tokens"
        self.runner.graph_runner.replay_split(fb, 0)
        p = _InflightPrefill(reqs, chunks, None, None, None, split=fb)
        info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
        if not info.is_all_greedy:
            # a slot of one graph draws its prompt's sampling noise at its launch, before the decode step chained
            # behind it, from the sampler's one generator: keep the generator's state for the second half's sampling
            # and move the generator on as that draw does (what a draw takes depends on the logits' shape and the
            # sampling path, not on their values), so the decode step between the halves draws what that decode step
            # would (``_launch_second``)
            sampler = self.runner.sampler
            p.gen = sampler.generator.get_state()
            sampler.sample(torch.zeros(len(reqs), self.runner.vocab_size, device=self.runner.device), info)
        return p

    def _launch_second(self, p: _InflightPrefill) -> _InflightPrefill:
        """Launch the second half of loop-split prefill ``p`` and its sampling. (``p.split`` is cleared only once
        they are launched: an exception leaves ``p`` a pending first half, not a prefill without results.)"""
        logits = self.runner.graph_runner.replay_split(p.split, 1)
        info = SamplingBatchInfo.from_params([r.sampling_params for r in p.reqs], self.runner.vocab_size, self.runner.device)
        sampler = self.runner.sampler
        if p.gen is None:
            ids, lps = sampler.sample(logits, info)
        else:  # (a sampled prompt: it draws from the state kept for it, see ``_launch_split``)
            assert tuple(logits.shape) == (len(p.reqs), self.runner.vocab_size), "the draw kept for it had this shape"
            after = sampler.generator.get_state()
            sampler.generator.set_state(p.gen)
            try:
                ids, lps = sampler.sample(logits, info)
            finally:
                sampler.generator.set_state(after)
        q = _InflightPrefill(p.reqs, p.chunks, *self._to_host(ids, lps), ids=ids)
        p.split = None
        return q

    def _advance_split(self, p: _InflightPrefill) -> list[Req]:
        """The first half of a slot's prefill is in flight: launch the decode step the running requests are owed
        behind it, then the second half, and read that decode step back (not the prefill), so that its tokens go out
        while the second half runs. The next step commits the prefill and launches the decode step after it, as the
        step after a slot of one prefill graph launches it while that decode step is still in flight: the requests
        a stop ended in it ride in it, their tokens dropped (``_riding``), and the prompt's request decodes in it
        unless its first token ended it. The forwards hold the requests they hold without the split, in another
        order on the device. That costs the host's launch of that decode step after the second half on the device,
        which waits for it (the prompt's first token is read back first). With a request waiting by now, or no
        decode step to launch, the second half follows the first at once: the slot of one prefill graph."""
        if not self.waiting and not self.auto_waiting:
            self._chain_decode()
            if self._inflight is not None:
                self._inflight.key = ()  # (its time from launch to end holds the first half's: not filed for late commit)
        q = self._launch_second(p)
        self._inflight_prefill = q
        if self._inflight is None:
            return self._advance_prefill()
        q.after = True
        self.num_split_prefills += 1
        step, self._inflight = self._inflight, None
        return self._resolve(step, None, riding=True)

    def _end_riding(self, nxt: "_InflightDecode | None") -> None:
        """Settle the decode step that a loop-split slot read back early, as it is settled without the split: right
        after the launch of the decode step ``nxt`` behind it (None: nothing launched, a flush). The requests that
        finished in it leave the running list; those not in ``nxt`` give their memory back now, the others when
        ``nxt`` is resolved (their tokens there are dropped). (Never pending when a step decides what to launch:
        ``_advance_prefill`` launches ``nxt`` in the step that commits the second half.)"""
        riding, self._riding = self._riding, None
        in_next = {id(r) for r in nxt.reqs} if nxt is not None else set()
        for r in riding.values():
            if id(r) not in in_next:
                self._release(r)
        self.running = [r for r in self.running if not r.finished]

    def _hold_slot(self, p: _InflightPrefill) -> None:
        """Late commit for a slot that drains a queue (``prefill_drain_tokens``) and has tokens
        left, nothing waiting: the prefill ``p`` in flight started when the forward before it
        ended, which the previous step waited for. Do not launch the decode step the running
        requests are owed behind it yet: poll the arrival hook until ``p`` is about to end (its
        prefill graph's start-up timing), so that a prompt arriving meanwhile joins the slot
        instead of waiting for that decode step and a step of its own. H200, Nanbeige, prompts of
        256-1024 tokens at 16 requests/s: a prompt that arrived during a slot's last prefill got
        its first token 79 ms after it arrived, 17 of them for the owed decode step and its own
        mixed step's decode rows."""
        gr = self.runner.graph_runner
        if (not self._late or self.arrival_hook is None or p.done is None or gr is None or len(p.reqs) != 1
                or self._side is not None):
            return  # (with a side stream fresh prompts do not take slots)
        cost = gr.prefill_cost(p.chunks[0])
        if cost is None or self._interleave_budget() is None:
            return
        until = time.perf_counter() + cost - self._lead(cost)
        hook, done = self.arrival_hook, p.done
        while time.perf_counter() < until:
            if hook() or done.query():
                break
            time.sleep(HOLD_POLL)

    def _launch_prefill(self, reqs: list[Req], chunks: list[int]) -> _InflightPrefill:
        """Launch one prefill forward and its sampling; ``_finish_prefill`` commits them."""
        order = sort_by_depth(list(zip(reqs, chunks)), key=lambda rc: rc[0])
        reqs, chunks = [r for r, _ in order], [c for _, c in order]
        tokens = [r.fill_ids[r.kv_committed_len : r.kv_committed_len + n] for r, n in zip(reqs, chunks)]
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, ForwardMode.EXTEND, reqs, tokens, sparse=True)
        assert fb is not None, "admission already reserved the tokens"
        logits = self.runner.forward(fb)
        info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
        ids, lps = self.runner.sampler.sample(logits, info)
        return _InflightPrefill(reqs, chunks, *self._to_host(ids, lps), ids=ids)

    # ---------------------------------------------------- side-stream prefill
    def _feed_side(self):
        """Admit waiting requests one forward at a time and launch those the side stream
        takes. Returns the first admitted batch it does not take (a cache hit, a prompt
        without a captured prefill graph, a chunk of a long prompt), for a slot, or None. A long prompt being chunked
        goes on with nothing else waiting too (until round 8 its next chunk waited for an arrival or for every
        decoding request to end: B200, Nanbeige, 8k-32k prompts at 0.5 requests/s, first tokens p99 2.16 s, 0.74
        prefill first)."""
        launched = 0
        while ((self.waiting or self.chunked_req is not None) and len(self._side_prefills) < SIDE_PREFILLS_AHEAD
               and launched < SIDE_PREFILLS_PER_STEP):
            batch = self._get_prefill_batch(True)
            if not batch:
                break
            reqs, chunks = batch
            if not (len(reqs) == 1 and reqs[0].kv_committed_len == 0 and chunks[0] == reqs[0].fill_len
                    and not reqs[0].mm_items  # (not with images: their encoder would run on the side stream)
                    and self.runner.graph_runner.prefill_graph_ready(chunks[0], reqs[0].num_loops)):
                return batch
            rows = kv_needs(self.runner, reqs, chunks, sparse=True)
            self._settle(self._side)
            with torch.cuda.stream(self._side):
                self._side_prefills.append(self._launch_prefill(reqs, chunks))
            self._side_prefills[-1].left = self.runner.graph_runner.prefill_cost(chunks[0])
            self.num_side_prefills += 1
            launched += 1
            self._evict_ahead(rows)
        return None

    def _evict_ahead(self, rows: list[int]) -> None:
        """Behind a prompt launched on the side stream, which took ``rows`` of each KV family: evict as many windowed pages
        for the next one. Evicted when that one is admitted, they are ready for the side stream behind the running step
        only: once cached prefixes filled the pool, every prompt waited for the step (B200, Dory: first tokens 4-7% later).
        At most a thirty-second of the pool, which costs a small pool (4-16 running requests) up to 3% more prompt tokens
        computed. (Family 0 keeps the running requests' future tokens free: ``_reserved``.)"""
        allocs = self.runner.allocators
        if len(allocs) > 1 and allocs[1].page_size > 1:
            heads = len(self.running) + len(self._ahead()) + 1
            self._ensure([0, *(a.page_size * heads + min(n, a.size // 32) for a, n in zip(allocs[1:], rows[1:]))])

    def _settle(self, stream) -> None:
        """Before ``stream`` is given work on a request row or on token slots: let it wait
        for the device work of the last releases, queued on the main stream and possibly
        behind the decode step in flight (``memory_pool._mark_release``). Without it the
        row's old slots could be read, to free them, after the new request's were written
        there, and slots could be handed out before the free list holds them."""
        for pool in (self.runner.req_to_token_pool, *self.runner.allocators):
            event = getattr(pool, "released", None)
            if event is not None:
                if not event.query():
                    stream.wait_event(event)
                pool.released = None

    def _poll_side(self) -> tuple[list[Req], int]:
        """Commit the side-stream prefills that have ended, oldest first, without waiting:
        (requests that finished with their first token, prefills committed)."""
        finished, n = [], 0
        while self._side_prefills and self._side_prefills[0].done.query():
            finished += self._finish_prefill(self._side_prefills.popleft())
            n += 1
        return finished, n

    def _decode_first(self, step: _InflightDecode) -> bool:
        """Wait for ``step`` or for the side stream's oldest prefill, whichever ends first;
        True if it was ``step``."""
        side = self._side_prefills[0].done
        while True:
            if step.done.query():
                return True
            if side.query():
                return False
            time.sleep(2e-5)

    def _decode_gate(self, prev: _InflightDecode | None = None, rows: int = 0) -> list[_InflightPrefill]:
        """The side-stream prefills the decode step being launched (of ``rows`` requests, behind
        ``prev``) waits for on the device (for the end of the last of them), if any. Each
        prompt in flight holds back one decode step, the oldest first: the first one launched
        once the prompt has little work left (``_overlaps_more``; before that the decode steps
        run beside it). When more requests wait for their first token (queued, or in flight)
        than ``prefill_interleave_waiting``, the step waits for every prompt in flight, up to
        ``prefill_drain_tokens``: beside decode steps the queue would drain no faster than
        through slots, and a queue this deep keeps growing the time to first token.

        The current stream waits for them from here on, before anything else of the step is queued: what the step frees,
        reads and writes for a request that joins it (``_join_side``: the prefix cache takes the request's rows from its
        table row, which its prefill writes) must not run beside that request's prefill."""
        ahead = [p for p in self._side_prefills if not p.gated]
        if not ahead:
            return []
        n = 1
        if (self.args.prefill_drain_tokens > 0
                and len(self.waiting) + len(self._side_prefills) > self.args.prefill_interleave_waiting):
            tokens = sum(ahead[0].chunks)
            while n < len(ahead) and tokens + sum(ahead[n].chunks) <= self.args.prefill_drain_tokens:
                tokens += sum(ahead[n].chunks)
                n += 1
        elif self._overlaps_more(ahead[0], prev, rows):
            return []
        for p in ahead[:n]:
            p.gated = True
        torch.cuda.current_stream().wait_event(ahead[n - 1].done)
        return ahead[:n]

    def _step_time(self, rows: int) -> float | None:
        """A decode step of ``rows`` requests alone on the device: as measured while serving,
        else by the graphs' start-up timing (seconds; None: unknown)."""
        gr = self.runner.graph_runner
        if gr is None:
            return None
        key = ("d", gr.decode_bucket(rows))
        return self._dur.get(key, gr.cost.get(key))

    def _overlaps_more(self, p: _InflightPrefill, prev: _InflightDecode | None, rows: int) -> bool:
        """Whether the decode step being launched runs beside side-stream prefill ``p`` instead
        of waiting for it (``prefill_side_gate``). A step that waits makes the decoding
        requests' gap the prefill's remaining time plus the step: behind a long prompt that
        is their longest gap (B200, Dory, 1024 tokens: 13-14 ms against a 4 ms step). So the
        step waits only once the prompt has at most ``prefill_side_gate`` decode steps of work
        left, by the prefill graph's start-up timing and what ran beside it since; until
        then the decode steps go on beside it, each a shorter gap and a later first token
        (a prefill gets ``SIDE_PROGRESS`` of its own work done per unit of decode work beside
        it). Returns False where nothing is timed: every prompt holds back the first step."""
        limit = self.args.prefill_side_gate
        if limit is None or p.left is None or len(self._side_prefills) > 1:
            return False  # (several prompts in flight: each holds back one step, as they queue)
        step = self._step_time(rows)
        if step is None:
            return False
        x = 0.0
        if prev is not None and prev.done is not None and not prev.done.query():
            x = max(0.0, (prev.work or step) - (time.perf_counter() - prev.start))
        left = p.left - SIDE_PROGRESS * x  # when the step being launched starts
        if left <= limit * step:
            return False
        p.left = left
        self.num_side_overlaps += 1
        return True

    def _join_side(self, gated: list[_InflightPrefill]) -> list[_InflightPrefill]:
        """Of the side-stream prefills the decode step being launched waits for, those whose
        requests decode in that step (``prefill_side_join``): the step runs when their first
        tokens are on the device, so it takes them from there, as it takes the decoding
        requests' from the step in flight. Without it the request would join the step
        launched after its prefill is committed: one or two steps later, its longest gap.
        The request is committed here as far as the next steps are concerned (its KV length,
        the running list, the prefix cache); ``_finish_prefill`` adds the token."""
        if not self.args.prefill_side_join:
            return []
        join = [p for p in gated if len(p.reqs) == 1 and p.ids is not None and self._continues(p.reqs[0], 1)]
        for p in join:
            req = p.reqs[0]
            p.joined = True
            req.kv_committed_len += p.chunks[0]
            self._first_pending.add(id(req))
            # (shareable from now on: whoever reads its KV runs behind this prefill, or behind
            # the decode step that waits for it; and before that step trims its windowed rows)
            self.tree_cache.cache_unfinished_req(req)
            self.running.append(req)
        if join:
            self._order_running()
            self.num_side_joins += len(join)
        return join

    def _unjoin_side(self, join: list[_InflightPrefill]) -> None:
        """Take back ``_join_side`` (no room for the requests' next tokens): they join when
        their prefills are committed."""
        for p in join:
            req = p.reqs[0]
            p.joined = False
            req.kv_committed_len -= p.chunks[0]
            self._first_pending.discard(id(req))
            self.running.remove(req)
        self.num_side_joins -= len(join)

    def _chain_decode(self) -> None:
        """Launch the decode step the running requests are owed behind the prefill just
        launched (interleaved prefill); the prefilled requests join the step after it.
        Skipped when KV is short: the next decode step then retracts on the serial path."""
        assert self._inflight is None and self._riding is None
        dec = [r for r in sort_by_depth(self.running) if not r.finished and self._continues(r, False)]
        if dec and self._ensure(kv_needs(self.runner, dec, [1] * len(dec))):
            self._decay_new_token_ratio()
            self._inflight = self._launch_decode(dec, None, {})
            self._prefilled_last = False

    def _finish_prefill(self, p: _InflightPrefill) -> list[Req]:
        """Commit a launched prefill: wait for it (not for a decode step behind it)."""
        if p.done is not None:
            p.done.synchronize()
            if self._inflight is not None and p.left is None and not p.gated:
                # (a prefill on the main stream) the decode step behind it starts now
                self._inflight.start = max(self._inflight.start, time.perf_counter())
        reqs, chunks = p.reqs, p.chunks
        next_ids, logprobs = p.ids_host.tolist(), p.lps_host.tolist()
        if p.joined:
            # the request decodes already, in the step that waited for this prefill
            # (``_join_side``): its first token is all that is left to commit. If it ends the
            # request, the steps it is part of release it when they are resolved.
            req = reqs[0]
            self._first_pending.discard(id(req))
            self._commit_tokens(req, [next_ids[0]], [logprobs[0]], allocated=0)
            if req.finished:
                self.running = [r for r in self.running if r is not req]
                return [req]
            return []
        for req, n in zip(reqs, chunks):
            req.kv_committed_len += n
        trim = len(self.runner.allocators) > 1 and not self.tree_cache.shares_prefixes
        if trim and any(r.kv_committed_len < r.fill_len for r in reqs):
            # a prefill chunk's windowed rows past the window go back now, before other
            # requests' prefills (the prefix cache instead adopts them, evictably)
            trim_windows(self.runner, reqs, [r.kv_committed_len for r in reqs])
            trim = False
        finished, going_on = [], []
        for i, req in enumerate(reqs):
            if req.kv_committed_len < req.fill_len:  # more chunks to go
                self.tree_cache.cache_unfinished_req(req)
                continue
            if req is self.chunked_req:
                self.chunked_req = None
            self._commit_tokens(req, [next_ids[i]], [logprobs[i]], allocated=0)
            if req.finished:
                if self.tree_cache.shares_prefixes:  # (the tree adopts them in request order)
                    self._release(req)
                finished.append(req)
            else:
                # the prompt is shareable from now on, not only once this request finishes
                self.tree_cache.cache_unfinished_req(req)
                self.running.append(req)
                going_on.append(req)
        if trim and going_on:
            # (after the commits, for the requests that decode on: a request that ends with its prefill frees
            # every row in cache_finished_req, its windows' too; trimming them first was one more batched free
            # on the host while the GPU idled, 0.33 ms per prefill of one 1024-token prompt and 1.0 ms of
            # 16, B200)
            trim_windows(self.runner, going_on, [r.kv_committed_len for r in going_on])
        if finished and not self.tree_cache.shares_prefixes:
            self._release(*finished)  # one free per allocator for all of them
        self._order_running()
        return finished

    def _run_mixed(self, reqs: list[Req], chunks: list[int]) -> list[Req]:
        """One forward for the admitted prefill chunks plus one token of every decoding
        request (``enable_mixed_chunk``)."""
        dec = [r for r in self.running if not r.finished and self._continues(r, False)]
        if not dec or not self._ensure(kv_needs(self.runner, [*reqs, *dec], [*chunks, *[1] * len(dec)], sparse=True)):
            return self._run_prefill(reqs, chunks)
        self._decay_new_token_ratio()
        decoding = {id(r) for r in dec}
        order = sort_by_depth([*zip(reqs, chunks), *[(r, 1) for r in dec]], key=lambda rc: rc[0])
        batch = [r for r, _ in order]
        tokens = [r.fill_ids[r.kv_committed_len : r.kv_committed_len + n] for r, n in order]
        self._drop_stale_window_locks(batch)
        fb = build_forward_batch(self.runner, ForwardMode.EXTEND, batch, tokens, sparse=True)
        assert fb is not None, "_ensure reserved the slots"
        next_ids, logprobs = self._sample(batch, self.runner.forward(fb))
        for r, n in order:
            if id(r) not in decoding:
                r.kv_committed_len += n
        if len(self.runner.allocators) > 1 and not self.tree_cache.shares_prefixes:
            trim_windows(self.runner, reqs, [r.kv_committed_len for r in reqs])
        finished, new_running = [], []
        for i, (req, n) in enumerate(order):
            if id(req) in decoding:
                self._commit_tokens(req, [next_ids[i]], [logprobs[i]], allocated=1)
            else:
                if req.kv_committed_len < req.fill_len:  # more chunks to go
                    self.tree_cache.cache_unfinished_req(req)
                    continue
                if req is self.chunked_req:
                    self.chunked_req = None
                self._commit_tokens(req, [next_ids[i]], [logprobs[i]], allocated=0)
                if not req.finished:
                    self.tree_cache.cache_unfinished_req(req)
                    new_running.append(req)
            if req.finished:
                self._release(req)
                finished.append(req)
        self.running = [r for r in self.running if not r.finished] + new_running
        self._order_running()
        return finished

    # ----------------------------------------------------------------- decode
    def _decay_new_token_ratio(self) -> None:
        self.new_token_ratio = max(self.min_new_token_ratio, self.new_token_ratio - self.new_token_ratio_decay)

    def _run_decode(self, prefill=None) -> list[Req]:
        """One decode step or speculative round of the running requests. ``prefill``:
        (requests, tokens of each) admitted just now whose prompts the worker's round
        carries (``SpecWorker.folds_prefill``)."""
        self._decay_new_token_ratio()
        reqs = sort_by_depth(self.running)
        # a worker that verifies by itself (several target forwards per round) hands back the
        # drafts with their logits; otherwise: propose, then one TARGET_VERIFY forward
        own = None
        if self.spec_worker is not None:
            own = (self.spec_worker.draft_and_verify(self, reqs) if prefill is None
                   else self.spec_worker.draft_and_verify(self, reqs, prefill))
        if prefill is not None:
            if own is None:  # no round this step (nothing to draft, KV short): a prefill forward as usual
                self._prefilled_last = True
                return self._run_prefill(*prefill)
            finished = self._finish_decode(reqs, own[0], own[1], True)
            info = SamplingBatchInfo.from_params([r.sampling_params for r in prefill[0]], self.runner.vocab_size, self.runner.device)
            p = _InflightPrefill(*prefill, *self._to_host(*self.runner.sampler.sample(own[2], info)))
            return finished + self._finish_prefill(p)
        if own is not None:
            return self._finish_decode(reqs, own[0], own[1], True)
        drafts = self.spec_worker.propose(reqs) if self.spec_worker else [[] for _ in reqs]
        alloc = self.runner.token_allocator
        if not self._ensure(kv_needs(self.runner, reqs, [len(d) + 1 for d in drafts])):
            # Not enough KV: drop the drafts, then retract until one token each fits.
            while not self._ensure(kv_needs(self.runner, reqs, [1] * len(reqs))):
                if len(reqs) == 1:
                    # The one request left does not fit one more token: it ends here, with what it has
                    # produced, as at the context limit ("length"). Raising would end every request of the
                    # engine (over HTTP: the engine thread, so the server answers nothing from then on).
                    req = reqs[0]
                    logger.warning("request %s ends after %d tokens: the KV pool (%d tokens) holds no more of "
                                   "it; raise max_total_tokens", req.rid, len(req.output_ids),
                                   self.runner.max_total_tokens)
                    req.finished_reason = "length"
                    self._release(req)
                    self.num_kv_truncations += 1
                    self.running = []
                    return [req]
                # the request that would hold its KV longest (most tokens left), and among
                # those the cheapest to prefill again (shortest, then shallowest)
                victim = max(reqs, key=lambda r: (self._remaining(r), -r.fill_len * r.num_loops))
                reqs.remove(victim)
                self._retract(victim)
            self.running = list(reqs)
            drafts = [[] for _ in reqs]
            # admission was too optimistic: reserve more for the tokens still to come
            done = sum(len(r.output_ids) for r in reqs)
            budget = sum(len(r.output_ids) + self._remaining(r) for r in reqs) or 1
            self.new_token_ratio = min(1.0, max(self.new_token_ratio, (done + RETRACT_DECODE_STEPS * len(reqs)) / budget))

        speculative = any(drafts)
        tokens = [[r.output_ids[-1], *d] for r, d in zip(reqs, drafts)]
        mode = ForwardMode.TARGET_VERIFY if speculative else ForwardMode.DECODE
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, mode, reqs, tokens, logits_mode="all" if speculative else "last")
        assert fb is not None
        # (a plain decode step's logits as the LM head made them: ``Sampler.sample`` widens them where it needs to)
        return self._finish_decode(reqs, drafts, self.runner.forward(fb, raw_logits=not speculative), speculative)

    def _finish_decode(self, reqs: list[Req], drafts: list[list[int]], logits, speculative: bool) -> list[Req]:
        """Accept, commit and free: ``logits`` are the rows of ``[last_token, *draft]`` of
        every request (one row per request when nothing was drafted)."""
        if speculative:
            info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
            results = verify_chain(self.runner.sampler, logits, drafts, info)
            self.spec_worker.on_verified(reqs, [t for t, _ in results])
        else:
            ids, lps = self._sample(reqs, logits)
            results = [([t], [lp]) for t, lp in zip(ids, lps)]

        finished, still_running = [], []
        for req, draft, (toks, lps) in zip(reqs, drafts, results):
            n_out = len(req.output_ids)
            self._commit_tokens(req, toks, lps, allocated=len(draft) + 1)
            if speculative:
                # every request of the round counts the round (with no draft too); of its accepted draft tokens
                # (``toks`` but the last), those the output kept: a stop token or the budget ends the commit early
                req.spec_verify_steps += 1
                req.spec_accepted_tokens += min(len(req.output_ids) - n_out, len(toks) - 1)
            if req.finished:
                self._release(req)
                finished.append(req)
            else:
                still_running.append(req)
        self.running = still_running
        return finished

    # -------------------------------------------------------- overlap decode
    def _continues(self, req: Req, pending: int) -> bool:
        """Whether ``req`` needs another step after its ``pending`` in-flight tokens
        (finishing by length is decided by counts alone, see ``Req.check_finished``)."""
        n_out = len(req.output_ids) + pending
        if n_out >= req.sampling_params.max_new_tokens:
            return False
        return len(req.origin_input_ids) + n_out < self.runner.max_context_len

    def _run_decode_overlap(self, fresh=None) -> list[Req]:
        """Launch the next decode step, then commit the one in flight. ``fresh``: an admitted
        prefill batch of one fresh prompt, which rides in the step launched (a mixed step)."""
        if self._early is not None:
            # both steps were launched by an earlier call, which returned a side prefill's token
            assert fresh is None
            prev, nxt = self._early
            self._early = None
        else:
            self._decay_new_token_ratio()
            prev = self._inflight
            slot_in_prev = {id(r): i for i, r in enumerate(prev.reqs)} if prev is not None else {}
            first = self._first_pending
            riding = self._riding or {}  # (finished between a split slot's halves: they ride, see _end_riding)
            reqs = [r for r in sort_by_depth(self.running)
                    if (not r.finished or id(r) in riding) and self._continues(r, (id(r) in slot_in_prev) + (id(r) in first))]
            if fresh is not None:
                new, off = fresh[0][0], fresh[1][0]
                carried = self._mixed.can_carry(off, reqs, new)
                if not carried or not self._ensure(kv_needs(self.runner, [new, *reqs], [off] + [1] * len(reqs))):
                    finished = self.flush()
                    if carried and self.running:
                        # KV is short for the chunk and a step: the serial path retracts a
                        # request, and the prompt rides on with the next step
                        self._ride = new
                        return finished + self._run_decode()
                    # nothing can carry it (a request joined that the graphs do not cover;
                    # without CUDA graphs: the decoding requests ended with the step in
                    # flight): the rest of the prompt as a prefill forward, room made for it
                    # first (the decode rows may have used what an optimistic admission left;
                    # the rows of requests that ended went to the prefix cache); where even
                    # that is short, it goes on in chunks as a long prompt does
                    self._ride = None
                    rest = new.fill_len - new.kv_committed_len
                    if not self._ensure(kv_needs(self.runner, [new], [rest], sparse=True)):
                        self.chunked_req = new
                        return finished
                    self._prefilled_last = True
                    return finished + self._run_prefill([new], [rest])
            nxt = None
            if fresh is not None and not reqs:
                # the decoding requests ended with the step in flight: the chunk goes on in the
                # pipeline, from the mixed graph with no decode rows (a prefill behind a prefix)
                nxt = self._launch_decode(reqs, prev, slot_in_prev, fresh)
            elif reqs:
                gated = self._decode_gate(prev, len(reqs)) if self._side_prefills else []
                join = self._join_side(gated) if gated and fresh is None else []
                if join:
                    batch = sort_by_depth(reqs + [p.reqs[0] for p in join])
                    if self._ensure(kv_needs(self.runner, batch, [1] * len(batch))):
                        reqs = batch
                    else:
                        self._unjoin_side(join)
                        join = []
                if not self._ensure(kv_needs(self.runner, reqs, [1] * len(reqs))):
                    # KV is short: settle what is in flight, then let the serial path retract
                    finished = self.flush()
                    return finished + (self._run_decode() if self.running else [])
                nxt = self._launch_decode(reqs, prev, slot_in_prev, fresh, gated, join)
            if self._riding is not None:
                self._end_riding(nxt)
        if prev is not None and self._side_prefills and not self._decode_first(prev):
            # a side-stream prefill ended first: its token goes back now, the decode step's
            # with the next call
            self._early = (prev, nxt)
            return self._poll_side()[0]
        finished = self._resolve(prev, nxt) if prev is not None else []
        self._inflight = nxt
        return finished

    def _launch_decode(self, reqs: list[Req], prev: _InflightDecode | None, slot_in_prev: dict,
                       fresh=None, gated: list | None = None, join=()) -> _InflightDecode:
        """Launch a decode step of ``reqs`` and its sampling. ``fresh``: an admitted prefill
        batch of one fresh prompt (``_mixed_fits``); its tokens come first in the forward (a
        mixed step), its request is row 0 of the step and decodes from the next step on.
        ``gated``: the side-stream prefills the step waits for on the device (``_decode_gate``; None: decided
        here); ``join``: those of them whose requests are in ``reqs`` (``_join_side``)."""
        runner = self.runner
        t_launch = time.perf_counter()
        if gated is None:
            gated = self._decode_gate(prev, len(reqs)) if self._side_prefills else []
        self._drop_stale_window_locks(reqs)
        joining = {id(p.reqs[0]): p for p in join}
        last = [[0 if id(r) in slot_in_prev or id(r) in joining else r.output_ids[-1]] for r in reqs]
        if fresh is None:
            batch, off = reqs, 0
            fb = build_forward_batch(runner, ForwardMode.DECODE, reqs, last)
            key = ("d", runner.graph_runner.decode_bucket(len(reqs))) if runner.graph_runner is not None else ("d", len(reqs))
        else:
            new, off = fresh[0][0], fresh[1][0]
            batch, at = [new, *reqs], new.kv_committed_len
            fb = build_forward_batch(runner, ForwardMode.EXTEND, batch, [new.fill_ids[at : at + off], *last])
            if fb is not None:
                fb.mixed_split = (off, len(reqs))
            key = ("m", *(self._mixed.mixed_size(off, len(reqs), new.num_loops) or (off, len(reqs))))
        assert fb is not None, "_ensure_tokens reserved the slots"
        if slot_in_prev:  # inputs sampled by the in-flight step, still on the device
            rows = [i for i, r in enumerate(reqs) if id(r) in slot_in_prev]
            src = [slot_in_prev[id(reqs[i])] for i in rows]
            if not off and len(rows) == len(reqs) == len(prev.reqs) and src == rows:
                fb.input_ids.copy_(prev.ids)
            else:
                fb.input_ids[h2d([off + i for i in rows], torch.int64, runner.device)] = prev.ids[h2d(src, torch.int64, runner.device)]
        for i, r in enumerate(reqs):
            if id(r) in joining:  # its first token, sampled behind its prefill on the side stream
                fb.input_ids[off + i : off + i + 1].copy_(joining[id(r)].ids)
        for r in reqs:
            r.kv_committed_len += 1  # this step writes its input token's KV
        work = self._dur.get(key) or (self._step_time(len(reqs)) if fresh is None else None) or 0.0
        if self._side_prefills:
            key = ()  # beside a side-stream prefill: not a time of this step alone
        logits = runner.forward(fb, raw_logits=True)  # (the sampler widens them where it needs float32)
        same = prev is not None and len(prev.reqs) == len(batch) and all(a is b for a, b in zip(prev.reqs, batch))
        info = prev.info if same else SamplingBatchInfo.from_params(
            [r.sampling_params for r in batch], runner.vocab_size, runner.device
        )
        ids, lps = runner.sampler.sample(logits, info)
        # (no request returns log-probabilities: no copy of the sampler's zeros)
        step = _InflightDecode(batch, ids, *self._to_host(ids, lps if info.need_logprobs else None), info, key=key,
                               joined=tuple(join), work=work)
        if fresh is not None:
            new.kv_committed_len += off
            # The prompt (what is computed of it) is shareable from now on: whoever reads its KV
            # is launched behind this forward. Before the request's next step trims its
            # windowed rows.
            self.tree_cache.cache_unfinished_req(new)
            if new.kv_committed_len < new.fill_len:
                step.partial, self._ride = True, new  # more chunks ride in the next steps
            else:
                step.fresh, self._ride = new, None
                self.running.append(new)  # it decodes from the next step on, from its token on the device
            self.num_mixed_steps += 1
        return self._timed(step, t_launch)

    @staticmethod
    def _to_host(ids: torch.Tensor, lps: torch.Tensor | None):
        """Host copies of sampled ids and log-probabilities that do not wait for the device,
        and the event after which they are valid (None on CPU). ``lps`` None: zeros, not copied
        (a device-to-host copy is a few microseconds of the step on the stream, B200)."""
        cuda = ids.is_cuda
        ids_host = torch.empty(ids.shape, dtype=ids.dtype, pin_memory=cuda)
        ids_host.copy_(ids, non_blocking=cuda)
        if lps is None:
            lps_host = torch.zeros(ids.shape, dtype=torch.float32)
        else:
            lps_host = torch.empty(lps.shape, dtype=lps.dtype, pin_memory=cuda)
            lps_host.copy_(lps, non_blocking=cuda)
        done = None
        if cuda:
            done = torch.cuda.Event()
            done.record(torch.cuda.current_stream(ids.device))  # (where the copies were queued, whatever the thread's device)
        return ids_host, lps_host, done

    def _resolve(self, step: _InflightDecode, nxt: _InflightDecode | None, riding: bool = False) -> list[Req]:
        """Commit ``step``'s tokens. A request that finishes here while it is part of the
        already launched ``nxt`` keeps its memory until ``nxt`` is resolved. ``riding``: read
        back before the next decode step is launched (a loop-split slot): the requests that
        finish here stay running until then (``_riding``, ``_end_riding``)."""
        if step.done is not None:
            waited = not step.done.query()
            step.done.synchronize()
            self._observe(step, waited, nxt)
        ids, lps = step.ids_host.tolist(), step.lps_host.tolist()
        in_next = {id(r) for r in nxt.reqs} if nxt is not None else set()
        finished = []
        # the first tokens of the requests that joined this step come before its tokens (the
        # prefills ended before it ran; they are committed oldest first)
        while any(p in self._side_prefills for p in step.joined):
            finished += self._finish_prefill(self._side_prefills.popleft())
        rows = zip(step.reqs, ids, lps)
        if step.partial:
            next(rows)  # row 0: an earlier chunk of a prompt, no token yet
        for req, tok, lp in rows:
            if req.finished:  # stopped before this step ran; its token is discarded
                if id(req) not in in_next:  # (a request that joined may be in the next step as well)
                    self._release(req)
                continue
            req.output_ids.append(int(tok))
            if req.sampling_params.return_logprob:
                req.output_logprobs.append(float(lp))
            req.check_finished(self.eos_token_ids, self.runner.max_context_len)
            if req.finished:
                finished.append(req)
                if id(req) not in in_next and not riding:
                    self._release(req)
        if riding:
            assert self._riding is None
            self._riding = {id(r): r for r in finished} if finished else None
        elif finished:
            self.running = [r for r in self.running if not r.finished]
        if step.fresh is not None:
            self._order_running()
        return finished

    @whole
    def flush(self) -> list[Req]:
        """Commit what is in flight: the decode step, then an interleaved prefill launched
        behind it (before prefill, retraction, or when a caller needs every launched token
        on the host)."""
        finished = []
        p = self._inflight_prefill
        if p is not None and p.after:
            # (a loop-split slot's second half: committed before the decode step between the halves is settled, as
            # the prefill is before the decode step chained behind it without the split)
            self._inflight_prefill, self._slot_left, self._prefilled_last = None, 0, False
            finished = self._finish_prefill(p)
        finished += self._flush_decode()
        if self._inflight_backlog is not None:
            p, self._inflight_backlog = self._inflight_backlog, None
            finished += self._finish_prefill(p)
        if self._inflight_prefill is not None:
            p, self._inflight_prefill = self._inflight_prefill, None
            self._prefilled_last, self._slot_left = True, 0
            if p.split is not None:  # (a loop-split slot's second half: right behind the first)
                p = self._launch_second(p)
            finished += self._finish_prefill(p)
        while self._side_prefills:
            finished += self._finish_prefill(self._side_prefills.popleft())
        return finished

    def _flush_decode(self) -> list[Req]:
        finished = []
        if self._riding is not None:  # (nothing in flight behind the decode step a loop-split slot read back early)
            self._end_riding(None)
        if self._early is not None:  # two decode steps are launched: resolve the first
            prev, nxt = self._early
            self._early = None
            finished = self._resolve(prev, nxt)
            self._inflight = nxt
        step, self._inflight = self._inflight, None
        return finished + (self._resolve(step, None) if step is not None else [])

    def abort(self, reqs: list[Req]) -> None:
        """Stop requests wherever they are and release what they hold (a client that went
        away, a benchmark harness). What is in flight is committed first, so a request may
        still finish by itself here: it then keeps its own ``finished_reason``. A waiting
        request leaves the queue (it holds no memory), a prompt that is being prefilled in
        chunks and a running request give their KV back as a finished one does (to the
        prefix cache when caching). After a step that raised or was interrupted: ``recover``,
        which ends every request. Between steps only: an ``arrival_hook`` runs inside one."""
        if self._torn:
            self.recover(reqs)
        elif any(not r.finished for r in reqs):
            self._stop(reqs)

    @whole
    def _stop(self, reqs: list[Req]) -> None:
        stop = {id(r) for r in reqs if not r.finished}
        self.flush()
        if any(id(r) in stop for r in self.waiting):
            self.waiting = deque(r for r in self.waiting if id(r) not in stop)
        if any(id(r) in stop for r in self.auto_waiting):
            self.auto_waiting = deque(r for r in self.auto_waiting if id(r) not in stop)
        chunked, ride = self.chunked_req, self._ride
        if chunked is not None and id(chunked) in stop:
            self.chunked_req = None
            self._release(chunked)
        if ride is not None and id(ride) in stop:
            self._ride = None
            self._release(ride)
        for req in self.running:
            if id(req) in stop:
                self._release(req)
        self.running = [r for r in self.running if id(r) not in stop]
        for req in reqs:
            if id(req) in stop and not req.finished:
                req.finished_reason = "abort"

    def recover(self, reqs: list[Req] = ()) -> None:
        """After a step that raised or was interrupted (``whole``; nothing to do otherwise), start afresh, so that the
        engine serves on: once the devices are idle, every request ends (``reqs`` too; its reason is "abort" unless it had
        finished), every KV row and request row is free, the prefix cache is empty (it may hold rows no forward wrote),
        the kernels' scratch on these devices is zero, and the thread is back on the main streams (it may have been stopped
        at a switch to a side stream)."""
        if not self._torn:
            return
        several = self.runner.split or self.runner.tp
        devices = several.devices if several is not None else [self.runner.device]
        if self.runner.tp is not None:
            self.runner.tp.release()  # (no rank's thread or kernel waits for another's from here on)
        for i, device in enumerate(map(torch.device, devices)):
            if device.type != "cuda":
                continue
            torch.cuda.synchronize(device)
            if i and self.runner.split is not None:
                continue  # (a layer split's own stream is the main one there: ``LayerSplit``)
            with torch.cuda.device(device):  # (``set_stream`` changes the current device too)
                torch.cuda.set_stream(torch.cuda.default_stream(device))
        self.tree_cache.clear()
        for pool in (self.runner.req_to_token_pool, *self.runner.allocators):
            pool.clear()
        zero_scratch(devices)
        for req in [*self._requests.values(), *reqs]:
            req.reset_memory_state()
            if not req.finished:
                req.finished_reason = "abort"
        self._empty()

    def _free_window_rows_past(self, req: Req, keep: int, end: int) -> None:
        """Free windowed rows of positions [keep, end) (rejected drafts)."""
        for g in range(1, len(self.runner.allocators)):
            alloc = self.runner.allocators[g]
            if alloc.page_size == 1:
                if end > keep:
                    alloc.free(self.runner.req_to_token_pool.tables[g][req.req_pool_idx, keep:end].clone())
            else:
                first = req.win_start[g] // alloc.page_size
                n_pages = max(0, -(-keep // alloc.page_size) - first)
                alloc.free_pages(req.win_pages[g][n_pages:])
                del req.win_pages[g][n_pages:]

    # --------------------------------------------------------------- helpers
    def _sample(self, reqs: list[Req], logits):
        info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
        ids, lps = self.runner.sampler.sample(logits, info)
        return ids.tolist(), lps.tolist()

    def _commit_tokens(self, req: Req, toks: list[int], lps: list[float], allocated: int) -> None:
        """Append generated tokens until the request finishes, then trim KV.

        ``allocated`` KV entries were written this step after the committed prefix,
        for ``[input_token, *draft]``. Appending m tokens keeps the KV of the input
        token and the first m-1 drafts (the newest token's KV is computed next step).
        """
        appended = 0
        for tok, lp in zip(toks, lps):
            req.output_ids.append(int(tok))
            if req.sampling_params.return_logprob:
                req.output_logprobs.append(float(lp))
            appended += 1
            req.check_finished(self.eos_token_ids, self.runner.max_context_len)
            if req.finished:
                break
        if allocated:
            keep = appended
            start = req.kv_committed_len
            alloc = self.runner.token_allocator
            if alloc.page_size == 1:
                row = self.runner.req_to_token_pool.req_to_token[req.req_pool_idx]
                alloc.free(row[start + keep : start + allocated].clone())
            else:  # pages past the kept tokens are ours (prefix pages lie before them)
                n_pages = -(-(start + keep) // alloc.page_size)
                alloc.free_pages(req.kv_pages[n_pages:])
                del req.kv_pages[n_pages:]
            self._free_window_rows_past(req, start + keep, start + allocated)
            req.kv_committed_len = start + keep
