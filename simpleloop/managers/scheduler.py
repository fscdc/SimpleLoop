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
Beside stage steps (``depth_schedule="carry"``) each forward of a refill is a slot of its
own, the decoding requests owed a step behind it (``PrefillKind.REFILL_SLOT``), and a step that runs
the rest of the cycle (beside the side stream) ends at its next token boundary for a prompt that a
slot or the side-stream prefill takes (``_cut_stage``).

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
with state slots unless asked for (``prefill_side_stream=True``), serial decoding, and every prompt while more requests decode than
``prefill_side_max_running`` (two forwards that are both bound by computation only take
turns).

What the two streams share, and who waits; a launch added to either keeps to it:

* table rows, token slots and pages given back behind work still queued on a stream: the pools hand them to another
  stream only once that work has passed, or make it wait for it (``ReqToTokenPool``, ``TokenToKVPoolAllocator``,
  ``PagedTokenToKVPoolAllocator``; ``track_releases``), and hand out what that work has passed first;
* a prompt's table row, KV and first token, written on the side stream: the main stream waits (``_decode_gate``, or the host for
  ``_finish_prefill``) before it is given anything that reads, frees or caches them;
* the prefill graphs' inputs, memory pool and workspaces: a replay waits for the last one on the other stream
  (``CudaGraphRunner.replay_prefill``), a capture on first use for the device;
* a tensor made on one stream that a launch on the other reads, to copy it included: ``record_stream``, or the caching allocator
  hands its storage out again before that launch has run (``TokenToKVPoolAllocator.alloc``: the free list);
* a GPU's one workspace of the split-K and cuBLASLt GEMMs: no wait. Kernels that need it are refused where two streams run
  (``cublaslt.streams_overlap``);
* the kernels' scratch (``kernels.lane_scratch``: the MoE routing's counters): no wait either. The prefill graphs that replay
  on the side stream take a lane of their own (``cuda_graph_runner.PREFILL_LANE``), the decode graphs lane 0 (a prefill graph
  of TML in lane 0 beside decode graphs: 240 of 300 replays with other bits).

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

import enum
import functools
import hashlib
import heapq
import itertools
import logging
import math
import time
import types
import weakref
from array import array
from collections import OrderedDict, deque
from dataclasses import dataclass

import numpy as np
import torch

from simpleloop.config.server_args import ServerArgs
from simpleloop.config.settings import state_slots_keep_side_off
from simpleloop.kernels import zero_lane_scratch
from simpleloop.layers.sampler import SamplingBatchInfo
from simpleloop.loop.depth_head import decide
from simpleloop.loop.stage import CarryCycle, next_segments, plan_step, times_per_token
from simpleloop.managers.schedule_batch import (Req, alloc_stage_rows, build_forward_batch, free_rows_past,
                                                free_unstarted_rows, kv_needs, sort_by_depth, stage_rows_end, trim_windows)
from simpleloop.mem_cache import state_rows
from simpleloop.mem_cache.radix_cache import NoPrefixCache, RadixCache
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.model_executor.model_runner import ModelRunner
from simpleloop.speculative.base import create_spec_worker
from simpleloop.speculative.verify import verify_chain
from simpleloop.utils.device import h2d

logger = logging.getLogger(__name__)

# A waiting request is held back one round when it shares at least this many uncached
# leading tokens with a request of its depth admitted in the same round (SGLang uses 32 as well).
IN_BATCH_PREFIX_MIN = 32
_PREFIX_BLOCK = 32
# Interleaved prefill (prefill_interleave_waiting): a prefill step takes one request, plus
# further cache hits while the step stays this small (the reuses of a cached prompt: a few
# tokens each, one eager forward for all of them costs less than a step per request).
PREFILL_INTERLEAVE_SMALL = 512
# What a prefill forward costs the decoding requests that wait for it, counted in prompt tokens: at least this many, whatever its own (its
# fixed cost: B200, prefill graphs of 64 and 4096 tokens 5.9 and 50.9 ms, about 470 tokens' worth). A drain slot (``prefill_drain_tokens``)
# and the prefills of requests that end with their first token (``Scheduler._decode_due``) are bounded by tokens counted so: a slot of
# 4096 tokens took tiny prompts one forward each, about 590 forwards between two decode steps (TML, B200: 3.7-4.8 s between two tokens of a
# chat beside 40 clients of one token with prompts of 4-10 tokens).
PREFILL_FORWARD_TOKENS = 512
# Refills (prefill_refill_min): the smallest bound whose freed slots are refilled in batches.
REFILL_GATE_MIN_BOUND = 128
# Slots held back for a larger refill are filled once they have stood empty for this many decode steps of the whole batch
# (free slots, summed over the steps, over the running bound): about what the refill's stall costs. B200, bound 256, never / 4 / 2 /
# 1: Nanbeige near its capacity (answers of 2,000 tokens, 6.8 requests/s), first tokens p90 4.7 / 3.0 / 2.3 / 2.1 s, tokens/s within
# 0.3%; offline batches of variable lengths (Dory) within 0.5% of each other.
REFILL_IDLE_STEPS = 1
# ... and once the decoding requests have run for about as long as the last refill stalled them: a decode step of the whole batch
# takes the time of this many prompt tokens per slot (B200, Nanbeige, bound 256: 10 ms, 51k prompt tokens/s). Beside refills of
# 8 prompts of 6,000 tokens, 32 steps between refills left the decoding requests a third of the time.
REFILL_STEP_TOKENS = 2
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
# samples of one, is not decided again). A request that shares as much with one of the same forward waits for it.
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
# Admission follows the KV rows held step by step over this many steps ahead (``_FutureRows``): decode steps in sync
# steps; under ``depth_schedule="carry"`` loop passes, a token boundary's cost included (``_stage_rates``), so about
# FUTURE_STEPS / (D + 1) stage cycles of the deepest depth D. Past them a request keeps all it grows by.
FUTURE_STEPS = 4096


def _prompt_window(window: int, page_size: int, fill: int) -> int:
    """The rows of a windowed family that a prompt of ``fill`` tokens not computed yet holds once it is, where the prefix
    cache does not take it (``_FutureRows``): the window less one, the rows before its first token to come that this
    token's query reads beside its own row, which it takes (the forward's ``trim_windows`` gives back the rest). Paged
    families keep whole pages: a window there."""
    return min(window - 1 if page_size == 1 else window, fill)


@functools.lru_cache(maxsize=1024)
def _stage_rates(depths: tuple[int, ...], cycle: tuple[int, ...], lag: bool) -> types.MappingProxyType:
    """Requests of each of ``depths`` (ascending, the cycle's deepest among them) in a batch of them under stage steps of
    ``cycle``: their tokens per unit of time (a loop pass, ``times_per_token``: the token boundaries of every depth cost
    each request time) and the most tokens a step starts beyond one, whose rows it takes at the step's launch: those of
    the step ``CarryCycle.step`` runs (one segment; beside the side stream the rest of the cycle, from its start) from
    token boundaries. No step starts more: a row starts a token only at a segment's start, so one segment starts at most
    one; in the whole cycle a row in the middle of a token ends it no later than one at a boundary ends its first, and
    the token it starts then ends no earlier than that one (it takes the depth's passes from there), so it starts at most
    as many. (One at least: a cycle shorter than the batch's depths leaves it one depth, ``_rate_of_depth``, whose steps
    start only the tokens that end in them, none in a step shorter than the depth; they all end at token boundaries, so
    every step is the first.) Each depth alone gave deep requests 8-17% too few passes per token beside shallow ones (depths 3-5 at TML's
    default cycle [2, 3]: 6.0 against 6.5 and 7.0), and shallow ones a token too few started per step in 28 mixes of
    depths and cycles. (A mapping that cannot be changed: every caller shares the cached one.)"""
    per = times_per_token(depths, cycle, lag)
    segments = next_segments(list(cycle), 0, sum(cycle) if lag else 1)
    plan = plan_step(list(depths), [0] * len(depths), [sum(cycle) + 1] * len(depths), segments, lag)
    return types.MappingProxyType({d: (1.0 / float(p), max(m, 1) - 1) for d, p, m in zip(depths, per, plan.started)})


class _Read:
    """What ``Scheduler._read`` reads of a set of requests, a list per field (and per windowed family), in their order."""

    __slots__ = ("left", "certain", "own0", "depth", "rise_own", "fix_own", "fix_locked")


class _Columns:
    """What ``_FutureRows`` reads of a set of requests (``Scheduler._columns``: ``Scheduler._read`` as arrays), an array
    per field and windowed family, from one pass: the values ``Scheduler._expected``, ``_rises`` and ``_growth`` give
    request by request. A round at a running bound of 512 counts and lays out up to 512 requests: request by request,
    those three took TML on B200 (sync, long outputs) about 1.8 of the 3.14 s its admission took per load; a round that
    counts the bound afresh lays the steps out after it in most rounds there (``_FutureRows.exact``), from the same pass."""

    __slots__ = ("n", "take", "left", "certain", "depth", "own0", "rise_own", "own", "locked")


class _Growths:
    """``Scheduler._growth`` of a set of requests, an array per field (and per windowed family: window, own rows, rows
    of its prompt's window the cache holds for it alone), in the requests' order (``_FutureRows._lay``)."""

    __slots__ = ("n", "rate", "grow", "end", "own0", "ahead", "w", "own", "locked")

    def __len__(self) -> int:
        return self.n

    @classmethod
    def of(cls, xs) -> "_Growths":
        """From ``_growth``'s tuples."""
        out = cls()
        out.n = len(xs)
        out.rate, out.grow, out.end, out.own0 = (np.array(c, dtype=np.float64) for c in zip(*(x[:4] for x in xs)))
        out.ahead = np.array([x[5] for x in xs], dtype=np.float64)
        wins = [[np.array(c, dtype=np.float64) for c in zip(*(x[4][g] for x in xs))] for g in range(len(xs[0][4]))]
        out.w, out.own, out.locked = ([f[i] for f in wins] for i in range(3))
        return out


class _FutureRows:
    """How the KV rows held by a set of requests will change over the decode steps ahead, per family and step by step
    (``Scheduler._future``). Admission keeps free the most the change reaches at any step ahead (``exact``): a request's
    rows grow by a row per token (a windowed family's up to its window) and go back where it ends (to the prefix cache,
    where nothing else holds them) and, in a windowed family, where its window has left its prompt's window, which the
    cache keeps locked for it until then. The sum of what each request grows by at most (each holding the most it ever
    would, all at once) kept TML's windowed pool a fifth emptier than it could be: 8-11% fewer tokens per second at a
    running bound of 256 than admitting without it.

    The steps ahead are laid out (``Scheduler._growths`` of a set's ``_columns``, ``_growth`` of the one request weighed)
    only once an admission needs the exact peak: until then ``upper`` bounds it by the sum of what each request's rows
    grow by at most (``Scheduler._rises_of``; ``_rises`` of one request). With ``track``
    (admission) that sum comes from the scheduler (``Scheduler._bound``): what the requests admitted since it was last
    counted grow by at most, which only shrinks as they run and end, so a round that admits within it costs nothing
    per running request; it is counted afresh (``refresh``) where it does not hold the admission.

    The steps of a round's requests are laid out once, at its first ``exact``, and kept for the requests it weighs after:
    a prefix that one of those locks in the cache (``_init_req_memory``) beside a running request still goes back in the
    layout where that request ends, or where its window has left its prompt's (``own0``, ``locked``: ``Scheduler._read``).
    That is up to one shared prefix (or prompt window) per request and round too few; laid out afresh at every weighing,
    320 CPU loads of requests that cannot stop early had no fewer retractions."""

    _UNSET = object()

    def __init__(self, sch: "Scheduler", reqs, track: bool = False):
        self.sch, self.track = sch, track
        n = len(sch.runner.families)
        self.ahead = 0 if sch.stage is None else sch.runner.max_loops - 1  # (a stage step's tokens ahead: one per pass)
        self.timing = self._UNSET  # (the steps' cycle: ``Scheduler._timing``, once laid out)
        self.v = self.tail = None  # change at steps 0 .. FUTURE_STEPS, and past them (laid out by ``exact``)
        self.top = [0] * n  # the peak of ``v``
        # requests not laid out yet: those that hold rows and the rows each takes (None: not counted, ``stale``), and
        # those only weighed beside them (``add``); two lists each, not a pair per request (a round makes no object per
        # running request: their garbage collections had cost a TML load 1%)
        self.held, self.guests, self.guest_takes = list(reqs), [], []
        self._weighed = None  # (the request ``exact`` weighed last, its curve and the peak with it: ``add``)
        self._cols = None  # (``Scheduler._columns`` of held + guests, read for the bound: ``exact`` lays them out)
        kept = track and sch._bound is not None
        # (counted afresh in this step already, by an admission before the read-back of a backlog's forward for one: what
        # the requests took since is in it, and counting it again would find the same)
        self.stale = kept and not sch._bound_fresh
        if kept:
            self.takes = None
            self.bound = list(sch._bound)  # the sum of their largest rises (at least)
        else:
            self._cols = cols = sch._columns(self.held)
            self.takes = cols.take.tolist()
            self.bound = sch._rises_of(cols, self.ahead)
            if track:
                sch._bound, sch._bound_fresh = list(self.bound), True

    def add(self, req: Req, admitted: bool = True) -> None:
        """``req`` joins (``admitted``: it holds rows from now on; else it is only weighed beside them). Admitted right after
        ``exact`` weighed it beside the steps laid out, it joins them with the curve weighed (``_weighed``), not laid out
        again at the next ``exact``: a layout of one request cost more than weighing it (numpy's calls: 0.1 ms each), and
        most requests of a round where the pool binds were weighed and laid out so, one by one."""
        take = self.sch._expected(req)
        more = self.sch._rises([req], [take], self.ahead)
        weighed, self._weighed, self._cols = self._weighed, None, None
        if admitted and weighed is not None and weighed[0] is req:
            self.v += weighed[1]
            self.top = weighed[2]
        elif admitted:
            self.held.append(req)
            if self.takes is not None:
                self.takes.append(take)
            self.bound = [b + x for b, x in zip(self.bound, more)]
        else:
            self.guests.append(req)
            self.guest_takes.append(take)
            self.bound = [b + x for b, x in zip(self.bound, more)]
        if admitted and self.track and self.sch._bound is not None:
            self.sch._bound = [b + x for b, x in zip(self.sch._bound, more)]

    def upper(self, req: Req | None = None) -> list[int]:
        """A bound of ``exact`` (with ``req`` joining)."""
        more = self.sch._rises([req], [self.sch._expected(req)], self.ahead) if req is not None else [0.0] * len(self.bound)
        return [math.ceil(t + b + x) for t, b, x in zip(self.top, self.bound, more)]

    def refresh(self) -> bool:
        """Count the bound of a ``track`` set afresh from the requests' rows now (whether it was the scheduler's)."""
        if not self.stale:
            return False
        sch, held = self.sch, len(self.held)
        self._cols = cols = sch._columns([*self.held, *self.guests], self.guest_takes)
        self.takes = cols.take[:held].tolist()
        sch._bound = sch._rises_of(cols, self.ahead, 0, held)  # (they are every request that holds rows)
        sch._bound_fresh = True
        more = sch._rises_of(cols, self.ahead, held, cols.n)
        self.bound = [b + x for b, x in zip(sch._bound, more)]
        self.stale = False
        return True

    def exact(self, req: Req | None = None) -> list[int]:
        """The most the rows held grow by at any step ahead, per family (with ``req`` joining)."""
        sch = self.sch
        if self.timing is self._UNSET:
            self.timing = sch._timing([*self.held, *self.guests, *([req] if req is not None else [])])
            self.v, self.tail = np.zeros((len(self.top), 1)), np.zeros(len(self.top))
        if self.held or self.guests:
            self._weighed = None
            cols = self._cols
            if cols is None:  # (the rows each takes as counted where it joined, or now: ``_expected``)
                takes = self.guest_takes if self.takes is None else [*self.takes, *self.guest_takes]
                cols = sch._columns([*self.held, *self.guests], takes)
            xs = sch._growths(cols, self.timing)
            self._reach(xs)
            v, tail = self._lay(xs)
            self.v += v
            self.tail += tail
            self.held, self.takes, self.guests, self.guest_takes, self._cols = [], [], [], [], None
            self.bound, self.stale = [0.0] * len(self.bound), False
            self.top = self._peak(self.v, self.tail)
        if req is None:
            return list(self.top)
        x = sch._growth(req, sch._expected(req), self.timing)
        self._reach([x])
        curve = self._curve(x)
        peak = self._peak(self.v + curve, self.tail)
        self._weighed = (req, curve, peak) if self._within(x) else None
        return peak

    def _within(self, x) -> bool:
        """Whether every event of the growth ``x`` lies within the steps laid out (``_curve`` then lays it out alone)."""
        rate, grow, end = x[:3]
        return max(grow / rate, end if math.isfinite(end) else 0.0) <= self.v.shape[1] - 2

    def _curve(self, x) -> np.ndarray:
        """``_lay`` of the one growth ``x`` whose events all lie within the steps laid out (``_reach``), at once: a rise
        clipped at its top, then what goes back (a TML round weighed a request in a fifth of the time)."""
        rate, grow, end, own0, wins, ahead = x
        n, h = self.v.shape
        if not self._within(x):  # (past the last step: ``_lay`` keeps the rest)
            v, tail = self._lay([x])
            return v + tail[:, None] * (np.arange(h) == h - 1)
        u = np.arange(h) * rate
        out = np.empty((n, h))
        out[0] = np.minimum(u, grow) + ahead
        fin = math.ceil(end - 1e-9) if math.isfinite(end) else h
        out[0, fin:] = -own0
        for g, (w, own, locked) in enumerate(wins, 1):
            rows = max(0.0, min(w - own, grow))
            out[g] = np.minimum(u, rows) + ahead
            if locked and rows > 0 and grow >= w - own:
                out[g, math.ceil(rows / rate + 1 - 1e-9):] -= locked
            out[g, fin:] = -(own + locked)
        return out

    def _reach(self, xs) -> None:
        """Lay out the steps ahead as far as the last event of growths ``xs`` (at most ``FUTURE_STEPS``): ``v`` past its
        events stays as it ends (a TML load's outputs of 32-512 tokens: 9 times fewer steps than the limit's to add up)."""
        if isinstance(xs, _Growths):
            ends = np.where(np.isfinite(xs.end), xs.end, 0.0)
            last = float(np.maximum(xs.grow / xs.rate, ends).max()) if xs.n else 0.0
        else:
            last = max((max(x[1] / x[0], x[2] if math.isfinite(x[2]) else 0.0) for x in xs), default=0.0)
        h = min(FUTURE_STEPS, math.ceil(last) + 2) + 1
        if h > self.v.shape[1]:
            self.v = np.concatenate([self.v, np.repeat(self.v[:, -1:], h - self.v.shape[1], 1)], 1)

    @staticmethod
    def _peak(v: np.ndarray, tail: np.ndarray) -> list[int]:
        top = np.maximum(v.max(1), v[:, -1] + tail)
        return [max(0, math.ceil(t - 1e-6)) for t in top.tolist()]

    def _lay(self, xs) -> tuple[np.ndarray, np.ndarray]:
        """The change of the rows of growths ``xs`` (``_Growths``, or ``_growth``'s tuples) at every step ahead
        (``FUTURE_STEPS``). Each rises from now at its rate (tokens per step) to its largest rise; a windowed family's
        prompt window goes back the step after its own rows hold a window (where it grows that far); everything goes
        back the step after the last token a request may make (``end``; inf for one that may stop early in carry's stage
        steps: ``Scheduler._growth``). Events past the last step drop out (nothing goes back after it); a rise still
        running there adds the rest of it to ``tail``."""
        if not isinstance(xs, _Growths):
            xs = _Growths.of(xs)
        n, h = self.v.shape
        rate, grow, end, own0, ahead = xs.rate, xs.grow, xs.end, xs.own0, xs.ahead
        step, slope, base = np.zeros((n, h)), np.zeros((n, h)), np.zeros((n, h))
        tail = np.zeros(n)
        fin = np.isfinite(end)
        step[:, 0] += ahead.sum()  # (the rows of tokens a stage step started, held until they end)

        def at(g, u, dh=None, dm=None):
            i = np.ceil(u - 1e-9).astype(np.int64)  # (an event between two steps counts from the later one)
            k = i < h
            if dh is not None:
                np.add.at(step[g], i[k], dh[k])
            if dm is not None:
                np.add.at(slope[g], i[k], dm[k])
                np.add.at(base[g], i[k], (dm * u)[k])

        def rise(g, rows):
            stop = rows / rate
            up = rows > 0
            slope[g, 0] += rate[up].sum()
            at(g, stop[up], dm=-rate[up])
            far = up & (stop > h - 1)
            tail[g] += (rows[far] - rate[far] * (h - 1)).sum()
            return stop

        rise(0, grow)
        at(0, end[fin], dh=-(grow + own0 + ahead)[fin])
        for g in range(1, n):
            w, own, locked = xs.w[g - 1], xs.own[g - 1], xs.locked[g - 1]
            rows = np.clip(np.minimum(w - own, grow), 0, None)
            stop = rise(g, rows)
            freed = (locked > 0) & (rows > 0) & (grow >= w - own)
            at(g, stop[freed] + 1, dh=-locked[freed])
            at(g, end[fin], dh=-(own + rows + ahead + np.where(freed, 0, locked))[fin])
        u = np.arange(h)
        return step.cumsum(1) + u * slope.cumsum(1) - base.cumsum(1), tail


class _PrefixBlocks:
    """Chained hashes of the leading ``_PREFIX_BLOCK``-token blocks of the prompts admitted
    in one scheduling round: ``shared_len`` is the longest block-aligned prefix a new
    prompt has in common with one of them that it could take from the prefix cache afterwards: one of its own
    depth (``Req.cache_namespace``), or of any depth (``any_depth``: for a request whose depth is not chosen yet)."""

    def __init__(self, any_depth: bool = False) -> None:
        self.any_depth = any_depth
        self.seen: set[tuple] = set()

    def _space(self, req: Req) -> tuple:
        return () if self.any_depth else req.cache_namespace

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
        self.seen.update((self._space(req), h) for _, h in self._chain(req))

    def shared_len(self, req: Req) -> int:
        n, space = 0, self._space(req)
        for end, h in self._chain(req):
            if (space, h) not in self.seen:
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


class _RefillGate:
    """When the slots that decode steps free are refilled, with prefill first while requests decode. A prefill step stalls every
    decoding request, so requests that end one by one are replaced several at a time, not by one small prefill step each
    (B200, Dory, 1024 requests of variable lengths: 409 prefill steps of 1.6k tokens took half the run). Free slots are held back
    until as many are free as the gate (``Scheduler.refill_min``), or as wait, or until they have stood empty for
    ``REFILL_IDLE_STEPS`` decode steps of the whole batch since the last admission (or the last one that found no room in the KV pool)
    and the decoding requests have had about the time that the last refill's prompts took (``REFILL_STEP_TOKENS``).

    The gate then opens for as many requests as slots are free, over as many forwards as they take, and holds again after them:
    requests of one token leave their slots free, and a gate that stayed open as long as slots were free admitted them without end
    (B200, Nanbeige, 248 long answers beside 100 clients of one token: 1 token/s per answer instead of 80). Slots that are free when
    a request comes to empty queues are not held back either: a burst of 32 prompts beside 225 long answers and 31 free slots waited
    21 s for those answers to end, a burst of 31 did not."""

    def __init__(self) -> None:
        self.left = 0  # requests that may still be admitted before the gate holds again
        self.idle = 0  # for how many steps slots have been held back since the last admission, summed over the slots
        self.steps = 0  # those steps
        self.tokens = 0  # prompt tokens of the last refill (the admissions since the gate opened), or of an admission after it

    def open(self, free: int) -> None:
        self.left, self.idle, self.steps, self.tokens = max(0, free), 0, 0, 0

    def admitted(self, n: int, tokens: int) -> None:
        """``n`` requests with ``tokens`` prompt tokens (``Scheduler._refill_tokens``) were admitted: as part of a refill, or each
        admission by itself (summed up beside a queue that is never empty, they held a burst for ever)."""
        self.tokens = tokens + (self.tokens if self.left else 0)
        self.left, self.idle, self.steps = max(0, self.left - n), 0, 0

    def close(self) -> None:
        """An admission found nobody, or no room in the KV pool: the next one after the time that slots may stand empty."""
        self.left = self.idle = self.steps = 0

    def goes_on(self, free: int, waiting: int, least: int) -> bool:
        """Whether an admission is allowed now whatever the time the slots have stood empty."""
        return free > 0 and (self.left > 0 or free >= min(waiting, least))

    def holds(self, free: int, waiting: int, least: int, bound: int) -> bool:
        """Whether ``free`` slots of ``bound`` are held back from ``waiting`` requests in this step (which counts)."""
        if free <= 0:
            self.left = self.idle = 0
            self.steps += 1
            return True
        if not self.goes_on(free, waiting, least):
            self.idle += free
            self.steps += 1
            if self.idle < REFILL_IDLE_STEPS * bound or self.steps * REFILL_STEP_TOKENS * bound < self.tokens:
                return True
        if not self.left:
            self.open(free)
        return False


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
    # a stage step (``depth_schedule``): the tokens each row ends in it (``ids_host`` / ``lps_host`` are [B, n_passes],
    # ``ids`` each row's last token); None: one token per row
    emitted: list | None = None

    def pending(self, slot: int) -> int:
        """Tokens of row ``slot`` that the step samples."""
        return 1 if self.emitted is None else self.emitted[slot]


class PrefillKind(enum.Enum):
    """How a prefill forward stands to the decoding requests (``Scheduler._prefill_kind``)."""

    FILL = "fill"  # prefill first, nothing decoded yet (a batch's first fill): forwards back to back
    REFILL = "refill"  # prefill first while requests decode, beside sync steps: forwards back to back (refills)
    # a refill beside stage steps (``depth_schedule="carry"``): a slot of its own; with overlap scheduling one that runs
    # eagerly runs a loop at a time, the decoding requests' step between its pieces (``Scheduler._launch_pieces``)
    REFILL_SLOT = "refill slot"
    INTERLEAVED = "interleaved"  # an interleaved slot (``prefill_interleave_waiting``), or a prompt riding a mixed step

    @property
    def slot(self) -> bool:
        """A slot between two decode steps: the decoding requests get a step behind it before the next prefill."""
        return self is PrefillKind.REFILL_SLOT or self is PrefillKind.INTERLEAVED


class Launch(enum.Enum):
    """What of a prefill in flight (``_InflightPrefill``) is launched."""

    WHOLE = "whole"  # its forward and its sampling, on the main stream
    SIDE = "side"  # its forward and its sampling, on the side stream (``gated``, ``joined``, ``left``)
    # parts of its forward, the others left (``parts``): a loop-split slot's first half (``Scheduler._advance_split``),
    # a refill slot's pieces (``Scheduler._advance_pieces``)
    SPLIT = "split"
    PIECES = "pieces"
    # a loop-split slot's second half and its sampling, launched behind the decode step between the halves, which was
    # read back early (``Scheduler._riding``): its commit launches the decode step after it
    AFTER_SPLIT = "after split"


@dataclass(eq=False)
class _InflightPrefill:
    """A launched prefill whose sampled tokens have not been committed yet (interleaved
    prefill: launched behind the decode step in flight, read back one step later)."""

    reqs: list[Req]
    chunks: list[int]
    ids_host: torch.Tensor | None  # (None while parts of the forward are left: ``Launch.SPLIT`` / ``PIECES``)
    lps_host: torch.Tensor | None
    done: object  # torch.cuda.Event, or None on CPU
    kind: Launch = Launch.WHOLE
    ids: torch.Tensor | None = None  # the sampled tokens on the device
    # the parts of its forward left to launch (``Launch.SPLIT`` / ``PIECES``): ``launch()`` launches the next one and
    # returns the logits after the last (``_SplitHalves``, ``EagerForward``)
    parts: object = None
    gen: object = None  # a loop-split slot's sampled prompt: the sampler's generator state its first token draws from
    gated: bool = False  # side-stream prefill: a decode step waits for it on the device
    joined: bool = False  # side-stream prefill: its request decodes in that step already
    left: float | None = None  # side-stream prefill: its work left when the newest decode step starts (estimate, s)


class _SplitHalves:
    """The parts of a loop-split slot's prefill (``launch``, as ``EagerForward.launch``): the two halves of its prefill
    graph (``CudaGraphRunner.replay_split``), the second returning the logits."""

    def __init__(self, graphs, fb):
        self.graphs, self.fb, self.done = graphs, fb, 0

    def launch(self) -> torch.Tensor | None:
        out = self.graphs.replay_split(self.fb, self.done)
        self.done += 1
        return out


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
# its own reservation exceeds the pool even alone is admitted with room for its whole length and no reservation
# (``Scheduler._rows_to_hold``).
ADMIT_WHOLE_PROMPT = True
# A prompt rides in chunks of ``prefill_mixed_tokens`` only while fewer than this many other prompts wait behind it or
# are in the decode pipeline ahead of it; with more it rides whole (``Scheduler._chunk_tokens``). H200, prompts of
# 256-1024 tokens at 16 requests/s: 1 (whole beside any other prompt) took TTFT p99 lower but put the gaps of whole
# 1024-token mixed steps into the decoding requests' longest 1% (ITL p99 +0.7-1.8 ms, Dory's behind vLLM's on one
# node); 2 leaves ITL p99 where it was.
SPLIT_PENDING = 2


def _take_out(queue: deque, taken: set[int]) -> None:
    """Take the entries at the positions ``taken`` out of ``queue``, in place: only its head up to the last of them, which
    an admission looked at, is rebuilt (the whole queue was, at every admission: 10k waiting, 1 ms each, CPU)."""
    last = max(taken) + 1
    head = [r for i, r in enumerate(itertools.islice(queue, last)) if i not in taken]
    for _ in range(last):
        queue.popleft()
    queue.extendleft(reversed(head))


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
        # the windowed families: (family, window, page size) (``_read``, per running request per admission round)
        self._windows = [(g, runner.families[g].window, runner.allocators[g].page_size) for g in range(1, len(runner.families))]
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
        # stage steps (``depth_schedule``, loop/stage.py): decode steps of batches that mix depths, or whose requests
        # are in the middle of tokens
        self.stage = runner.stage
        self.overlap = not args.disable_overlap_schedule and self.spec_worker is None
        # side-stream prefill: its stream
        graphs = runner.graph_runner
        self._side = None
        if (self.overlap and graphs is not None and getattr(graphs, "side_stream", None) is not None
                and not state_slots_keep_side_off(runner, args) and not args.enable_mixed_chunk):
            # (models with state slots, Inkling's convolution states, only when asked for: ``settings.state_slots_keep_side_off``;
            # their prefill graphs count the MoE routing in a scratch lane of their own, ``cuda_graph_runner.PREFILL_LANE``)
            self._side = graphs.side_stream
            for pool in (runner.req_to_token_pool, *runner.allocators):
                pool.track_releases = True
        # (a stage step waits on the device for the side-stream prefills ``_decode_gate`` picks, as a decode step does, but
        # takes none of their requests: they join the steps launched after their prefills are committed, ``_join_side``)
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
        self.num_stage_cuts = 0  # stage steps ended at a token boundary inside them for a prompt (``_cut_stage``)
        # late commit: requests that arrive while a step waits come through this hook (it adds
        # them with ``add_request`` and returns how many); durations of steps by key, the host
        # time of a launch, and the commits a step's end overtook
        self.arrival_hook = None
        # called with each request that takes a request row (``_take_row``): from then on it may produce tokens or end,
        # and only such requests (or those its caller ends itself) do. ``EngineLoop`` looks at those for outputs instead of
        # at every request it holds, of which most wait in a deep queue (10k waiting: 1.5 ms per step, CPU)
        self.admit_hook = None
        self._late = self.overlap and args.decode_late_commit
        self._dur: dict[tuple, float] = {}
        self._launch_time = 0.0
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
        self._num_added = 0  # requests queued so far (``Req.order``)
        # the requests that ended with their first token beside decoding ones since the last decode step (``_decode_due``): what
        # their prefills cost in prompt tokens, and how many of them came with a first fill's batch (counted, not costed)
        self._first_ends = (0, 0)
        self._fill_mark = 0  # ``Req.order`` of the last request queued when a first fill's first forward ended
        self._refused = 0  # ``Req.order`` of the waiting request that the last admission did not take (``_get_prefill_batch``)
        self._stage_passes = 0  # loop passes of the decode steps launched since the last prefill forward (``_cut_stage``, ``_prefill_launched``)
        self._gate = _RefillGate()
        self.new_token_ratio = self.init_new_token_ratio
        # what the rows of the requests admitted since it was last counted grow by at most, per family (``_FutureRows``)
        self._bound: list[float] | None = None
        self._bound_fresh = False  # (counted afresh since the last decode step: ``_FutureRows`` counts it again only after one)
        self._inflight: _InflightDecode | None = None
        # where the stage steps are in the token boundaries' cycle
        self._cycle = (CarryCycle(self.args.stage_boundaries, self.args.stage_side_stream)
                       if self.stage is not None else None)
        # the last prefill forward: its kind (``_prefill_kind``); whether the decoding requests have not been stepped
        # since (after a slot they are owed a step before the next prefill: ``PrefillKind.slot``); the tokens further
        # requests may add to it (an interleaved slot being run)
        self._last_kind = PrefillKind.FILL
        self._owed = False
        self._slot_left = 0
        self._prefill_full = False  # the last admission used its whole token budget, or its pack (``prefill_pack_tokens``)
        self._inflight_prefill: _InflightPrefill | None = None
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
            if self.stage is not None:
                raise ValueError(f"num_loops='auto' is not supported with depth_schedule={self.args.depth_schedule!r}")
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
        self._num_added += 1
        req.order = self._num_added
        # (a backlog forward in flight: its requests decode by the time it is read back)
        req.backlog = not self.running and self._inflight_backlog is None
        if not self.waiting and not self.auto_waiting:
            self._gate.open(self._free_slots())
            if self._cycle is not None and not self.has_work():
                self._cycle.restart()  # (an idle engine: its next batch runs as a fresh engine's)
        (self.auto_waiting if req.depth_pending else self.waiting).append(req)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self.chunked_req or self._inflight is not None
                    or self._inflight_prefill is not None or self._side_prefills or self._ride is not None
                    or self._inflight_backlog is not None or self.auto_waiting)

    def _auto_first(self) -> bool:
        """Whether ``auto_waiting`` has the older head of the two queues. Requests are admitted from that queue only, a forward's
        worth at a time: first come, first served, so that neither queue passes the other's head by for ever."""
        return bool(self.auto_waiting) and (not self.waiting or self.auto_waiting[0].order < self.waiting[0].order)

    def _auto_next(self) -> bool:
        """Whether the next admission is one of ``auto_waiting``: until it is made (a decode step is owed first, the refill gate holds, the
        KV pool has no room) nobody is admitted. A prompt in the middle of its chunks came before both queues."""
        return self.chunked_req is None and self._auto_first()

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

    def _first_fill(self) -> bool:
        """Whether nothing has decoded yet: no request running, or the forwards of a batch's first fill going on."""
        return not self.running or (self._owed and self._last_kind is PrefillKind.FILL)

    def _refill_tokens(self, reqs: list[Req]) -> int:
        """The prompt tokens of ``reqs``, being admitted, that the refill gate has the decoding requests make up for: none in a first
        fill (nobody decodes) or in an interleaved slot of one prompt (they get a step behind each)."""
        if self._first_fill() or self._interleave_budget() == 0:
            return 0
        return sum(r.fill_len - r.kv_committed_len for r in reqs)

    def _free_slots(self) -> int:
        return self.args.max_running_requests - len(self.running) - len(self._ahead())

    def _decode_due(self) -> bool:
        """Prefill first ends once the prefills of requests that ended with their first token since the last decode step have taken
        about as long as a drain slot (``prefill_drain_tokens``; ``chunked_prefill_size`` where slots do not drain): a forward that only
        such requests took counts as at least ``PREFILL_FORWARD_TOKENS``, one shared with requests that go on their prompt tokens. Such
        requests never fill the batch, and as long as they kept coming the decoding ones got
        no step. Counted by requests instead (as many as the running bound), 256 prompts of 3,000-5,000 tokens went first between two
        tokens of a chat (B200, Nanbeige: 12.6 s).

        In a first fill (``_first_fill``) the requests of its own batch (queued before its first forward ended: ``_fill_mark``) are
        counted that way still, against the running bound: the fill keeps its forwards back to back (``_prefill_kind``), and a decode
        step inside it made the rest of it refills, under ``depth_schedule="carry"`` slots in pieces (TML, B200, one offline call of 128
        requests of one token and 128 generating ones: +4.1% of its time). Those that came later (clients that ask again as soon as
        they are answered) cost their tokens: they would hold a fill, and the first token of a request that decodes beside them, for
        ever."""
        tokens, batch = self._first_ends
        return (tokens >= (self.args.prefill_drain_tokens or self.args.chunked_prefill_size)
                or batch >= self.args.max_running_requests)

    @staticmethod
    def _forward_tokens(chunks: list[int]) -> int:
        """What a prefill forward of ``chunks`` costs the decoding requests that wait for it, in prompt tokens (``PREFILL_FORWARD_TOKENS``)."""
        return max(sum(chunks), PREFILL_FORWARD_TOKENS)

    def _defer_refill(self, queue: deque[Req]) -> bool:
        """Prefill first while requests decode: whether the free slots are held back from ``queue`` in this step, for a larger
        refill (``_RefillGate``; it counts the step: asked for the queue that is next). A request being chunked continues at once."""
        if not self.running or not queue or self.chunked_req is not None:
            return False
        return self._gate.holds(self._free_slots(), len(queue), self.refill_min, self.args.max_running_requests)

    def _prefill_kind(self, reqs: list[Req], interleave: bool) -> PrefillKind:
        """The kind of the prefill forward of ``reqs`` being admitted (``interleave``: an interleaved admission).
        ``step``, ``_advance_prefill`` and ``_advance_backlog_prefill`` ask here and run the forward as its kind says.
        (``_run_auto`` sets the kind of its own forwards: automatic depth has no stage steps.) Prefill first: the first
        fill of a batch while nothing has decoded yet (no request running, or the forwards of a first fill going on),
        else a refill, which takes a slot of its own where the batch it joins (the running requests, those whose
        prefills are in flight, ``reqs``) needs stage steps (``depth_schedule="carry"``): the decoding requests get a
        step behind it before the refill's next forward, and one between the pieces of an eager forward of several loops
        (``_advance_pieces``). Requests of different depths end at different times, also with equal output lengths, so
        refills fall in the middle of the deepest requests' outputs, and a refill's forwards back to back stalled them
        for all of its forwards at once (also while the deepest requests decode alone in sync steps, their shallower
        neighbours gone). The first fill keeps its forwards back to back, and requests of one depth refilled beside
        requests of that depth at token boundaries keep the refills of ``depth_schedule="sync"``, whatever forward of
        the refill they come in."""
        if interleave:
            return PrefillKind.INTERLEAVED
        if self._first_fill():
            return PrefillKind.FILL
        if self.stage is not None and self._needs_stage([*self.running, *self._ahead(), *reqs]):
            return PrefillKind.REFILL_SLOT
        return PrefillKind.REFILL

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
            self._owed = False
            return self._run_decode_overlap(self._ride_chunk(self._ride))
        if self._auto_next():
            # after a prefill (of either kind) the decoding requests get a step before the next one, unless every
            # request waiting here belongs to a backlog
            owed = self.running and (self._decode_due() or self._owed and not all(r.backlog for r in self.auto_waiting))
            if not owed and not (any(r.backlog for r in self.auto_waiting) and self._defer_refill(self.auto_waiting)):
                done = self._run_auto()
                if done is not None:
                    return done
                if self._auto_next():  # (not where all of it was decided before and went on to ``waiting``)
                    self._gate.close()
        self._hold()
        budget = self._interleave_budget()
        interleave = budget is not None
        # (serial decoding: the slot's next request is admitted here, one forward per step)
        continuing = interleave and self._owed and self._slot_left > 0
        prefill = None
        if interleave and not budget and not continuing and self._mixed_candidate():
            # a fresh prompt rides in the decode step being launched (a mixed step); what the
            # admission returns instead (a cache hit after all) takes a slot. Not with a deeper
            # queue (a budget): that is drained in slots, prompt after prompt, as before.
            prefill = self._get_prefill_batch(True)
            if prefill and self._mixed_fits(*prefill):
                self._last_kind, self._owed, self._slot_left = self._prefill_kind(prefill[0], True), False, 0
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
            owed = self.running and (self._decode_due() or self._owed and (interleave or self._last_kind.slot) and not continuing)
            if not owed and not self._auto_next() and ((interleave and not budget) or not self._defer_refill(self.waiting)):
                prefill = self._get_prefill_batch(interleave, self._slot_left if continuing else None)
                if not prefill:
                    self._gate.close()
        if prefill:
            kind = self._last_kind = self._prefill_kind(prefill[0], interleave)
            if self.spec_worker is not None and self.running and self.spec_worker.folds_prefill(
                    self, sort_by_depth(self.running), *prefill):
                # the prompts ride in the round's verification forward (LFlash): no forward of
                # their own, no prefill slot, and the decoding requests do not wait for one
                self._owed = False
                self._slot_left = 0
                return self._run_decode(prefill)
            self._slot_left = ((self._slot_left if continuing else budget) - self._forward_tokens(prefill[1])) if interleave else 0
            if kind.slot and self.overlap:
                return self._launch_slot(*prefill, kind)
            if self._refill_behind_decode():
                # launched behind the decode step in flight, which is read back while it runs
                p = self._launch_refill(*prefill)
                finished = self.flush()
                self._owed = True
                # (decided with the forward's rows taken: as the step after the forward decides on the serial path,
                # which pipelines the next forward only if both decisions do)
                if self._backlog_follows(*prefill):
                    self._inflight_backlog = p
                    return finished
                return finished + self._run_prefill(*prefill, launched=p)
            finished = self.flush()
            self._owed = True
            if self.args.enable_mixed_chunk and self.spec_worker is None and self.running:
                return finished + self._run_mixed(*prefill)
            if self._backlog_follows(*prefill):
                # the backlog goes on after this forward: the next step launches its next
                # forward before this one is read back
                self._inflight_backlog = self._launch_prefill(*prefill)
                return finished
            return finished + self._run_prefill(*prefill)
        if self.running:
            self._owed = False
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

    def _launch_slot(self, reqs: list[Req], chunks: list[int], kind: PrefillKind) -> list[Req]:
        """Launch the prefill of a slot (``PrefillKind.slot``, ``kind``) behind the decode step in flight, whose tokens
        are read back now: they would otherwise reach the caller only after the prefill. What follows the prefill is
        launched in the next step, before its own tokens are read back (``_advance_prefill``): a refill slot's forward
        runs a loop at a time where it runs eagerly (``_launch_pieces``), a lone fresh prompt's in two halves where the
        split graphs take it (``_splits``). (Overlap scheduling: on the serial path a slot is one whole forward, run by
        ``step``.) A refill slot right behind a prefill-first forward (a refill whose earlier
        forward kept the running requests' one depth, ``_prefill_kind``) gets the decoding requests' step before it
        too: a slot of its own."""
        if self._inflight is None and self._owed and kind is PrefillKind.REFILL_SLOT:
            self._chain_decode()
        self._inflight_prefill = (self._launch_split(reqs, chunks) if self._splits(reqs, chunks)
                                  else self._launch_pieces(reqs, chunks) if kind is PrefillKind.REFILL_SLOT
                                  else self._launch_prefill(reqs, chunks))
        if self._inflight is not None:
            return self._flush_decode()
        return self._advance_prefill()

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
                break
            time.sleep(HOLD_POLL)
        step.held = held

    def _timed(self, step: _InflightDecode, t_launch: float, took: float | None = None) -> _InflightDecode:
        """File a launched step: the host time its launch took (``took``: less what it waited for meanwhile), and when
        the device starts on it (now, unless work launched before it is still in flight)."""
        now = time.perf_counter()
        took = now - t_launch if took is None else took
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
        # (rows of the prompt's depth at a token boundary: a sync step, which a mixed graph carries)
        if (any(r.num_loops != req.num_loops for r in dec) or self._needs_stage(dec)
                or gr.mixed_size(chunk, len(dec), req.num_loops) is None):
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

    def _take_row(self, req: Req) -> bool:
        """Give ``req`` a request row (False: none is free); ``admit_hook`` hears of it."""
        idx = self.runner.req_to_token_pool.alloc()
        if idx is None:
            return False
        req.req_pool_idx = idx
        if self.admit_hook is not None:
            self.admit_hook(req)
        return True

    def _init_req_memory(self, req: Req) -> bool:
        if not self._take_row(req):
            return False
        # Keep at least one token to compute so the last position yields logits.
        self.tree_cache.assign_prefix(req, req.fill_ids[:-1])
        n = len(req.prefix_indices)
        req.kv_committed_len = n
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

    def _future(self, reqs, track: bool = False) -> _FutureRows:
        """How the KV rows ``reqs`` hold will change step by step as they generate (``_FutureRows``; ``track``: they are
        every request that holds rows, and those that join are admitted)."""
        return _FutureRows(self, reqs, track)

    def _expected(self, req: Req) -> float:
        """The KV rows ``req`` takes for the tokens it may still generate: ``new_token_ratio`` of them, all of them for a
        request that cannot stop early (``ignore_eos`` without stop tokens; both scaled by ``schedule_conservativeness``).
        Taking less for those only admits requests that are retracted later (IQuest-40B on H200, 256 requests of
        1024 + 256 tokens: 123 running, 10 retractions, 4.6% slower than a bound of 96)."""
        p = req.sampling_params
        return (self.certain_ratio if p.ignore_eos and not p.stop_token_ids else self.new_token_ratio) * self._remaining(req)

    def _rises(self, reqs, grows, ahead: int) -> list[float]:
        """The sum of the most the rows of ``reqs`` grow by at once, per family (``_growth`` without the steps): what each
        takes (``grows``) and ``ahead`` (``_rate``), a windowed family's up to the window from the rows it holds as
        ``_read`` counts them (none where a sparse span may hold fewer: ``state_rows``). Request by request, as
        ``_rises_of`` adds those of a round's ``_columns``."""
        rise_own, k = self._read(reqs).rise_own, ahead * len(grows)
        out = [sum(grows) + k]
        for (_, w, _), ro in zip(self._windows, rise_own):
            total = 0.0
            for own, grow in zip(ro, grows):
                total += max(0.0, min(w - own, grow))
            out.append(total + k)
        return out

    def _read(self, reqs) -> _Read:
        """What admission counts of each of ``reqs`` (``_Read``), read in one pass: the one reading of their fields that
        ``_rises``, ``_growth`` (one request) and ``_columns`` (a round's, as arrays) all take, so that what a request
        holds is counted alike wherever it is weighed. The tokens it may still generate (``_remaining``), whether it can
        stop early (``_expected``), the rows of family 0 it gives back where it ends (those of its prefix that no other
        request holds), its depth under stage steps; per windowed family the rows it holds as ``_rises`` counts them
        (``rise_own``: a decoding request's own rows, whole pages in a paged family, none for a sparse span; a prompt not
        computed yet: what its forward leaves it, ``_prompt_window``, or none behind a cached prefix), and the exceptions
        to ``_growth``'s own rows (none below zero; a sparse span's that it owns: ``fix_own``) and to its rows of a
        prompt's window that the cache holds for it alone (mostly none: ``fix_locked``), as (family, request, rows)."""
        windows, shares, max_ctx = self._windows, self.tree_cache.shares_prefixes, self.runner.max_context_len
        ckpt, max_loops = self.runner.state_ckpt, self.runner.max_loops
        left, certain, own0 = [], [], []
        depth = [] if self.stage is not None else None  # (sync steps: every rate is one token per step)
        rise_own, fix_own, fix_locked = [[] for _ in windows], [], []
        add_left, add_certain, add_own0 = left.append, certain.append, own0.append
        each = [(j, g, pg, ro.append) for j, ((g, _, pg), ro) in enumerate(zip(windows, rise_own))]
        for i, r in enumerate(reqs):
            p = r.sampling_params
            nout, plen = len(r.output_ids), len(r.origin_input_ids)
            fill = plen + nout
            a, b = p.max_new_tokens - nout, max_ctx - fill
            m = a if a <= b else b  # (``_remaining``)
            add_left(m if m > 0 else 0)
            add_certain(True if p.ignore_eos and not p.stop_token_ids else False)
            if depth is not None:
                d = r.num_loops
                depth.append(d if isinstance(d, int) else max_loops)
            committed = r.kv_committed_len
            ws = None
            if committed >= plen:  # (its prompt computed: it decodes)
                node = r.last_node
                prefix = node.pos + len(node.key) if node is not None and node.parent is not None else 0
                while node is not None and node.parent is not None and node.lock_ref == 1:
                    node = node.parent
                add_own0(committed - (node.pos + len(node.key) if node is not None and node.parent is not None else 0))
                ws = r.win_start
            else:
                add_own0(fill - committed)
            if ws:
                sparse = r.state_sparse
                for j, g, pg, add in each:
                    if pg > 1:  # (whole pages)
                        add(len(r.win_pages[g]) * pg)
                    elif sparse:  # (none counted; ``_growth``'s, those it owns)
                        add(0)
                        fix_own.append((j, i, state_rows.owned_count(ckpt, r, g, ws[g], committed)))
                    else:  # (a row per position from the window's start: ``owned_count``)
                        add(committed - ws[g])
                locks = r.win_locks
                if prefix and locks and locks.count(None) != len(locks):  # (its prompt's window locked in the cache)
                    for j, (g, w, _) in enumerate(windows):
                        lock = locks[g]
                        if lock is not None and lock[0].win_lock[g] == 1:
                            fix_locked.append((j, i, w if w < prefix else prefix))
            elif shares:  # (a prompt not computed yet starts its own rows behind the cached prefix)
                for j, ((_, w, _), ro) in enumerate(zip(windows, rise_own)):
                    ro.append(0)
                    fix_locked.append((j, i, w if w < fill else fill))
            else:
                for (_, w, pg), ro in zip(windows, rise_own):
                    ro.append(_prompt_window(w, pg, fill))
        rd = _Read()
        rd.left, rd.certain, rd.own0, rd.depth = left, certain, own0, depth
        rd.rise_own, rd.fix_own, rd.fix_locked = rise_own, fix_own, fix_locked
        return rd

    def _columns(self, reqs, takes=None) -> _Columns:
        """``reqs``' fields that ``_FutureRows`` reads (``_Columns``): ``_read`` as arrays, with ``_expected`` (``takes``:
        those of the last requests, as counted where they joined) and ``_growth``'s own and locked rows per family."""
        rd = self._read(reqs)
        left, certain, own0, depth, rise_own = rd.left, rd.certain, rd.own0, rd.depth, rd.rise_own
        cols = _Columns()
        n = cols.n = len(left)
        cols.depth = depth
        cols.left, cols.certain = np.array(left, dtype=np.int64), np.array(certain, dtype=bool)
        cols.take = np.where(cols.certain, self.certain_ratio, self.new_token_ratio) * cols.left
        if takes:
            cols.take[n - len(takes):] = takes
        cols.own0 = np.array(own0, dtype=np.float64)
        cols.rise_own = [np.array(x, dtype=np.int64) for x in rise_own]
        cols.own = [np.maximum(x, 0).astype(np.float64) for x in cols.rise_own]
        cols.locked = [np.zeros(n) for _ in rise_own]
        for j, i, x in rd.fix_own:
            cols.own[j][i] = x
        for j, i, x in rd.fix_locked:
            cols.locked[j][i] = x
        return cols

    def _rises_of(self, cols: _Columns, ahead: int, lo: int = 0, hi: int | None = None) -> list[float]:
        """``_rises`` of the requests ``lo`` to ``hi`` of ``cols``, the same values: family 0's sum as Python's ``sum``
        adds (compensated), a windowed family's one by one (``np.add.accumulate``)."""
        hi = cols.n if hi is None else hi
        take, k = cols.take[lo:hi], ahead * (hi - lo)
        out = [sum(take.tolist()) + k]
        for (_, w, _), own in zip(self._windows, cols.rise_own):
            x = np.maximum(0.0, np.minimum(w - own[lo:hi], take))
            out.append((float(np.add.accumulate(x)[-1]) if hi > lo else 0.0) + k)
        return out

    def _growths(self, cols: _Columns, timing) -> _Growths:
        """``_growth`` of the requests of ``cols``, the same values, as arrays (``_Growths``)."""
        out = _Growths()
        n = out.n = cols.n
        if timing is None:
            out.rate, out.ahead = np.ones(n), np.zeros(n)
        else:
            per = {d: self._rate_of_depth(d, timing) for d in set(cols.depth)}
            out.rate = np.array([per[d][0] for d in cols.depth], dtype=np.float64)
            out.ahead = np.array([per[d][1] for d in cols.depth], dtype=np.float64)
        out.grow, out.own0, out.own, out.locked = cols.take, cols.own0, cols.own, cols.locked
        out.end = np.where(cols.certain if timing is not None else True, cols.left / out.rate + 1.0, math.inf)
        out.w = [np.full(n, w, dtype=np.float64) for _, w, _ in self._windows]
        return out

    def _growth(self, req: Req, grow: float, timing) -> tuple:
        """The KV rows ``req`` will take and give back as it generates (``_FutureRows``), from those it holds once its
        prompt is computed (a prompt not computed yet: from those its admission takes); ``grow``: the rows it takes in
        all (``_expected``); ``timing``: the steps' (``_timing``).

        (tokens per step of the time ahead (``FUTURE_STEPS``), rows it takes, the step after its last token or inf, rows
        of family 0 it gives back then, per windowed family (window, own rows, rows of the prompt's window the cache holds
        for it alone), rows a step takes ahead of its tokens (``_rate``)).

        A request that cannot stop early gives its rows back where it ends: those of every family, but rows of its prefix
        that other requests hold too. In sync steps (``timing`` None: ``depth_schedule="sync"``, and carry's batches of one
        depth) one that may stop early does so too where its budget ends, the step after the last token it may make (it
        ends there at the latest), beside the share of its budget
        ``_expected`` guesses it takes: laid out as holding its rows for good, its prompt's rows were kept apart for
        requests that had ended (TML on B200, sync at a running bound of 512, prompts and outputs of 64-1024 tokens: 2-5%
        more tokens per second where a stop token is never reached, 8-9% where requests stop at a fraction of their
        budget; no change at 256, where the bound binds first). Not in carry's stage steps: the more running requests made
        two such offline loads 1-2% slower at 512 (a heavy tail of requests that do not stop; a ratio at its floor from
        the start), against 3-5% faster on the others: the longest chain's passes set the time there. Under carry a
        request makes tokens at its depth's time per token in the stage cycle (``_rate``); one per step otherwise.

        A windowed family: its own rows grow by a row per token up to the window, after which each token frees one as it
        takes one. The window of its prompt stays in the prefix cache, locked by it until its own rows hold a window
        (``_drop_stale_window_locks``): until then it holds both, up to twice the window, with a prompt longer than the
        window too; then the cache can evict the prompt's (where no other request holds them). A prompt not computed yet
        starts its own rows behind it where the cache takes it (``shares_prefixes``), otherwise from what its forward leaves
        it (``_prompt_window``: a window less the row of its first token).
        Counted as nothing, these rows were taken from a pool filled to the brim at admission by requests whose windows
        then grew into each other (TML, B200, its 1024-token window: 39 retractions at a running bound of 256, 346 at 512,
        every one for that family; 26-240k prompt tokens computed again)."""
        rd = self._read([req])
        rate, ahead = self._rate(req, timing)
        own = [ro[0] if ro[0] > 0 else 0 for ro in rd.rise_own]
        locked = [0] * len(own)
        for j, _, x in rd.fix_own:
            own[j] = x
        for j, _, x in rd.fix_locked:
            locked[j] = x
        wins = [(w, o, x) for (_, w, _), o, x in zip(self._windows, own, locked)]
        left, end = rd.left[0], math.inf
        if rd.certain[0] or timing is None:
            end = left / rate + 1
        return rate, grow, end, rd.own0[0], wins, ahead

    def _timing(self, reqs) -> tuple | None:
        """The steps that ``reqs`` will run (``_rate``): None for sync steps (``depth_schedule="sync"``, or requests of one
        depth: a stage step of them is a sync step); else the stage cycle and its lag (``CarryCycle.timing``) and the
        batch's depths, the cycle's deepest among them (each at most that)."""
        if self.stage is None:
            return None
        depths = [r.num_loops if isinstance(r.num_loops, int) else self.runner.max_loops for r in reqs]
        if len(set(depths)) <= 1:
            return None
        cycle, lag = self._cycle.timing(depths)
        deep = sum(cycle)
        return tuple(cycle), lag, tuple(sorted({min(d, deep) for d in depths} | {deep}))

    def _rate(self, req: Req, timing) -> tuple[float, int]:
        """``req``'s tokens per step of the time ahead (``_FutureRows``) and the most tokens a step starts beyond one: one
        and none in sync steps; under stage steps (``timing``) its depth's in a batch of the timing's depths and its own
        (``_stage_rates``; a depth deeper than the cycle's: slower by its share). (A round's timing is taken at its first
        weighing: a request that joins later with a depth that would change the cycle is laid out at that cycle.)"""
        if timing is None:
            return 1.0, 0
        return self._rate_of_depth(req.num_loops if isinstance(req.num_loops, int) else self.runner.max_loops, timing)

    @staticmethod
    def _rate_of_depth(d: int, timing) -> tuple[float, int]:
        """``_rate`` of a request of depth ``d`` under stage steps (``timing``)."""
        cycle, lag, depths = timing
        deep = sum(cycle)
        rate, ahead = _stage_rates(tuple(sorted({*depths, min(d, deep)})), cycle, lag)[min(d, deep)]
        return (rate * deep / d if d > deep else rate), ahead

    def _rows_to_hold(self, first: int, later: int, alone: bool, future: int, others: int) -> int:
        """Rows of family 0 that a request is admitted with beside those it takes at once (``first``: its first forward's,
        a decode step's, its cached prefix's): the ``later`` tokens of its prompt and the most that the rows of the running
        requests and of it grow by at any step ahead (``future``; ``others``: without its own).

        A request that all of this keeps out of the pool even alone (a pool smaller than the context, a budget up to
        the context) would never be admitted. It is admitted without its future tokens: the decode step ends it as "length"
        where the pool holds no more of it (``_run_decode``). Its prompt still counts in full while others run: admitted
        with room for its first chunk only, its later chunks took the rows of the requests that decode. ``alone`` in the
        engine it need not. A prompt computed whole waits until it is alone. Alone is its own share of the peak
        (``future - others``): with the whole peak, a prompt cut by its forward lost its future wherever the pool could not
        hold every request's at once, and was admitted beside requests it then had retracted (a pool of 400 rows, a running
        request of 10 + 125 tokens, a prompt of 250 + 100: the running one retracted after 74 tokens)."""
        later = later if ADMIT_WHOLE_PROMPT else 0
        if first + later + future - others > self.runner.allocators[0].size and (later or alone):
            future = others
            if alone and first + later > self.runner.allocators[0].size:
                later = 0
        return future + later

    def _make_room(self, needs: list[int], future: _FutureRows, req: Req, first: int, later: int, alone: bool) -> bool:
        """Free rows (``_ensure``) for ``req``, admitted beside ``needs`` (the rows of
        every family the admission takes at once) and the requests of ``future``: the most that all of their rows grow by
        at any step ahead, of family 0 through ``_rows_to_hold`` (``first`` / ``later``: its prompt's rows now and to come;
        ``alone``). Where the pool holds even the bound of that most (``_FutureRows.upper``) as it is, without evicting,
        the steps ahead are not laid out."""
        def total(peak, others):
            out = list(needs)
            out[0] += self._rows_to_hold(first, later, alone, peak[0], others[0])
            out[1:] = [x + k for x, k in zip(out[1:], peak[1:])]
            return out

        allocs = self.runner.allocators

        def holds() -> bool:
            return all(a.available_size() >= x for a, x in zip(allocs, total(future.upper(req), future.upper())))

        if holds() or (future.refresh() and holds()):
            return True
        return self._ensure(total(future.exact(req), future.exact()))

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
        """Give the KV of requests that leave the engine (finished, aborted) or are retracted back: to the prefix
        cache when caching, as whole tokens of their prompt and output. A request may own rows past those: of a step
        launched behind the one that ended it (a request that joined from the side stream and stops at its first token
        is in two steps by then) and, under ``depth_schedule="carry"`` (``stage_rows_end``), of its token in progress
        (stopped in the middle of a token) or of tokens a stage step computed after its stop token. Its whole tokens are
        its committed rows (``kv_committed_len``, of the steps launched: each runs before anything reads them) up to
        ``fill_len``, its prompt and kept output: the rows past them go back first (``free_rows_past``), so that it is
        cached with a row per token, the same under both schedules (the row of its last token too where a step computed
        it). Called once per request, by the last step that holds it."""
        for req in reqs:
            if stage_rows_end(req) > req.fill_len or req.stage_phase:
                free_rows_past(self.runner, req, min(req.kv_committed_len, req.fill_len))
        self.tree_cache.cache_finished_reqs(list(reqs))

    def _retract(self, req: Req) -> None:
        """Give a running request's KV back (to the tree when caching) and requeue it."""
        self._release(req)
        req.reset_memory_state()
        req.retracted = True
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
        if self._auto_next():
            return None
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
        # (a prompt whose last chunk is in this forward holds its future tokens like a running request; one with more to come
        # leaves no budget for others)
        future = None  # (``_future`` of these, made where the first request is weighed: most rounds admit none)
        held = [*self.running, *ahead, *(reqs if ADMIT_WHOLE_PROMPT else ())]
        # ``prefill_pack_tokens``: no more prompts behind prompts computed whole in this forward (their first tokens
        # wait for it) once they hold that many tokens; a long prompt's last chunk does not count (a backlog's forwards
        # stay full). Not while every prompt of the forward returns with the others (``Req.returns_together``: no
        # first token is handed out early, and a full forward costs less per token); past the pack such prompts join
        # only whole, so the prompts the pack rule computes whole keep their bits
        pack, whole = self.args.prefill_pack_tokens or self.args.chunked_prefill_size, 0
        together = all(r.returns_together for r in reqs)
        # (behind the last chunk of a prompt others join as far as the refill goes: prompts of requests of one token, each cut by
        # the forward's end, would follow one another without end)
        joins = not (reqs and self.running and not interleave) or self._gate.goes_on(
            self.args.max_running_requests - n_running - len(reqs), len(self.waiting), self.refill_min)
        for i, req in enumerate(self.waiting if joins and not self._auto_first() else ()):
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
            # chunked here is admitted with room for the rest of it too (``ADMIT_WHOLE_PROMPT``).
            needs = kv_needs(self.runner, [*reqs, req], [*chunks, n], sparse=True)
            heads = n_running + len(reqs) + 1
            needs = [x + a.page_size * heads for x, a in zip(needs, self.runner.allocators)]
            first = kv_needs(self.runner, [req], [n], sparse=True)[0] + self.runner.allocators[0].page_size
            future = future or self._future(held, track=True)
            if not self._make_room(needs, future, req, first + req.kv_committed_len, remaining - n, not reqs and not n_running):
                self._release_unscheduled(req)
                self._gate.close()
                break
            admitted.add(i)
            if not req.retracted:  # (admitted again, it finds its own earlier KV: no cache hit of its prompt)
                req.cached_prefix_len = min(req.kv_committed_len, len(req.origin_input_ids))
            reqs.append(req)
            chunks.append(n)
            budget -= n
            whole += n if n == remaining else 0
            together = together and req.returns_together
            future.add(req)
            if sharing is not None:
                sharing.add(req)
            if n < remaining:
                self.chunked_req = req
        if admitted:
            self._gate.admitted(len(admitted), self._refill_tokens([self.waiting[i] for i in admitted]))
            _take_out(self.waiting, admitted)
        self._prefill_full = budget <= 0 or whole >= pack
        if not reqs:
            # (every admission comes here: a slot's, the side stream's, a backlog's; ``_slot_waits`` ends no stage step
            # early for the request it did not take, which may find no room in the KV pool for many steps)
            self._refused = self.waiting[0].order if self.waiting else 0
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
        sharing = _PrefixBlocks(any_depth=True) if self.tree_cache.shares_prefixes else None
        ahead = self._ahead()
        if sharing is not None:
            for r in ahead:
                sharing.add(r)
        n_running = len(self.running) + len(ahead)
        future = None  # (``_future`` of the running requests, made where the first prompt is weighed)
        depths = range(head.cfg.k_min, min(head.cfg.max_loops, runner.max_loops) + 1)
        reqs, chunks, fill, taken, decided = [], [], [], set(), []
        windows = set()  # (the decision windows of this forward)
        for i, req in enumerate(self.auto_waiting):
            n = min(req.fill_len, window)
            decision = self._decision_key(req, n)
            scores = self._decisions.get(decision)
            if scores is not None:  # decided before: no forward
                self._decisions.move_to_end(decision)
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
            enough = max(AUTO_PROBE_MIN_TOKENS, AUTO_PROBE_SHARE * n)
            probe = hit >= enough
            # A prompt that starts as one prefilled in this forward waits for the next round, where its prefix
            # is cached, if it takes that one's decision (the same window) or is probed then. A probe keeps no KV: prompts
            # that share a prefix are probed together.
            if not probe and sharing is not None and self._reusable(req, sharing.shared_len(req)) >= (
                    IN_BATCH_PREFIX_MIN if decision in windows else enough):
                continue
            if not self._take_row(req):
                break
            self.tree_cache.assign_prefix(req, [])  # (no prefix: the decision reads the window from its first token)
            req.kv_committed_len = 0
            needs = kv_needs(runner, [*reqs, req], [*chunks, n])
            needs = [x + a.page_size * (n_running + len(reqs) + 1) for x, a in zip(needs, runner.allocators)]
            if not probe:
                future = future or self._future([*self.running, *ahead], track=True)
            fits = self._ensure(needs) if probe else self._make_room(
                needs, future, req, kv_needs(runner, [req], [n])[0] + runner.allocators[0].page_size, req.fill_len - n,
                not reqs and not n_running)
            if not fits:
                self._release_unscheduled(req)
                self._gate.close()
                break
            windows.add(decision)
            reqs.append(req)
            chunks.append(n)
            fill.append(not probe)
            taken.add(i)
            budget -= n
            if not probe:
                future.add(req)
                if sharing is not None:
                    sharing.add(req)
        if taken:
            self._gate.admitted(sum(fill), self._refill_tokens([r for r, f in zip(reqs, fill) if f]))
            _take_out(self.auto_waiting, taken)
            self._join_waiting(decided)
        return (reqs, chunks, fill) if reqs else None

    def _join_waiting(self, reqs: list[Req]) -> None:
        """Requests of ``auto_waiting`` whose depth is decided go on in ``waiting``, at the place they came in."""
        self.waiting = deque(heapq.merge(self.waiting, reqs, key=lambda r: r.order))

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
        self._owed, self._slot_left = True, 0
        self._last_kind = (PrefillKind.FILL if not decoding else PrefillKind.REFILL if all(r.backlog for r in reqs) else PrefillKind.INTERLEAVED)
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
                self._join_waiting([req])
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
        * the forward used its whole token budget and the refill goes on (``_RefillGate.goes_on``), or it leaves a prompt
          unfinished,
        * requests of the backlog still wait (no interleaving while they do, with or without
          requests decoding), and
        * every KV family has room for a whole forward, a page per request and the
          reservations: the early admission then neither evicts nor fails where the
          admission after the read-back would not.
        Never with a speculative worker, ``enable_mixed_chunk`` or side-stream prefills in
        flight: those paths stay as they are."""
        if not (BACKLOG_PIPELINE and self.overlap) or self.args.enable_mixed_chunk or self._side_prefills or (
                self.running and self._decode_due()):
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
        free = self.args.max_running_requests - len(held)
        if cont is None and self.running and not self._gate.goes_on(free, len(self.waiting), self.refill_min):
            return False
        m = max(0, min(free, len(self.waiting)))
        if m == 0 and cont is None:
            return False
        future = self._future(held, track=True)
        for r in itertools.islice(self.waiting, m):
            future.add(r, admitted=False)
        budget = self.args.chunked_prefill_size
        rows = [self.runner.forward_rows(g, budget, m + 1) for g in range(len(self.runner.allocators))]

        def holds(reserved) -> bool:
            return all(a.available_size() >= rows[g] + a.page_size * (len(held) + 2 * m + 2) + reserved[g]
                       for g, a in enumerate(self.runner.allocators))

        return holds(future.upper()) or (future.refresh() and holds(future.upper())) or holds(future.exact())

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
        tokens are handed back as their forward ends. A forward admitted early that takes a slot of its own
        (``PrefillKind.REFILL_SLOT``: the batch it joins needs stage steps) is not launched behind the one in flight:
        that one is read back first, and the slot runs as from ``step``."""
        p = self._inflight_backlog
        nxt = keep = slot = None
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
                kind = self._last_kind = self._prefill_kind(batch[0], False)
                self._slot_left, self._owed = 0, True
                if kind.slot:
                    slot = (*batch, kind)  # (launched once ``p`` is read back)
                else:
                    nxt = self._launch_prefill(*batch)
                    self.num_pipelined_prefills += 1
            else:  # nothing admitted early: the next step decides as it would have
                self._prefill_full = full
        self._inflight_backlog = nxt
        if keep is not None:
            if p.done is not None:
                p.done.synchronize()
            p = _InflightPrefill(p.reqs, p.chunks, p.ids_host[keep], p.lps_host[keep], None)
        finished = self._finish_prefill(p)
        if slot is not None:
            finished += self._launch_slot(*slot)
        return finished

    def _advance_prefill(self) -> list[Req]:
        """An interleaved prefill is in flight. Launch what follows it, then read it back
        (waiting for it, not for what was launched behind it): the slot's next request while
        the slot has tokens left, requests wait and the refill goes on (``_RefillGate``), else the decode step the running
        requests are owed. A slot takes more than one request only for a deeper queue
        (``prefill_drain_tokens``): its prompts then run back to back, one forward each, so
        each replays its prefill graph and gets its first token when its own forward ends.
        One eager forward for all of them would be no faster where prefill is bound by
        computation, would pay for every new batch shape once, and would hand out every first
        token at its end."""
        p = self._inflight_prefill
        if p.kind is Launch.SPLIT:
            return self._advance_split(p)
        if p.kind is Launch.PIECES:
            return self._advance_pieces(p)
        if p.kind is Launch.AFTER_SPLIT:
            # a loop-split slot's second half: the decode step owed ran between the halves. Commit the prefill, then
            # launch the decode step after it, as the step after a slot of one graph launches it with nothing waiting
            # (``_advance_split``): what arrived during the second half comes after it, as it would have arrived later
            self._inflight_prefill, self._slot_left, self._owed = None, 0, False
            finished = self._finish_prefill(p)
            return finished + self._run_decode_overlap() if self.running else finished
        more = None
        if self._slot_left > 0 and not self.waiting:
            self._hold_slot(p)
        if (self._slot_left > 0 and self.waiting and self._interleave_budget() is not None
                and self._gate.goes_on(self._free_slots(), len(self.waiting), self.refill_min)):
            more = self._get_prefill_batch(True, self._slot_left)
        self._owed = True
        if more:
            self._last_kind = self._prefill_kind(more[0], True)
            self._slot_left -= self._forward_tokens(more[1])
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
        self._prefill_launched()
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, ForwardMode.EXTEND, reqs, [reqs[0].fill_ids[: chunks[0]]], sparse=True)
        assert fb is not None, "admission already reserved the tokens"
        parts = _SplitHalves(self.runner.graph_runner, fb)
        parts.launch()
        p = _InflightPrefill(reqs, chunks, None, None, None, kind=Launch.SPLIT, parts=parts)
        info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
        if not info.is_all_greedy:
            # a slot of one graph draws its prompt's sampling noise at its launch, before the decode step chained
            # behind it, from the sampler's one generator: keep the generator's state for the second half's sampling
            # and move the generator on as that draw does (what a draw takes depends on the logits' shape and the
            # sampling path, not on their values), so the decode step between the halves draws what that decode step
            # would (``_sampled``)
            sampler = self.runner.sampler
            p.gen = sampler.generator.get_state()
            sampler.sample(torch.zeros(len(reqs), self.runner.vocab_size, device=self.runner.device), info)
        return p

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
        q = self._launch_part(p)
        self._inflight_prefill = q
        if self._inflight is None:
            return self._advance_prefill()
        q.kind = Launch.AFTER_SPLIT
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

    def _prefill_batch(self, reqs: list[Req], chunks: list[int]):
        """The forward batch of a prefill of ``chunks`` tokens of ``reqs`` (KV rows taken): (requests, chunks, batch),
        the requests sorted by depth."""
        order = sort_by_depth(list(zip(reqs, chunks)), key=lambda rc: rc[0])
        reqs, chunks = [r for r, _ in order], [c for _, c in order]
        tokens = [r.fill_ids[r.kv_committed_len : r.kv_committed_len + n] for r, n in zip(reqs, chunks)]
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, ForwardMode.EXTEND, reqs, tokens, sparse=True)
        assert fb is not None, "admission already reserved the tokens"
        return reqs, chunks, fb

    def _prefill_launched(self) -> None:
        """A prefill forward is being launched (of a slot, a backlog, a refill, the side stream; a split or pieced slot's
        first part): the decoding requests' passes since the last one start anew (``_cut_stage``)."""
        self._stage_passes = 0

    def _launch_prefill(self, reqs: list[Req], chunks: list[int]) -> _InflightPrefill:
        """Launch one prefill forward and its sampling; ``_finish_prefill`` commits them."""
        reqs, chunks, fb = self._prefill_batch(reqs, chunks)
        self._prefill_launched()
        return self._sampled(reqs, chunks, self.runner.forward(fb))

    def _launch_pieces(self, reqs: list[Req], chunks: list[int]) -> _InflightPrefill:
        """Launch a refill slot's prefill (``PrefillKind.REFILL_SLOT``): where its forward runs eagerly over several
        loops, only its first piece (``ModelRunner.prefill_pieces``; ``_advance_pieces`` launches the others), else the
        whole forward and its sampling."""
        reqs, chunks, fb = self._prefill_batch(reqs, chunks)
        self._prefill_launched()
        parts = self.runner.prefill_pieces(fb)
        if parts is None:
            return self._sampled(reqs, chunks, self.runner.forward(fb))
        parts.launch()
        return _InflightPrefill(reqs, chunks, None, None, None, kind=Launch.PIECES, parts=parts)

    def _sampled(self, reqs: list[Req], chunks: list[int], logits: torch.Tensor, gen=None) -> _InflightPrefill:
        """The sampling of a launched prefill forward's ``logits``, launched: the prefill in flight. ``gen``: the
        sampler's generator state to draw from (a loop-split slot's sampled prompt, ``_launch_split``), the generator
        left where it was."""
        info = SamplingBatchInfo.from_params([r.sampling_params for r in reqs], self.runner.vocab_size, self.runner.device)
        sampler = self.runner.sampler
        if gen is None:
            ids, lps = sampler.sample(logits, info)
        else:
            assert tuple(logits.shape) == (len(reqs), self.runner.vocab_size), "the draw kept for it had this shape"
            after = sampler.generator.get_state()
            sampler.generator.set_state(gen)
            try:
                ids, lps = sampler.sample(logits, info)
            finally:
                sampler.generator.set_state(after)
        return _InflightPrefill(reqs, chunks, *self._to_host(ids, lps), ids=ids)

    def _launch_part(self, p: _InflightPrefill) -> _InflightPrefill:
        """Launch the next part of ``p``'s forward (``Launch.SPLIT`` / ``PIECES``); after the last one its sampling: the
        prefill in flight, which ``_finish_prefill`` commits."""
        logits = p.parts.launch()
        return p if logits is None else self._sampled(p.reqs, p.chunks, logits, p.gen)

    def _advance_pieces(self, p: _InflightPrefill) -> list[Req]:
        """A piece of a refill slot's forward is in flight (``PrefillKind.REFILL_SLOT``): launch the decode step the
        running requests are owed behind it, then the forward's next piece behind that step, and read the decode step
        back while the piece runs. The decoding requests thus wait for one piece at a time (a loop of the forward, its
        prelude in the first and its coda in the last), not for the whole forward; the forward's requests decode from
        the step after its last piece, which the next scheduler step commits as a slot's prefill. (``_advance_split``
        also runs a decode step between parts of a prefill, but that step is the one the slot owes, read back early
        so that the batches are those of a slot of one graph; these are steps of their own, read back as any.)"""
        self._owed = True
        self._chain_decode()
        step, self._inflight = self._inflight, None
        if step is not None:
            step.key = ()  # (its time from launch to end holds the piece's: not filed for late commit)
        self._inflight_prefill = self._launch_part(p)
        return self._resolve(step, None) if step is not None else []

    # ---------------------------------------------------- side-stream prefill
    def _feed_side(self):
        """Admit waiting requests one forward at a time and launch those the side stream
        takes. Returns the first admitted batch it does not take (a cache hit, a prompt
        without a captured prefill graph, a chunk of a long prompt), for a slot, or None. A long prompt being chunked
        goes on with nothing else waiting too: its next chunk must not wait for an arrival, nor for every decoding request to end."""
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
            # (its row was taken here, on the main stream, its slots are taken on the side stream: each pool makes a
            # stream wait only for releases still behind another stream's work, ``memory_pool``)
            self.runner.req_to_token_pool.wait_for(reqs[0].req_pool_idx, self._side)
            with torch.cuda.stream(self._side):
                p = self._launch_prefill(reqs, chunks)
            p.kind, p.left = Launch.SIDE, self.runner.graph_runner.prefill_cost(chunks[0])
            self._side_prefills.append(p)
            self.num_side_prefills += 1
            launched += 1
            self._evict_ahead(rows)
        return None

    def _evict_ahead(self, rows: list[int]) -> None:
        """Behind a prompt launched on the side stream, which took ``rows`` of each KV family: evict as many windowed rows
        (or pages) for the next one. Evicted when that one is admitted, they are ready for the side stream behind the
        running step only: once cached prefixes filled the pool, every prompt waited for the step (B200, Dory: first tokens
        4-7% later; TML, whose conv-state family is small, took rows still behind the step in 8 of 10 launches). At most a
        thirty-second of the pool, which costs a small pool (4-16 running requests) up to 3% more prompt tokens computed.
        (Family 0 keeps the running requests' future tokens free: ``_future``.)"""
        allocs = self.runner.allocators
        if len(allocs) > 1:
            heads = len(self.running) + len(self._ahead()) + 1
            self._ensure([0, *(a.page_size * heads + min(n, a.size // 32) for a, n in zip(allocs[1:], rows[1:]))])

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
        launched (interleaved prefill; or before a refill slot, ``_launch_slot``; between the parts of a slot's forward,
        ``_advance_split`` / ``_advance_pieces``); the prefilled requests join the step after it. Skipped when KV is
        short: the next decode step then retracts on the serial path. An owed step is never ended early (``_cut_stage``):
        the next scheduler step goes on with the slot in flight, or launches the decode step it owes, not a slot."""
        assert self._inflight is None and self._riding is None
        dec = [r for r in sort_by_depth(self.running) if not r.finished and self._continues(r, False)]
        if not dec:
            return
        plan, needs = self._step_plan(dec)
        if self._ensure(needs):
            self._decay_new_token_ratio()
            self._inflight = self._launch_step(dec, None, {}, plan)
            self._owed = False

    def _finish_prefill(self, p: _InflightPrefill) -> list[Req]:
        """Commit a launched prefill: wait for it (not for a decode step behind it)."""
        if p.done is not None:
            p.done.synchronize()
            if self._inflight is not None and p.kind is not Launch.SIDE:
                # (a prefill on the main stream) the decode step behind it starts now
                self._inflight.start = max(self._inflight.start, time.perf_counter())
        reqs, chunks = p.reqs, p.chunks
        filling = not self.running  # (this forward is a first fill's first: what is queued by its end is its batch)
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
            self._release(*finished)  # (one free per allocator for all of them)
        self._order_running()
        if filling:
            self._fill_mark = self._num_added
        if not self.running:
            self._first_ends = (0, 0)
        elif finished:
            # their prompt tokens, and the forward's fixed cost where nothing else was in it; in a first fill those of its batch
            # counted instead
            batch = self._fill_mark if self._first_fill() else 0
            costed = {id(r) for r in finished if r.order > batch}
            tokens, n = self._first_ends
            tokens += (self._forward_tokens(chunks) if len(costed) == len(reqs)
                       else sum(c for r, c in zip(reqs, chunks) if id(r) in costed))
            self._first_ends = (tokens, n + len(finished) - len(costed))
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
        self._first_ends = (0, 0)  # (called for every decode step)
        self._bound_fresh = False  # (what each request takes changed: ``_FutureRows`` may count it afresh)
        self.new_token_ratio = max(self.min_new_token_ratio, self.new_token_ratio - self.new_token_ratio_decay)

    def _run_decode(self, prefill=None) -> list[Req]:
        """One decode step or speculative round of the running requests. ``prefill``:
        (requests, tokens of each) admitted just now whose prompts the worker's round
        carries (``SpecWorker.folds_prefill``)."""
        first_ends = self._first_ends
        self._decay_new_token_ratio()
        reqs = sort_by_depth(self.running)
        if self._needs_stage(reqs):
            plan = self._stage_plan(reqs)
            if self._ensure(kv_needs(self.runner, reqs, plan.started)):
                return self._run_stage(reqs, plan)
            # not enough KV for every token: one token each, retracting until that fits; what is left may be the
            # requests of one depth at a token boundary (a sync step, below)
            ended = self._retract_until_fits(reqs)
            if ended:
                return ended
            if self._needs_stage(reqs):
                return self._run_stage(reqs, self._stage_plan(reqs, budget=1))
        # a worker that verifies by itself (several target forwards per round) hands back the
        # drafts with their logits; otherwise: propose, then one TARGET_VERIFY forward
        own = None
        if self.spec_worker is not None:
            own = (self.spec_worker.draft_and_verify(self, reqs) if prefill is None
                   else self.spec_worker.draft_and_verify(self, reqs, prefill))
        if prefill is not None:
            if own is None:  # no round this step (nothing to draft, KV short): a prefill forward as usual, and no decode step
                self._first_ends = first_ends
                self._owed = True
                return self._run_prefill(*prefill)
            finished = self._finish_decode(reqs, own[0], own[1], True)
            info = SamplingBatchInfo.from_params([r.sampling_params for r in prefill[0]], self.runner.vocab_size, self.runner.device)
            p = _InflightPrefill(*prefill, *self._to_host(*self.runner.sampler.sample(own[2], info)))
            return finished + self._finish_prefill(p)
        if own is not None:
            return self._finish_decode(reqs, own[0], own[1], True)
        drafts = self.spec_worker.propose(reqs) if self.spec_worker else [[] for _ in reqs]
        if not self._ensure(kv_needs(self.runner, reqs, [len(d) + 1 for d in drafts])):
            # Not enough KV: drop the drafts, then retract until one token each fits.
            ended = self._retract_until_fits(reqs)
            if ended:
                return ended
            drafts = [[] for _ in reqs]

        speculative = any(drafts)
        tokens = [[r.output_ids[-1], *d] for r, d in zip(reqs, drafts)]
        mode = ForwardMode.TARGET_VERIFY if speculative else ForwardMode.DECODE
        self._drop_stale_window_locks(reqs)
        fb = build_forward_batch(self.runner, mode, reqs, tokens, logits_mode="all" if speculative else "last")
        assert fb is not None
        # (a plain decode step's logits as the LM head made them: ``Sampler.sample`` widens them where it needs to)
        return self._finish_decode(reqs, drafts, self.runner.forward(fb, raw_logits=not speculative), speculative)

    def _retract_until_fits(self, reqs: list[Req]) -> list[Req]:
        """Retract requests of ``reqs`` (in place; they become the running list) until one more token each fits the
        KV pool. Returns the one request left if not even its token fits (it ends with what it has), else []."""
        while not self._ensure(kv_needs(self.runner, reqs, [1] * len(reqs))):
            part = self.chunked_req or self._ride
            if len(reqs) == 1 and part is not None:
                # not alone: a prompt computed in part holds rows too. It gives way (its budget was a guess: ``_expected``)
                self.chunked_req = self._ride = None
                self._retract(part)
                continue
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
        # admission was too optimistic: reserve more for the tokens still to come
        done = sum(len(r.output_ids) for r in reqs)
        budget = sum(len(r.output_ids) + self._remaining(r) for r in reqs) or 1
        self.new_token_ratio = min(1.0, max(self.new_token_ratio, (done + RETRACT_DECODE_STEPS * len(reqs)) / budget))
        self._bound = None  # (a larger ratio: what each request takes grew)
        return []

    def _needs_stage(self, reqs: list[Req]) -> bool:
        """Whether a decode step of ``reqs`` is a stage step (``depth_schedule="carry"``): unless every request is at a
        token boundary and they are of one depth (a sync step)."""
        if self.stage is None:
            return False
        return any(r.stage_phase for r in reqs) or any(r.num_loops != reqs[0].num_loops for r in reqs)

    def _cut_stage(self, step: _InflightDecode, s: int, prev: _InflightDecode | None = None,
                   resolved: list | None = None) -> bool:
        """Whether the stage step being launched (``step``) ends after its pass ``s``, the token boundary inside it that
        its launch has reached (``StagePlan.cut``): a request waits that the next scheduler step takes into a slot or
        onto the side stream (``_slot_waits``), and the decoding requests have run a cycle's passes (their deepest depth) since the last
        prefill forward, as a sync step gives them between two slots (``_stage_passes``). Asked for the steps
        ``_run_decode_overlap`` launches only: a step owed behind or between a slot's forwards (``_chain_decode``) goes
        on to the cycle's end. Beside the side stream a step runs the rest of the cycle, and a prompt waited for all of
        it, the step being launched too where it arrived during that launch (B200, TML, depths 1,1,1,1,5 at 8 / 14 / 22
        requests/s, two engines each: TTFT p50 1.29 / 1.26 / 1.12x of sync's; steps of one segment without the side
        stream gave 0.93 / 0.85 / 0.67x in another run, but end to end 35-60% longer). Slots one segment apart held the
        decoding requests back (end to end 3-6% longer at 22 requests/s and with depths 1-5 evenly); a cycle's passes
        between two prefills: TTFT p50 0.91 / 0.89 / 0.81x of sync's, end to end within 2% of whole steps'
        (docs/user_guide/loop_depth.md, serving).

        Where requests arrive while steps run (``arrival_hook``, late commit), the step in flight ``prev`` is resolved
        here, at the first boundary where the step may end, with the requests that arrive until it ends: what is
        launched before the boundary keeps the device busy meanwhile, and the step ends for a prompt that arrived while
        ``prev`` ran, not only for one there before. ``resolved`` takes ``prev``'s finished requests
        (``_run_decode_overlap`` returns them instead of resolving it)."""
        if self._stage_passes + s + 1 < max(r.num_loops for r in step.reqs):
            return False
        if (prev is not None and resolved is not None and not resolved and self._late and self.arrival_hook is not None
                and prev.done is not None and self._riding is None and not self._side_prefills):
            resolved.append(self._resolve(prev, step, waited=self._await(prev)))
        return self._slot_waits()

    def _await(self, step: _InflightDecode) -> bool:
        """Wait for the launched ``step`` to end, handing over the requests that arrive meanwhile (``arrival_hook``);
        True if it had not ended yet. (``_slot_waits`` hands over what arrived once more before deciding, so the hook
        here changes no decision: a server's intake of the arrivals runs while the device works, not after.)"""
        if step.done.query():
            return False
        while not step.done.query():
            self.arrival_hook()
            time.sleep(HOLD_POLL)
        return True

    def _slot_waits(self) -> bool:
        """Whether a request waits that the next scheduler step admits into a slot between two decode steps, the
        requests that arrived handed over first: an interleaved slot of one request (``_interleave_budget`` 0), or of a
        deeper queue that the refill gate lets in, with a running slot free and no decode step owed (``_decode_due``);
        where the next step feeds the side stream (``_feed_side``), any prompt it would admit, with fewer than
        ``SIDE_PREFILLS_AHEAD`` prefills in flight there. Not for the request that the last admission did not take (no
        room in the KV pool, the refill gate), nor for a backlog's (prefill first: its refills follow the gate)."""
        if self.arrival_hook is not None:
            self.arrival_hook()
        if (not self.waiting or self.waiting[0].order == self._refused or self.chunked_req is not None
                or self._auto_next() or self._decode_due()):
            return False
        free, budget = self._free_slots(), self._interleave_budget()
        if self._side is not None and len(self.running) <= self.args.prefill_side_max_running:
            # the next step feeds the side stream (``_feed_side``): a fresh prompt that a prefill graph covers starts there,
            # beside what is queued on the main stream; a cache hit, a prompt beyond the largest prefill graph or one with
            # images takes a slot. Either way the step ends here: the rest of a cycle queued ahead of a side prefill ran
            # beside it for all of it (TML, B200, carry, 1024-token prompts of depth 1 at 8 / 14 requests/s: 10.1 / 13.3 ms
            # median against 7.7 alone, now 9.8 / 10.1; TTFT p50 -12 / -22%, end to end within 2%)
            return free > 0 and budget is not None and len(self._side_prefills) < SIDE_PREFILLS_AHEAD
        return free > 0 and (budget == 0 or (budget is not None
                                             and self._gate.goes_on(free, len(self.waiting), self.refill_min)))

    def _step_plan(self, reqs: list[Req], pending: list[int] | None = None):
        """The decode step of ``reqs`` (each with ``pending`` tokens in flight): its stage plan (None: a sync step)
        and the KV rows it needs per family (``kv_needs``)."""
        plan = self._stage_plan(reqs, pending) if self._needs_stage(reqs) else None
        return plan, kv_needs(self.runner, reqs, [1] * len(reqs) if plan is None else plan.started)

    def _launch_step(self, reqs: list[Req], prev: _InflightDecode | None, slot_in_prev: dict, plan, fresh=None,
                     gated: list | None = None, join=(), cut=None) -> _InflightDecode:
        """Launch the decode step of ``_step_plan``: a sync step (``_launch_decode``, which may carry a prompt or join
        side-stream prefills) or the stage step ``plan`` (``_launch_stage``, ``cut``), which carries neither."""
        if plan is None:
            return self._launch_decode(reqs, prev, slot_in_prev, fresh, gated, join)
        assert fresh is None and not join, "a prompt rides, or a side prefill joins, in sync steps only"
        return self._launch_stage(reqs, prev, slot_in_prev, plan, cut)

    def _stage_plan(self, reqs: list[Req], pending: list[int] | None = None, budget: int | None = None):
        """The stage step of ``reqs`` (``plan_step``), each ending at most what it may still generate after its
        ``pending`` tokens in flight (or ``budget``; a finished request that rides, ``_end_riding``: one token, which is
        dropped. What it kept of its output does not count the rows its steps took, so what it may still generate could
        run past the context), from the pass it is at (``Req.stage_phase``, of its last step
        launched): the next segment of the boundaries' cycle (``CarryCycle``), so that a request's tokens reach the
        caller when they end and a prompt waits for one segment at most; the rest of the cycle where the batch's depths
        use the side stream (it overlaps the boundaries inside a step), which ends at its next boundary for a prompt that
        a slot takes (``_cut_stage``)."""
        pending = pending or [0] * len(reqs)
        depths = [r.num_loops for r in reqs]
        segments, lag = self._cycle.step(depths)
        return plan_step(depths, [r.stage_phase for r in reqs],
                         [budget or (1 if r.finished else self._remaining(r) - n) for r, n in zip(reqs, pending)],
                         segments, lag)

    def _stage_forward(self, reqs: list[Req], plan, inputs: torch.Tensor, info: SamplingBatchInfo, cut=None):
        """The forward of the stage step ``plan`` of ``reqs`` from ``inputs`` (device: each request's input token),
        launched: KV rows for the tokens it starts, then its passes (``StageRunner.step``; ``cut``: whether it ends at a
        token boundary inside it, ``StagePlan.cut``, the rows of the tokens it then did not start given back). Each
        request's KV and pass counter advance to after the step (its tokens committed when it is resolved, unless a stop
        token ends it there: ``_release``); the next step starts where it ends in the cycle. Returns its tokens and
        log-probabilities, [B, n_passes] each on the device, and the plan run."""
        self._drop_stale_window_locks(reqs)
        base = [stage_rows_end(r) for r in reqs]
        alloc_stage_rows(self.runner, reqs, plan.started)
        ids, lps, ran = self.stage.step(plan, [r.req_pool_idx for r in reqs], base, inputs,
                                        [r.sampling_params for r in reqs], info, cut)
        self._stage_passes += ran.n_passes
        if ran is not plan:
            self.num_stage_cuts += 1
            free_unstarted_rows(self.runner, reqs, [b + n for b, n in zip(base, ran.started)],
                                [b + n for b, n in zip(base, plan.started)])
        for r, b, n, k, phase in zip(reqs, base, ran.started, ran.emitted, ran.phase_end):
            r.kv_committed_len += k
            r.stage_phase = phase
            assert stage_rows_end(r) == b + n  # (the rows it owned, and those of the tokens it started)
        self._cycle.advance([r.num_loops for r in reqs], ran.n_passes)
        return ids, lps, ran

    def _launch_stage(self, reqs: list[Req], prev: _InflightDecode | None, slot_in_prev: dict, plan,
                      cut=None) -> _InflightDecode:
        """Launch the stage step ``plan`` of ``reqs`` in the decode pipeline (``_resolve`` commits it): the requests of
        the step in flight take their inputs from it, on the device. ``cut(step, s)``: asked at each token boundary inside
        the step (``StagePlan.cuts``) with the step being launched (its requests known, its tokens not yet) and the
        boundary's pass; True ends the step there (``_cut_stage``). The time spent in it (waiting for the step ahead)
        is not the launch's (``_timed``)."""
        runner = self.runner
        t_launch = time.perf_counter()
        inputs = h2d([0 if id(r) in slot_in_prev else r.output_ids[-1] for r in reqs], torch.int64, runner.device)
        self._inputs_in_flight(inputs, reqs, prev, slot_in_prev)
        same = prev is not None and len(prev.reqs) == len(reqs) and all(a is b for a, b in zip(prev.reqs, reqs))
        info = prev.info if same else SamplingBatchInfo.from_params([r.sampling_params for r in reqs], runner.vocab_size,
                                                                     runner.device)
        step = _InflightDecode(reqs, None, None, None, None, info)
        asked = [0.0]  # (host time in ``cut``)

        def ask(s: int) -> bool:
            t = time.perf_counter()
            try:
                return cut(step, s)
            finally:
                asked[0] += time.perf_counter() - t

        ids, lps, plan = self._stage_forward(reqs, plan, inputs, info, ask if cut is not None else None)
        # (each request's last token: of those it ends in the step, else its input, the one before; a step of one
        # segment ends none for a request in the middle of a token or at a boundary it waits at)
        emitted = h2d(plan.emitted, torch.int64, ids.device)
        step.ids = torch.where(emitted > 0, ids.gather(1, (emitted - 1).clamp(min=0)[:, None])[:, 0], inputs)
        step.ids_host, step.lps_host, step.done = self._to_host(ids, lps if info.need_logprobs else None)
        step.key = (("s", runner.graph_runner.decode_bucket(len(reqs)) if runner.graph_runner is not None else len(reqs),
                     plan.n_passes) if not self._side_prefills else ())  # (beside a side-stream prefill: not its time alone)
        step.emitted = plan.emitted
        return self._timed(step, t_launch, time.perf_counter() - t_launch - asked[0])

    def _run_stage(self, reqs: list[Req], plan) -> list[Req]:
        """The stage step ``plan`` of ``reqs`` (sorted by depth; ``loop/stage.py``; its KV made room for) on the serial
        path: the pipeline's step (``_launch_stage``), resolved at once. Each request ends the tokens the step's passes
        give its depth, at most what it may still generate; committed as speculative tokens are (a stop token or EOS
        ends a request's commit early, its later tokens dropped)."""
        self.running = list(reqs)  # (in depth order, as the serial decode step leaves them)
        step = self._launch_stage(reqs, None, {}, plan)
        step.key = ()  # (its time is not filed for late commit, as a serial decode step's is not)
        return self._resolve(step, None)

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
        resolved = []  # (the step in flight's finished requests, where the launch of a stage step resolved it: ``_cut_stage``)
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
                    if (not r.finished or id(r) in riding)
                    and self._continues(r, (prev.pending(slot_in_prev[id(r)]) if id(r) in slot_in_prev else 0)
                                        + (id(r) in first))]
            if fresh is not None:
                new, off = fresh[0][0], fresh[1][0]
                carried = self._mixed.can_carry(off, reqs, new) and not self._needs_stage(reqs)
                if not carried or not self._ensure(kv_needs(self.runner, [new, *reqs], [off] + [1] * len(reqs))):
                    finished = self.flush()
                    if carried and self.running:
                        # KV is short for the chunk and a step: the serial path retracts a request (this prompt,
                        # if only one other is left), and the prompt rides on with the next step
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
                    self._owed = True
                    return finished + self._run_prefill([new], [rest])
            nxt = None
            if fresh is not None and not reqs:
                # the decoding requests ended with the step in flight: the chunk goes on in the
                # pipeline, from the mixed graph with no decode rows (a prefill behind a prefix)
                nxt = self._launch_decode(reqs, prev, slot_in_prev, fresh)
            elif reqs:
                gated = self._decode_gate(prev, len(reqs)) if self._side_prefills else []
                # (a stage step takes no side prefill's request: ``_launch_step``)
                join = self._join_side(gated) if gated and fresh is None and not self._needs_stage(reqs) else []
                if join:
                    batch = sort_by_depth(reqs + [p.reqs[0] for p in join])
                    if not self._needs_stage(batch) and self._ensure(kv_needs(self.runner, batch, [1] * len(batch))):
                        reqs = batch
                    else:
                        self._unjoin_side(join)
                        join = []
                plan, needs = self._step_plan(reqs, [prev.pending(slot_in_prev[id(r)]) if id(r) in slot_in_prev
                                                     else 0 for r in reqs])
                if not self._ensure(needs):
                    # KV is short: settle what is in flight, then let the serial path retract
                    finished = self.flush()
                    return finished + (self._run_decode() if self.running else [])
                nxt = self._launch_step(reqs, prev, slot_in_prev, plan, fresh, gated, join,
                                        cut=lambda step, s: self._cut_stage(step, s, prev, resolved))
            if self._riding is not None:
                self._end_riding(nxt)
        if prev is not None and self._side_prefills and not self._decode_first(prev):
            # a side-stream prefill ended first: its token goes back now, the decode step's
            # with the next call (which resolves ``prev``: the launch did not, ``_cut_stage`` resolves it only without
            # side-stream prefills, and nothing between there and here launches one)
            assert not resolved, "the step in flight would be resolved twice"
            self._early = (prev, nxt)
            return self._poll_side()[0]
        if resolved:
            finished = resolved[0]
        else:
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
        assert fb is not None, "_ensure made room"
        self._inputs_in_flight(fb.input_ids, reqs, prev, slot_in_prev, off)
        for i, r in enumerate(reqs):
            if id(r) in joining:  # its first token, sampled behind its prefill on the side stream
                fb.input_ids[off + i : off + i + 1].copy_(joining[id(r)].ids)
        for r in reqs:
            r.kv_committed_len += 1  # this step writes its input token's KV
        if self.stage is not None and reqs:
            self._stage_passes += max(r.num_loops for r in reqs)  # (a sync step: a cycle's passes, ``_cut_stage``)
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

    def _inputs_in_flight(self, inputs: torch.Tensor, reqs: list[Req], prev: _InflightDecode | None, slot_in_prev: dict,
                          off: int = 0) -> None:
        """A step launched before the step in flight ``prev`` is committed: the inputs of its requests that ``prev``
        holds are the last tokens ``prev`` samples for them (``prev.ids``, on the device), written into ``inputs`` at
        their rows (plus ``off``: a mixed step's prompt tokens come first)."""
        if not slot_in_prev:
            return
        rows = [i for i, r in enumerate(reqs) if id(r) in slot_in_prev]
        src = [slot_in_prev[id(reqs[i])] for i in rows]
        if not off and len(rows) == len(reqs) == len(prev.reqs) and src == rows:
            inputs.copy_(prev.ids)
        else:
            dev = self.runner.device
            inputs[h2d([off + i for i in rows], torch.int64, dev)] = prev.ids[h2d(src, torch.int64, dev)]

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

    def _resolve(self, step: _InflightDecode, nxt: _InflightDecode | None, riding: bool = False,
                 waited: bool | None = None) -> list[Req]:
        """Commit ``step``'s tokens. A request that finishes here while it is part of the
        already launched ``nxt`` (or being launched: ``_cut_stage``) keeps its memory until ``nxt`` is resolved.
        ``riding``: read back before the next decode step is launched (a loop-split slot): the requests that
        finish here stay running until then (``_riding``, ``_end_riding``). ``waited``: whether the host waited for it to
        end (``_await``; None: found here)."""
        if step.done is not None:
            waited = not step.done.query() if waited is None else waited
            step.done.synchronize()
            self._observe(step, waited, nxt)
        ids, lps = step.ids_host.tolist(), step.lps_host.tolist()
        in_next = {id(r) for r in nxt.reqs} if nxt is not None else set()
        finished = []
        # the first tokens of the requests that joined this step come before its tokens (the
        # prefills ended before it ran; they are committed oldest first)
        while any(p in self._side_prefills for p in step.joined):
            finished += self._finish_prefill(self._side_prefills.popleft())
        for slot, (req, row_ids, row_lps) in enumerate(zip(step.reqs, ids, lps)):
            if step.partial and slot == 0:
                continue  # row 0: an earlier chunk of a prompt, no token yet
            if req.finished:  # stopped before this step ran; its tokens are discarded
                if id(req) not in in_next:  # (a request that joined may be in the next step as well)
                    self._release(req)
                continue
            # (a stage step: the row's tokens, up to the first that ends the request)
            toks = [(row_ids, row_lps)] if step.emitted is None else zip(row_ids[: step.emitted[slot]], row_lps)
            for tok, lp in toks:
                req.output_ids.append(int(tok))
                if req.sampling_params.return_logprob:
                    req.output_logprobs.append(float(lp))
                req.check_finished(self.eos_token_ids, self.runner.max_context_len)
                if req.finished:
                    break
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
        if p is not None and p.kind is Launch.AFTER_SPLIT:
            # (a loop-split slot's second half: committed before the decode step between the halves is settled, as
            # the prefill is before the decode step chained behind it without the split)
            self._inflight_prefill, self._slot_left, self._owed = None, 0, False
            finished = self._finish_prefill(p)
        finished += self._flush_decode()
        if self._inflight_backlog is not None:
            p, self._inflight_backlog = self._inflight_backlog, None
            finished += self._finish_prefill(p)
        if self._inflight_prefill is not None:
            p, self._inflight_prefill = self._inflight_prefill, None
            self._owed, self._slot_left = True, 0
            while p.parts is not None:  # (parts of its forward left: one right behind the other)
                p = self._launch_part(p)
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

    def cut(self, req: Req) -> bool:
        """Let the running request ``req`` end at its next token, committed with the work in flight, instead of a flush
        (``abort``: a client gone, a stop string matched on the front): its budget becomes one token past its committed
        ones, and it ends the way any request that reaches its budget ends. Its next token is the one a step in flight
        ends for it (a stage step that ends several: the first, the others dropped as after a stop token), else the
        one in progress (a stage step in the middle of its token: the next steps run its passes up to it, at most its
        depth's), else the one its next step computes; for a request whose prefill is in flight, or whose prompt
        rides in mixed steps, its first token. With sync steps that is the one token in flight, so a batch of one
        depth is cut as with ``depth_schedule="sync"``, bit for bit. False where no cut is defined, for ``abort``:
        serial decoding (nothing in flight to end with) and a prompt mid-way through a chunked prefill (its first
        token is chunks away)."""
        if not self.overlap or req is self.chunked_req:
            return False
        p = req.sampling_params
        p.max_new_tokens = min(p.max_new_tokens, len(req.output_ids) + 1)
        return True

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

    def dequeue(self, reqs: list[Req]) -> list[Req]:
        """Take those of ``reqs`` that wait, in either queue, out of it (they hold nothing): one pass over each queue (a
        removal each cost a pass, with dataclass comparisons: 5,000 aborts in a queue of 10,000 held the loop for 3.5 s,
        CPU). Returns them."""
        ids = {id(r) for r in reqs}
        found = [r for q in (self.waiting, self.auto_waiting) for r in q if id(r) in ids]
        if found:
            self.waiting = deque(r for r in self.waiting if id(r) not in ids)
            self.auto_waiting = deque(r for r in self.auto_waiting if id(r) not in ids)
        return found

    @whole
    def _stop(self, reqs: list[Req]) -> None:
        stop = {id(r) for r in reqs if not r.finished}
        self.flush()
        self.dequeue([r for r in reqs if id(r) in stop])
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

    def drop_blocked(self) -> Req | None:
        """After ``CannotSchedule``: take the request that stops the others out of the engine and return it (None: there
        is none). The prompt being computed in chunks, if its next one does not fit though nothing else runs, else the head
        of the queue, which needs more KV than the pools hold."""
        req = self.chunked_req
        if req is not None:
            self.chunked_req = None
            self._release(req)
        elif self.waiting or self.auto_waiting:
            req = (self.auto_waiting if self._auto_first() else self.waiting).popleft()
        return req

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
        if self.stage is not None and self.stage.graphs is not None:
            self.stage.graphs.leave_side_stream()
        self.tree_cache.clear()
        for pool in (self.runner.req_to_token_pool, *self.runner.allocators):
            pool.clear()
        zero_lane_scratch(devices)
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
