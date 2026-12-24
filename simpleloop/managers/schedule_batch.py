"""Request state and batch assembly (cf. SGLang ``schedule_batch.py``)."""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Any

import torch

from simpleloop.managers.io_struct import SamplingParams
from simpleloop.mem_cache import state_rows
from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode
from simpleloop.utils.device import h2d


@dataclass
class Req:
    rid: str
    origin_input_ids: list[int]
    sampling_params: SamplingParams
    num_loops: int
    kv_policy: str
    output_ids: list[int] = field(default_factory=list)
    output_logprobs: list[float] = field(default_factory=list)
    # images of the prompt (``multimodal.ImageItem``, placed: their placeholders in
    # origin_input_ids carry each image's pseudo id); None for a text prompt
    mm_items: list | None = field(default=None, repr=False, compare=False)

    # memory state
    req_pool_idx: int | None = None
    kv_committed_len: int = 0  # leading tokens of fill_ids whose KV is in the row
    prefix_indices: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.int64))
    last_node: Any = None
    cached_prefix_len: int = 0  # prompt tokens served from the prefix cache (stats)
    # page_size > 1: page ids backing positions [0, len(kv_pages) * P), host side; the
    # first len(prefix_indices) // P are shared prefix-cache pages, the rest are owned
    kv_pages: list[int] = field(default_factory=list)
    # Windowed KV families g >= 1 (entry 0 unused; empty for one-family layouts): the rows
    # this request owns start at position win_start[g] (earlier ones were freed once out
    # of the window, or belong to the prefix cache); a paged family's owned pages back the
    # logical pages win_start[g] // P onward; win_locks[g] is the prefix-cache lock taken
    # on the cached rows the request's first window reads (radix cache).
    win_start: list[int] = field(default_factory=list)
    win_pages: list[list[int]] = field(default_factory=list)
    win_locks: list = field(default_factory=list)
    # Sparse prefill forwards (``mem_cache/state_rows.py``): spans (start, end) of positions whose rows
    # of the state-only families this request wrote only at checkpoints and at the span's last
    # ``window`` positions; kept while the request still owns rows of a span's body.
    state_sparse: list[tuple[int, int]] = field(default_factory=list)

    finished_reason: str | None = None
    spec_verify_steps: int = 0
    spec_accepted_tokens: int = 0
    spec_draft_blocks: int = 0  # drafter passes (LFlash: several blocks per verified window)
    # (token count, chained hashes of the leading blocks): the scheduler's in-batch prefix
    # sharing test, kept while the tokens are unchanged (a waiting request is tested each round)
    prefix_chain: tuple | None = field(default=None, repr=False, compare=False)
    # chained hashes of the prompt's leading blocks: the scheduler's decode-batch order
    # (requests sharing a prompt prefix next to each other)
    prefix_key: tuple | None = field(default=None, repr=False, compare=False)
    # queued while nothing was decoding (an offline batch, a first request): prefilled back
    # to back with the others; interleaved prefill is for requests that arrive while
    # others decode (set by Scheduler.add_request)
    backlog: bool = field(default=False, repr=False, compare=False)
    # one of several requests whose outputs reach the caller together (``Engine.generate`` with a list): no first
    # token is seen before the last request ends, so forwards of such prompts fill up to ``chunked_prefill_size``
    # (``prefill_pack_tokens`` keeps first tokens early for requests whose tokens are handed out as they come)
    returns_together: bool = field(default=False, repr=False, compare=False)
    # num_loops="auto": the depth head chooses ``num_loops`` after the first pass over the prompt
    # (``num_loops`` holds the deepest choice until then); ``depth_scores`` are the head's
    # continue-scores once it has decided (``Scheduler._run_auto``)
    auto_depth: bool = False
    depth_scores: list[float] | None = None

    @property
    def depth_pending(self) -> bool:
        """An automatic depth not decided yet."""
        return self.auto_depth and self.depth_scores is None

    @property
    def fill_ids(self) -> list[int]:
        return self.origin_input_ids + self.output_ids

    @property
    def fill_len(self) -> int:
        """``len(fill_ids)`` without building the list (the scheduler asks it of every running request per round)."""
        return len(self.origin_input_ids) + len(self.output_ids)

    @property
    def cache_namespace(self) -> tuple:
        return (self.kv_policy, self.num_loops)

    @property
    def finished(self) -> bool:
        return self.finished_reason is not None

    def loop_schedule(self) -> dict:
        """The result's record of what produced its tokens: depth and KV policy (an RL learner recomputes a
        rollout's log-probabilities at the same depth); with ``num_loops="auto"`` the depth head's
        continue-scores too (depths k_min .. K-1)."""
        out = {"num_loops": self.num_loops, "kv_policy": self.kv_policy}
        if self.auto_depth:
            out["auto"] = {"scores": [round(float(x), 5) for x in self.depth_scores or []]}
        return out

    def check_finished(self, eos_ids: set[int], max_context_len: int) -> None:
        if self.finished or not self.output_ids:
            return
        last = self.output_ids[-1]
        p = self.sampling_params
        if not p.ignore_eos and last in eos_ids:
            self.finished_reason = "stop"
        elif p.stop_token_ids and last in p.stop_token_ids:
            self.finished_reason = "stop"
        elif len(self.output_ids) >= p.max_new_tokens:
            self.finished_reason = "length"
        elif len(self.origin_input_ids) + len(self.output_ids) >= max_context_len:  # len(fill_ids), no list built
            self.finished_reason = "length"

    def reset_memory_state(self) -> None:
        self.req_pool_idx = None
        self.kv_committed_len = 0
        self.prefix_indices = torch.empty(0, dtype=torch.int64)
        self.last_node = None
        self.kv_pages = []
        self.win_start = []
        self.win_pages = []
        self.win_locks = []
        self.state_sparse = []


def request_depth(runner, num_loops: int | str | None) -> tuple[int, bool]:
    """``(num_loops, auto)`` of a request that asks for ``num_loops`` (an int, ``"auto"``, or None: the engine's
    default). An automatic depth holds the depth head's deepest choice until the head decides."""
    if num_loops == "auto" or (num_loops is None and runner.default_auto):
        head = runner.depth_head
        if head is None:
            raise ValueError("num_loops='auto' needs a depth head (the checkpoint's loop_config.depth_head, or "
                             "--depth-head)")
        return min(head.cfg.max_loops, runner.max_loops), True
    # (None alone is the default: a 0 is refused by ``Scheduler.check_request``, not run at the default depth)
    return (runner.default_loops if num_loops is None else num_loops), False


def sort_by_depth(items: list, key=lambda x: x) -> list:
    """Stable sort by non-increasing depth (the order ForwardBatch requires)."""
    return sorted(items, key=lambda it: -key(it).num_loops)


def init_window_state(runner, req: Req, prefix_len: int) -> None:
    """A request starts owning windowed rows at the end of its cached prefix."""
    n = len(runner.allocators)
    req.win_start = [0] + [prefix_len] * (n - 1)
    req.win_pages = [[] for _ in range(n)]
    req.win_locks = [None] * n


def _win_trim(runner, g: int, req: Req, first_query: int) -> tuple[int, int] | None:
    """Free ``req``'s rows of windowed family ``g`` that no query from position
    ``first_query`` on reads; return the freed position range (page size 1: the caller
    frees the rows, gathered for the whole batch)."""
    w = runner.families[g].window
    alloc = runner.allocators[g]
    a, upto = req.win_start[g], first_query - w + 1
    if upto <= a:
        return None
    p = alloc.page_size
    if p == 1:
        req.win_start[g] = upto
        return a, upto
    n_pages = upto // p - a // p  # owned pages lying entirely below ``upto``
    if n_pages <= 0:
        return None
    alloc.free_pages(req.win_pages[g][:n_pages])
    del req.win_pages[g][:n_pages]
    req.win_start[g] = a + n_pages * p
    return None


def trim_windows(runner, reqs: list[Req], first_queries: list[int]) -> None:
    """Return windowed rows that left every request's window to their allocators (of a sparse
    span, the rows it holds: ``state_rows.owned_positions``)."""
    ckpt = getattr(runner, "state_ckpt", None)
    for g in range(1, len(runner.allocators)):
        rows, pos = [], []
        for r, q in zip(reqs, first_queries):
            rng = _win_trim(runner, g, r, q)
            if rng is None:
                continue
            a, b = rng
            p = state_rows.owned_positions(ckpt, r, g, a, b)
            if p is None:
                p = torch.arange(a, b, dtype=torch.int64)
            if p.numel():
                rows.append(torch.full((p.numel(),), r.req_pool_idx, dtype=torch.int64))
                pos.append(p)
        if rows:
            idx = h2d(torch.stack([torch.cat(rows), torch.cat(pos)]), torch.int64, runner.device)
            runner.allocators[g].free(runner.req_to_token_pool.tables[g][idx[0], idx[1]])
    if ckpt is not None:
        for r in reqs:
            if r.state_sparse:
                state_rows.prune(ckpt, r)


def sparse_forward(runner, mode: ForwardMode, total: int, sparse: bool) -> bool:
    """Whether a forward of ``total`` tokens writes the state-only families' rows at checkpoints only
    (``state_rows``): a scheduler prefill forward (``sparse``) longer than the rule's dense size."""
    ckpt = getattr(runner, "state_ckpt", None)
    if ckpt is None or mode != ForwardMode.EXTEND:
        return False
    return (sparse or ckpt.always) and ckpt.sparse(total)  # (``always``: whoever builds it)


def kv_needs(runner, reqs: list[Req], new_lens: list[int], sparse: bool = False) -> list[int]:
    """Allocator rows per KV family that appending ``new_lens[i]`` tokens to ``reqs[i]``
    takes, net of the windowed rows the same step frees. ``sparse``: a scheduler prefill forward
    of exactly these requests and tokens (``build_forward_batch(sparse=True)``)."""
    needs = [kv_slots_needed(runner.allocators[0], reqs, new_lens)]
    ckpt = getattr(runner, "state_ckpt", None)
    sparse = sparse_forward(runner, ForwardMode.EXTEND, sum(new_lens), sparse)
    for g in range(1, len(runner.allocators)):
        w = runner.families[g].window
        p = runner.allocators[g].page_size
        total = 0
        for r, n in zip(reqs, new_lens):
            s = r.kv_committed_len
            a = r.win_start[g] if r.win_start else s
            upto = s - w + 1
            if p == 1:
                new = ckpt.segment_rows(g, s, n) if sparse and g in ckpt.windows else n
                total += new - state_rows.owned_count(ckpt, r, g, a, upto)
            else:
                first = a // p
                end = first + (len(r.win_pages[g]) if r.win_pages else 0)
                total += (max(0, (s + n - 1) // p + 1 - end) - max(0, upto // p - first)) * p
        needs.append(max(0, total))
    return needs


def free_rows_past(runner, req: Req, keep: int) -> None:
    """Give back the rows of positions [keep, ``req.kv_committed_len``) that ``req`` owns in every family (a windowed
    family's from ``win_start`` on: rows before it went back as they left the window) and leave it with ``keep`` committed
    rows. Pages past them (page size above 1) go back with the request's others (``cache_finished_reqs``)."""
    end = req.kv_committed_len
    for g, alloc in enumerate(runner.allocators):
        start = max(keep, req.win_start[g]) if g and req.win_start else keep
        if end > start and alloc.page_size == 1:
            alloc.free(runner.req_to_token_pool.tables[g][req.req_pool_idx, start:end].clone())
    req.kv_committed_len = min(end, keep)


def kv_slots_needed(allocator, reqs: list[Req], new_lens: list[int]) -> int:
    """Allocator slots that appending ``new_lens[i]`` tokens to ``reqs[i]`` consumes
    (tokens with page size 1; whole new pages otherwise)."""
    p = allocator.page_size
    if p == 1:
        return sum(new_lens)
    pages = sum(max(0, -(-(r.kv_committed_len + n) // p) - len(r.kv_pages)) for r, n in zip(reqs, new_lens))
    return pages * p


def _paged_locs(allocator, reqs: list[Req], new_tokens: list[list[int]]) -> torch.Tensor | None:
    """Grow each request's pages to cover its new positions; return their slots (host)."""
    p = allocator.page_size
    grabbed = []
    for req, toks in zip(reqs, new_tokens):
        need = -(-(req.kv_committed_len + len(toks)) // p) - len(req.kv_pages)
        if need > 0:
            pages = allocator.alloc_pages(need)
            if pages is None:  # roll back this call's pages
                for r, ps in grabbed:
                    del r.kv_pages[len(r.kv_pages) - len(ps) :]
                    allocator.free_pages(ps)
                return None
            req.kv_pages.extend(pages)
            grabbed.append((req, pages))
    if all(len(t) == 1 for t in new_tokens):
        # a decode batch: one slot per request, as Python ints and one tensor (a tensor per request cost the host
        # ~3 us each, 0.7 ms per step at 256 requests)
        return torch.tensor([r.kv_pages[r.kv_committed_len // p] * p + r.kv_committed_len % p for r in reqs],
                            dtype=torch.int64)
    parts = []
    lane = torch.arange(p, dtype=torch.int64)
    for req, toks in zip(reqs, new_tokens):
        start, n = req.kv_committed_len, len(toks)
        if n == 1:
            parts.append(torch.tensor([req.kv_pages[start // p] * p + start % p], dtype=torch.int64))
        else:
            first, last = start // p, (start + n - 1) // p
            slots = (torch.tensor(req.kv_pages[first : last + 1], dtype=torch.int64)[:, None] * p + lane).reshape(-1)
            parts.append(slots[start - first * p : start - first * p + n])
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)


def release_req_kv(runner, req: Req, loc: torch.Tensor, fb: ForwardBatch | None = None) -> None:
    """Free a request's KV outside the scheduler (oracles, probes, scorers): ``loc`` with page
    size 1, its pages otherwise (``fb``: the batch that allocated it, for windowed rows). Of a
    batch of several requests, only ``req``'s own windowed rows go back: call it once per request."""
    if runner.token_allocator.page_size == 1:
        runner.token_allocator.free(loc)
    else:
        runner.token_allocator.free_pages(req.kv_pages)
        req.kv_pages = []
    span = None
    if len(runner.allocators) > 1 and fb.batch_size > 1:  # (one request: every row of the batch is its own)
        i = fb.req_pool_indices.index(req.req_pool_idx)
        span = (sum(fb.extend_lens[:i]), fb.extend_lens[i])
    for g in range(1, len(runner.allocators)):
        if runner.allocators[g].page_size == 1:
            if span is None:
                runner.allocators[g].free(fb.sparse_rows.get(g, fb.out_cache_locs[g]))
            else:
                rows = fb.out_cache_locs[g][span[0] : span[0] + span[1]]
                if g in fb.sparse_rows:  # each token's row, the dummy row 0 for the tokens that keep none
                    rows = rows[rows != 0]
                runner.allocators[g].free(rows)
        else:
            runner.allocators[g].free_pages(req.win_pages[g])
            req.win_pages[g] = []


def _paged_win_locs(alloc, g: int, reqs: list[Req], new_tokens: list[list[int]]):
    """Paged windowed family ``g``: grow each request's owned pages over its new positions;
    return their rows (host), or None (pages of this call returned)."""
    p = alloc.page_size
    grabbed = []
    for req, toks in zip(reqs, new_tokens):
        first = req.win_start[g] // p
        need = (req.kv_committed_len + len(toks) - 1) // p + 1 - (first + len(req.win_pages[g]))
        if need > 0:
            pages = alloc.alloc_pages(need)
            if pages is None:
                for r, ps in grabbed:
                    del r.win_pages[g][len(r.win_pages[g]) - len(ps):]
                    alloc.free_pages(ps)
                return None
            req.win_pages[g].extend(pages)
            grabbed.append((req, pages))
    if all(len(t) == 1 for t in new_tokens):
        # a decode batch: the slot of position s is page (s // p - win_start // p) of the owned ones, lane s % p; Python
        # ints and one tensor (four tensor ops per request cost 3 ms per step at 256 requests: Dory's decode steps)
        return torch.tensor([r.win_pages[g][r.kv_committed_len // p - r.win_start[g] // p] * p + r.kv_committed_len % p
                             for r in reqs], dtype=torch.int64)
    parts = []
    lane = torch.arange(p, dtype=torch.int64)
    for req, toks in zip(reqs, new_tokens):
        start, n = req.kv_committed_len, len(toks)
        base = req.win_start[g] // p
        first, last = start // p - base, (start + n - 1) // p - base
        slots = (torch.tensor(req.win_pages[g][first : last + 1], dtype=torch.int64)[:, None] * p + lane).reshape(-1)
        off = start - (first + base) * p
        parts.append(slots[off : off + n])
    return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)


def release_tail(runner, req: Req, keep_end: int, alloc_end: int) -> None:
    """Give back the rows a request holds for positions ``[keep_end, alloc_end)``, its
    newest ones (page size 1), or the pages lying wholly past ``keep_end`` (paged): the
    rejected tail of a speculative block. Layouts with one KV family (the scheduler's
    commit handles windowed families)."""
    assert len(runner.allocators) == 1, "windowed KV families release their rows at commit"
    alloc = runner.token_allocator
    if alloc.page_size == 1:
        if alloc_end > keep_end:
            alloc.free(runner.req_to_token_pool.req_to_token[req.req_pool_idx, keep_end:alloc_end].clone())
    else:
        n_pages = -(-keep_end // alloc.page_size)
        alloc.free_pages(req.kv_pages[n_pages:])
        del req.kv_pages[n_pages:]


def forward_batch_over(
    runner,
    mode: ForwardMode,
    reqs: list[Req],
    starts: list[int],
    tokens: list[list[int]],
    logits_mode: str = "all",
) -> ForwardBatch:
    """A batch over positions ``[starts[i], starts[i] + len(tokens[i]))`` of each request
    whose rows are allocated already (written by earlier loops of the same tokens, see
    ``LoopRunner.run_loops``): nothing is allocated and ``kv_committed_len`` is not read."""
    assert len(runner.allocators) == 1, "loop-range forwards are limited to one KV family"
    input_ids, positions, row_ids, seq_lens, extend_lens = [], [], [], [], []
    for req, start, toks in zip(reqs, starts, tokens):
        n = len(toks)
        input_ids.extend(toks)
        positions.extend(range(start, start + n))
        row_ids.extend([req.req_pool_idx] * n)
        seq_lens.append(start + n)
        extend_lens.append(n)
    total = len(input_ids)
    pad = total & 1  # even rows: 16-byte aligned views (see build_forward_batch)
    packed = h2d([input_ids + [0] * pad, positions + [0] * pad, row_ids + [0] * pad], torch.int64, runner.device)[:, :total]
    return ForwardBatch(
        forward_mode=mode,
        input_ids=packed[0],
        positions=packed[1],
        out_cache_loc=runner.req_to_token_pool.req_to_token[packed[2], packed[1]],
        req_pool_indices=[r.req_pool_idx for r in reqs],
        seq_lens=seq_lens,
        extend_lens=extend_lens,
        num_loops=[r.num_loops for r in reqs],
        req_to_token_pool=runner.req_to_token_pool,
        kv_pool=runner.kv_pool,
        attn_backend=runner.attn_backend,
        cache_layout=runner.cache_layout,
        logits_mode=logits_mode,
        token_rows=packed[2],
        out_cache_locs=None,
        kv_map=runner.kv_map,
    )


# Forwards of at least this many tokens (prefill chunks) assemble their inputs with tensor ops:
# built element by element, the token, position and row lists of an 8 x 1024-token prefill
# cost the host 1.2 ms in which the GPU ran nothing (B200, Nanbeige: 2.1 ms between two
# prefill forwards of 88 ms). Decode batches (a token per request) keep the short lists.
VECTORIZE_FROM = 512


def _pack_rows(reqs: list[Req], new_tokens: list[list[int]], extend_lens: list[int], total: int, pad: int,
               host_parts: list, pin: bool) -> torch.Tensor:
    """[3 + len(host_parts), total + pad] int64 on the host (pinned for a CUDA engine): the
    batch's token ids, positions and request-pool rows, then ``host_parts`` (rows the
    allocators handed out on the host), each padded with ``pad`` zeros."""
    ids = array("q")
    for toks in new_tokens:
        ids.extend(toks)
    out = torch.zeros((3 + len(host_parts), total + pad), dtype=torch.int64, pin_memory=pin)
    lens = torch.tensor(extend_lens, dtype=torch.int64)
    first = torch.cumsum(lens, 0) - lens  # index of each request's first token in the batch
    starts = torch.tensor([r.kv_committed_len for r in reqs], dtype=torch.int64)
    out[0, :total] = torch.frombuffer(ids, dtype=torch.int64)
    out[1, :total] = torch.arange(total, dtype=torch.int64) + torch.repeat_interleave(starts - first, lens)
    out[2, :total] = torch.repeat_interleave(torch.tensor([r.req_pool_idx for r in reqs], dtype=torch.int64), lens)
    for k, x in enumerate(host_parts, start=3):
        out[k, :total] = x
    return out


def _sparse_index(ckpt, g: int, reqs: list[Req], extend_lens: list[int], total: int) -> torch.Tensor:
    """[T] int64 (host) of a sparse forward: 1 + the index among the family's new rows of each token
    that writes family ``g``'s rows, 0 for the tokens that write none (``state_rows``)."""
    lens = torch.tensor(extend_lens, dtype=torch.int64)
    starts = torch.tensor([r.kv_committed_len for r in reqs], dtype=torch.int64)
    first = torch.cumsum(lens, 0) - lens
    pos = torch.arange(total, dtype=torch.int64) + torch.repeat_interleave(starts - first, lens)
    keep = ckpt.keep_mask(g, pos, torch.repeat_interleave(starts + lens, lens))
    return torch.cumsum(keep, 0) * keep


def build_forward_batch(
    runner,
    mode: ForwardMode,
    reqs: list[Req],
    new_tokens: list[list[int]],
    logits_mode: str = "last",
    sparse: bool = False,
) -> ForwardBatch | None:
    """Allocate KV slots for ``new_tokens[i]`` (appended after each request's committed
    KV) and assemble the model input. Returns None if the KV pool is exhausted.
    ``sparse``: a scheduler prefill forward, whose state-only families keep rows at checkpoints
    only when it is longer than the rule's dense size (``mem_cache/state_rows.py``)."""
    total = sum(len(t) for t in new_tokens)
    allocator = runner.token_allocator
    windowed = len(runner.allocators) > 1
    ckpt = getattr(runner, "state_ckpt", None)
    sparse = windowed and sparse_forward(runner, mode, total, sparse)
    if windowed:  # rows no query of this forward (or later) reads go back first
        for r in reqs:
            if not r.win_start:  # requests built outside the scheduler (oracles, probes)
                init_window_state(runner, r, r.kv_committed_len)
        trim_windows(runner, reqs, [r.kv_committed_len for r in reqs])
    host_loc = None
    if allocator.page_size == 1:
        loc = allocator.alloc(total)
        if loc is None:
            return None
    else:
        host_loc = _paged_locs(allocator, reqs, new_tokens)
        if host_loc is None:
            return None
    extend_lens = [len(t) for t in new_tokens]
    win_locs = []  # per windowed family: device rows, or host rows (paged)
    sparse_idx = {}  # sparse family -> [T] host index of each token's row (0: none)
    for g in range(1, len(runner.allocators)):
        alloc = runner.allocators[g]
        if sparse and g in ckpt.windows:
            sparse_idx[g] = _sparse_index(ckpt, g, reqs, extend_lens, total)
            got = alloc.alloc(sum(ckpt.segment_rows(g, r.kv_committed_len, n) for r, n in zip(reqs, extend_lens)))
        else:
            got = alloc.alloc(total) if alloc.page_size == 1 else _paged_win_locs(alloc, g, reqs, new_tokens)
        if got is None:  # the scheduler checked every family first
            # give back the slots this call took, so a caller that recovers (the benchmarks' scorer) leaks none
            # (pages of paged families belong to their requests already and go back with them)
            if host_loc is None:
                allocator.free(loc)
            for g2, x in enumerate(win_locs, start=1):
                if runner.allocators[g2].page_size == 1:
                    runner.allocators[g2].free(x)
            raise RuntimeError(f"KV family {g} (window {runner.families[g].window}) is out of rows")
        win_locs.append(got)
    # One host->device copy and one scatter per family for the whole batch (not one per request).
    # rows of an even length: each row view of ``packed`` starts 16-byte aligned (Triton
    # specializes on it; an odd token count would compile second variants mid-serving)
    pad = total & 1
    host_parts = ([host_loc] if host_loc is not None else []) + [
        x for g, x in enumerate(win_locs, start=1) if not x.is_cuda and g not in sparse_idx]
    host_parts += list(sparse_idx.values())  # (a sparse family's rows are not per token: its index rows are)
    seq_lens = [r.kv_committed_len + len(t) for r, t in zip(reqs, new_tokens)]
    if total >= VECTORIZE_FROM:
        rows = _pack_rows(reqs, new_tokens, extend_lens, total, pad, host_parts, runner.device.type == "cuda")
    else:
        input_ids, positions, row_ids = [], [], []
        for req, toks in zip(reqs, new_tokens):
            start, n = req.kv_committed_len, len(toks)
            input_ids.extend(toks)
            positions.extend(range(start, start + n))
            row_ids.extend([req.req_pool_idx] * n)
        rows = [input_ids + [0] * pad, positions + [0] * pad, row_ids + [0] * pad]
        if host_parts or (windowed and runner.device.type != "cuda"):
            rows = torch.stack([torch.tensor(r, dtype=torch.int64) for r in rows]
                               + [torch.nn.functional.pad(x.cpu(), (0, pad)) for x in host_parts])
    packed = h2d(rows, torch.int64, runner.device)[:, :total]
    k = 3
    if host_loc is not None:
        loc = packed[k]
        k += 1
    tables = runner.req_to_token_pool.tables
    tables[0][packed[2], packed[1]] = loc
    locs = None
    sparse_rows = {}
    if windowed:
        locs = [loc]
        rows_of = {}
        for g, x in enumerate(win_locs, start=1):
            if not x.is_cuda and runner.device.type == "cuda" and g not in sparse_idx:
                x = packed[k]
                k += 1
            elif x.device != packed.device:
                x = x.to(packed.device)
            rows_of[g] = x
        base = packed.shape[0] - len(sparse_idx)  # (the index rows come last)
        for i, g in enumerate(sparse_idx):  # each token's row, or the dummy row 0 (its stores are skipped)
            got = sparse_rows[g] = rows_of[g]
            rows_of[g] = torch.cat([torch.zeros(1, dtype=got.dtype, device=got.device), got])[packed[base + i]]
        for g in range(1, len(runner.allocators)):
            tables[g][packed[2], packed[1]] = rows_of[g]
            locs.append(rows_of[g])
        if sparse_idx:
            w = min(ckpt.windows[g] for g in sparse_idx)
            for r, n in zip(reqs, extend_lens):
                if n > w:
                    r.state_sparse.append((r.kv_committed_len, r.kv_committed_len + n))
    mm = None
    if mode != ForwardMode.DECODE and any(r.mm_items for r in reqs):  # (decode tokens are never image rows)
        from simpleloop.multimodal import mm_batch

        mm = mm_batch(reqs, [r.kv_committed_len for r in reqs], extend_lens)
    return ForwardBatch(
        forward_mode=mode,
        input_ids=packed[0],
        positions=packed[1],
        out_cache_loc=loc,
        req_pool_indices=[r.req_pool_idx for r in reqs],
        seq_lens=seq_lens,
        extend_lens=extend_lens,
        num_loops=[r.num_loops for r in reqs],
        req_to_token_pool=runner.req_to_token_pool,
        kv_pool=runner.kv_pool,
        attn_backend=runner.attn_backend,
        cache_layout=runner.cache_layout,
        logits_mode=logits_mode,
        token_rows=packed[2],
        out_cache_locs=locs,
        kv_map=runner.kv_map,
        mm=mm,
        sparse_rows=sparse_rows,
    )
