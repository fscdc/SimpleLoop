"""KV memory, following SGLang's three-level design.

* ``ReqToTokenPool``: request row -> token slot indices, one row per running request
* ``TokenToKVPoolAllocator``: free list of token slots (page size 1, the default), or
  ``PagedTokenToKVPoolAllocator``: free list of pages of P slots (paged kernels)
* ``LoopKVPool``: the actual K/V buffers, one pair per slot of the ``CacheLayout``

Slots are grouped into ``KVFamily``s (``loop/cache_layout.py``). A family's index
addresses the same row in every slot of the family, so one allocation reserves a token's
KV for all (layer, loop) visits in it. Family 0 holds the full-attention slots and every
token has a row there; a windowed family (sliding-window KV, short-conv state) has its
own allocator and ``req_to_token`` table, and keeps rows only for the positions a later
query can still read. Index 0 of every family is a dummy sink: padded or inactive tokens
may write there and it is never read.
"""

from __future__ import annotations

from collections import deque

import torch

from simpleloop.kernels import use_triton
from simpleloop.loop.cache_layout import CacheLayout


def _mark_release(pool, device: torch.device) -> None:
    """Remember where the device is with a release (``pool.track_releases``): a CUDA event on
    the current stream. The device work of a release (copying a request's row of slots,
    appending them to the free list) is queued on that stream, possibly behind a forward
    still running there; work that another stream then queues on what was released (the row
    reused, the slots handed out again) must not overtake it, so that stream waits for the
    event first (``Scheduler._settle``)."""
    if pool.track_releases and device.type == "cuda":
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))  # (the pool's device, not the thread's current one)
        pool.released = event


class ReqToTokenPool:
    """``size`` allocatable rows plus one reserved all-zero row (``dummy_row``) that
    padded batch entries (CUDA graph replay) point at: it maps to dummy token 0."""

    track_releases = False
    released = None  # see _mark_release

    def __init__(self, size: int, max_context_len: int, device: torch.device, num_families: int = 1):
        self.size = size
        self.max_context_len = max_context_len
        # one table per KV family; tables[0] (= req_to_token) maps to family 0's token slots
        self.tables = [torch.zeros((size + 1, max_context_len), dtype=torch.int64, device=device)
                       for _ in range(num_families)]
        self.req_to_token = self.tables[0]
        self.dummy_row = size
        self.clear()

    def clear(self) -> None:
        self.free_slots = list(range(self.size))

    def available_size(self) -> int:
        return len(self.free_slots)

    def alloc(self) -> int | None:
        return self.free_slots.pop() if self.free_slots else None

    def free(self, idx: int) -> None:
        self.free_slots.append(idx)
        _mark_release(self, self.req_to_token.device)


class TokenToKVPoolAllocator:
    page_size = 1
    track_releases = False
    released = None  # see _mark_release

    def __init__(self, size: int, device: torch.device):
        self.size = size
        self.device = device
        self.clear()

    def clear(self) -> None:
        self.free_slots = torch.arange(1, self.size + 1, dtype=torch.int64, device=self.device)

    def available_size(self) -> int:
        return int(self.free_slots.numel())

    def alloc(self, n: int) -> torch.Tensor | None:
        if n > self.available_size():
            return None
        out, self.free_slots = self.free_slots[:n], self.free_slots[n:]
        if self.track_releases and out.is_cuda:
            # Side-stream prefill (``Scheduler._feed_side``): the slots are a view of the free list's
            # storage, allocated on another stream than the forward reading them (or the copy below) may
            # run on. A release replaces the free list (``free``: torch.cat), and once this view is dropped
            # the caching allocator could hand the storage out again while that forward still reads it.
            # Recording the reading stream keeps the storage until the work queued there has passed.
            out.record_stream(torch.cuda.current_stream(out.device))
        if out.data_ptr() % 16:
            # a view at an odd offset into the free list: kernels reading the slots specialize
            # on 16-byte alignment, so an unaligned one would compile a second variant
            out = out.clone()
        return out

    def free(self, indices: torch.Tensor) -> None:
        if indices.numel():
            self.free_slots = torch.cat([self.free_slots, indices.to(self.device)])
            _mark_release(self, self.free_slots.device)


class PagedTokenToKVPoolAllocator:
    """Free list of pages of ``page_size`` consecutive token slots (page ids kept on the host).

    Token slot ``t`` lives in page ``t // page_size``; page 0 holds the dummy token 0 and
    is never handed out. A request owns whole pages and fills them in position order, so
    every page holds consecutive positions of one request: the layout paged kernels
    (FlashInfer trtllm-gen) read through a page table. Token-level backends keep reading
    ``req_to_token`` and do not notice the paging.

    The device may still work on pages the host has freed (a decode step in flight reads the windowed rows that the
    launch of the next one trims). With ``track_releases`` (work on two streams) such pages are handed out last, and
    another stream than the one they were freed on waits for that work first.
    """

    track_releases = False

    def __init__(self, size: int, page_size: int, device: torch.device):
        assert page_size > 1
        self.page_size = page_size
        self.num_pages = size // page_size
        self.size = self.num_pages * page_size
        self.device = device
        self.clear()

    def clear(self) -> None:
        self.free_list = list(range(self.num_pages, 0, -1))  # pop order: page 1 first
        self.behind: deque = deque()  # (stream, event, pages) freed behind work of that stream, oldest first
        self.num_behind = 0

    def available_size(self) -> int:
        return (len(self.free_list) + self.num_behind) * self.page_size

    def alloc_pages(self, n: int) -> list[int] | None:
        if n > len(self.free_list) + self.num_behind:
            return None
        if n <= 0:
            return []
        while self.behind and self.behind[0][1].query():
            pages = self.behind.popleft()[2]
            self.num_behind -= len(pages)
            self.free_list.extend(pages)
        out = self.free_list[-n:]
        del self.free_list[-n:]
        out.reverse()
        while len(out) < n:
            stream, event, pages = self.behind.popleft()
            current = torch.cuda.current_stream(self.device)
            if current != stream:
                current.wait_event(event)
            taken, left = pages[: n - len(out)], pages[n - len(out) :]
            if left:
                self.behind.appendleft((stream, event, left))
            self.num_behind -= len(taken)
            out += taken
        return out

    def free_pages(self, pages) -> None:
        pages = list(pages)
        if not (pages and self.track_releases and self.device.type == "cuda"):
            self.free_list.extend(pages)
            return
        stream = torch.cuda.current_stream(self.device)
        self.behind.append((stream, stream.record_event(), pages))
        self.num_behind += len(pages)


class LoopKVPool:
    """``size`` rows (+ the dummy row 0) per slot, or ``family_sizes[g]`` rows for the slots
    of family ``families[g]``."""

    def __init__(self, layout: CacheLayout, size: int, dtype: torch.dtype, device: torch.device,
                 families: list | None = None, family_sizes: list[int] | None = None,
                 slot_devices: tuple[list, list] | None = None):
        self.layout = layout
        self.size = size
        self.dtype = dtype
        # a layer split keeps a slot's buffers on its layer's device: (per KV slot, per state slot)
        kv_dev, state_dev = slot_devices or ([device] * layout.num_slots, [device] * len(layout.state_slots))
        kv_rows = [size] * layout.num_slots
        state_rows = [size] * len(layout.state_slots)
        for fam, n in zip(families or [], family_sizes or []):
            for slot in fam.kv_slots:
                kv_rows[slot] = n
            for slot in fam.state_slots:
                state_rows[slot] = n
        self.k_buffers = [
            torch.zeros((n + 1, s.num_kv_heads, s.head_dim), dtype=dtype, device=d)
            for s, n, d in zip(layout.slots, kv_rows, kv_dev)
        ]
        self.v_buffers = [
            torch.zeros((n + 1, s.num_kv_heads, s.v_dim), dtype=dtype, device=d)
            for s, n, d in zip(layout.slots, kv_rows, kv_dev)
        ]
        self.state_buffers = [
            torch.zeros((n + 1, s.dim), dtype=s.dtype or dtype, device=d)
            for s, n, d in zip(layout.state_slots, state_rows, state_dev)
        ]

    def set_state(self, slot: int, loc: torch.Tensor, x: torch.Tensor) -> None:
        buf = self.state_buffers[slot]
        buf[loc] = x.to(buf.dtype)

    def set_kv(self, slot: int, loc: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        kb, vb = self.k_buffers[slot], self.v_buffers[slot]
        if k.dtype == self.dtype and v.dtype == self.dtype and use_triton(k):
            from simpleloop.kernels.triton_ops import store_kv

            store_kv(kb, vb, loc, k, v)  # one fused launch for K and V
            return
        kb[loc] = k.to(self.dtype)
        vb[loc] = v.to(self.dtype)

    def get_kv(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffers[slot], self.v_buffers[slot]

    @staticmethod
    def bytes_per_token(layout: CacheLayout, dtype: torch.dtype) -> int:
        return layout.bytes_per_token(torch.empty((), dtype=dtype).element_size())
