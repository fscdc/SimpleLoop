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


class ReqToTokenPool:
    """``size`` allocatable rows plus one reserved all-zero row (``dummy_row``) that
    padded batch entries (CUDA graph replay) point at: it maps to dummy token 0.

    ``track_releases`` (work on two streams: side-stream prefill): a row given back while work queued on the current
    stream may still read it (the release's own reads of its slots, behind the decode step in flight) waits in
    ``behind`` until that work has passed; meanwhile rows given back earlier are handed out, and only a row still
    behind makes another stream wait (``alloc``), as the token allocators do; so does a stream that writes a row it
    was not taken on (``wait_for``: the scheduler takes a side-stream prompt's row on the main stream). A stream that
    wrote a row reused at once would write the new request's slots where the old one's are still read."""

    track_releases = False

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
        self.behind: deque = deque()  # (stream, event, row) given back behind work of that stream, oldest first
        self.pending: dict = {}  # row -> (stream, event): handed out from ``behind`` before that work had passed

    def available_size(self) -> int:
        return len(self.free_slots) + len(self.behind)

    def all_free(self) -> list[int]:
        """Every free row, those still behind queued work included (for checks; ``alloc`` hands rows out)."""
        return self.free_slots + [b[2] for b in self.behind]

    def alloc(self) -> int | None:
        while self.behind and self.behind[0][1].query():
            self.free_slots.append(self.behind.popleft()[2])
        if self.free_slots:
            return self.free_slots.pop()
        if not self.behind:
            return None
        stream, event, row = self.behind.popleft()
        current = torch.cuda.current_stream(self.req_to_token.device)
        if current != stream:
            current.wait_event(event)
        self.pending[row] = (stream, event)
        return row

    def wait_for(self, row: int, stream) -> None:
        """``stream`` is about to write ``row``: let it wait for the work ahead of the row's release if the row was
        handed out before that work had passed and the release was another stream's."""
        got = self.pending.pop(row, None)
        if got is not None and got[0] != stream and not got[1].query():
            stream.wait_event(got[1])

    def free(self, idx: int) -> None:
        self.pending.pop(idx, None)
        if self.track_releases and self.req_to_token.is_cuda:
            stream = torch.cuda.current_stream(self.req_to_token.device)
            self.behind.append((stream, stream.record_event(), idx))
        else:
            self.free_slots.append(idx)


class TokenToKVPoolAllocator:
    """Free list of token slots (page size 1): a device tensor, taken from the front.

    ``track_releases`` (work on two streams: side-stream prefill): slots given back while work queued on the current
    stream may still read them (a decode step in flight reads the windowed rows that the launch of the next one trims)
    wait in ``behind`` until that work has passed, and only then join the free list. The free list is rebuilt
    (``_fold``) on a stream of the allocator's own, which waits for nothing queued elsewhere, so every stream can take
    slots from it at once, instead of waiting for the work ahead of a release on the stream that made it. Only slots
    still behind make another stream wait (``alloc``). (With one event for the last release instead, a TML prompt on
    the side stream waited for the decode step in flight in 9 of 10 launches, 5-6 ms of its first token's 15-20.)"""

    page_size = 1
    track_releases = False

    def __init__(self, size: int, device: torch.device):
        self.size = size
        self.device = device
        self._own = None  # the stream the free list is rebuilt on (``_fold``), made on first use
        self.clear()

    def clear(self) -> None:
        self.free_slots = torch.arange(1, self.size + 1, dtype=torch.int64, device=self.device)
        self.behind: deque = deque()  # (stream, event, slots) given back behind work of that stream, oldest first
        self.num_behind = 0
        self.ready = None  # the event after the last rebuild of the free list on ``_own``

    def available_size(self) -> int:
        return int(self.free_slots.numel()) + self.num_behind

    def all_free(self) -> torch.Tensor:
        """Every free slot, those still behind queued work included (for checks; ``alloc`` hands slots out), read on
        the current stream once the free list's last rebuild there has run (``ready``)."""
        if self.ready is not None:
            torch.cuda.current_stream(self.device).wait_event(self.ready)
        return torch.cat([self.free_slots, *(b[2] for b in self.behind)])

    def _fold(self) -> None:
        """Move the slots whose release the device has passed from ``behind`` to the free list, rebuilt on ``_own``:
        its inputs are ready, so it runs at once, and ``ready`` marks its end for the streams that take slots."""
        done = []
        while self.behind and self.behind[0][1].query():
            done.append(self.behind.popleft()[2])
        if not done:
            return
        self.num_behind -= sum(int(t.numel()) for t in done)
        if self._own is None:
            self._own = torch.cuda.Stream(device=self.device)
        own = self._own
        # (the inputs' storage stays until the rebuild has read it: they were made on other streams)
        for t in (self.free_slots, *done):
            t.record_stream(own)
        with torch.cuda.stream(own):
            self.free_slots = torch.cat([self.free_slots, *done])
            self.ready = own.record_event()

    def alloc(self, n: int) -> torch.Tensor | None:
        if n > self.available_size():
            return None
        tracked = self.track_releases and self.device.type == "cuda"
        if tracked:
            current = torch.cuda.current_stream(self.device)
            self._fold()
            if self.ready is not None:
                if self.ready.query():
                    self.ready = None
                else:  # (the rebuild was just queued on ``_own``: microseconds)
                    current.wait_event(self.ready)
        out, self.free_slots = self.free_slots[:n], self.free_slots[n:]
        if tracked and out.numel() < n:
            # the free list is short: slots still behind work queued on some stream, the oldest first, waiting for that
            # work where it is another stream's
            parts, need = [out], n - int(out.numel())
            while need:
                stream, event, slots = self.behind.popleft()
                if current != stream:
                    current.wait_event(event)
                if slots.numel() > need:
                    self.behind.appendleft((stream, event, slots[need:]))
                    slots = slots[:need]
                self.num_behind -= int(slots.numel())
                need -= int(slots.numel())
                parts.append(slots)
            # (their storage, made on other streams and dropped here, stays until this stream has read it: else the
            # stream that made it reused it first, and TML's side-stream prompts read slots that were never free)
            for t in parts:
                t.record_stream(current)
            out = torch.cat(parts)
        if tracked and out.is_cuda:
            # Side-stream prefill (``Scheduler._feed_side``): the slots are a view of the free list's
            # storage, allocated on another stream than the forward reading them (or the copy below) may
            # run on. A rebuild replaces the free list (``_fold``: torch.cat), and once this view is dropped
            # the caching allocator could hand the storage out again while that forward still reads it.
            # Recording the reading stream keeps the storage until the work queued there has passed.
            out.record_stream(current)
        if out.data_ptr() % 16:
            # a view at an odd offset into the free list: kernels reading the slots specialize
            # on 16-byte alignment, so an unaligned one would compile a second variant
            out = out.clone()
        return out

    def free(self, indices: torch.Tensor) -> None:
        if not indices.numel():
            return
        if self.track_releases and self.device.type == "cuda":
            # (a copy, made in the stream's order: the slots may be a view of a table row that is written again
            # before the free list takes them in)
            stream, kept = torch.cuda.current_stream(self.device), indices.to(self.device, copy=True)
            self.behind.append((stream, stream.record_event(), kept))  # (the event behind the copy)
            self.num_behind += int(indices.numel())
        else:
            self.free_slots = torch.cat([self.free_slots, indices.to(self.device)])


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
    of family ``families[g]``.

    ``stacked`` (mixed-stage forwards, ``loop/stage.py``): the slots of each layer that owns one slot per
    pass (``CacheLayout.pass_stacks``) are consecutive blocks of rows of one tensor, pass after pass, and the
    buffer of its pass-0 slot is the whole tensor: row ``loc + pass_offset(p, g)`` of it is row ``loc`` of
    pass p's slot (g: the slots' family). A forward whose rows run different passes adds that offset to
    the rows it reads and writes (``ForwardBatch.pass_offsets``) and addresses every pass through the
    pass-0 slots. The other slots' buffers are their own blocks, as without stacking."""

    def __init__(self, layout: CacheLayout, size: int, dtype: torch.dtype, device: torch.device,
                 families: list | None = None, family_sizes: list[int] | None = None,
                 slot_devices: tuple[list, list] | None = None, stacked: bool = False):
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
        # rows of a slot of each family (its dummy row included): the row offset from one pass's slot to the next
        self.pass_rows = [n + 1 for n in family_sizes] if family_sizes else [size + 1]
        kv_stacks, state_stacks = layout.pass_stacks() if stacked else ([], [])
        self.stacked = bool(kv_stacks or state_stacks)

        def buffers(specs, rows, devs, stacks, shape, kind_dtype):
            out = [None] * len(specs)
            for group in stacks:
                n, s = rows[group[0]] + 1, specs[group[0]]
                whole = torch.zeros((len(group) * n, *shape(s)), dtype=kind_dtype(s), device=devs[group[0]])
                for p, slot in enumerate(group):
                    out[slot] = whole if p == 0 else whole[p * n : (p + 1) * n]
            return [b if b is not None else torch.zeros((n + 1, *shape(s)), dtype=kind_dtype(s), device=d)
                    for b, s, n, d in zip(out, specs, rows, devs)]

        self.k_buffers = buffers(layout.slots, kv_rows, kv_dev, kv_stacks, lambda s: (s.num_kv_heads, s.head_dim),
                                 lambda s: dtype)
        self.v_buffers = buffers(layout.slots, kv_rows, kv_dev, kv_stacks, lambda s: (s.num_kv_heads, s.v_dim),
                                 lambda s: dtype)
        self.state_buffers = buffers(layout.state_slots, state_rows, state_dev, state_stacks, lambda s: (s.dim,),
                                     lambda s: s.dtype or dtype)

    def pass_offset(self, passes, family: int):
        """The row offset of loop pass ``passes`` (an int, or a tensor of them) in the stacked slots of family
        ``family``: row ``loc + pass_offset(p, g)`` of the pass-0 slot's buffer is row ``loc`` of pass p's slot."""
        return passes * self.pass_rows[family]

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
