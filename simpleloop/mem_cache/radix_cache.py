"""Prefix caching (radix tree over token ids), after SGLang's RadixCache.

With a paged allocator (page size P > 1) the tree works in whole pages: matches and
splits are page-aligned, children are keyed by their first page of tokens, nodes keep
their page ids on the host, and only full pages are inserted (a request's partial
last page stays with it and is freed when it finishes).

Loop-specific part: every request carries a ``cache_namespace`` (its depth and the
server's KV policy), and each namespace has its own tree. KV written at depth 3 is
not the KV a depth-2 request would compute (coda layers and shared/last-loop slots
depend on total depth), so blocks are never shared across depths. Cross-depth
reuse for per-loop layouts without a coda is a possible later optimization.

Windowed KV families (``KVFamily``: sliding-window KV, short-conv state) have rows of
their own. A node keeps, per windowed family, the rows of its tokens or nothing (a
tombstone: they were freed under that family's memory pressure, LRU, or the request
had already dropped them as out of its window). A cached prefix of length m is usable
only where every family still has the rows positions m - window + 1 .. m - 1 hold,
since that is what the next token reads; a match is cut back to the deepest such m.
A request locks those rows (``win_lock``) by walking up from its last node to a
boundary node it records; a split hands the boundary to the upper part, so the walk
stays exact (SGLang's SWA radix cache uses the same scheme).

A state-only family's rows of a long prefill forward exist only at checkpoints
(``state_rows``): such a node records the checkpoint stride (``win_stride``) and its rows
tensor holds the dummy row 0 at the other positions; a prefix is usable there only at a
checkpoint (``_usable``), and only the rows it holds go back to the allocator.
"""

from __future__ import annotations

import heapq
import itertools
import os
import time
from typing import TYPE_CHECKING, Hashable

import torch

from simpleloop.mem_cache import state_rows
from simpleloop.mem_cache.memory_pool import ReqToTokenPool, TokenToKVPoolAllocator

if TYPE_CHECKING:
    from simpleloop.managers.schedule_batch import Req

_ids = itertools.count()
# ``RadixCache.evict_window``: windowed rows of a cached node's head go before its tail (0: whole nodes, LRU)
KEEP_WINDOW_TAILS = os.environ.get("SIMPLELOOP_WINDOW_TAILS", "1") == "1"


class TreeNode:
    __slots__ = ("children", "parent", "key", "value", "pages", "lock_ref", "last_access_time", "id",
                 "win", "win_pages", "win_lock", "uid", "pos", "win_stride", "entry")

    def __init__(self, n_fam: int = 1) -> None:
        self.children: dict = {}  # first token (page size 1) or first page tuple -> child
        self.parent: TreeNode | None = None
        self.key: list[int] = []
        self.value: torch.Tensor | None = None
        self.pages: list[int] = []  # page ids of ``value`` (page size > 1)
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.id = next(_ids)
        # windowed family g >= 1: rows of the node's tokens (None: freed), their page ids
        # when the family is paged, and how many requests read them
        self.win: list = [None] * n_fam
        self.win_pages: list = [None] * n_fam
        self.win_lock: list[int] = [0] * n_fam
        self.uid = next(_ids)  # window-lock boundary marker
        self.pos = 0  # position of the node's first token
        # windowed family g: 0, or the checkpoint stride of rows written sparsely (``state_rows``)
        self.win_stride: list[int] = [0] * n_fam
        # the node's entry in each of ``RadixCache``'s eviction heaps (None: it has none there)
        self.entry: list = [None] * (2 * n_fam)

    def __lt__(self, other: "TreeNode") -> bool:
        return self.last_access_time < other.last_access_time


_MATCH_BLOCK = 64


def _match_len(a: list[int], b: list[int], at: int = 0) -> int:
    """How many leading tokens of ``a`` and of ``b[at:]`` agree. Whole blocks are compared as slices (in C), the block
    where they differ token by token: a loop over every token cost 1.9 ms per 32k-token prompt (CPU)."""
    n = min(len(a), len(b) - at)
    if (a if n == len(a) else a[:n]) == b[at : at + n]:
        return n
    i = 0
    while i + _MATCH_BLOCK <= n and a[i : i + _MATCH_BLOCK] == b[at + i : at + i + _MATCH_BLOCK]:
        i += _MATCH_BLOCK
    while i < n and a[i] == b[at + i]:
        i += 1
    return i


class BasePrefixCache:
    """Interface the scheduler uses; ``NoPrefixCache`` is the disabled variant."""

    shares_prefixes = False  # whether requests can reuse KV that other requests computed

    def __init__(self, req_to_token_pool: ReqToTokenPool, allocator: TokenToKVPoolAllocator,
                 allocators: list | None = None, windows: list | None = None, state_ckpt=None):
        self.req_to_token_pool = req_to_token_pool
        self.allocator = allocator
        self.page_size = allocator.page_size
        # KV families: allocator and window per family (family 0 = ``allocator``, full KV)
        self.allocators = list(allocators) if allocators else [allocator]
        self.windows = list(windows) if windows else [None]
        self.n_fam = len(self.allocators)
        self.tables = req_to_token_pool.tables
        self.state_ckpt = state_ckpt  # ``state_rows.StateCheckpoints`` (None: every row is written)

    def clear(self) -> None:
        """Forget every cached prefix; the rows are the caller's to give back (``Scheduler.recover`` clears the pools)."""

    def match_prefix(self, namespace: Hashable, key: list[int]):
        return torch.empty(0, dtype=torch.int64), None

    def peek_prefix_len(self, namespace: Hashable, key: list[int]) -> int:
        return 0

    def node_pages(self, node) -> list[int]:
        """Page ids of the cached prefix ending at ``node`` (page size > 1)."""
        return []

    def inc_lock_ref(self, node) -> None:
        pass

    def dec_lock_ref(self, node) -> None:
        pass

    def evict(self, num_tokens: int) -> None:
        pass

    def evict_window(self, family: int, num_rows: int) -> None:
        pass

    def evictable_size(self) -> int:
        return 0

    # ------------------------------------------------------- request memory
    def _init_windows(self, req: "Req", prefix_len: int) -> None:
        if self.n_fam > 1:
            req.win_start = [0] + [prefix_len] * (self.n_fam - 1)
            req.win_pages = [[] for _ in range(self.n_fam)]
            req.win_locks = [None] * self.n_fam

    def assign_prefix(self, req: "Req", key: list[int]) -> None:
        """Point ``req`` (with a request row) at the longest usable cached prefix of ``key``:
        fill its rows of every family, set ``prefix_indices`` / ``last_node`` / pages and
        lock what it reads."""
        req.prefix_indices, req.last_node, req.kv_pages = torch.empty(0, dtype=torch.int64), None, []
        self._init_windows(req, 0)

    def release_prefix(self, req: "Req") -> None:
        """Drop the locks ``assign_prefix`` took (a request that was not scheduled)."""

    def _free_req_rows(self, req: "Req", g: int, a: int, b: int) -> None:
        """Free the rows ``req`` holds of family ``g`` (page size 1) for positions [a, b)."""
        if b <= a:
            return
        pos = state_rows.owned_positions(self.state_ckpt, req, g, a, b)
        table = self.tables[g]
        if pos is None:
            self.allocators[g].free(table[req.req_pool_idx, a:b].clone())
        elif pos.numel():
            self.allocators[g].free(table[req.req_pool_idx, pos.to(table.device)])

    def _free_own_windows(self, req: "Req") -> None:
        """Free the windowed rows ``req`` still owns."""
        for g in range(1, self.n_fam):
            if not req.win_start:
                break
            alloc = self.allocators[g]
            if alloc.page_size == 1:
                self._free_req_rows(req, g, req.win_start[g], req.kv_committed_len)
            else:
                alloc.free_pages(req.win_pages[g])
                req.win_pages[g] = []
            req.win_start[g] = max(req.win_start[g], req.kv_committed_len)
        state_rows.prune(self.state_ckpt, req)

    def cache_finished_req(self, req: "Req") -> None:
        """Release a request's KV: free it, or hand it to the tree."""
        if self.page_size > 1:
            self.allocator.free_pages(req.kv_pages)
            req.kv_pages = []
        else:
            row = self.req_to_token_pool.req_to_token[req.req_pool_idx]
            self.allocator.free(row[: req.kv_committed_len].clone())
        self._free_own_windows(req)
        self.req_to_token_pool.free(req.req_pool_idx)

    def cache_finished_reqs(self, reqs: list["Req"]) -> None:
        """``cache_finished_req`` for each of ``reqs``, in order."""
        for req in reqs:
            self.cache_finished_req(req)

    def cache_unfinished_req(self, req: "Req") -> None:
        """Called after a prefill (chunk); the KV stays owned by the request."""

    def window_size(self, family: int) -> int:
        """Rows of windowed family ``family`` held by the cache."""
        return 0


class NoPrefixCache(BasePrefixCache):
    def cache_finished_reqs(self, reqs: list["Req"]) -> None:
        """Release several requests' KV at once (page size 1): one free per allocator for all of them. A free
        appends to the allocator's free list, a launch or two on the host and a copy of the whole list on the
        GPU, and per request and family it cost the prefill of 16 prompts that end with it about 1 ms on the
        host while the GPU idled (B200). Each allocator gets the same rows in the same order as from
        ``cache_finished_req`` request by request."""
        if len(reqs) < 2 or any(a.page_size > 1 for a in self.allocators):
            return super().cache_finished_reqs(reqs)
        rows = self.req_to_token_pool.req_to_token
        self.allocator.free(torch.cat([rows[r.req_pool_idx, : r.kv_committed_len] for r in reqs]))
        for g in range(1, self.n_fam):
            table, parts = self.tables[g], []
            for r in reqs:
                if not r.win_start:
                    continue
                a, b = r.win_start[g], r.kv_committed_len
                if b > a:  # as ``_free_req_rows``
                    pos = state_rows.owned_positions(self.state_ckpt, r, g, a, b)
                    if pos is None:
                        parts.append(table[r.req_pool_idx, a:b])
                    elif pos.numel():
                        parts.append(table[r.req_pool_idx, pos.to(table.device)])
                r.win_start[g] = max(a, r.kv_committed_len)
            if parts:
                self.allocators[g].free(torch.cat(parts))
        for r in reqs:
            state_rows.prune(self.state_ckpt, r)
            self.req_to_token_pool.free(r.req_pool_idx)


class RadixCache(BasePrefixCache):
    shares_prefixes = True

    def __init__(self, req_to_token_pool: ReqToTokenPool, allocator: TokenToKVPoolAllocator,
                 allocators: list | None = None, windows: list | None = None, state_ckpt=None):
        super().__init__(req_to_token_pool, allocator, allocators, windows, state_ckpt)
        self.clear()

    def clear(self) -> None:
        self.roots: dict[Hashable, TreeNode] = {}
        self._evictable = 0
        # tokens of every node (``total_size``): an ``EngineLoop`` reads it after every step that hands over tokens, and a
        # walk of the tree cost 2.5 ms with 11k nodes (CPU, tiny engine)
        self._total = 0
        # What eviction takes next, kept as the tree changes (``_offer``), so that no call walks the tree: heaps of one
        # entry per node (``TreeNode.entry``). [0]: ``evict``'s unlocked leaves by last access; [g], g >= 1:
        # ``evict_window``'s unlocked nodes with family-g rows by (last access, position); [n_fam + g]: those of them
        # longer than their tail (``_tail_rows``: heads first). A node's key only grows (it is touched, a split moves
        # its start on), so its entry is not renewed when it does: the entry pops early, and goes back with the node's
        # key then (``_pop``); a node that no longer qualifies leaves the heap there, and is offered again when it
        # qualifies again. Walking and sorting the whole tree at every call cost 2-4 ms with a few thousand nodes: TML,
        # 768 prompts of 64-128 tokens after a load of long ones, 3.1 s of a 5.6-second load; an entry pushed at every
        # touch, 2% of a load with 18k nodes, and garbage collections 2.5 times as often.
        self._heaps: list[list] = [[] for _ in range(2 * self.n_fam)]
        self._limit = [64] * (2 * self.n_fam)  # a heap this long drops the entries of nodes that do not qualify
        self._tails = [0] + [self._tail_rows(g) for g in range(1, self.n_fam)]

    # ------------------------------------------------------------------ tree ops
    def _root(self, namespace: Hashable) -> TreeNode:
        root = self.roots.get(namespace)
        if root is None:
            root = TreeNode(self.n_fam)
            root.lock_ref = 1  # roots are never evicted
            root.value = torch.empty(0, dtype=torch.int64)
            self.roots[namespace] = root
        return root

    # ------------------------------------------------------- eviction order
    def _leaf_ok(self, node: TreeNode) -> bool:
        """Whether ``evict`` may take ``node`` now: an unlocked leaf of the tree."""
        p = node.parent
        return (node.lock_ref == 0 and not node.children and p is not None
                and p.children.get(self._ckey(node.key)) is node)

    def _qualifies(self, k: int, node: TreeNode) -> bool:
        """Whether eviction may take ``node`` from heap ``k`` now."""
        if k == 0:
            return self._leaf_ok(node)
        g = k if k < self.n_fam else k - self.n_fam
        return node.win[g] is not None and node.win_lock[g] == 0 and (k < self.n_fam or len(node.key) > self._tails[g])

    @staticmethod
    def _key(k: int, node: TreeNode) -> tuple:
        """``node``'s place in heap ``k`` now (the id breaks ties)."""
        return (node.last_access_time, node.id) if k == 0 else (node.last_access_time, node.pos, node.id)

    def _push(self, k: int, node: TreeNode) -> None:
        """Give ``node`` an entry in heap ``k`` with its key, unless it has one (whose key is at most the node's)."""
        if node.entry[k] is not None:
            return
        e = node.entry[k] = (*self._key(k, node), node)
        heap = self._heaps[k]
        heapq.heappush(heap, e)
        if len(heap) > self._limit[k]:  # (amortized: the nodes that do not qualify leave)
            live = []
            for x in heap:
                if self._qualifies(k, x[-1]):
                    live.append(x)
                else:
                    x[-1].entry[k] = None
            heapq.heapify(live)
            heap[:] = live
            self._limit[k] = 2 * len(live) + 64

    def _pop(self, k: int) -> TreeNode | None:
        """Take out of heap ``k`` the node that eviction takes next (None: none qualifies)."""
        heap = self._heaps[k]
        while heap:
            e = heapq.heappop(heap)
            node = e[-1]
            node.entry[k] = None
            if not self._qualifies(k, node):
                continue  # (offered again when it qualifies again)
            key = self._key(k, node)
            if e[:-1] != key:
                # touched or moved on since its entry was made: back with its key, which only grows (``clear``), so
                # the entry popped early, never too late
                assert e[:-1] < key, (e[:-1], key)
                self._push(k, node)
                continue
            return node
        return None

    def _offer_leaf(self, node: TreeNode) -> None:
        if node.lock_ref == 0 and not node.children and node.parent is not None:
            self._push(0, node)

    def _offer_window(self, node: TreeNode, g: int) -> None:
        if node.win[g] is not None and node.win_lock[g] == 0:
            self._push(g, node)
            if len(node.key) > self._tails[g]:
                self._push(self.n_fam + g, node)

    def _offer(self, node: TreeNode) -> None:
        """Queue ``node`` where it now qualifies, with its current key (added, touched or split)."""
        self._offer_leaf(node)
        for g in range(1, self.n_fam):
            self._offer_window(node, g)

    def _hold(self, node: TreeNode, g: int) -> None:
        """``node`` now has family-``g`` rows (``node.win[g]`` set)."""
        self._offer_window(node, g)

    def _touch(self, node: TreeNode, now: float) -> None:
        node.last_access_time = now
        self._offer(node)

    def _ckey(self, key: list[int], at: int = 0):
        """The child key of ``key[at:]``."""
        return key[at] if self.page_size == 1 else tuple(key[at : at + self.page_size])

    def _matched(self, a: list[int], b: list[int], at: int = 0) -> int:
        """``_match_len`` in whole pages."""
        n = _match_len(a, b, at)
        return n if self.page_size == 1 else n - n % self.page_size

    def node_pages(self, node) -> list[int]:
        chunks = []
        while node is not None and node.parent is not None:
            chunks.append(node.pages)
            node = node.parent
        return [pg for chunk in reversed(chunks) for pg in chunk]

    def _walk(self, namespace: Hashable, key: list[int]) -> tuple[TreeNode, list[TreeNode]]:
        """The root and the path of nodes matching a prefix of ``key`` (the last one split
        at the divergence). (``key`` is read at an offset: its rest, copied at every node, cost the square of the path's
        length: 18 ms for a 32k-token chat of 128 turns, CPU.)"""
        node = root = self._root(namespace)
        path = []
        now = time.monotonic()
        m = 0
        while len(key) - m >= self.page_size:
            child = node.children.get(self._ckey(key, m))
            if child is None:
                break
            n = self._matched(child.key, key, m)
            if n < len(child.key):
                child = self._split(child, n)
            self._touch(child, now)
            path.append(child)
            node = child
            m += n
        return root, path

    def peek_prefix_len(self, namespace: Hashable, key: list[int]) -> int:
        """Leading tokens of ``key`` the tree holds (whole pages), without touching it: no
        split, no access time. An upper bound of what ``assign_prefix`` would hand out."""
        node = self.roots.get(namespace)
        if node is None:
            return 0
        p, m, n = self.page_size, 0, len(key)
        while n - m >= p:
            child = node.children.get(key[m] if p == 1 else tuple(key[m : m + p]))
            if child is None:
                break
            k = self._matched(child.key, key, m)
            m += k
            if k < len(child.key):
                break
            node = child
        return m

    def match_prefix(self, namespace: Hashable, key: list[int]):
        root, path = self._walk(namespace, key)
        indices = torch.cat([n.value for n in path]) if path else torch.empty(0, dtype=torch.int64)
        return indices, path[-1] if path else root

    def insert(self, namespace: Hashable, key: list[int], value: torch.Tensor, pages: list[int] | None = None) -> int:
        """Insert ``key -> value`` (and its ``pages`` when paged; ``key`` page-aligned);
        return how many leading tokens were already cached. New nodes start without
        windowed rows (``_adopt_windows`` gives them the request's)."""
        node = self._root(namespace)
        matched = 0
        now = time.monotonic()
        p = self.page_size
        pages = list(pages or [])
        while matched < len(key):  # (read at an offset, as ``_walk`` does)
            child = node.children.get(self._ckey(key, matched))
            if child is None:
                break
            n = self._matched(child.key, key, matched)
            if n < len(child.key):
                child = self._split(child, n)
            self._touch(child, now)
            matched += n
            node = child
        if matched < len(key):
            new = TreeNode(self.n_fam)
            new.parent = node
            new.pos = matched
            new.key = key[matched:]
            new.value = value[matched:].clone()
            new.pages = pages[matched // p :] if p > 1 else pages
            node.children[self._ckey(new.key)] = new
            self._evictable += len(new.key)
            self._total += len(new.key)
            self._offer_leaf(new)
        return matched

    def _split(self, child: TreeNode, n: int) -> TreeNode:
        parent = child.parent
        assert parent is not None
        mid = TreeNode(self.n_fam)
        mid.parent = parent
        mid.pos = child.pos
        child.pos += n
        mid.win_stride = list(child.win_stride)
        mid.key = child.key[:n]
        mid.value = child.value[:n]
        mid.lock_ref = child.lock_ref
        mid.last_access_time = child.last_access_time
        child.key = child.key[n:]
        child.value = child.value[n:]
        if self.page_size > 1:
            mid.pages, child.pages = child.pages[: n // self.page_size], child.pages[n // self.page_size :]
        for g in range(1, self.n_fam):
            mid.win_lock[g] = child.win_lock[g]
            if child.win[g] is not None:
                mid.win[g], child.win[g] = child.win[g][:n], child.win[g][n:]
                self._hold(mid, g)
                if child.win_pages[g] is not None:
                    q = n // self.allocators[g].page_size
                    mid.win_pages[g], child.win_pages[g] = child.win_pages[g][:q], child.win_pages[g][q:]
        # a window lock that ended at ``child`` must now end at its upper part
        mid.uid, child.uid = child.uid, next(_ids)
        child.parent = mid
        mid.children[self._ckey(child.key)] = child
        parent.children[self._ckey(mid.key)] = mid
        self._offer(child)  # (its position and length changed)
        return mid

    def inc_lock_ref(self, node: TreeNode | None) -> None:
        while node is not None and node.parent is not None:
            if node.lock_ref == 0:
                self._evictable -= len(node.key)
            node.lock_ref += 1
            node = node.parent

    def dec_lock_ref(self, node: TreeNode | None) -> None:
        while node is not None and node.parent is not None:
            assert node.lock_ref > 0
            node.lock_ref -= 1
            if not node.lock_ref:
                self._evictable += len(node.key)
                self._offer_leaf(node)
            node = node.parent

    # ------------------------------------------------------------- window locks
    def _lock_window(self, node: TreeNode, g: int, need: int):
        """Lock family ``g``'s rows of the last ``need`` positions up to ``node``; return
        (node, boundary uid) or None. The topmost node is split so that the lock covers
        only what the window reads (whole pages): a short window (conv state) must not pin
        a whole cached prompt."""
        if need <= 0 or node is None or node.parent is None:
            return None
        p = self.page_size
        cur, acc = node, 0
        while cur.parent is not None:
            keep = -(-(need - acc) // p) * p
            if 0 < keep < len(cur.key):
                self._split(cur, len(cur.key) - keep)  # ``cur`` keeps its last ``keep`` tokens
            cur.win_lock[g] += 1
            acc += len(cur.key)
            if acc >= need or cur.parent.parent is None:
                return node, cur.uid
            cur = cur.parent
        return None

    def _unlock_window(self, g: int, lock) -> None:
        if lock is None:
            return
        cur, top = lock
        while cur is not None and cur.parent is not None:
            assert cur.win_lock[g] > 0
            cur.win_lock[g] -= 1
            if not cur.win_lock[g]:
                self._offer_window(cur, g)
            if cur.uid == top:
                return
            cur = cur.parent
        raise AssertionError("window lock boundary not found")

    def release_window_lock(self, req: "Req", g: int) -> None:
        """``req`` no longer reads cached family-``g`` rows (its window moved past them)."""
        if req.win_locks and req.win_locks[g] is not None:
            self._unlock_window(g, req.win_locks[g])
            req.win_locks[g] = None

    # ---------------------------------------------------------------- eviction
    def evictable_size(self) -> int:
        return self._evictable

    def _held(self, node: TreeNode, g: int) -> int:
        """Rows of family ``g`` the node holds (its tokens', or a sparse node's checkpoints)."""
        if node.win[g] is None:
            return 0
        b = node.win_stride[g]
        return len(node.key) if not b else state_rows.body_rows(b, self.windows[g], node.pos, node.pos + len(node.key))

    def _drop_window(self, node: TreeNode, g: int) -> int:
        rows = node.win[g]
        if rows is None:
            return 0
        held = self._held(node, g)
        if node.win_pages[g] is not None:
            self.allocators[g].free_pages(node.win_pages[g])
        elif node.win_stride[g]:  # the checkpoints' rows (the other entries are the dummy row)
            b, w = node.win_stride[g], self.windows[g]
            keep = state_rows.body_positions(b, w, node.pos, node.pos + len(node.key)) - node.pos
            if keep.numel():
                self.allocators[g].free(rows[keep.to(rows.device)])
        else:
            self.allocators[g].free(rows)
        node.win[g] = node.win_pages[g] = None
        node.win_stride[g] = 0
        return held

    def evict(self, num_tokens: int) -> None:
        """Free ``num_tokens`` tokens' KV (or what there is) of unlocked leaves, least recently used first."""
        freed = 0
        while freed < num_tokens:
            node = self._pop(0)
            if node is None:
                break
            parent = node.parent
            if self.page_size > 1:
                self.allocator.free_pages(node.pages)
            else:
                self.allocator.free(node.value)
            for g in range(1, self.n_fam):
                self._drop_window(node, g)
            freed += len(node.key)
            self._evictable -= len(node.key)
            self._total -= len(node.key)
            del parent.children[self._ckey(node.key)]
            self._offer_leaf(parent)

    def _tail_rows(self, family: int) -> int:
        """Rows of family ``family`` a query at a node's end reads (its last window - 1 positions), in whole pages of
        every family (a split there keeps every family's pages whole)."""
        p = max([self.page_size] + [a.page_size for a in self.allocators])
        return -(-(self.windows[family] - 1) // p) * p

    def evict_window(self, family: int, num_rows: int) -> None:
        """Free family ``family``'s rows of unlocked nodes, least recently used first; the
        nodes stay for the full-attention KV (tombstones in that family). Heads first
        (``KEEP_WINDOW_TAILS``): of a node longer than what a query at its end reads, the rows
        before that tail go first (the node is split there), so a prefix that ends where a
        node ends (a prompt's or a chunk's end: where requests branch) stays usable; then
        whole nodes. Long prompts with long shared prefixes (Inkling 2 Mini, 32k tokens: 624 KiB
        of conv state per token row) otherwise lost the rows at the branch point first."""
        freed = 0
        if KEEP_WINDOW_TAILS and self._tails[family]:
            while freed < num_rows:
                node = self._pop(self.n_fam + family)
                if node is None:
                    break
                freed += self._drop_window(self._split(node, len(node.key) - self._tails[family]), family)
        while freed < num_rows:
            node = self._pop(family)
            if node is None:
                break
            freed += self._drop_window(node, family)

    def eviction_order(self, family: int = 0, heads: bool = False) -> list[TreeNode]:
        """The nodes eviction would take next, in order (``evict`` for family 0: the unlocked leaves; ``evict_window``
        for family g: the unlocked nodes with rows, ``heads``: those longer than their tail), from the heaps; for
        tests against a walk of the tree."""
        k = family + (self.n_fam if heads else 0)
        live = [e[-1] for e in self._heaps[k] if e[-1].entry[k] is e and self._qualifies(k, e[-1])]
        return sorted(live, key=lambda node: self._key(k, node))

    def _iter_nodes(self):
        stack = [c for r in self.roots.values() for c in r.children.values()]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(node.children.values())

    def total_size(self) -> int:
        """Tokens the tree holds (locked or not)."""
        return self._total

    def window_size(self, family: int) -> int:
        return sum(self._held(n, family) for n in self._iter_nodes())

    # ------------------------------------------------------------ windowed rows
    @staticmethod
    def _spans(path: list[TreeNode]):
        pos = 0
        for node in path:
            yield pos, pos + len(node.key), node
            pos += len(node.key)

    def _window_lo(self, g: int, m: int) -> int:
        """First position whose family-``g`` rows a query at position m reads (page-aligned
        for paged families: a page table needs the page's first row)."""
        lo = max(0, m - self.windows[g] + 1)
        p = self.allocators[g].page_size
        return lo - lo % p

    def _usable(self, path: list[TreeNode], m: int) -> int:
        """The deepest cut <= m of ``path`` where every windowed family has the rows the
        next token reads (in a sparse node: a checkpoint, ``state_rows.resume_point``)."""
        spans = list(self._spans(path))
        while m > 0:
            cut = None
            for g in range(1, self.n_fam):
                lo = self._window_lo(g, m)
                for a, b, node in reversed(spans):
                    if b <= lo:
                        break
                    if a >= m:
                        continue
                    if node.win[g] is None:
                        c = a
                    elif node.win_stride[g]:
                        st, w = node.win_stride[g], self.windows[g]
                        # the last position of the window in this node without a row
                        q = next((q for q in range(min(b, m) - 1, max(a, lo) - 1, -1) if q % st < st - w), None)
                        if q is None:
                            continue
                        c = state_rows.resume_point(st, w, a, q)
                    else:
                        continue
                    cut = c if cut is None else min(cut, c)
                    break
            if cut is None:
                return m
            m = cut - cut % self.page_size
        return 0

    def _cut(self, root: TreeNode, path: list[TreeNode], m: int) -> list[TreeNode]:
        """Shorten ``path`` to end exactly at position m (splitting the node across it)."""
        out = []
        for a, b, node in self._spans(path):
            if b <= m:
                out.append(node)
            else:
                if a < m:
                    out.append(self._split(node, m - a))
                break
        return out

    def _rows(self, path: list[TreeNode], g: int, lo: int, hi: int) -> torch.Tensor:
        parts = []
        for a, b, node in self._spans(path):
            if b <= lo or a >= hi:
                continue
            assert node.win[g] is not None, "windowed rows missing in a usable prefix"
            parts.append(node.win[g][max(lo, a) - a : min(hi, b) - a])
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.int64)

    @staticmethod
    def _path_to(node: TreeNode) -> list[TreeNode]:
        """Nodes from the root's child down to ``node``."""
        out = []
        while node is not None and node.parent is not None:
            out.append(node)
            node = node.parent
        return out[::-1]

    def _point_windows(self, req: "Req", path: list[TreeNode], m: int) -> None:
        """Fill ``req``'s windowed tables with the cached rows its next query reads, and
        lock them (locking may split nodes, so the path is re-read per family)."""
        last = path[-1] if path else None
        for g in range(1, self.n_fam):
            lo = self._window_lo(g, m)
            if last is None:
                req.win_locks[g] = None
                continue
            if lo < m:
                rows = self._rows(self._path_to(last), g, lo, m)
                self.tables[g][req.req_pool_idx, lo:m] = rows.to(self.tables[g].device)
            req.win_locks[g] = self._lock_window(last, g, m - lo)

    def assign_prefix(self, req: "Req", key: list[int]) -> None:
        root, path = self._walk(req.cache_namespace, key)
        m = sum(len(n.key) for n in path)
        if self.n_fam > 1 and m:
            cut = self._usable(path, m)
            if cut < m:
                path = self._cut(root, path, cut)
                m = cut
        node = path[-1] if path else root
        indices = torch.cat([n.value for n in path]) if path else torch.empty(0, dtype=torch.int64)
        req.prefix_indices, req.last_node = indices, node
        self.inc_lock_ref(node)
        if m:
            self.tables[0][req.req_pool_idx, :m] = indices.to(self.tables[0].device)
        req.kv_pages = self.node_pages(node) if m else []
        self._init_windows(req, m)
        if self.n_fam > 1 and m:
            self._point_windows(req, path, m)

    def release_prefix(self, req: "Req") -> None:
        for g in range(1, self.n_fam):
            self.release_window_lock(req, g)
        self.dec_lock_ref(req.last_node)

    def _adopt_windows(self, req: "Req", namespace: Hashable, tokens: list[int], own: int) -> None:
        """After inserting ``tokens``: every node over positions [own, len(tokens)) that has
        no rows of a windowed family takes the request's (where it still has them), and so
        does a sparse node (checkpoints only) for which the request has every row and which no
        request reads; the request's rows for nodes that had their own are freed as
        duplicates. The request then owns no windowed rows below len(tokens)."""
        n = len(tokens)
        _, path = self._walk(namespace, tokens)
        assert sum(len(x.key) for x in path) == n
        ckpt, spans_sparse = self.state_ckpt, req.state_sparse
        if ckpt is not None and spans_sparse:
            # nodes over the request's rows end where a sparse span's body does (and where it starts):
            # each node is then all checkpoints or all rows
            cuts = sorted({x for s, e in spans_sparse for g in ckpt.families
                           for x in (s, e - self.windows[g]) if own < x < n})
            if cuts:
                for x in cuts:
                    for a, b, node in self._spans(path):
                        if a < x < b:
                            self._split(node, x - a)
                            break
                    _, path = self._walk(namespace, tokens)
        for g in range(1, self.n_fam):
            alloc = self.allocators[g]
            p = alloc.page_size
            start = req.win_start[g]  # the request has rows for [start, n)
            spans = list(self._spans(path))
            k = 0
            while k < len(spans):
                a, b, node = spans[k]
                k += 1
                if b <= max(own, start):
                    continue
                if node.win[g] is None and a < start:  # split off the part the request has rows for
                    upper = self._split(node, start - a)
                    path[path.index(node)] = node  # (node object is now the lower part)
                    path.insert(path.index(node), upper)
                    spans = list(self._spans(path))
                    k = next(i for i, (a2, _, _) in enumerate(spans) if a2 == start)
                    continue
                lo = max(a, start)
                sparse_here = ckpt is not None and g in ckpt.windows and any(
                    s_ <= a < e_ - self.windows[g] for s_, e_ in spans_sparse)
                if node.win[g] is None:  # adopt the request's rows
                    node.win[g] = self.tables[g][req.req_pool_idx, a:b].clone()
                    self._hold(node, g)
                    if p > 1:
                        first = start // p
                        node.win_pages[g] = req.win_pages[g][a // p - first : b // p - first]
                    elif sparse_here:
                        node.win_stride[g] = ckpt.stride
                elif p == 1 and node.win_stride[g] and not sparse_here and a >= start and node.win_lock[g] == 0:
                    # a sparse node (checkpoints only) that nobody reads takes the request's rows of every position,
                    # so that prefixes ending inside it are usable again: a chat template's opening first cached by a
                    # long prompt's sparse forward otherwise sent every later prompt back to the block start (0)
                    self._drop_window(node, g)
                    node.win[g] = self.tables[g][req.req_pool_idx, a:b].clone()
                    self._hold(node, g)
                elif p == 1:  # duplicates of rows the tree has
                    self._free_req_rows(req, g, lo, b)
                else:
                    first = start // p
                    alloc.free_pages(req.win_pages[g][lo // p - first : b // p - first])
            if p > 1:
                del req.win_pages[g][: max(0, n // p - start // p)]
            req.win_start[g] = max(start, n)
        state_rows.prune(ckpt, req)

    def _insert_req(self, req: "Req") -> tuple[list[int], torch.Tensor, int]:
        """Insert the request's committed (page-aligned) KV; free our copies of what the
        tree already held beyond our own prefix. Returns (tokens, row, cached length)."""
        p = self.page_size
        n = req.kv_committed_len if p == 1 else req.kv_committed_len - req.kv_committed_len % p
        tokens = req.fill_ids[:n]
        row = self.req_to_token_pool.req_to_token[req.req_pool_idx]
        kv = row[:n].clone()
        already = self.insert(req.cache_namespace, tokens, kv, req.kv_pages[: n // p] if p > 1 else None)
        own = len(req.prefix_indices)
        if p == 1:
            self.allocator.free(kv[own:already])
        else:
            self.allocator.free_pages(req.kv_pages[own // p : already // p])
        if self.n_fam > 1 and n > own:
            self._adopt_windows(req, req.cache_namespace, tokens, own)
        return tokens, row, already

    def cache_finished_req(self, req: "Req") -> None:
        tokens, _, _ = self._insert_req(req)
        if self.page_size > 1:  # pages past the inserted full pages (partial last page)
            self.allocator.free_pages(req.kv_pages[len(tokens) // self.page_size :])
            req.kv_pages = []
        self._free_own_windows(req)
        self.release_prefix(req)
        self.req_to_token_pool.free(req.req_pool_idx)

    def cache_unfinished_req(self, req: "Req") -> None:
        tokens, row, _ = self._insert_req(req)
        root, path = self._walk(req.cache_namespace, tokens)
        indices = torch.cat([n.value for n in path]) if path else torch.empty(0, dtype=torch.int64)
        node = path[-1] if path else root
        assert len(indices) == len(tokens)
        start = len(req.prefix_indices)
        # (through the table, not the row view: a layer split repeats table writes on its devices)
        self.tables[0][req.req_pool_idx, start : len(tokens)] = indices[start:]
        if self.page_size > 1:  # our pages now point at the tree's; the partial page stays ours
            req.kv_pages[: len(tokens) // self.page_size] = self.node_pages(node)
        self.release_prefix(req)
        self.inc_lock_ref(node)
        req.prefix_indices = indices
        req.last_node = node
        if self.n_fam > 1 and tokens:
            self._point_windows(req, path, len(tokens))
