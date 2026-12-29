"""Unit tests for loop declarations, cache layouts and the radix cache."""

import pytest
import torch

from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import LAST_LOOP, PER_LOOP, LoopSpec
from simpleloop.mem_cache.memory_pool import ReqToTokenPool, TokenToKVPoolAllocator
from simpleloop.mem_cache.radix_cache import RadixCache


def test_loop_spec_ranges():
    spec = LoopSpec(default_loops=2, min_loops=1, max_loops=4, kv_policies=(PER_LOOP, LAST_LOOP))
    assert spec.check_loops(3) == 3
    with pytest.raises(ValueError):
        spec.check_loops(5)
    assert spec.check_loops(5, allow_untrained=True) == 5
    with pytest.raises(ValueError):
        spec.check_kv_policy("shared_first")
    assert LoopSpec.fixed(2).min_loops == LoopSpec.fixed(2).max_loops == 2


def test_build_layout_policies():
    slots = {i: KVSlotSpec(2, 16) for i in range(4)}
    per = build_layout(PER_LOOP, slots, looped_layers=[1, 2], max_loops=3)
    # 2 non-looped layers once + 2 looped layers x 3 loops
    assert per.num_slots == 2 + 2 * 3
    assert len({per.slot(1, r) for r in range(3)}) == 3
    assert per.slot(0) != per.slot(3)
    # loop-major order: all loop-0 slots come first
    assert max(per.slot(i, 0) for i in range(4)) < min(per.slot(1, 1), per.slot(2, 1))

    last = build_layout(LAST_LOOP, slots, looped_layers=[1, 2], max_loops=3)
    assert last.num_slots == 4
    assert last.slot(1, 0) == last.slot(1, 2)
    with pytest.raises(KeyError):
        per.slot(0, 1)  # prelude layers are only visited at loop 0
    assert per.bytes_per_token(2) == 8 * 2 * 2 * 16 * 2


def _cache(size=64):
    pool = ReqToTokenPool(4, 128, torch.device("cpu"))
    alloc = TokenToKVPoolAllocator(size, torch.device("cpu"))
    return RadixCache(pool, alloc), alloc


def test_no_prefix_cache_batched_release_matches_per_request():
    """NoPrefixCache.cache_finished_reqs (the requests that end with their prefill): every allocator's free list
    and the request rows as from cache_finished_req request by request, windows partly trimmed."""
    from types import SimpleNamespace

    from simpleloop.mem_cache.radix_cache import NoPrefixCache

    def run(batched):
        pool = ReqToTokenPool(4, 64, torch.device("cpu"), num_families=3)
        allocs = [TokenToKVPoolAllocator(256, torch.device("cpu")) for _ in range(3)]
        cache = NoPrefixCache(pool, allocs[0], allocators=allocs, windows=[None, 8, 4])
        reqs = []
        for n, start in ((20, 0), (5, 0), (33, 26)):  # the third's window rows below 26 are gone already
            r = SimpleNamespace(req_pool_idx=pool.alloc(), kv_committed_len=n, prefix_indices=None)
            cache._init_windows(r, 0)
            for g in range(3):
                pool.tables[g][r.req_pool_idx, :n] = allocs[g].alloc(n)
            for g in (1, 2):
                cache._free_req_rows(r, g, 0, start)
                r.win_start[g] = start
            reqs.append(r)
        if batched:
            cache.cache_finished_reqs(reqs)
        else:
            for r in reqs:
                cache.cache_finished_req(r)
        return [a.free_slots.tolist() for a in allocs], sorted(pool.free_slots), [r.win_start for r in reqs]

    assert run(True) == run(False)


@pytest.mark.parametrize("page_size", [1, 4])
def test_radix_eviction_heap_against_a_fresh_walk(page_size):
    """Random inserts (shared prefixes, splits), locks, unlocks and evictions: after every one the heap ``evict`` keeps
    with the tree gives the unlocked leaves least recently used first, as a walk of the tree would, and a tree whose
    ``evict`` takes a fresh walk at every call (the former code) evicts the same nodes: the same tree, the same free
    pages. ``total_size`` (a count) is what a walk of the tree sums."""
    import heapq
    import random

    from simpleloop.mem_cache.memory_pool import PagedTokenToKVPoolAllocator

    class Fresh(RadixCache):
        def evict(self, num_tokens):
            leaves = [n for n in self._iter_nodes() if not n.children and n.lock_ref == 0]
            heapq.heapify(leaves)
            freed = 0
            while freed < num_tokens and leaves:
                node = heapq.heappop(leaves)
                parent = node.parent
                if parent is None or node.lock_ref > 0:
                    continue
                if self.page_size > 1:
                    self.allocator.free_pages(node.pages)
                else:
                    self.allocator.free(node.value)
                freed += len(node.key)
                self._evictable -= len(node.key)
                del parent.children[self._ckey(node.key)]
                if parent.parent is not None and not parent.children and parent.lock_ref == 0:
                    heapq.heappush(leaves, parent)

    def make(cls):
        pool = ReqToTokenPool(4, 512, torch.device("cpu"))
        alloc = (TokenToKVPoolAllocator(160, torch.device("cpu")) if page_size == 1
                 else PagedTokenToKVPoolAllocator(160, page_size, torch.device("cpu")))
        return cls(pool, alloc), alloc, []

    def take(alloc, n):  # (slots, pages) of n tokens, or None
        if page_size == 1:
            v = alloc.alloc(n)
            return None if v is None else (v, None)
        pages = alloc.alloc_pages(n // page_size)
        if pages is None:
            return None
        return torch.tensor([p * page_size + i for p in pages for i in range(page_size)]), pages

    def dump(node):
        return [(tuple(c.key), c.lock_ref, dump(c)) for _, c in sorted(node.children.items(), key=lambda kv: str(kv[0]))]

    rng = random.Random(7)
    heads = [[rng.randrange(1, 9) for _ in range(page_size * rng.randrange(1, 4))] for _ in range(5)]
    keys = []
    trees = [make(RadixCache), make(Fresh)]
    for step in range(600):
        op = rng.random()
        insert = op < 0.45 or not keys
        if insert:
            key = rng.choice(heads)[: page_size * rng.randrange(0, 3)] + [rng.randrange(1, 9) for _ in range(page_size * rng.randrange(1, 4))]
            keys.append(key)
        else:
            key = rng.choice(keys)
            n = rng.randrange(1, 40)
        for cache, alloc, locked in trees:
            if insert:
                got = take(alloc, len(key))
                if got is None:
                    cache.evict(len(key))
                    got = take(alloc, len(key))
                if got is None:
                    continue
                v, pages = got
                m = cache.insert("ns", key, v, pages)
                if m:  # (the duplicates of what the tree holds go back, as the engine does)
                    if page_size == 1:
                        alloc.free(v[:m])
                    else:
                        alloc.free_pages(pages[: m // page_size])
            elif op < 0.65:
                _, node = cache.match_prefix("ns", key)
                cache.inc_lock_ref(node)
                locked.append(node)
            elif op < 0.85 and locked:
                cache.dec_lock_ref(locked.pop(step % len(locked)))
            else:
                cache.evict(n)
        (a, aa, la), (b, ba, lb) = trees
        fresh = sorted((x for x in a._iter_nodes() if not x.children and x.lock_ref == 0), key=lambda x: x.last_access_time)
        assert a.eviction_order(0) == fresh, step
        assert dump(a.roots.get("ns", a._root("ns"))) == dump(b.roots.get("ns", b._root("ns"))), step
        assert a.evictable_size() == b.evictable_size(), step
        assert a.total_size() == sum(len(x.key) for x in a._iter_nodes()), step  # (a count kept as the tree changes)
        free = [(x.free_slots.tolist() if page_size == 1 else sorted(x.free_list)) for x in (aa, ba)]
        assert free[0] == free[1], step


def test_radix_eviction_heap_stays_small():
    """A node locked and unlocked again and again (each unlock queues it once more) leaves one entry behind in the
    heap: dead and duplicate entries go when it has doubled."""
    cache, alloc = _cache()
    cache.insert("ns", [1, 2, 3], alloc.alloc(3))
    _, node = cache.match_prefix("ns", [1, 2, 3])
    for _ in range(500):
        cache.inc_lock_ref(node)
        cache.dec_lock_ref(node)
    assert len(cache._heaps[0]) < 100 and cache.eviction_order(0) == [node]


def test_radix_match_split_and_namespaces():
    cache, alloc = _cache()
    v = alloc.alloc(6)
    assert cache.insert("d2", [1, 2, 3, 4, 5, 6], v) == 0
    idx, node = cache.match_prefix("d2", [1, 2, 3, 9])
    assert idx.tolist() == v[:3].tolist()  # split at the divergence
    assert cache.match_prefix("d3", [1, 2, 3])[0].numel() == 0  # other depth: no hit
    assert cache.insert("d2", [1, 2, 3, 7], torch.tensor([90, 91, 92, 93])) == 3
    assert cache.total_size() == 7


def test_radix_peek_matches_without_touching_the_tree():
    """peek_prefix_len: what match_prefix would return, with no node split (the scheduler asks
    it for every waiting request every round)."""
    cache, alloc = _cache()
    cache.insert("ns", [1, 2, 3, 4, 5, 6], alloc.alloc(6))
    cache.insert("ns", [1, 2, 3, 7, 8], torch.tensor([50, 51, 52, 53, 54]))  # splits at 3

    def nodes(n):
        return 1 + sum(nodes(c) for c in n.children.values())

    before = nodes(cache.roots["ns"])
    for key in ([1, 2, 3, 4, 5, 6, 9], [1, 2, 3, 7], [1, 2, 9], [1, 2, 3, 4, 5], [9], []):
        assert cache.peek_prefix_len("ns", key) == _common(cache, key), key
    assert cache.peek_prefix_len("other", [1, 2, 3]) == 0 and "other" not in cache.roots
    assert nodes(cache.roots["ns"]) == before  # [1, 2, 3, 4, 5] ends inside a node: not split


def _common(cache, key):
    """The longest prefix of ``key`` the tree holds, by brute force."""
    return max(n for n in range(len(key) + 1) if _is_prefix(cache.roots["ns"], key[:n]))


def _is_prefix(node, key):
    """Whether ``key`` is a prefix of some root-to-node token string below ``node``."""
    if not key:
        return True
    for child in node.children.values():
        k = child.key
        m = min(len(k), len(key))
        if list(k[:m]) == list(key[:m]) and (len(key) <= len(k) or _is_prefix(child, key[len(k):])):
            return True
    return False


def test_match_len_compares_blocks_as_a_token_loop_does():
    """``_match_len`` (whole blocks compared as slices, at an offset into the second key) against a loop over tokens:
    differences before, at and after block edges, keys of every relative length."""
    import random

    from simpleloop.mem_cache.radix_cache import _MATCH_BLOCK, _match_len

    def loop(a, b, at):
        i = 0
        while i < len(a) and at + i < len(b) and a[i] == b[at + i]:
            i += 1
        return i

    rng = random.Random(3)
    for _ in range(3000):
        n = rng.choice([0, 1, _MATCH_BLOCK - 1, _MATCH_BLOCK, _MATCH_BLOCK + 1, 3 * _MATCH_BLOCK, rng.randrange(400)])
        a = [rng.randrange(4) for _ in range(n)]
        at = rng.randrange(0, 50)
        b = [rng.randrange(4) for _ in range(at)] + a[: rng.randrange(n + 1)] + [rng.randrange(4) for _ in range(rng.randrange(80))]
        if b[at:] and rng.random() < 0.5:  # a difference at a chosen place
            k = rng.choice([0, _MATCH_BLOCK - 1, _MATCH_BLOCK, rng.randrange(len(b) - at)]) % (len(b) - at)
            b[at + k] = 9
        assert _match_len(a, b, at) == loop(a, b, at), (a, b, at)
    # templated keys (a chat template repeated before every turn): the same blocks at other offsets of ``b``, so a block
    # compared at the wrong offset agrees where the right one does not, and the other way round
    seen = 0
    for _ in range(2000):
        t = [rng.randrange(4) for _ in range(rng.choice([_MATCH_BLOCK, _MATCH_BLOCK + 1, 2 * _MATCH_BLOCK, 100]))]
        turns = [[rng.randrange(4) for _ in range(rng.choice([0, 3, _MATCH_BLOCK, 90]))] for _ in range(3)]
        b = [rng.randrange(4) for _ in range(rng.choice([0, 1, 7]))]
        starts = []
        for u in turns:
            starts.append(len(b))
            b += t + u
        a = t + rng.choice(turns + [[rng.randrange(4) for _ in range(40)]]) + t[: rng.randrange(len(t) + 1)]
        for at in starts + [rng.randrange(len(b))]:
            got, want = _match_len(a, b, at), loop(a, b, at)
            assert got == want, (a, b, at)
            seen += want >= _MATCH_BLOCK
    assert seen > 1000


@pytest.mark.parametrize("templated", [False, True], ids=["random", "templated"])
@pytest.mark.parametrize("page_size", [1, 4])
def test_radix_long_keys_along_deep_paths(page_size, templated):
    """Keys of hundreds of tokens (blocks of ``_match_len``) that share prefixes of every length, inserted one after the
    other (a deep path, as a chat's turns make): ``insert`` returns the cached length, ``peek_prefix_len`` and
    ``match_prefix`` what the tree holds (brute force), the slots match those inserted, ``total_size`` the tokens.
    ``templated``: the keys' turns are made of a few repeated 64-token blocks (a chat template before every turn), so a
    node's key holds the same blocks at other offsets."""
    import random

    from simpleloop.mem_cache.radix_cache import _MATCH_BLOCK

    from simpleloop.mem_cache.memory_pool import PagedTokenToKVPoolAllocator

    rng = random.Random(5)
    pool = ReqToTokenPool(4, 4096, torch.device("cpu"))
    alloc = (TokenToKVPoolAllocator(1 << 16, torch.device("cpu")) if page_size == 1
             else PagedTokenToKVPoolAllocator(1 << 16, page_size, torch.device("cpu")))
    cache = RadixCache(pool, alloc)
    keys, slot_of = [], {}
    blocks = [[rng.randrange(3) for _ in range(_MATCH_BLOCK)] for _ in range(2)]
    for _ in range(120):
        base = rng.choice(keys) if keys and rng.random() < 0.8 else []
        cut = rng.randrange(len(base) + 1) // page_size * page_size
        tail = [rng.randrange(3) for _ in range(page_size * rng.randrange(1, 60))]
        if templated:
            tail = [x for _ in range(rng.randrange(1, 4)) for x in rng.choice(blocks)] + tail[: page_size * rng.randrange(3)]
        key = base[:cut] + tail
        held = _common(cache, key) // page_size * page_size if cache.roots else 0
        assert cache.peek_prefix_len("ns", key) == held
        value = torch.arange(len(key)) + 10_000 * len(keys)
        pages = [int(v) // page_size for v in value[::page_size]] if page_size > 1 else None
        assert cache.insert("ns", key, value, pages) == held
        for i in range(held, len(key)):  # (a slot belongs to its whole page: siblings may share a page's first tokens)
            slot_of[tuple(key[: (i // page_size + 1) * page_size]), i % page_size] = int(value[i])
        keys.append(key)
        probe = rng.choice(keys)[: rng.randrange(1, 400)]
        idx, _ = cache.match_prefix("ns", probe)
        m = _common(cache, probe) // page_size * page_size
        assert len(idx) == m and idx.tolist() == [slot_of[tuple(probe[: (i // page_size + 1) * page_size]), i % page_size]
                                         for i in range(m)]
    assert cache.total_size() == sum(len(n.key) for n in cache._iter_nodes())


def test_an_admission_takes_out_its_entries_and_keeps_the_others_in_order():
    """``_take_out`` (an admission rebuilds only the queue's head it looked at): the entries at the positions taken leave,
    the others keep their order, those it skipped (held back for a prefix being computed) in front of the rest."""
    import random
    from collections import deque

    from simpleloop.managers.scheduler import _take_out

    rng = random.Random(7)
    for _ in range(500):
        q = deque(range(rng.randint(1, 30)))
        taken = set(rng.sample(range(len(q)), rng.randint(1, min(len(q), 8))))
        want = [x for i, x in enumerate(q) if i not in taken]
        _take_out(q, taken)
        assert list(q) == want


def test_window_trim_rows_built_at_once_are_those_built_one_request_at_a_time():
    """``trim_windows``' (request row, position) pairs, built at once for ranges (a decode step's single positions, a
    prefill's longer ranges) or with a sparse span's positions among them, are the pairs and the order of a tensor per
    request (the former code): the same rows go back to the allocator in the same order."""
    import random

    from simpleloop.managers.schedule_batch import _rows_at

    def one_by_one(segs):
        rows, pos = [], []
        for r, p in segs:
            p = torch.arange(*p, dtype=torch.int64) if isinstance(p, tuple) else p
            rows.append(torch.full((p.numel(),), r, dtype=torch.int64))
            pos.append(p)
        return torch.stack([torch.cat(rows), torch.cat(pos)])

    rng = random.Random(0)
    for _ in range(500):
        segs = []
        for _ in range(rng.randint(1, 20)):
            a, kind = rng.randrange(100), rng.random()
            if kind < 0.4:
                segs.append((rng.randrange(50), (a, a + 1)))
            elif kind < 0.8 or rng.random() < 0.5:
                segs.append((rng.randrange(50), (a, a + rng.randint(1, 30))))
            else:
                segs.append((rng.randrange(50), torch.tensor(sorted(rng.sample(range(200), rng.randint(1, 9))))))
        assert torch.equal(_rows_at(segs), one_by_one(segs)), segs


def test_radix_lock_and_evict():
    cache, alloc = _cache()
    a, b = alloc.alloc(4), alloc.alloc(4)
    cache.insert("ns", [1, 2, 3, 4], a)
    cache.insert("ns", [5, 6, 7, 8], b)
    _, node = cache.match_prefix("ns", [1, 2, 3, 4])
    cache.inc_lock_ref(node)
    assert cache.evictable_size() == 4
    free_before = alloc.available_size()
    cache.evict(100)
    assert alloc.available_size() == free_before + 4  # only the unlocked branch
    assert cache.match_prefix("ns", [1, 2, 3, 4])[0].numel() == 4
    cache.dec_lock_ref(node)
    cache.evict(100)
    assert cache.total_size() == 0


def test_token_allocator_hands_out_16_byte_aligned_slots():
    """Kernels reading slot tensors specialize on 16-byte pointer alignment: a view at an
    odd offset into the free list would compile a second variant mid-serving."""
    alloc = TokenToKVPoolAllocator(64, torch.device("cpu"))
    a, b, c = alloc.alloc(3), alloc.alloc(5), alloc.alloc(2)
    for t in (a, b, c):
        assert t.data_ptr() % 16 == 0
    assert a.tolist() == [1, 2, 3] and b.tolist() == [4, 5, 6, 7, 8] and c.tolist() == [9, 10]
    assert alloc.available_size() == 64 - 10


def test_pad_rows_aligns_every_row():
    from simpleloop.utils.device import pad_rows

    assert pad_rows([[1, 2, 3], [4, 5, 6]], 4) == [[1, 2, 3, 0], [4, 5, 6, 0]]
    assert pad_rows([[1, 2], [3]], 2) == [[1, 2], [3, 0]]
    rows = torch.tensor(pad_rows([[1, 2, 3]] * 5, 4), dtype=torch.int32)[:, :3]
    assert all(rows[k].data_ptr() % 16 == 0 for k in range(5))


def test_cuda_major_is_torchs_answer_asked_once_per_device(monkeypatch):
    """``cuda_major``: ``torch.cuda.get_device_capability(device)[0]``, looked up once per device index (the eager
    forward's kernels ask at every layer visit)."""
    from simpleloop.utils import device as D

    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=None: calls.append(index) or (10 + index, 0))
    D._cuda_major.cache_clear()
    try:
        assert D.cuda_major(torch.device("cuda", 1)) == 11 and D.cuda_major(1) == 11
        assert D.cuda_major(torch.device("cuda", 2)) == 12 and D.cuda_major(torch.device("cuda", 1)) == 11
        assert calls == [1, 2]
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
        assert D.cuda_major(torch.device("cuda")) == 12 and calls == [1, 2]
    finally:
        D._cuda_major.cache_clear()


def test_host_cdiv_and_next_power_of_2_are_tritons():
    """``triton_ops.cdiv`` / ``next_power_of_2``: Triton's own functions called without their constexpr wrapper (the
    host code of the kernels' launches), the same values everywhere, zero and negative arguments included."""
    triton = pytest.importorskip("triton")  # not installed with the CPU wheel of torch

    from simpleloop.kernels.triton_ops import cdiv, next_power_of_2

    for n in [*range(-3, 2100), 2**31 - 1, 2**31, 2**40 + 3]:
        assert next_power_of_2(n) == triton.next_power_of_2(n)
        for d in (1, 2, 3, 16, 128, 1000):
            assert cdiv(n, d) == triton.cdiv(n, d)


def test_paged_allocator_keeps_pages_contiguous_per_request():
    """Paged kernels read a request's KV through ``req_to_token[row, ::P] // P``: every
    page must hold consecutive positions of one request, also after prefix-cache hits,
    chunked prefill and decode across page boundaries."""
    from conftest import random_prompts, strong_engine
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    p = 4
    engine = strong_engine("ouro", page_size=p, chunked_prefill_size=7)
    sch, runner = engine.scheduler, engine.runner
    base = random_prompts(1, 13, 13, seed=1)[0]
    engine.generate(input_ids=base, sampling_params={"max_new_tokens": 3, "temperature": 0.0})  # cache a prefix
    prompts = [base + [5, 6], base[:9] + [7] * 6, random_prompts(1, 11, 11, seed=2)[0]]
    reqs = [Req(f"r{i}", ids, SamplingParams(max_new_tokens=9, temperature=0.0), runner.default_loops,
                runner.runtime.kv_policy) for i, ids in enumerate(prompts)]
    for r in reqs:
        sch.add_request(r)
    seen_hit = False
    for _ in range(12):
        sch.step()
        for r in sch.running:
            n = r.kv_committed_len
            row = runner.req_to_token_pool.req_to_token[r.req_pool_idx, :n].cpu()
            pos = torch.arange(n)
            assert torch.equal(row // p, torch.tensor(r.kv_pages)[pos // p]), r.rid
            assert torch.equal(row % p, pos % p), r.rid
            assert len(r.prefix_indices) % p == 0
            seen_hit |= len(r.prefix_indices) > 0
    assert seen_hit, "no request hit the prefix cache"
    sch.abort(list(sch.running))


def test_default_context_is_what_the_checkpoint_declares():
    """``max_context_len`` left unset (round 8): the smallest of vLLM's context keys on the config and its
    ``text_config`` (Inkling 2 Mini declares only ``text_config.model_max_length``), at most the model class's cap
    (131072 by default, none for Inkling 2 Mini); 8192 when none is declared."""
    from simpleloop.model_executor.model_runner import declared_context_len, default_context_len
    from simpleloop.utils.hf_config import HFConfig

    assert default_context_len(HFConfig({"max_position_embeddings": 262144})) == 131072  # (the default cap)
    assert default_context_len(HFConfig({"max_position_embeddings": 262144}), None) == 262144
    assert default_context_len(HFConfig({"text_config": {"model_max_length": 1048576}}), None) == 1048576
    assert declared_context_len(HFConfig({"max_position_embeddings": 65536, "text_config": {"seq_length": 32768}})) == 32768
    assert declared_context_len(HFConfig({"vocab_size": 10, "text_config": None})) is None
    assert default_context_len(HFConfig({})) == 8192


# ------------------------------------------------------ CUDA graphs' static index tables (sizes only: CPU)
def _index_backend(cls, windows):
    """A token-level attention backend with only what its graph tables' sizing reads (no FlashInfer, no GPU)."""
    b = object.__new__(cls)
    b.device, b.windows = torch.device("cpu"), list(windows)
    b.pool_tokens = 50_000  # (what round 8's merge bounded the full-attention table by)
    return b


@pytest.mark.parametrize("name", ["flashinfer", "rel_bias"])
def test_decode_graph_index_tables_take_shared_prefixes(name):
    """Requests behind one cached prefix each have an index entry per position of it, so a decode batch's entries can
    outnumber the KV pool's tokens: a decode graph's full-attention table is sized for ``max_bs`` requests at the
    context length (round 8's merge bounded it by the pool: such batches decoded eagerly), at most
    ``GRAPH_INDEX_MAX_ENTRIES`` (Inkling 2 Mini's 1M positions), with an entry more per graph slot for padding rows."""
    from simpleloop.attention.flashinfer_backend import FlashInferAttnBackend
    from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

    b = _index_backend(FlashInferAttnBackend if name == "flashinfer" else RelBiasAttnBackend, (None, 512))
    b.init_cuda_graph_state(64, 8192)
    # 64 requests behind a 2048-token prefix with 552 tokens of their own: 37k tokens of KV, 166k index entries
    assert b.cuda_graph_fits([2600] * 64) and not b.cuda_graph_fits([8192] * 64 + [1])
    table = b.cg_indices if name == "flashinfer" else b.cg["indices"]
    assert table[None].numel() == 64 * 8192 + 64 and table[512].numel() == 64 * 512 + 64
    from simpleloop.attention.base import GRAPH_INDEX_MAX_ENTRIES, graph_index_capacity

    assert graph_index_capacity(256, 1 << 20, None) == GRAPH_INDEX_MAX_ENTRIES == 256 * 131072
    assert graph_index_capacity(256, 1 << 20, 1024) == 256 * 1024
    assert graph_index_capacity(4, 1 << 26, None) == 1 << 26  # (one request at the context length, always)


def test_flashinfer_mixed_graphs_reserve_a_request_for_the_prompt(monkeypatch):
    """The prompt part of a FlashInfer mixed graph's index tables holds a request's worth (the context length, at most
    the window) and a chunk, whatever the KV pool's size; ``mixed_graph_fits`` checks what the prompt reads of its
    prefix against it, and ``_tables`` refuses to fill past a static table (its Triton kernel checks no bounds)."""
    import sys
    import types

    from simpleloop.attention.flashinfer_backend import FlashInferAttnBackend

    b = _index_backend(FlashInferAttnBackend, (None, 512))
    b.pool_tokens, b.mixed_attn = 8192, "split"
    b.init_cuda_graph_state(256, 16384)
    b.init_mixed_graph_state(1024)
    assert b.mx_indices[None].numel() == 16384 + 1024 and b.mx_indices[512].numel() == 512 + 1024
    # a 1024-token prompt riding as 3 chunks of 342 (bucket 384): the third behind 684 tokens
    assert b.mixed_graph_fits(384, [100] * 8, 684) and b.mixed_graph_fits(1024, [100] * 8, 16384)
    assert not b.mixed_graph_fits(1024, [100] * 8, 16385) and not b.mixed_graph_fits(64, [16384] * 300)
    filled = []
    fake = types.ModuleType("simpleloop.kernels.triton_ops")
    fake.fill_kv_indices = lambda table, req, start, lens, ptr, dst, max_len=None: filled.append(dst.numel())
    monkeypatch.setitem(sys.modules, "simpleloop.kernels.triton_ops", fake)
    b.tables = {w: torch.zeros(4, 32768, dtype=torch.int64) for w in b.windows}
    b._tables([1], [684 + 384], [684], out=b.mx_indices)
    assert filled == [684 + 384, 511 + 384]
    with pytest.raises(AssertionError):
        b._tables([1], [16384 + 1024 + 1], [0], out=b.mx_indices)


def test_decode_graphs_beyond_the_default_bound_write_into_the_largest_graphs_logits():
    """Decode graphs of the default depth keep logits of their own up to the default bound (as before: no copy) and
    the largest graph's beyond it, so that what they keep is the default bound's rows plus one buffer, not the sum of
    every captured size (the square of the bound: TML at 512 kept 12.5 GiB and ran out of memory at start-up)."""
    from simpleloop.model_executor import cuda_graph_runner as CG

    sizes = CG.default_batch_sizes(512)
    own = [b for b in sizes if CG.own_logits(b, 512, True)]
    assert own == [b for b in sizes if b <= CG.DEFAULT_MAX_BS] + [512]
    assert sum(own) == sum(CG.default_batch_sizes(CG.DEFAULT_MAX_BS)) + 512 < sum(sizes) / 3
    assert all(CG.own_logits(b, CG.DEFAULT_MAX_BS, True) for b in CG.default_batch_sizes(CG.DEFAULT_MAX_BS))
    assert all(CG.own_logits(b, 512, False) for b in sizes)  # (speculative decoding: every graph its own)


def test_the_largest_decode_graph_follows_the_running_bound(monkeypatch):
    """``graph_max_bs``: unset, decode graphs go up to ``max_running_requests`` (a step past the largest graph runs
    eagerly: TML on B200 at a bound of 512 with graphs up to 256 took 1.9-3.2x as long), at most ``DEFAULT_MAX_BS``
    with speculative decoding (every graph keeps its own logits there); set, it is capped at the bound. The
    tensor-parallel all-reduce buffers are sized from the same value."""
    from types import SimpleNamespace

    import simpleloop.kernels.tp_allreduce as AR
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.distributed import tensor_parallel as TP
    from simpleloop.model_executor import cuda_graph_runner as CG

    def args(**kw):
        return ServerArgs(model_path="m", **kw)

    assert CG.graph_max_bs(args()) == 256 == CG.DEFAULT_MAX_BS  # (the default bound: the graphs of before)
    assert CG.graph_max_bs(args(max_running_requests=64)) == 64
    assert CG.graph_max_bs(args(max_running_requests=512)) == 512
    assert CG.graph_max_bs(args(max_running_requests=1000)) == 1000
    assert CG.default_batch_sizes(CG.graph_max_bs(args(max_running_requests=1000)))[-1] == 1000
    assert CG.graph_max_bs(args(max_running_requests=512, cuda_graph_max_bs=384)) == 384
    assert CG.graph_max_bs(args(max_running_requests=128, cuda_graph_max_bs=384)) == 128
    assert CG.graph_max_bs(args(max_running_requests=512, speculative_algorithm="ngram")) == CG.DEFAULT_MAX_BS
    assert CG.graph_max_bs(args(max_running_requests=64, speculative_algorithm="ngram")) == 64
    assert CG.graph_max_bs(args(max_running_requests=512, cuda_graph_max_bs=512, speculative_algorithm="ngram")) == 512

    made = []

    class Kernel:
        cap = 0

        def __init__(self, devices, max_elements, lamport_elements=None, mc_elements=None):
            made.append((max_elements, lamport_elements, mc_elements))

    monkeypatch.setattr(AR, "AllReduce", Kernel)
    tp = object.__new__(TP.TensorParallel)  # (four ranks "on CUDA" whose start-up launch is skipped)
    tp._cuda, tp.same_gpu, tp.size, tp._meet = True, False, 4, lambda launch: None
    tp.devices = [torch.device("cpu")] * 4
    hidden = 64
    for bound, want in ((256, 256), (512, 512), (8192, 8192)):
        made.clear()
        runner = SimpleNamespace(dtype=torch.bfloat16, args=args(max_running_requests=bound, chunked_prefill_size=1024),
                                 hf_config=SimpleNamespace(hidden_size=hidden))
        assert tp.create_kernel(runner)
        tokens, rows, mc = made[0]
        assert tokens == max(want, CG.PREFILL_BUCKETS[-1]) * hidden
        assert rows == max(want, TP.FUSE_MAX_TOKENS) * hidden and mc == max(want, TP.FUSE_MAX_TOKENS) * hidden


def test_the_graph_runner_and_the_settings_record_take_the_running_bound_s_graph_limit():
    """Review 25: the graph runner sizes its decode graphs and the attention backend's graph tables from ``graph_max_bs``
    (a bound of 512 set alone: graphs and tables up to 512, not 256), and the settings record names the decode steps
    that a smaller limit leaves to eager forwards. On the CPU: the runner stops at the backend's tables, past its
    sizes."""
    from types import SimpleNamespace

    from simpleloop.config.server_args import ServerArgs
    from simpleloop.model_executor import cuda_graph_runner as CG
    from simpleloop.model_executor.model_runner import graph_limit_decision

    class Tables(Exception):
        pass

    def built(**kw):
        seen = []

        def init_cuda_graph_state(max_bs, context):
            seen.append(max_bs)
            raise Tables

        backend = SimpleNamespace(supports_extend_graph=False, init_cuda_graph_state=init_cuda_graph_state)
        runner = SimpleNamespace(args=ServerArgs(model_path="m", **kw), attn_backend=backend, device=torch.device("cpu"),
                                 req_to_token_pool=SimpleNamespace(tables=[None], dummy_row=0), model=None,
                                 max_context_len=64)
        gr = object.__new__(CG.CudaGraphRunner)
        with pytest.raises(Tables):
            gr.__init__(runner)
        return gr, seen[0]

    gr, tables = built(max_running_requests=512)
    assert gr.max_bs == gr.batch_sizes[-1] == tables == 512 and len(gr.batch_sizes) == 4 + 512 // 8 - 1
    value, source, why = graph_limit_decision(gr.runner.args, gr)
    assert (value, source, why) == (512, "default", "67 decode graphs (1..512)")
    gr, tables = built(max_running_requests=512, cuda_graph_max_bs=256)
    assert gr.max_bs == tables == 256
    value, source, why = graph_limit_decision(gr.runner.args, gr)
    assert (value, source) == (256, "argument") and why.endswith("; decode steps of 257 to 512 rows run eagerly")
    gr, tables = built(max_running_requests=512, speculative_algorithm="ngram")
    assert gr.max_bs == 256 and graph_limit_decision(gr.runner.args, gr)[2].endswith(
        "rows run eagerly (speculative decoding keeps a logits output per graph)")
    no_graphs = ServerArgs(model_path="m", disable_cuda_graph=True)
    assert graph_limit_decision(no_graphs, None) == (None, "argument", "no CUDA graphs")


def test_decode_past_the_graph_bound_is_counted_and_logged(caplog):
    """A decode batch that the graphs' KV bounds leave to an eager forward is counted (``eager_over_bound``) and the
    first one logged: eager looped decode costs 5-20x a graph step, which a benchmark should show."""
    from types import SimpleNamespace

    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner
    from simpleloop.model_executor.forward_batch import ForwardMode

    gr = object.__new__(CudaGraphRunner)
    gr.max_bs, gr.depth, gr.eager_over_bound = 8, None, 0
    gr.backend = SimpleNamespace(cuda_graph_fits=lambda lens: sum(lens) <= 100)

    def fb(lens, loops=None):
        return SimpleNamespace(forward_mode=ForwardMode.DECODE, logits_mode="last", batch_size=len(lens), seq_lens=lens,
                               num_loops=loops or [2] * len(lens))

    with caplog.at_level("WARNING"):
        assert gr.can_run(fb([50, 50]))
        assert not gr.can_run(fb([60, 50])) and not gr.can_run(fb([70, 50]))
        assert not gr.can_run(fb([10, 10], [3, 2]))  # (mixed depths without depth graphs: not a bound)
        assert not gr.can_run(fb([1] * 9))  # (past the largest graph: not a bound)
    assert gr.eager_over_bound == 2 and caplog.text.count("runs eagerly") == 1


def test_startup_captures_of_other_depths_follow_the_rule(monkeypatch, caplog):
    """``cuda_graph_other_depths``: None captures the other depths' graphs at start-up for a trained range of at most 4
    depths, not with ``allow_untrained_loop_config`` (any depth from 1), for more depths or for a model whose graphs are
    costly to capture (``coarse_graph_buckets``); True / False as given, ``cuda_graph_all_depths`` implies it. Nothing
    with a layer split, tensor parallelism, ``SIMPLELOOP_DEPTH_GRAPHS=0`` or speculative decoding, where a set
    argument logs one warning naming the reason; nothing where every request runs one depth."""
    from types import SimpleNamespace

    from simpleloop.config.server_args import ServerArgs
    from simpleloop.model_executor.depth_graph import startup_other_depths

    def runner(lo=1, hi=4, default=2, coarse=False, split=None, tp=None, **kw):
        return SimpleNamespace(args=ServerArgs(model_path="m", **kw), loop_spec=LoopSpec(default, lo, hi),
                               max_loops=hi, default_loops=default, model=SimpleNamespace(coarse_graph_buckets=coarse),
                               split=split, tp=tp)

    with caplog.at_level("INFO"):
        assert startup_other_depths(runner())  # (Ouro-1.4B, Dory with max_loops 4: depths 1-4)
        assert startup_other_depths(runner(lo=3, hi=4, default=4))
        assert not startup_other_depths(runner(hi=5))
        assert startup_other_depths(runner(hi=5, cuda_graph_other_depths=True))
        assert not startup_other_depths(runner(lo=3, hi=4, default=4, allow_untrained_loop_config=True))
        assert not startup_other_depths(runner(coarse=True))
        assert not startup_other_depths(runner(cuda_graph_other_depths=False))
        assert startup_other_depths(runner(cuda_graph_other_depths=False, cuda_graph_all_depths=True))
        assert startup_other_depths(runner(coarse=True, cuda_graph_all_depths=True))
    assert "cuda_graph_other_depths=True captures them" in caplog.text and "WARNING" not in caplog.text
    for blocked, reason in ((dict(split=object()), "a layer split"), (dict(tp=object()), "tensor parallelism"),
                            (dict(speculative_algorithm="ngram"), "speculative decoding"), ({}, "SIMPLELOOP_DEPTH_GRAPHS=0")):
        if not blocked:
            monkeypatch.setenv("SIMPLELOOP_DEPTH_GRAPHS", "0")
        caplog.clear()
        with caplog.at_level("WARNING"):
            assert not startup_other_depths(runner(**blocked))  # (nothing asked: no warning)
            assert not startup_other_depths(runner(cuda_graph_all_depths=True, **blocked))
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert len(warnings) == 1 and reason in warnings[0].getMessage(), (reason, caplog.text)
        assert "cuda_graph_all_depths=True does nothing" in warnings[0].getMessage()
    monkeypatch.delenv("SIMPLELOOP_DEPTH_GRAPHS")
    caplog.clear()
    with caplog.at_level("INFO"):
        assert not startup_other_depths(runner(lo=2, hi=2, default=2, cuda_graph_all_depths=True))  # (one depth)
    assert not caplog.records


def test_a_batch_without_its_graph_stands_in_a_deeper_one_until_the_masked_passes_cost_a_capture(monkeypatch):
    """``DepthGraphs.stand_in``: a batch whose (size, depth) graph is missing replays the next deeper graph of its size
    (not one of another size, not a shallower one) until its replays' masked loops (the deeper graph's replay time,
    their share of its loops) have cost the capture of its own (the deeper graph's capture time, scaled to its loops);
    while the stand-in's first replay has not ended its time is unknown and it stands in; ``STAND_IN`` off: capture."""
    from simpleloop.model_executor import depth_graph

    class Ends:  # (a CUDA event pair: ``done`` whether the replay has ended)
        def __init__(self, ms, done):
            self.ms, self.done = ms, done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.ms

    import types

    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

    dg = depth_graph.DepthGraphs.__new__(depth_graph.DepthGraphs)
    dg.gr = types.SimpleNamespace(graphs={}, capture_times={}, warmups_for=CudaGraphRunner.warmups_for,
                                  backend=types.SimpleNamespace())
    dg.per_loop_attn = False
    dg.graphs = {(8, 3): None, (8, 5): None, (16, 5): None}
    dg.capture_times = {(8, 3): 0.12, (8, 5): 0.2, (16, 5): 0.25}
    dg.stand_ins, dg.stand_in_ms = {}, {}
    assert dg.stand_in(8, 5) is None and dg.stand_in(16, 5) is None  # (the deepest: nothing deeper)
    assert dg.stand_in(4, 2) is None  # (no graph of its size)
    assert dg.stand_in(8, 2) == 3 and dg.stand_in(8, 4) == 5 and dg.stand_in(16, 3) == 5
    # (more than ``STAND_IN_MAX_RATIO`` = 2 times as deep: its steps would take three or five times as long: capture now)
    assert dg.stand_in(8, 1) is None and dg.stand_in(16, 1) is None and dg.stand_in(16, 2) is None
    # (8, 4) on (8, 5): one masked loop of 5; capture 0.2 s x 4 / 5 = 160 ms; the replay 4 ms, its masked loop 0.8 ms
    dg.stand_in_ms[(8, 5)] = (Ends(0, True), Ends(4.0, False))
    assert all(dg.stand_in(8, 4) == 5 for _ in range(300))  # (time unknown while the replay runs)
    dg.stand_in_ms[(8, 5)] = (Ends(0, True), Ends(4.0, True))
    dg.stand_ins[(8, 4, False)] = 0
    assert [dg.stand_in(8, 4) for _ in range(201)] == [5] * 200 + [None]  # (200 x 0.8 ms = 160 ms)
    assert dg.stand_in_ms[(8, 5)] == 4.0 and dg.stand_ins[(8, 4, False)] == 200
    # (8, 2) on (8, 3): capture 0.12 x 2 / 3 = 80 ms, a masked loop of a 3 ms replay 1 ms
    dg.stand_in_ms[(8, 3)] = 3.0
    assert [dg.stand_in(8, 2) for _ in range(80)] == [3] * 79 + [None]  # (one replay counted above)
    # (16, 3) on (16, 5): two masked loops of a 4 ms replay, 1.6 ms; capture 0.25 x 3 / 5 = 150 ms: 93.75 replays
    dg.stand_in_ms[(16, 5)] = 4.0
    assert [dg.stand_in(16, 3) for _ in range(94)] == [5] * 93 + [None]  # (one replay counted above)
    monkeypatch.setattr(depth_graph, "STAND_IN_MAX_RATIO", 3)
    assert dg.stand_in(8, 1) == 3 and dg.stand_in(16, 2) == 5 and dg.stand_in(16, 1) is None
    monkeypatch.setattr(depth_graph, "STAND_IN_MAX_RATIO", 2)
    # (a batch of one depth pays for its decode graph, a mixed one for its depth graph: neither buys with the other's)
    assert [dg.stand_in(8, 4, uniform=True) for _ in range(201)] == [5] * 200 + [None]
    assert dg.stand_in(8, 4) is None and dg.stand_in(8, 2, uniform=True) == 3
    dg.stand_ins = {(8, 4, True): 200}
    assert dg.stand_in(8, 4) == 5 and dg.stand_in(8, 4, uniform=True) is None
    monkeypatch.setattr(depth_graph, "STAND_IN", False)
    assert dg.stand_in(8, 1) is None


def test_a_capture_s_cost_is_the_cheapest_capture_per_loop_of_its_size_without_first_uses_or_warm_ups():
    """``DepthGraphs.capture_cost``: what capturing a graph of a size would take now is the cheapest capture per loop of
    the graphs of that size (depth graphs and decode graphs, each timed without its warm-up runs), times its loops, its
    own warm-up runs counted: a start-up capture that held the first uses of its kernels (TML in a cold process: Triton
    compiles inside its depth graphs of depth 3, 2.8-7.4 s each against 0.15 s warm) does not set the price, which kept a
    uniform batch of depth 1 on the depth-3 graph's three passes for good where it stood in (on8_s: 289 replays at 8 rows,
    none captured)."""
    import types

    from simpleloop.model_executor import depth_graph
    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

    dg = depth_graph.DepthGraphs.__new__(depth_graph.DepthGraphs)
    gr = types.SimpleNamespace(graphs={(8, 3, False): None}, capture_times={(8, 3): 0.12}, backend=types.SimpleNamespace(),
                               warmups_for=CudaGraphRunner.warmups_for)
    dg.gr, dg.per_loop_attn = gr, False
    dg.graphs, dg.capture_times = {(8, 3): None, (8, 5): None}, {(8, 3): 7.35, (8, 5): 0.25}  # (depth 3: compiles inside)
    dg.stand_ins, dg.stand_in_ms = {}, {(8, 3): 3.0, (8, 5): 5.0}
    assert dg.capture_cost(8, 1) == pytest.approx(0.04)  # (the decode graph's 0.12 s over 3 loops: 0.04 a loop)
    assert dg.capture_cost(8, 4) == pytest.approx(0.16) and dg.capture_cost(16, 1) is None
    # a uniform batch of depth 2 on the depth-3 graph: a masked loop of a 3 ms replay, 1 ms a step, against 80 ms (by the
    # depth-3 graph's own capture time 4.9 s: 4,900 replays)
    assert [dg.stand_in(8, 2, uniform=True) for _ in range(81)] == [3] * 80 + [None]
    gr.capture_times[(8, 3)] = 0.36  # (the decode graph slower per loop than the depth-5 graph: 0.05 a loop then)
    assert dg.capture_cost(8, 1) == pytest.approx(0.05)
    # warm-up runs of its own: a depth graph behind per-loop metadata that set up objects at a first run (FlashInfer's),
    # one at least; a uniform batch's decode graph none where a graph of its size ran its kernels
    dg.per_loop_attn = True
    assert dg.capture_cost(8, 2) == pytest.approx(0.2) and dg.capture_cost(8, 2, uniform=True) == pytest.approx(0.1)
    gr.backend.depth_graph_warm_free = True
    assert dg.capture_cost(8, 2) == pytest.approx(0.1)
    # (only a depth-1 graph of its size: a graph of depth 2 has kernels of its own, the messages of the pass before, so a
    # warm-up run: ``warmups_for``)
    gr.graphs, dg.graphs, dg.capture_times = {}, {(16, 1): None}, {(16, 1): 0.05}
    assert dg.capture_cost(16, 2, uniform=True) == pytest.approx(0.2)


def test_a_stand_in_s_first_replay_is_timed_and_its_batch_captures_its_own_once_the_rent_is_paid(monkeypatch):
    """``DepthGraphs.replay`` times a stand-in's first replay (CUDA events, read once done without waiting) and the batch
    replays the deeper graph until its masked passes have cost its own capture, then captures that once and replays it:
    without the timing a stand-in's cost stays unknown and it stands in for good (on Inkling a batch at depth 1 would run
    the depth-3 graph's three passes per step)."""
    import types

    import torch

    from simpleloop.model_executor import depth_graph

    class Event:  # (a CUDA event: 5 ms between the pair recorded around the replay, done at once)
        made = []

        def __init__(self, enable_timing=False):
            Event.made.append(self)

        def record(self):
            pass

        def query(self):
            return True

        def elapsed_time(self, other):
            return 5.0

    class Graph:
        def __init__(self, depth):
            self.depth = depth

        def replay(self):
            replayed.append(self.depth)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    replayed, captured = [], []
    bs, n = 8, 3
    from simpleloop.model_executor.cuda_graph_runner import CudaGraphRunner

    gr = types.SimpleNamespace(input_ids=torch.zeros(bs, dtype=torch.long), positions=torch.zeros(bs, dtype=torch.long),
                               out_cache_locs=[torch.zeros(bs, dtype=torch.long)], token_rows=torch.zeros(bs, dtype=torch.long),
                               dummy_row=0, backend=types.SimpleNamespace(init_forward_metadata_replay_cuda_graph=lambda *a: None),
                               graphs={}, capture_times={}, warmups_for=CudaGraphRunner.warmups_for)
    dg = depth_graph.DepthGraphs.__new__(depth_graph.DepthGraphs)
    dg.gr, dg.sizes, dg.per_loop_attn, dg.replays = gr, [bs], False, 0
    dg.graphs, dg.capture_times = {(bs, 5): Graph(5)}, {(bs, 5): 0.2}
    dg.stand_ins, dg.stand_in_ms = {}, {}
    dg.active, dg.logits = torch.zeros(5, bs, dtype=torch.bool), torch.zeros(bs, 4)

    def capture(b, d):
        captured.append((b, d))
        dg.graphs[(b, d)] = Graph(d)

    dg.capture = capture
    fb = types.SimpleNamespace(batch_size=n, num_loops=[4, 2, 1], input_ids=torch.ones(n, dtype=torch.long),
                               positions=torch.ones(n, dtype=torch.long), out_cache_loc=torch.ones(n, dtype=torch.long),
                               out_cache_locs=None, token_rows=None, req_pool_indices=[1, 2, 3], seq_lens=[5, 6, 7])
    for _ in range(200):
        dg.replay(fb)
    # (a masked loop of the depth-5 graph's 5 ms replay: 1 ms a step; its capture 0.2 s x 4 / 5 = 160 ms)
    assert captured == [(bs, 4)] and replayed == [5] * 160 + [4] * 40, (captured, replayed[:3], len(replayed))
    assert len(Event.made) == 2 and dg.stand_in_ms[(bs, 5)] == 5.0  # (only the first replay timed)
    assert dg.active[:4, :n].tolist() == [[True] * 3, [True, True, False], [True, False, False], [True, False, False]]


def _clocked(monkeypatch):
    """A fake ``time.perf_counter`` (``clock[0]``) and no device synchronization: graph captures timed on the CPU."""
    import contextlib
    import time

    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)

    class Graph:
        def pool(self):
            return "pool"

    return clock, Graph, lambda *a: contextlib.nullcontext()


def test_a_decode_graph_s_capture_is_recorded_without_its_warm_up_runs_and_a_long_context_one_is_not(monkeypatch):
    """``CudaGraphRunner._capture_one`` records the seconds of each decode graph's capture (``capture_times``: the price of
    a stand-in's own capture, ``DepthGraphs.capture_cost``), its warm-up runs not counted, a long-context graph's not at
    all (its kernels are bound by the context length). Read here as the engine writes it, not filled by hand."""
    import types

    from simpleloop.model_executor.cuda_graph_runner import CAPTURE_WARMUPS, CudaGraphRunner

    clock, Graph, capturing = _clocked(monkeypatch)
    backend = types.SimpleNamespace(capturing_long=False, init_forward_metadata_capture_cuda_graph=lambda fb: None)

    def step(fb):  # (a decode step: 1 s; one of a long-context graph 5 s)
        clock[0] += 5.0 if backend.capturing_long else 1.0
        return "logits"

    gr = CudaGraphRunner.__new__(CudaGraphRunner)
    gr.backend, gr.graphs, gr.capture_times, gr.pool, gr.stream, gr.depth = backend, {}, {}, None, None, None
    gr.runner = types.SimpleNamespace(run_decode_step=step)
    gr._reset_static_inputs = lambda: None
    gr._static_batch = lambda bs, depth: types.SimpleNamespace(scratch={})
    gr._new_graph, gr._capturing = Graph, capturing
    gr._capture_one(8, 3)
    assert gr.capture_times == {(8, 3): 1.0} and clock[0] == 1.0 + CAPTURE_WARMUPS  # (warmed up once, captured in 1 s)
    gr._capture_one(8, 3, long=True)
    assert gr.capture_times == {(8, 3): 1.0} and (8, 3, True) in gr.graphs and not backend.capturing_long
    gr._capture_one(16, 3)
    assert gr.capture_times == {(8, 3): 1.0, (16, 3): 1.0}


def test_a_depth_graph_s_capture_is_recorded_without_its_warm_up_runs(monkeypatch):
    """``DepthGraphs.capture`` records the capture alone (``capture_times``); ``capture_seconds`` holds its warm-up runs
    too (the start-up's account)."""
    import types

    from simpleloop.model_executor import depth_graph
    from simpleloop.model_executor.cuda_graph_runner import CAPTURE_WARMUPS, CudaGraphRunner

    clock, Graph, capturing = _clocked(monkeypatch)
    gr = types.SimpleNamespace(graphs={}, capture_times={}, warmups_for=CudaGraphRunner.warmups_for, pool=None,
                               stream=None, backend=types.SimpleNamespace(), _reset_static_inputs=lambda: None,
                               _static_batch=lambda bs, depth: types.SimpleNamespace(scratch={}),
                               _new_graph=Graph, _capturing=capturing)
    dg = depth_graph.DepthGraphs.__new__(depth_graph.DepthGraphs)
    dg.gr, dg.per_loop_attn, dg.graphs, dg.capture_times, dg.capture_seconds = gr, False, {}, {}, 0.0
    dg.logits, dg.active = object(), torch.zeros(5, 8, dtype=torch.bool)
    dg._views = lambda fb, depth: [fb]

    def body(fb, views, depth):  # (2 s a run)
        clock[0] += 2.0

    dg._body = body
    dg.capture(8, 3)
    assert dg.capture_times == {(8, 3): 2.0} and dg.capture_seconds == 2.0 * (1 + CAPTURE_WARMUPS)


def test_a_stand_in_counts_the_decode_graphs_warm_ups_and_prices_a_uniform_batch_as_a_decode_graph():
    """``DepthGraphs._warmups``: a decode graph of the size that ran the kernels (depth 2 or more, not a long-context one)
    spares a capture its warm-up run, as a depth graph does; ``stand_in`` prices a uniform batch's capture as the decode
    graph it is (no warm-up run where one of its size ran its kernels), a mixed batch's as a depth graph (behind per-loop
    metadata, one at least): the uniform batch captures after half the replays."""
    import types

    from simpleloop.model_executor import depth_graph
    from simpleloop.model_executor.cuda_graph_runner import CAPTURE_WARMUPS, CudaGraphRunner

    dg = depth_graph.DepthGraphs.__new__(depth_graph.DepthGraphs)
    gr = types.SimpleNamespace(graphs={(16, 3, False): None, (32, 3, True): None}, capture_times={},
                               warmups_for=CudaGraphRunner.warmups_for, backend=types.SimpleNamespace())
    dg.gr, dg.per_loop_attn, dg.graphs, dg.capture_times = gr, False, {}, {}
    assert dg._warmups(16, 2) == 0 and dg._warmups(32, 2) == CAPTURE_WARMUPS and dg._warmups(64, 2) == CAPTURE_WARMUPS
    dg.per_loop_attn = True
    dg.graphs, dg.capture_times = {(8, 3): None, (8, 5): None}, {(8, 3): 0.12, (8, 5): 0.2}
    dg.stand_ins, dg.stand_in_ms = {}, {(8, 5): 4.0}
    mixed = next(n for n in range(1, 1000) if dg.stand_in(8, 4) is None)
    uniform = next(n for n in range(1, 1000) if dg.stand_in(8, 4, uniform=True) is None)
    # (a masked loop of a 4 ms replay of 5 loops: 0.8 ms a step; a capture 0.04 s a loop x 4 = 160 ms, 320 ms with a warm-up)
    assert (mixed, uniform) == (401, 201)


def test_start_up_product_warm_up_runs_each_product_every_step_th_row_and_at_its_last():
    from simpleloop.kernels import gemm

    seen = []
    n, _ = gemm.warm_up_rows([(lambda m: seen.append(("a", m)), range(257, 1001)),
                              (lambda m: seen.append(("b", m)), range(9, 74)),
                              (lambda m: seen.append(("c", m)), range(5, 5))], step=64)
    assert [m for k, m in seen if k == "a"] == [*range(257, 1001, 64), 1000]
    assert [m for k, m in seen if k == "b"] == [9, 73]  # (the last on the grid: once)
    assert n == len(seen) and not [m for k, m in seen if k == "c"]
    assert gemm.warm_up_rows([(lambda m: seen.append(("d", m)), range(1, 10))], step=0) == (0, 0.0)
    assert not [m for k, m in seen if k == "d"]
