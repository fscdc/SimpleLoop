"""Randomized tests of the mixed-stage decode schedule (``depth_schedule="carry"``, ``loop/stage.py``): random
arrivals, depths, budgets, stop tokens, EOS, sampling, aborts (the scheduler's and the engine loop's soft one), prompts
that extend finished requests' outputs (prefix hits), KV taken away at runtime (retractions in the middle of tokens),
over the schedule's configurations and pool shapes (``test_fuzz_dense_oracle``); offline waves whose refills run a
loop at a time beside stage steps, with aborts and KV taken away while a refill forward's pieces are in flight
(``test_refill_waves``).

Held to: the recompute oracle (an uncached full prefill at the request's depth) on the dense-routing tiny checkpoint
(``tiny_dense``: no top-k near-ties) at depths 1-3; every row given back is overwritten with NaN (every KV and state
slot of its family, every pass; a request-pool row's loop-state store rows too), so a row read after its release, or
held by two owners, shows as NaN instead of stale but right data; every row of every family back at the end; the
prefix cache's rows whole tokens (each the value a full prefill writes, every pass of the namespace's depth); the
stopping rules exact. By default a covering set of each test's factors runs (``cases``); every combination with
``SIMPLELOOP_FUZZ_SEEDS`` > 1 (that many seeds each) or ``SIMPLELOOP_FUZZ_FULL=1``."""

import collections
import itertools
import os
import random

import pytest
import torch

from conftest import asked_cycles, poison
from simpleloop.managers.scheduler import Launch

pytest.importorskip("transformers.models.inkling2_loop")
from test_depth_schedule import _oracle_error, _req  # noqa: E402
from test_inkling import DENSE_DECODE_ATOL, _engine, _no_leak, tiny, tiny_dense  # noqa: E402,F401 (fixtures)

# |decode - recompute| log-probability per depth on ``tiny_dense``: twice the directed tests' bound, for the tail of many
# more tokens (depth 3: sync's own reaches 9e-3 on these cases, carry's 1.0e-2; depth 2: one isolated token 1.008e-3,
# its neighbours 1e-6..1e-4; a wrong row moves it by ~0.3 or to NaN, and spoils every later token)
TOL = {depth: 2 * tol for depth, tol in DENSE_DECODE_ATOL.items()}


# ------------------------------------------------------------------------------------------------ helpers
def _ref_rows(oracle, tokens: list[int], depth: int) -> dict:
    """{(kind, slot): [len(tokens), ...]}: what an uncached full prefill of ``tokens`` at ``depth`` writes at each
    position in each KV slot (k, v) and state slot it writes (passes < depth)."""
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
    from simpleloop.model_executor.forward_batch import ForwardMode

    r = oracle.runner
    req = Req(rid="ref", origin_input_ids=list(tokens), sampling_params=SamplingParams(), num_loops=depth,
              kv_policy=r.runtime.kv_policy)
    req.req_pool_idx = r.req_to_token_pool.alloc()
    fb = build_forward_batch(r, ForwardMode.EXTEND, [req], [list(tokens)], logits_mode="all")
    try:
        r.forward(fb)
        out = {}
        lay = r.cache_layout
        for layer, loop, s in lay.visits():
            if loop >= depth or not lay.writes(layer, loop):
                continue
            locs = r.req_to_token_pool.tables[r.slot_family[s]][req.req_pool_idx, : len(tokens)]
            out[("k", s)] = r.kv_pool.k_buffers[s][locs].clone()
            out[("v", s)] = r.kv_pool.v_buffers[s][locs].clone()
        for (layer, loop, kind), s in lay._state_visits.items():
            if loop >= depth:
                continue
            locs = r.req_to_token_pool.tables[r.state_family[s]][req.req_pool_idx, : len(tokens)]
            out[("s", s)] = r.kv_pool.state_buffers[s][locs].clone()
        return out
    finally:
        release_req_kv(r, req, fb.out_cache_loc, fb)
        r.req_to_token_pool.free(req.req_pool_idx)


def check_tree_whole_tokens(engine, oracle, rtol: float = 0.05, max_depth: int = 3) -> int:
    """Every row the prefix cache holds is a whole token: in every slot its namespace's depth writes (each pass), the
    value an uncached full prefill of the node's tokens writes (within ``rtol`` of the largest magnitude: decode against
    prefill is ~2e-3 at depth 3, a stale or foreign row ~1), never NaN; the values only at namespace depths up to
    ``max_depth`` (the untrained passes amplify rounding: fp32 sync's own cached rows reach 0.28 at depth 5, bf16's 2.2).
    Returns the positions checked."""
    tree = engine.scheduler.tree_cache
    r = engine.runner
    if not hasattr(tree, "_iter_nodes"):
        return 0
    checked = 0
    nodes = []
    for node in list(tree._iter_nodes()):
        path, n = [], node
        while n is not None and n.key:
            path.append(n)
            n = n.parent
        ns = next(k for k, root in tree.roots.items() if (n is root))
        nodes.append((node, ns, [t for p in reversed(path) for t in p.key]))
    # one prefill per path from a root to a leaf: a node's rows are those of any longer path through it (a full
    # prefill's rows depend on the tokens before them only)
    refs = []
    for node, ns, tokens in sorted(nodes, key=lambda x: -len(x[2])):
        ref = next((rf for ns2, toks, rf in refs if ns2 == ns and toks[: len(tokens)] == tokens), None)
        if ref is None:
            ref = _ref_rows(oracle, tokens, ns[1])
            refs.append((ns, tokens, ref))
        depth = ns[1]
        lo = node.pos
        for (kind, s), want in ref.items():
            g = r.slot_family[s] if kind != "s" else r.state_family[s]
            locs = node.value if g == 0 else node.win[g]
            if locs is None or (g and node.win_stride[g]):
                continue
            buf = {"k": r.kv_pool.k_buffers, "v": r.kv_pool.v_buffers, "s": r.kv_pool.state_buffers}[kind][s]
            got = buf[locs.to(buf.device)].float().cpu()
            w = want[lo : lo + len(node.key)].float().cpu()
            assert not torch.isnan(got).any(), ("NaN in a cached row", ns, kind, s, lo, tokens)
            if depth > max_depth:
                continue
            err = (got - w).abs().max().item() / max(1e-6, w.abs().max().item())
            assert err < rtol, ("cached row is not the prefill's", ns, kind, s, lo, len(node.key), err, tokens)
        checked += len(node.key)
    return checked


def check_oracle(oracle, prompt, depth, q) -> float:
    """``q``'s tokens against the oracle at ``depth`` (``_oracle_error`` within ``TOL``). Returns the largest error."""
    return _oracle_error(oracle, prompt, q.output_ids, q.output_logprobs if q.sampling_params.return_logprob else None,
                         depth, q.sampling_params.temperature == 0.0, TOL[depth], q.rid)


def check_stops(q, sp, max_ctx, truncations, aborted) -> None:
    """The stopping rules: at most max_new_tokens, no stop token or EOS before the last token, the finish reason
    consistent with the output."""
    gen, stops = q.output_ids, set(sp.get("stop_token_ids") or [])
    assert q.finished, (q.rid, q.finished_reason)
    assert len(gen) <= sp["max_new_tokens"], (q.rid, len(gen), sp)
    assert not any(t in stops for t in gen[:-1]), (q.rid, gen, stops)
    assert len(q.output_logprobs) == (len(gen) if sp.get("return_logprob", True) else 0), q.rid
    if q.finished_reason == "stop":
        assert gen and gen[-1] in stops, (q.rid, gen, stops)
    elif q.finished_reason == "length":
        assert (len(gen) == sp["max_new_tokens"] or truncations
                or len(q.origin_input_ids) + len(gen) >= max_ctx), (q.rid, len(gen), sp)
    else:
        assert q.finished_reason == "abort" and q.rid in aborted, (q.rid, q.finished_reason)


def half_as_asked(seed, monkeypatch) -> None:
    """Every other seed: the boundaries and the stream of its configuration for every batch, whatever its depths
    (``asked_cycles``; many mixes would run one boundary per cycle, or one stream); the others: as an engine chooses."""
    if random.Random(f"cycle {seed}").random() < 0.5:
        asked_cycles(monkeypatch)


# ------------------------------------------------------------------------------------------------- fuzz
CFGS = {
    "side_ov": dict(stage_side_stream=True),
    "side_ser": dict(stage_side_stream=True, disable_overlap_schedule=True),
    "b2_ov": dict(stage_side_stream=False),
    "b2_ser": dict(stage_side_stream=False, disable_overlap_schedule=True),
    "b3_ov": dict(stage_side_stream=False, stage_boundaries=3),
    "b4_side": dict(stage_side_stream=True, stage_boundaries=4),
    "every_ov": dict(stage_side_stream=False, stage_boundaries=None),
    "every_side": dict(stage_side_stream=True, stage_boundaries=None),
    "auto_ov": dict(stage_side_stream=False, stage_boundaries="auto"),
    "auto_side": dict(stage_side_stream=True, stage_boundaries="auto"),
}
POOLS = {
    "big": {},
    "ctx": dict(max_context_len=22),
    "small": dict(max_total_tokens=90, chunked_prefill_size=16, schedule_conservativeness=0.0),
    "tiny": dict(max_total_tokens=48, chunked_prefill_size=8, schedule_conservativeness=0.0, max_running_requests=4),
    "mixed": dict(prefill_mixed_step=True),  # (eager mixed steps: a prompt rides in a sync step of its depth)
    "mixed_chunks": dict(prefill_mixed_step=True, prefill_mixed_tokens=3),  # (a prompt rides in several steps)
    "nowin": dict(disable_windowed_kv=True),
}


def run_fuzz(path, seed, cfg, pool, radix, maxd, monkeypatch, n=10, steal=None):
    """Random arrivals, depths (incl. {1, maxd} and {maxd-1, maxd} mixes), budgets of 1-14 tokens, stop tokens,
    an EOS id for some, sampled requests, aborts (the scheduler's and the engine loop's soft one), prompts that
    extend finished requests' outputs (prefix hits on carry's cached outputs). Returns (engine, reqs, prompts)."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    rng = random.Random(seed)
    half_as_asked(seed, monkeypatch)
    sched = {"depth_schedule": "carry", **cfg}
    engine = _engine(path, max_loops=maxd, disable_radix_cache=not radix, state_checkpoint_stride=0, **sched, **pool)
    poison(engine, monkeypatch)
    sch, r = engine.scheduler, engine.runner
    sch._carry_cost = lambda *a: None  # (riding is decided from measured step times: two runs of a case would differ)
    eos = rng.randrange(90) if rng.random() < 0.3 else None
    if eos is not None:
        sch.eos_token_ids = {eos}
    mix = rng.choice(["all", "ends", "top2", "one"])
    pick = {"all": list(range(1, maxd + 1)), "ends": [1, maxd], "top2": [max(1, maxd - 1), maxd],
            "one": [rng.randint(1, maxd)]}[mix]
    loop = EngineLoop(engine) if rng.random() < 0.5 else None
    steal = rng.random() < 0.6 if steal is None else steal
    specs = []
    for i in range(n):
        sp = dict(max_new_tokens=rng.choice([1, 2, 2, 3, rng.randint(1, 14), rng.randint(4, 14)]),
                  temperature=0.0 if rng.random() < 0.7 else 0.9, return_logprob=rng.random() < 0.85)
        if rng.random() < 0.4:
            sp["stop_token_ids"] = [rng.randrange(90) for _ in range(rng.randint(1, 4))]
        if rng.random() < 0.2:
            sp["ignore_eos"] = True
        specs.append(dict(depth=rng.choice(pick), sp=sp, arrival=rng.randint(0, 20),
                          abort=rng.randint(0, 14) if rng.random() < 0.2 else None,
                          share=rng.random() < 0.4, plen=rng.randint(3, 12)))
    reqs, prompts, aborted = [None] * n, [None] * n, set()
    # KV pressure at runtime: rows taken from every family's free list at a few steps (leaving a few free), given
    # back some steps later, so that steps retract requests (in the middle of tokens too) and may truncate the last
    steals, held = {}, []
    if steal:
        for _ in range(rng.randint(1, 5)):
            a = rng.randint(1, 30)
            steals[a] = rng.randint(2, 16)
            steals[a + rng.randint(1, 12)] = 0
        sch._expected = lambda req: 0.0  # (admission reserves nothing for the tokens to come: growth retracts)

    def give_back():
        for g, rows in held:
            r.allocators[g].free(rows)
        held.clear()

    t = 0
    while True:
        if t in steals:
            give_back()
            if steals[t]:
                for g, alloc in enumerate(r.allocators):
                    k = alloc.available_size() - steals[t]
                    if k > 0:
                        held.append((g, alloc.alloc(k)))

        for i, s in enumerate(specs):
            if s["arrival"] == t:
                done = [j for j in range(n) if reqs[j] is not None and reqs[j].finished and reqs[j].output_ids
                        and reqs[j].num_loops == s["depth"]]
                if s["share"] and done:
                    j = rng.choice(done)
                    k = rng.choice([len(reqs[j].output_ids), rng.randint(0, len(reqs[j].output_ids))])
                    prompt = prompts[j] + reqs[j].output_ids[:k] + [rng.randrange(90) for _ in range(rng.randint(0, 2))]
                    if len(prompt) == len(prompts[j]) + k and k == 0:
                        prompt.append(rng.randrange(90))
                else:
                    prompt = [rng.randrange(90) for _ in range(s["plen"])]
                prompt = prompt[: min(r.max_context_len - 2, 30)]
                prompts[i] = prompt
                reqs[i] = _req(i, prompt, s["depth"], r, **s["sp"])
                sch.add_request(reqs[i])
            if s["abort"] is not None and reqs[i] is not None and s["arrival"] + s["abort"] == t \
                    and not reqs[i].finished:
                aborted.add(str(i))
                if loop is not None and i % 2:
                    loop._abort(sch, [reqs[i]])
                else:
                    sch.abort([reqs[i]])
        if t > max(s["arrival"] for s in specs) and not sch.has_work():
            break
        if held and not sch.running and (sch.waiting or sch.chunked_req is not None):
            give_back()  # (nothing running to make room: a prompt that cannot be admitted would stop the engine)
        sch.step()
        t += 1
        assert t < 3000, "no progress"
    sch.flush()
    give_back()
    _no_leak(engine)
    for i, (q, s) in enumerate(zip(reqs, specs)):
        sp = dict(s["sp"])
        if eos is not None and not sp.get("ignore_eos"):
            sp["stop_token_ids"] = list(sp.get("stop_token_ids") or []) + [eos]
        if loop is not None and q.rid in aborted and q.finished_reason != "abort":
            sp["max_new_tokens"] = q.sampling_params.max_new_tokens  # (the soft abort cut its budget)
        check_stops(q, sp, r.max_context_len, sch.num_kv_truncations, aborted)
    return engine, reqs, prompts


FUZZ_SEEDS = int(os.environ.get("SIMPLELOOP_FUZZ_SEEDS", "1"))
# every case of a fuzz test's factors over FUZZ_SEEDS seeds with SIMPLELOOP_FUZZ_SEEDS > 1 or SIMPLELOOP_FUZZ_FULL=1;
# by default a covering set at seed 0 (``covering``)
FULL = FUZZ_SEEDS > 1 or os.environ.get("SIMPLELOOP_FUZZ_FULL") == "1"


def covering(factors, strength: int = 2) -> list[tuple]:
    """Rows of the factors' product such that every combination of values of any ``strength`` factors is in some row
    (2: pairwise; 1: every value of every factor). Greedy: each row is the product's first that covers the most
    combinations not covered yet, of those the one whose values the rows so far have least (so that a factor of few
    values, the deepest depth, is spread over the others' cases)."""
    groups = list(itertools.combinations(range(len(factors)), strength))
    need = {tuple((i, row[i]) for i in g) for row in itertools.product(*factors) for g in groups}
    rows, used = [], collections.Counter()
    while need:
        row = max(itertools.product(*factors), key=lambda r: (sum(tuple((i, r[i]) for i in g) in need for g in groups),
                                                              -sum(used[c] for c in enumerate(r))))
        rows.append(row)
        used.update(enumerate(row))
        need -= {tuple((i, row[i]) for i in g) for g in groups}
    return rows


def cases(*factors, strength: int = 2) -> list[tuple]:
    """The cases (seed, *factors) of a fuzz test: the full product over FUZZ_SEEDS seeds where FULL, else ``covering``
    at seed 0."""
    if FULL:
        return list(itertools.product(range(FUZZ_SEEDS), *factors))
    return [(0, *row) for row in covering(factors, strength)]


_ORACLES: dict = {}


def oracle_engine(path, maxd: int, **kw):
    """The uncached full-prefill oracle of depths up to ``maxd`` (one per checkpoint, depth and options: it keeps no
    state between requests)."""
    key = (str(path), maxd, tuple(sorted(kw.items())))
    if key not in _ORACLES:
        _ORACLES[key] = _engine(path, max_loops=maxd, disable_radix_cache=True, state_checkpoint_stride=0, **kw)
    return _ORACLES[key]


@pytest.mark.parametrize("seed,maxd,cfg,pool,radix", cases((3, 5), list(CFGS), list(POOLS), (True, False)))
def test_fuzz_dense_oracle(tiny_dense, monkeypatch, seed, maxd, cfg, pool, radix):
    """Depths 1-3 (``maxd`` 3) or up to 5 (untrained 4-5: no oracle for them) on the dense-routing checkpoint: every
    token of depths 1-3 the oracle's, no NaN anywhere (a row read after its release), every row back, the stopping
    rules, every cached row a whole token."""
    s = 7919 * seed + 31 * list(CFGS).index(cfg) + 7 * list(POOLS).index(pool) + radix + (104729 if maxd > 3 else 0)
    engine, reqs, prompts = run_fuzz(tiny_dense, s, CFGS[cfg], POOLS[pool], radix, maxd, monkeypatch)
    oracle = oracle_engine(tiny_dense, maxd)
    for q, p in zip(reqs, prompts):
        assert all(x == x for x in q.output_logprobs), ("NaN log-probability", q.rid, q.num_loops)
        if q.num_loops <= 3:
            check_oracle(oracle, p, q.num_loops, q)
    if radix:
        check_tree_whole_tokens(engine, oracle)


# ------------------------------------------------------------------------------------------- refill waves
def _check_pieces_against_forward(engine) -> list:
    """Each refill forward launched in pieces (``ModelRunner.prefill_pieces``) is also run whole first (its KV rows
    written twice, with the same values), and the pieces' logits, launched in the scheduler's order with its decode
    steps between them, must be the whole forward's bit for bit (the views of the later loops built afresh, after those
    steps). Returns the mismatches (filled as the pieces end)."""
    r = engine.runner
    pieces, bad = r.prefill_pieces, []

    def on_pieces(fb):
        parts = pieces(fb)
        if parts is None:
            return None
        want = r.forward(fb).clone()
        fb.scratch.clear()  # (the later loops' views: rebuilt by the pieces, after the decode steps between them)
        fb.attn_metadata = None
        launch = parts.launch

        def on_launch():
            got = launch()
            if got is not None and not torch.equal(got, want):
                bad.append((fb.batch_size, list(fb.num_loops), list(fb.extend_lens),
                            float((got - want).abs().max())))
            return got

        parts.launch = on_launch
        return parts

    r.prefill_pieces = on_pieces
    return bad


WAVE_CFGS = {
    "side_ov": dict(stage_side_stream=True),
    "noside_ov": dict(stage_side_stream=False),
    "noside_ser": dict(stage_side_stream=False, disable_overlap_schedule=True),
    "b3_ov": dict(stage_side_stream=False, stage_boundaries=3),
    "every_side": dict(stage_side_stream=True, stage_boundaries=None),
    "every_ov": dict(stage_side_stream=False, stage_boundaries=None),
    "auto_side": dict(stage_side_stream=True, stage_boundaries="auto"),
}
WAVE_POOLS = {
    "big": dict(chunked_prefill_size=24),
    "chunks": dict(chunked_prefill_size=8),
    "small": dict(max_total_tokens=110, chunked_prefill_size=16, schedule_conservativeness=0.0),
    "nowin": dict(disable_windowed_kv=True, chunked_prefill_size=16),
    "mixed": dict(prefill_mixed_step=True, prefill_mixed_tokens=3, chunked_prefill_size=16),  # (late prompts ride)
    "ctx": dict(max_context_len=30, chunked_prefill_size=16),
}


def run_waves(path, seed, cfg, pool, radix, maxd, monkeypatch, waves=4, n=10, events=True):
    """Waves of ``n`` requests queued at once while nothing decodes, then refills: random depths (mixes incl. {1, maxd}),
    budgets of 1-16 tokens, stop tokens, EOS, sampling, follow-up prompts on earlier outputs, prompts longer than a
    chunk; a few late arrivals mid-wave (interleaved slots beside the refills). While a refill forward's pieces are in
    flight: aborts of its requests / a decoding request / a waiting one (half through the engine loop's soft abort), KV
    taken away (left a few rows) and given back later. No leak after every wave; the pieces of every refill forward
    the whole forward bit for bit. Returns (engine, reqs, prompts, aborted)."""
    from simpleloop.entrypoints.engine_loop import EngineLoop

    rng = random.Random(seed)
    half_as_asked(seed, monkeypatch)
    kw = dict(depth_schedule="carry", max_running_requests=rng.choice([3, 4, 6]),
              prefill_pack_tokens=rng.choice([4, 8, 16]), prefill_refill_min=rng.choice([1, 2, 3]), **cfg, **pool)
    if rng.random() < 0.3:
        kw["seed"] = rng.randrange(1000)
    engine = _engine(path, max_loops=maxd, disable_radix_cache=not radix, state_checkpoint_stride=0, **kw)
    poison(engine, monkeypatch)
    sch, r = engine.scheduler, engine.runner
    piece_bad = _check_pieces_against_forward(engine)
    eos = rng.randrange(90) if rng.random() < 0.25 else None
    if eos is not None:
        sch.eos_token_ids = {eos}
    loop = EngineLoop(engine)
    mix = rng.choice(["all", "ends", "top2", "all"])
    pick = {"all": list(range(1, maxd + 1)), "ends": [1, maxd], "top2": [max(1, maxd - 1), maxd]}[mix]
    reqs, prompts, specs, aborted = [], [], [], set()
    held = []
    squeeze = rng.random() < 0.5
    if squeeze:
        sch._expected = lambda req: 0.0  # (admission reserves nothing for tokens to come: growth retracts)

    def give_back():
        for g, rows in held:
            r.allocators[g].free(rows)
        held.clear()

    def add(depth):
        i = len(reqs)
        sp = dict(max_new_tokens=rng.choice([1, 2, rng.randint(1, 16), rng.randint(6, 16), rng.randint(6, 16)]),
                  temperature=0.0 if rng.random() < 0.7 else 0.9, return_logprob=rng.random() < 0.9)
        if sp["temperature"]:
            sp["top_k"] = rng.choice([5, 20, 0]) or None
            if sp["top_k"] is None:
                del sp["top_k"]
        if rng.random() < 0.35:
            sp["stop_token_ids"] = [rng.randrange(90) for _ in range(rng.randint(1, 3))]
        if rng.random() < 0.15:
            sp["ignore_eos"] = True
        done = [j for j, q in enumerate(reqs) if q.finished and q.output_ids and q.num_loops == depth]
        if done and rng.random() < 0.4:  # (a chat's next turn: the prompt, the output (or part of it), more)
            j = rng.choice(done)
            k = rng.choice([len(reqs[j].output_ids), rng.randint(1, len(reqs[j].output_ids))])
            prompt = prompts[j] + reqs[j].output_ids[:k] + [rng.randrange(90) for _ in range(rng.randint(1, 4))]
        else:
            prompt = [rng.randrange(90) for _ in range(rng.choice([rng.randint(3, 10), rng.randint(10, 30)]))]
        prompt = prompt[: min(r.max_context_len - 2, 40)]
        q = _req(i, prompt, depth, r, **sp)
        reqs.append(q)
        prompts.append(prompt)
        specs.append(sp)
        sch.add_request(q)
        return q

    def abort(q):
        aborted.add(q.rid)
        if rng.random() < 0.5:
            loop._abort(sch, [q])
        else:
            sch.abort([q])

    for w in range(waves):
        for _ in range(n):
            add(rng.choice(pick))
        late = rng.randint(0, 3)
        t = 0
        while sch.has_work() or held:
            if events and sch._inflight_prefill is not None and sch._inflight_prefill.kind is Launch.PIECES \
                    and rng.random() < 0.5:
                p = sch._inflight_prefill
                ev = rng.choice(["refill", "mid", "mid", "wait", "steal", "steal", "none"])
                live = [q for q in p.reqs if not q.finished]
                mid = [q for q in sch.running if q.stage_phase and not q.finished]
                if ev == "refill" and live:
                    abort(rng.choice(live))
                elif ev == "mid" and mid:
                    abort(rng.choice(mid))
                elif ev == "wait" and sch.waiting:
                    abort(rng.choice(list(sch.waiting)))
                elif ev == "steal" and not held:
                    tree = sch.tree_cache
                    if hasattr(tree, "evict"):  # (else ``_ensure`` evicts cached rows and never retracts)
                        tree.evict(r.max_total_tokens)
                        for g in range(1, len(r.allocators)):
                            tree.evict_window(g, r.allocators[g].size)
                    for g, alloc in enumerate(r.allocators):
                        k = alloc.available_size() - rng.randint(0, 3)
                        if k > 0:
                            held.append((g, alloc.alloc(k)))
            if held and (rng.random() < 0.15 or not sch.has_work()
                         or (not sch.running and (sch.waiting or sch.chunked_req is not None))):
                give_back()
            if late and t > 3 and rng.random() < 0.3 and sch.running:
                add(rng.choice(pick))
                late -= 1
            if not sch.has_work():
                continue
            sch.step()
            t += 1
            assert t < 4000, "no progress"
        sch.flush()
        give_back()
        _no_leak(engine)
    assert not piece_bad, ("refill pieces are not the whole forward", piece_bad[:3])
    for q, sp in zip(reqs, specs):
        sp = dict(sp)
        if eos is not None and not sp.get("ignore_eos"):
            sp["stop_token_ids"] = list(sp.get("stop_token_ids") or []) + [eos]
        if q.rid in aborted and q.finished_reason != "abort":
            sp["max_new_tokens"] = q.sampling_params.max_new_tokens  # (the soft abort cut its budget)
        check_stops(q, sp, r.max_context_len, sch.num_kv_truncations, aborted)
    return engine, reqs, prompts, aborted


WAVES = 4 if FULL else 2  # (waves per case)


@pytest.mark.parametrize("seed,maxd,cfg,pool,radix", [
    (seed, *maxd_cfg, pool, radix) for seed, maxd_cfg, pool, radix in
    cases(list(itertools.product((3, 5), WAVE_CFGS)), list(WAVE_POOLS), (True, False), strength=1)])
def test_refill_waves(tiny_dense, monkeypatch, seed, maxd, cfg, pool, radix):
    """Refill waves (``run_waves``) of depths 1-3 (``maxd`` 3) or up to 5 (no oracle past 3): every token of depths 1-3
    the oracle's, no NaN, no leak after every wave, the stopping rules, every cached row a whole token. (By default
    every configuration at both depths and every pool: a case costs several of ``test_fuzz_dense_oracle``'s.)"""
    s = 1000003 * seed + 101 * list(WAVE_CFGS).index(cfg) + 11 * list(WAVE_POOLS).index(pool) + radix
    s += 7000003 if maxd > 3 else 0
    engine, reqs, prompts, _ = run_waves(tiny_dense, s, WAVE_CFGS[cfg], WAVE_POOLS[pool], radix, maxd, monkeypatch,
                                         waves=WAVES)
    oracle = oracle_engine(tiny_dense, maxd)
    for q, p in zip(reqs, prompts):
        assert all(x == x for x in q.output_logprobs), ("NaN log-probability", q.rid, q.num_loops)
        if q.num_loops <= 3:
            check_oracle(oracle, p, q.num_loops, q)
    if radix:
        check_tree_whole_tokens(engine, oracle)


# ----------------------------------------------------------------------------------------------- CUDA fuzz
CUDA_CFGS = {
    "side": {},  # (the default: the side stream on, its green context of the default share where available)
    "side_sms8": dict(stage_side_sms=8),
    "side_sms0": dict(stage_side_sms=0),
    "noside": dict(stage_side_stream=False),
    "every_side": dict(stage_boundaries=None),
    "auto": dict(stage_boundaries="auto"),
    "b3_noskip": dict(stage_boundaries=3),  # (with SIMPLELOOP_SKIP_UNUSED_ROWS=0: CUDA_ENV)
    "graphs4": dict(cuda_graph_max_bs=4),  # (steps of more than 4 rows: eager, between graph steps)
    "eager_lag": dict(disable_cuda_graph=True, stage_side_stream=True),
}
CUDA_ENV = {"b3_noskip": {"SIMPLELOOP_SKIP_UNUSED_ROWS": "0"}}
CUDA_POOLS = {"big": {}, "small": dict(max_total_tokens=90, chunked_prefill_size=16, schedule_conservativeness=0.0)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("seed,cfg,pool,radix", cases(list(CUDA_CFGS), list(CUDA_POOLS), (True, False)))
def test_cuda_fuzz_is_deterministic_and_clean(tiny_dense, monkeypatch, seed, cfg, pool, radix):
    """The fuzz on CUDA (bf16, stage graphs, the side stream on its own stream): the same case twice, each in a fresh
    engine, gives the same tokens and log-probabilities bit for bit (a race between the streams would not); no NaN
    with every freed row poisoned; every row back; the stopping rules; cached rows whole tokens (bf16 tolerance)."""
    s = 15485863 + 7919 * seed + 31 * list(CUDA_CFGS).index(cfg) + 7 * list(CUDA_POOLS).index(pool) + radix
    for k, v in CUDA_ENV.get(cfg, {}).items():
        monkeypatch.setenv(k, v)
    runs = []
    for _ in range(2):
        kw = dict(device="cuda", dtype="bfloat16", prefill_chunk_graph=False, **CUDA_CFGS[cfg], **CUDA_POOLS[pool])
        engine, reqs, prompts = run_fuzz(tiny_dense, s, kw, {}, radix, 5, monkeypatch)
        for q in reqs:
            assert all(x == x for x in q.output_logprobs), ("NaN log-probability", q.rid, q.num_loops)
        runs.append([(q.output_ids, q.output_logprobs, q.finished_reason) for q in reqs])
        if radix:
            oracle = _engine(tiny_dense, device="cuda", dtype="bfloat16", max_loops=5, disable_radix_cache=True,
                             state_checkpoint_stride=0, prefill_chunk_graph=False)
            check_tree_whole_tokens(engine, oracle, rtol=0.15, max_depth=2)  # (bf16: sync's own reach 0.14 at depth 3)
        del engine
    assert runs[0] == runs[1]


# ------------------------------------------------------------------------------------------ CUDA refill waves
CUDA_WAVE_CFGS = {
    "side": {},  # (the default: the side stream on its green context)
    "side_sms8": dict(stage_side_sms=8),
    "noside": dict(stage_side_stream=False),
    "noside_ser": dict(stage_side_stream=False, disable_overlap_schedule=True),
    "every_side": dict(stage_boundaries=None),
    "auto": dict(stage_boundaries="auto"),
    "graphs4": dict(cuda_graph_max_bs=4),
    "eager": dict(disable_cuda_graph=True, stage_side_stream=True),
}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("seed,cfg,pool,radix", cases(list(CUDA_WAVE_CFGS), ["big", "chunks", "small"], (True, False),
                                                      strength=1))
def test_cuda_refill_waves_are_deterministic_and_clean(tiny_dense, monkeypatch, seed, cfg, pool, radix):
    """The refill waves on CUDA (bf16, stage graphs, the side stream, eager refill pieces between stage steps): the
    same case twice in fresh engines gives the same tokens and log-probabilities bit for bit; the pieces are the
    whole forward bit for bit; no NaN with freed rows poisoned; no leak after every wave."""
    s = 33000017 + 1000003 * seed + 101 * list(CUDA_WAVE_CFGS).index(cfg) + 11 * list(WAVE_POOLS).index(pool) + radix
    runs = []
    for _ in range(2):
        kw = dict(device="cuda", dtype="bfloat16", prefill_chunk_graph=False, **CUDA_WAVE_CFGS[cfg])
        engine, reqs, prompts, _ = run_waves(tiny_dense, s, kw, WAVE_POOLS[pool], radix, 5, monkeypatch, waves=WAVES)
        for q in reqs:
            assert all(x == x for x in q.output_logprobs), ("NaN log-probability", q.rid, q.num_loops)
        runs.append([(q.output_ids, q.output_logprobs, q.finished_reason) for q in reqs])
        del engine
    assert runs[0] == runs[1]
