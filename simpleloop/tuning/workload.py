"""Workloads the settings search runs through an engine's scheduler: an offline backlog and an
online load of Poisson arrivals, timed as ``scripts/bench_serving.py`` times them.

The driver hands requests to ``Engine.scheduler`` and steps it, as the HTTP server's engine loop
does; arrivals reach the scheduler through its arrival hook while a decode step runs (late commit).
Prompts are random tokens of the ordinary-token range, or token prompts of a prompts file
(``scripts/make_prompts_file.py``); greedy decoding, ``ignore_eos`` unless the file's stop tokens
end requests. Requests run at the engine's default depth, or at ``depths`` in their proportions.

An online load that mixes depths is also measured per depth: each depth's TTFT p50 / p90, time per output token
p50, ITL p99 and end-to-end p50, combined over the depths by their share of the requests (``mix_*``: the geometric
mean). Its time per token stands in for ITL p50 there: a stage step (``depth_schedule="carry"``) commits a shallow
request's tokens a few at a time, so most of its gaps are 0 and its ITL p50 says nothing of its speed.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass


@dataclass
class Workload:
    kind: str  # "offline": every request at once; "online": Poisson arrivals at ``rate`` per second
    num_prompts: int
    input_len: int = 1024
    output_len: int = 256
    range_ratio: float = 1.0  # < 1: lengths uniform in [range_ratio * n, n]
    rate: float = 0.0  # online: requests per second
    prompts_file: str | None = None  # token prompts (scripts/make_prompts_file.py); input_len caps them
    stop_at_eos: bool = False  # with a prompts file: requests end at its EOS / stop tokens
    depths: list[int] | None = None  # the requests' depths (num_loops), in these proportions; None: the engine's default

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Workload":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def describe(self) -> str:
        lens = (f"{self.input_len} in / {self.output_len} out" if self.range_ratio >= 1
                else f"{int(self.input_len * self.range_ratio)}-{self.input_len} in / "
                     f"{int(self.output_len * self.range_ratio)}-{self.output_len} out")
        src = " (prompts file)" if self.prompts_file else ""
        if self.depths:
            src += f", depths {','.join(map(str, self.depths))}"
        if self.kind == "online":
            return f"online: {self.num_prompts} requests at {self.rate:.3g}/s, {lens}{src}"
        return f"offline: {self.num_prompts} requests at once, {lens}{src}"


def _tokens(rng: random.Random, n: int, vocab: int) -> list[int]:
    hi = min(vocab, 32000) - 1  # the ordinary-token range of every tokenizer here
    lo = min(100, hi // 2)
    return [rng.randint(lo, hi) for _ in range(n)]


def _len(rng: random.Random, n: int, ratio: float) -> int:
    return n if ratio >= 1 else rng.randint(max(1, int(n * ratio)), n)


def make_requests(wl: Workload, vocab: int, seed: int, salt: int = 0) -> tuple[list[list[int]], list[int], list[int] | None]:
    """(prompts, output lengths, stop token ids or None) for one run. ``seed`` picks the lengths (and
    the arrivals, ``poisson_arrivals``); ``salt`` the random prompts' tokens, so runs compared with each
    other get the same lengths and arrival times and still no prefix-cache hits on each other's prompts."""
    rng = random.Random(seed)
    if wl.prompts_file:
        with open(wl.prompts_file) as f:
            data = json.load(f)
        pool = [p for p in data["prompts"] if 0 < len(p) <= wl.input_len]
        if not pool:
            raise ValueError(f"{wl.prompts_file}: no prompt of at most {wl.input_len} tokens")
        start = rng.randrange(len(pool))
        prompts = [pool[(start + i) % len(pool)] for i in range(wl.num_prompts)]
        stop = sorted(set(data.get("eos_token_ids") or []) | set(data.get("stop_token_ids") or [])) if wl.stop_at_eos else None
        return prompts, [_len(rng, wl.output_len, wl.range_ratio) for _ in prompts], stop or None
    in_lens = [_len(rng, wl.input_len, wl.range_ratio) for _ in range(wl.num_prompts)]
    out_lens = [_len(rng, wl.output_len, wl.range_ratio) for _ in range(wl.num_prompts)]
    tok = random.Random(seed * 1_000_003 + salt + 1)
    return [_tokens(tok, n, vocab) for n in in_lens], out_lens, None


def request_depths(wl: Workload, n: int, seed: int) -> list[int] | None:
    """The depths of a run's ``n`` requests: ``wl.depths`` in their proportions (exactly, as far as ``n`` allows), in an
    order ``seed`` picks (its own stream: the lengths and arrivals stay those of a run without depths). None: the
    engine's default depth."""
    if not wl.depths:
        return None
    out = [wl.depths[i % len(wl.depths)] for i in range(n)]
    random.Random(seed * 7_368_787 + 2).shuffle(out)
    return out


MIX_METRICS = ("ttft_p50_ms", "ttft_p90_ms", "tpot_p50_ms", "itl_p99_ms", "e2e_p50_ms")  # (each per depth, as mix_*)


def poisson_arrivals(n: int, rate: float, seed: int) -> list[float]:
    rng = random.Random(seed + 7919)
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate) if rate > 0 else 0.0
    return out


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def _reqs(engine, prompts, out_lens, stop, depths=None):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    r = engine.runner
    return [Req(rid=f"w{i}", origin_input_ids=list(p),
                sampling_params=SamplingParams(max_new_tokens=n, temperature=0.0, ignore_eos=stop is None,
                                               stop_token_ids=stop),
                num_loops=depths[i] if depths else r.default_loops, kv_policy=r.runtime.kv_policy)
            for i, (p, n) in enumerate(zip(prompts, out_lens))]


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def clear_prefix_cache(engine) -> None:
    """Evict what the prefix cache holds. Every run starts so (``_run``): prompts of a file repeat between runs, and
    random ones, which never hit, fill the cache run after run otherwise: a TML engine's offline baselines ran 4% slower
    by the third run, and 6-10% faster with the cache emptied (B200), a drift that set the noise a choice must beat."""
    tc = engine.scheduler.tree_cache
    n = tc.evictable_size() if hasattr(tc, "evictable_size") else 0
    if n:
        tc.evict(n)


def run(engine, wl: Workload, seed: int, salt: int = 0) -> dict:
    """Run ``wl`` once on ``engine`` (lengths and arrivals chosen by ``seed``, random tokens by ``salt``), with the thread
    on the engine's GPU (the driver steps the scheduler itself; ``Engine`` gives the caller its device back)."""
    with engine.runner.device_scope():
        return _run(engine, wl, seed, salt)


def _run(engine, wl: Workload, seed: int, salt: int) -> dict:
    clear_prefix_cache(engine)  # (whatever ran before: warm-up, rate probe, other runs)
    prompts, out_lens, stop = make_requests(wl, engine.runner.vocab_size, seed, salt)
    depths = request_depths(wl, len(prompts), seed)
    if wl.kind == "offline":
        return _offline(engine, prompts, out_lens, stop, depths)
    return _online(engine, prompts, out_lens, stop, poisson_arrivals(len(prompts), wl.rate, seed), depths)


def _offline(engine, prompts, out_lens, stop, depths=None) -> dict:
    """Every request at once, queued as one ``Engine.generate`` call queues them (``batch_order``)."""
    from simpleloop.managers.schedule_batch import Unfinished

    sch = engine.scheduler
    reqs = _reqs(engine, prompts, out_lens, stop, depths)
    order = engine._queue_order(reqs)
    retract0 = sch.num_retractions
    sizes = []
    _sync()
    t = time.perf_counter()
    for q in order:
        sch.add_request(q)
    left = Unfinished(reqs)
    while left:
        sizes.append(len(sch.running))
        sch.step()
    sch.flush()
    _sync()
    dt = time.perf_counter() - t
    out = sum(len(q.output_ids) for q in reqs)
    busy = [s for s in sizes if s]
    return {"wall_s": dt, "output_tok_s": out / dt, "total_tok_s": (out + sum(map(len, prompts))) / dt,
            "requests": len(reqs), "output_tokens": out, "retractions": sch.num_retractions - retract0,
            "peak_running": max(sizes, default=0), "mean_running": statistics.fmean(busy) if busy else 0.0}


def _online(engine, prompts, out_lens, stop, arrivals, depths=None) -> dict:
    from simpleloop.entrypoints.engine_loop import burst_queue_of, mark_burst
    from simpleloop.managers.schedule_batch import RowsTaken

    sch = engine.scheduler
    burst = burst_queue_of(engine.args)  # (an arrival that finds a deep queue joins a backlog, as the server has it)
    reqs = _reqs(engine, prompts, out_lens, stop, depths)
    times: list[list[float]] = [[] for _ in reqs]
    rows = RowsTaken(reqs)  # (the requests that took a request row and have not ended: only they produce tokens)
    active = rows.active
    nxt = [0]
    retract0 = sch.num_retractions
    _sync()
    t0 = time.perf_counter()

    def feed() -> int:
        """The requests that have arrived (also the scheduler's arrival hook: called while a decode
        step is in flight, as a server's queue of incoming requests is read)."""
        now, n = time.perf_counter() - t0, 0
        while nxt[0] < len(reqs) and arrivals[nxt[0]] <= now:
            sch.add_request(reqs[nxt[0]])
            mark_burst(sch, reqs[nxt[0]], burst)
            nxt[0] += 1
            n += 1
        return n

    hook = hasattr(sch, "arrival_hook")
    if hook:
        sch.arrival_hook = feed
    sch.admit_hook = rows.add
    peak = 0
    try:
        while nxt[0] < len(reqs) or sch.has_work():
            feed()
            if not sch.has_work():
                time.sleep(max(0.0, arrivals[nxt[0]] - (time.perf_counter() - t0)))
                continue
            sch.step()
            peak = max(peak, len(sch.running))
            now = time.perf_counter() - t0
            keep = []
            for j in active:
                n = len(reqs[j].output_ids)
                if n > len(times[j]):
                    times[j].extend([now] * (n - len(times[j])))
                if not reqs[j].finished:
                    keep.append(j)
            active[:] = keep
        sch.flush()
    finally:
        if hook:
            sch.arrival_hook = None
        sch.admit_hook = None
    dt = time.perf_counter() - t0
    ttft = [ts[0] - a for a, ts in zip(arrivals, times) if ts]
    itl = [b - a for ts in times for a, b in zip(ts, ts[1:])]
    e2e = [ts[-1] - a for a, ts in zip(arrivals, times) if ts]
    out = {"wall_s": dt, "requests": len(reqs), "output_tok_s": sum(len(q.output_ids) for q in reqs) / dt,
           "retractions": sch.num_retractions - retract0, "peak_running": peak}
    tpot = [(ts[-1] - ts[0]) / (len(ts) - 1) for ts in times if len(ts) > 1]
    for name, xs in (("ttft", ttft), ("itl", itl), ("e2e", e2e), ("tpot", tpot)):
        out[f"{name}_mean_ms"] = 1000 * statistics.fmean(xs) if xs else math.nan
        for q in (50, 90, 99):
            out[f"{name}_p{q}_ms"] = 1000 * pct(xs, q)
    if depths and len(set(depths)) > 1:
        out.update(_by_depth(arrivals, times, depths))
    return out


def _by_depth(arrivals, times, depths) -> dict:
    """Each depth's latencies (``d<depth>.<metric>``), their share-weighted geometric means (``mix_<metric>``,
    ``MIX_METRICS``; NaN where a depth lacks the metric, e.g. none of its requests got a token: a mean of the
    others would hide it), the shares (``depths``) and how many depths the load has (``mix_depths``)."""
    out, mix = {}, {m: [] for m in MIX_METRICS}
    n = len(depths)
    for d in sorted(set(depths)):
        mine = [i for i, x in enumerate(depths) if x == d and times[i]]
        ts = [times[i] for i in mine]
        lists = {"ttft": [t[0] - arrivals[i] for i, t in zip(mine, ts)],
                 "e2e": [t[-1] - arrivals[i] for i, t in zip(mine, ts)],
                 "itl": [b - a for t in ts for a, b in zip(t, t[1:])],
                 "tpot": [(t[-1] - t[0]) / (len(t) - 1) for t in ts if len(t) > 1]}
        share = depths.count(d) / n
        for m in MIX_METRICS:
            name, q = m.split("_")[0], int(m.split("_")[1][1:])
            v = 1000 * pct(lists[name], q)
            out[f"d{d}.{m}"] = v
            mix[m].append((share, v))
    for m, parts in mix.items():
        if all(math.isfinite(v) and v > 0 for _, v in parts):
            out[f"mix_{m}"] = math.exp(sum(s * math.log(v) for s, v in parts) / sum(s for s, _ in parts))
        else:
            out[f"mix_{m}"] = math.nan
    out["depths"] = {str(d): depths.count(d) / n for d in sorted(set(depths))}
    out["mix_depths"] = len(set(depths))
    return out
