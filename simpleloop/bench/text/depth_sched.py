"""What each depth's requests get when a batch mixes per-request depths (loop models, ours only).

Every request runs its own depth (``num_loops``). A depth mix gives each depth a share of the requests: ``--mix
1,2,3,4,5`` (equal shares), ``--mix 1:0.6,5:0.4`` (weights), ``--mix NAME=SPEC`` (named); repeat it for several. The
depths are apportioned exactly and shuffled with a fixed seed, so every run of a cell (any engine switch given with
``--set``, any other mix or batch size beside it) serves the same requests at the same depths.

Modes (``--modes``, comma-separated, one engine for all, run in this order):

  fixed    B requests (--batch-sizes) are prefilled, then --steps decode steps are timed (the best of --reps
           windows): the step time, total tok/s and, per depth, the tokens per second each request got (its
           effective inter-token latency). Tokens are counted, not steps: a schedule that commits several tokens of
           a request in one step, or none, is measured as it runs.
  offline  --num-prompts requests submitted at once (at most --max-running in flight), --output-len tokens each or
           uniform in [--range-ratio x len, len]: output tok/s; per depth the end-to-end times, the gaps between a
           request's tokens as its caller sees them, each request's decode rate and when the last one finished.
  online   the same requests arriving as a Poisson process of --request-rate: TTFT, ITL and end-to-end
           percentiles per depth and overall. Offline and online also report per depth how tokens reach the caller
           (``deliveries``: tokens per delivery, the gaps between deliveries).

The GPU time of each stage of a decode step inside the depth graphs, and the bounds of schedules computed from them:
the research script ``scripts/depth_sched_costs.py`` (the same engine arguments).

  python -m simpleloop.bench text speed depth-sched MODEL_DIR [--modes fixed,offline,online] [--mix 1,2,3,4,5 ...]
      [--batch-sizes 16,64,256] [--num-prompts 1024] [--request-rate 16] [--set KEY=VALUE ...] [--json-out FILE]
      [--save-outputs FILE]
  (python scripts/bench_depth_sched.py takes the same arguments)

Engine arguments: ``--set KEY=VALUE`` (any ServerArgs field, e.g. a schedule switch). By default every depth's graphs
are captured at start-up (``cuda_graph_other_depths``, ``cuda_graph_all_depths``) so that nothing is captured while a
cell is timed; each record counts the graphs captured during it (``captures``). A ``CELL`` line summarizes each cell,
``RESULT`` lines and ``--json-out`` records hold everything.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time

from .. import schema
from ..common import OURS, int_list
from ..stats import latency_stats, pct
from ..workloads import (assign_depths, load_prompts_file, make_prompts, make_workload, mix_name, parse_depth_mix,
                         poisson_arrivals)

SUITE = dict(track="text", kind="speed", suite="depth_sched")
MODES = ("fixed", "offline", "online")
DEFAULT_MIXES = ("u1-5=1,2,3,4,5", "s15=1,5", "shallow=1:0.6,5:0.4", "deep=1:0.2,5:0.8", "all3=3")
# server arguments the harness sets unless --set gives them: every depth's graphs at start-up
DEFAULT_SETS = ("cuda_graph_other_depths=True", "cuda_graph_all_depths=True")


# ------------------------------------------------------------------------------------------------ statistics
def fixed_stats(depths: list[int], tokens: list[int], seconds: float, steps: int) -> dict:
    """One timed window of a fixed batch: the step time, total tok/s and per depth the requests' token rate
    (``tok_s_req``: tokens per request per second, its inverse ``itl_ms``) and the fewest / most tokens a request
    of that depth got."""
    per = {}
    for d in sorted(set(depths)):
        got = [t for t, x in zip(tokens, depths) if x == d]
        rate = sum(got) / len(got) / seconds
        per[d] = dict(n=len(got), tok_s_req=rate, itl_ms=1e3 / rate if rate else math.inf,
                      tokens_min=min(got), tokens_max=max(got))
    return dict(step_ms=1e3 * seconds / steps, tok_s=sum(tokens) / seconds, per_depth=per)


def deliveries(token_times: list[list[float]]) -> dict:
    """How tokens reach the caller: a delivery is the tokens of a request handed over at one time (a step that commits
    several tokens of it delivers them together). ``burst_mean`` / ``burst_max``: tokens per delivery after the one of
    the first token; ``gap_p50_ms`` / ``gap_p90_ms`` / ``gap_p99_ms``: the time between a request's consecutive
    deliveries (its inter-token latency where every delivery is one token)."""
    sizes, gaps = [], []
    for ts in token_times:
        times = sorted(set(ts))
        sizes += [ts.count(t) for t in times[1:]]
        gaps += [b - a for a, b in zip(times, times[1:])]
    out = dict(burst_mean=statistics.fmean(sizes) if sizes else math.nan, burst_max=max(sizes, default=0))
    for q in (50, 90, 99):
        out[f"gap_p{q}_ms"] = 1000 * pct(gaps, q)
    return out


def depth_latency(depths: list[int], arrivals: list[float], token_times: list[list[float]]) -> dict:
    """Per depth, the requests' latencies (``stats.latency_stats``: TTFT, gaps between consecutive tokens as the
    caller sees them, end to end), how their tokens were delivered (``deliveries``), ``done_s`` (when the last of them
    finished), ``decode_tok_s_req`` (each request's tokens after its first per second until its last, the mean over
    the requests: its effective inter-token latency where several tokens arrive at once)."""
    per = {}
    for d in sorted(set(depths)):
        idx = [i for i, x in enumerate(depths) if x == d]
        arr, ts = [arrivals[i] for i in idx], [token_times[i] for i in idx]
        rates = [(len(t) - 1) / (t[-1] - t[0]) for t in ts if len(t) > 1 and t[-1] > t[0]]
        per[d] = dict(n=len(idx), tokens=sum(map(len, ts)), done_s=max((t[-1] for t in ts if t), default=math.nan),
                      decode_tok_s_req=statistics.fmean(rates) if rates else math.nan, **latency_stats(arr, ts),
                      **deliveries(ts))
    return per


# ------------------------------------------------------------------------------------------------ the engine
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--modes", default="fixed", help=f"comma-separated, of {', '.join(MODES)}")
    p.add_argument("--mix", action="append", default=None, metavar="[NAME=]SPEC",
                   help=f"a depth mix (repeatable; default: {' '.join(DEFAULT_MIXES)})")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--prompts-file", default=None,
                   help="token prompts of scripts/make_prompts_file.py (real text) instead of random tokens: those of "
                        "at most --input-len tokens, every mode")
    # fixed
    p.add_argument("--batch-sizes", default="16,64,256", type=int_list, help="fixed")
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--input-len-256", type=int, default=512, help="fixed: prompt length from batch 256 on (KV)")
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warm", type=int, default=3)
    p.add_argument("--reps", type=int, default=2, help="fixed: timed windows per cell (the best counts)")
    p.add_argument("--max-new-tokens", type=int, default=None,
                   help="fixed: per request (default: what the windows take if a row of depth d committed up to "
                        "ceil(max depth / d) tokens per step)")
    p.add_argument("--save-outputs", default=None,
                   help="fixed: append each cell's output tokens and log-probabilities per request (JSON lines; the "
                        "cells then also return log-probabilities)")
    # offline / online
    p.add_argument("--num-prompts", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--range-ratio", type=float, default=1.0,
                   help="offline / online: lengths uniform in [ratio*len, len]")
    p.add_argument("--request-rate", type=float, default=16.0)
    p.add_argument("--warmup-prompts", type=int, default=None, help="default: 2 x --max-running, at least 64")
    p.add_argument("--slow-steps", type=int, default=0,
                   help="offline / online: print the N slowest scheduler steps and the kernels compiled in each run")
    # engine
    p.add_argument("--max-running", type=int, default=256)
    p.add_argument("--mem-fraction", type=float, default=0.85)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--attention-backend", default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--load-format", default=None, help="'dummy' for random weights (smoke tests)")
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any other ServerArgs field")
    p.add_argument("--json-out", default=None, help="append one record per cell (JSON lines)")
    p.add_argument("--tag", default="")
    return p


def make_engine(a, mixes):
    """The serving adapter (``engines/ours.Serving``) every mode runs on: KV slots for the deepest depth of the
    mixes, the harness's default sets under the caller's."""
    from ..engines import ours
    from . import serving

    ns = serving.parser().parse_args([a.model])
    keys = {s.split("=", 1)[0] for s in a.set}
    ns.__dict__.update(
        mode="online", dtype=a.dtype, max_running=a.max_running, cuda_graph_max_bs=a.max_running,
        mem_fraction=a.mem_fraction, max_total_tokens=a.max_total_tokens, attention_backend=a.attention_backend,
        device=a.device, load_format=a.load_format, disable_cuda_graph=a.disable_cuda_graph, stop_ids=None,
        depth_mix=sorted({d for m in mixes.values() for d, _ in m}), seed=a.seed, slow_steps=a.slow_steps,
        set=[s for s in DEFAULT_SETS if s.split("=", 1)[0] not in keys] + list(a.set))
    return ours.Serving(ns)


def graphs_captured(gr) -> int:
    """Decode, depth, prefill and mixed graphs captured so far (0 without graphs)."""
    if gr is None:
        return 0
    n = len(gr.graphs) + len(getattr(gr, "prefill_graphs", {})) + len(gr.mixed_graphs)
    return n + (len(gr.depth.graphs) if gr.depth is not None else 0)


def _sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _in_len(a, b: int) -> int:
    return a.input_len if b < 256 else a.input_len_256


def _prompts(a, n: int, length: int, vocab: int, seed: int) -> list[list[int]]:
    """``n`` prompts: random tokens of ``length``, or with --prompts-file the file's prompts of at most ``length``
    tokens from a seeded offset (wrapping around)."""
    if a.prompts_file is None:
        return make_prompts(n, length, vocab, seed)
    pool = [p for p in load_prompts_file(a.prompts_file)["prompts"] if 0 < len(p) <= length]
    if not pool:
        raise SystemExit(f"{a.prompts_file}: no prompt of at most {length} tokens")
    return [pool[(seed * 7919 + i) % len(pool)] for i in range(n)]


def _start(sch, reqs, warm: int) -> None:
    """Admit ``reqs``, run until each has its first token, then ``warm`` decode steps; all of them must run."""
    for q in reqs:
        sch.add_request(q)
    while any(len(q.output_ids) == 0 for q in reqs):
        sch.step()
    for _ in range(warm):
        sch.step()
    if len(sch.running) != len(reqs):
        raise RuntimeError(f"{len(sch.running)} of {len(reqs)} requests running: the KV pool holds fewer "
                           "(--max-new-tokens, --input-len-256)")


def _stop(sch, reqs) -> None:
    sch.abort(reqs)
    while sch.has_work():
        sch.step()


def _requests(r, prompts, depths, max_new: int, temperature: float, logprobs: bool, tag: str):
    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req

    sp = SamplingParams(max_new_tokens=max_new, temperature=temperature, ignore_eos=True, return_logprob=logprobs)
    return [Req(rid=f"{tag}-{i}", origin_input_ids=ids, sampling_params=sp, num_loops=d, kv_policy=r.runtime.kv_policy)
            for i, (ids, d) in enumerate(zip(prompts, depths))]


def _depth_text(per: dict, key: str, fmt: str = "{:.2f}") -> str:
    return " ".join(f"d{d} " + fmt.format(v[key]) for d, v in per.items())


# ------------------------------------------------------------------------------------------------ modes
def run_fixed(serving, a, mixes) -> list[dict]:
    eng = serving.engine
    r, sch = eng.runner, eng.scheduler
    out = []
    for b in a.batch_sizes:
        seed = a.seed + b  # (the cell's own: the same requests whatever cells ran before it)
        for name, mix in mixes.items():
            depths = assign_depths(b, mix, seed)
            ratio = -(-max(depths) // min(depths))
            max_new = a.max_new_tokens or (a.warm + a.reps * a.steps + 8) * ratio
            reqs = _requests(r, _prompts(a, b, _in_len(a, b), r.vocab_size, seed), depths, max_new, a.temperature,
                             a.save_outputs is not None, f"{name}-{b}")
            _start(sch, reqs, a.warm)
            g0 = graphs_captured(r.graph_runner)
            windows = []
            for _ in range(a.reps):
                c0 = [len(q.output_ids) for q in reqs]
                _sync()
                t = time.perf_counter()
                for _ in range(a.steps):
                    sch.step()
                _sync()
                dt = time.perf_counter() - t
                windows.append(fixed_stats(depths, [len(q.output_ids) - c for q, c in zip(reqs, c0)], dt, a.steps))
            best = max(windows, key=lambda w: w["tok_s"])
            res = dict(mode="fixed", mix=name, mix_spec=_spec(mix), batch=b, n=b, input_len=_in_len(a, b),
                       steps=a.steps, prompts=_prompts_label(a), **best,
                       step_ms_runs=[round(w["step_ms"], 3) for w in windows],
                       tok_s_runs=[round(w["tok_s"], 1) for w in windows],
                       captures=graphs_captured(r.graph_runner) - g0, logprobs=a.save_outputs is not None, tag=a.tag)
            if a.save_outputs:
                with open(a.save_outputs, "a") as f:
                    f.write(json.dumps(dict(mix=name, batch=b, tag=a.tag, depths=depths,
                                            output_ids=[q.output_ids for q in reqs],
                                            logprobs=[q.output_logprobs for q in reqs])) + "\n")
            _stop(sch, reqs)
            print(f"CELL fixed mix={name} B={b} step {res['step_ms']:.2f} ms {res['tok_s']:.0f} tok/s | ITL ms "
                  f"{_depth_text(res['per_depth'], 'itl_ms')}" + (f" | {res['captures']} captures" if res["captures"]
                                                                   else ""), flush=True)
            out.append(res)
    return out


def _prompts_label(a) -> str:
    return "random" if a.prompts_file is None else a.prompts_file.rstrip("/").split("/")[-1]


def _spec(mix) -> str:
    return ",".join(f"{d}:{s:.4g}" for d, s in mix)


def run_serving(serving, a, mixes, mode: str) -> list[dict]:
    """offline (every request arrives at 0) or online (Poisson arrivals): every request's token times."""
    eng = serving.engine
    r, sch = eng.runner, eng.scheduler
    out = []
    w = argparse.Namespace(mode="offline", prompts_file=a.prompts_file, num_prompts=a.num_prompts,
                           input_len=a.input_len, output_len=a.output_len, range_ratio=a.range_ratio, seed=a.seed)
    for name, mix in mixes.items():
        prompts, out_lens = make_workload(w, r.vocab_size, a.seed)
        depths = assign_depths(len(prompts), mix, a.seed)
        warm_p, warm_o = make_workload(w, r.vocab_size, a.seed + 1000)
        nw = min(len(warm_p), a.warmup_prompts or max(2 * a.max_running, 64))
        warm_a = [0.0] * nw if mode == "offline" else poisson_arrivals(nw, a.request_rate, a.seed + 1000)
        serving.online(warm_p[:nw], [min(8, m) for m in warm_o[:nw]], a.temperature, warm_a,
                       depths=assign_depths(nw, mix, a.seed + 1000))
        arrivals = [0.0] * len(prompts) if mode == "offline" else poisson_arrivals(len(prompts), a.request_rate, a.seed)
        g0, retract0 = graphs_captured(r.graph_runner), sch.num_retractions
        dt, times = serving.online(prompts, out_lens, a.temperature, arrivals, depths=depths)
        n_in, n_out = sum(map(len, prompts)), sum(map(len, times))
        res = dict(mode=mode, mix=name, mix_spec=_spec(mix), num_requests=len(prompts), input_len=a.input_len,
                   prompts=_prompts_label(a), output_len=a.output_len, range_ratio=a.range_ratio, seconds=dt,
                   input_tokens=n_in, output_tokens=n_out, output_tok_s=n_out / dt,
                   total_tok_s=(n_in + n_out) / dt, retractions=sch.num_retractions - retract0,
                   captures=graphs_captured(r.graph_runner) - g0, temperature=a.temperature, tag=a.tag,
                   **latency_stats(arrivals, times), per_depth=depth_latency(depths, arrivals, times))
        if mode == "online":
            res["request_rate"] = a.request_rate
        per = res["per_depth"]
        print(f"CELL {mode} mix={name} N={len(prompts)}" + (f" rate={a.request_rate:g}" if mode == "online" else "")
              + f" {res['output_tok_s']:.0f} out tok/s | ITL p50 ms {_depth_text(per, 'itl_p50_ms')} | decode ms/tok "
              + " ".join(f"d{d} {1e3 / v['decode_tok_s_req']:.2f}" for d, v in per.items())
              + f" | e2e p50 ms {_depth_text(per, 'e2e_p50_ms', '{:.0f}')}"
              + f" | burst max {_depth_text(per, 'burst_max', '{:d}')}"
              + (f" | TTFT p99 ms {res['ttft_p99_ms']:.1f}" if mode == "online" else "")
              + (f" | {res['captures']} captures" if res["captures"] else ""), flush=True)
        out.append(res)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> None:
    a = parser().parse_args(argv)
    modes = [m for m in MODES if m in a.modes.split(",")]
    unknown = set(a.modes.split(",")) - set(MODES)
    if unknown or not modes:
        raise SystemExit(f"--modes: of {', '.join(MODES)} (got {a.modes!r})")
    mixes = {mix_name(s): parse_depth_mix(s) for s in (a.mix or DEFAULT_MIXES)}
    t0 = time.perf_counter()
    serving = make_engine(a, mixes)
    r = serving.engine.runner
    # (as the server after start-up, EngineLoop's gc_freeze: what start-up left alive out of the collector's sight, so
    # that no full collection walks the engine's heap in the middle of a timed cell: one such pause made a cell per
    # process ~2.5% slower, B200, TML)
    from simpleloop.entrypoints.engine_loop import GcWatch

    GcWatch.get().freeze()
    print(f"== {OURS} from {sys.modules[OURS].__file__}")
    print(f"== {a.model.rstrip('/').split('/')[-1]}  default depth {r.default_loops}  max {r.max_loops}  "
          f"{serving.info}  graphs {graphs_captured(r.graph_runner)}  start-up {time.perf_counter() - t0:.1f}s  "
          f"sets {a.set}", flush=True)
    results = []
    with r.device_scope():
        for mode in modes:
            if mode == "fixed":
                results += run_fixed(serving, a, mixes)
            else:
                results += run_serving(serving, a, mixes, mode)
    for res in results:
        print("RESULT " + json.dumps(res), flush=True)
    schema.append(a.json_out, [schema.stamp(res, **SUITE, engine=OURS, model=a.model, settings=a) for res in results])


__all__ = ["parser", "main", "SUITE", "fixed_stats", "deliveries", "depth_latency"]

if __name__ == "__main__":
    main()
