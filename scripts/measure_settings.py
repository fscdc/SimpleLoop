"""Measure the machine-dependent settings of one model on this machine and keep them in the cache.

    python scripts/measure_settings.py MODEL_DIR [--only chunked_prefill_size,prefill_side_stream] [--dry-run]

Every later start of the engine for this model, on this GPU / driver / library versions and this engine
build, takes the measured values instead of the rules by GPU type (``config/settings.py``; the start-up
log says "measured"). The cache is ``SIMPLELOOP_CACHE_DIR`` (default ``~/.cache/simpleloop``); an explicit
server argument still wins, and ``SIMPLELOOP_MEASURED=0`` ignores the measurements.

What is measured (each where the setting applies to the model):

* ``chunked_prefill_size`` (KV layouts without windowed families): one engine prefills --chunk-batch
  1024-token prompts with 8192- and with 16384-token forwards, alternating, --chunk-rounds times. 16384
  is kept if its median wall is lower by more than --chunk-margin and it is faster in most rounds (B200:
  1.5-3% faster, every round). The scheduler's whole prefill path is timed: device-only forwards of the
  same tokens do not show the difference (see docs/design/autotuning.md).
* ``prefill_side_stream`` (models whose side stream the rule may turn on, i.e. without state slots): the online
  load of the benchmarks page (``bench_serving.py``: --online-prompts prompts of --input-len tokens at
  --online-rate requests/s, --output-len new tokens) with the side stream on and off, each run an engine
  process of its own, alternating, --side-rounds times each. Score: round 3's latency objective (TTFT
  and ITL p50 / p99, end-to-end p50, as mean log ratios). The rule's value stays unless the other wins
  by more than --side-margin and twice the spread between runs of one value (round 3: B200 on by
  3.6-3.9%, H200 off by 3.0%).

It takes minutes (one engine for the chunk; 2 x --side-rounds engine processes for the side stream);
nothing is measured at an engine's start-up.
"""

from __future__ import annotations

import argparse
import gc
import os
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

SETTINGS = ("chunked_prefill_size", "prefill_side_stream")


def decide_chunk(walls: dict[int, list[float]], margin: float) -> tuple[int, dict]:
    """16384 if its median wall beats 8192's by more than ``margin`` and it wins most rounds; else 8192."""
    small, big = walls[8192], walls[16384]
    rel = statistics.median(big) / statistics.median(small) - 1.0
    wins = sum(b < s for s, b in zip(small, big))
    take = rel < -margin and wins > len(big) / 2
    return (16384 if take else 8192), {"median_change": round(rel, 4), "rounds_won_by_16384": wins,
                                       "rounds": len(big), "walls_ms": {str(k): [round(x, 2) for x in v] for k, v in walls.items()}}


def decide_side(prior: bool, runs: dict[bool, list[dict]], margin: float) -> tuple[bool, dict]:
    """The rule's value (``prior``) unless the other one's latency score beats it by more than
    ``margin`` and twice the larger spread between runs of one value."""
    from simpleloop.tuning import calibrate as cal

    base, other = cal.pooled(runs[prior]), cal.pooled(runs[not prior])
    gain = cal.score(other, base, "latency", "online")
    spread = max(cal.spread_of(runs[prior], "latency", "online"), cal.spread_of(runs[not prior], "latency", "online"))
    need = max(margin, 2 * spread)
    value = (not prior) if gain > need else prior
    return value, {"prior": prior, "gain_of_other": round(gain, 4), "spread": round(spread, 4), "needed": round(need, 4),
                   "metrics": {str(k): v for k, v in runs.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--only", default=",".join(SETTINGS), type=lambda s: s.split(","))
    p.add_argument("--dry-run", action="store_true", help="measure and print, keep nothing")
    p.add_argument("--chunk-batch", type=int, default=64)
    p.add_argument("--chunk-rounds", type=int, default=6)
    p.add_argument("--chunk-margin", type=float, default=0.005)
    p.add_argument("--side-rounds", type=int, default=2)
    p.add_argument("--side-margin", type=float, default=0.02)
    p.add_argument("--online-prompts", type=int, default=256)
    p.add_argument("--online-rate", type=float, default=16.0)
    p.add_argument("--online-max-running", type=int, default=256)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--log-dir", default=None)
    a = p.parse_args()
    unknown = set(a.only) - set(SETTINGS)
    if unknown:
        raise SystemExit(f"unknown settings {sorted(unknown)}; known: {list(SETTINGS)}")

    import torch

    from simpleloop.config import settings as ms

    t0 = time.time()
    device = torch.device("cuda")
    cap = torch.cuda.get_device_capability(device)
    print(f"== measure_settings {os.path.basename(a.model.rstrip('/'))} on {torch.cuda.get_device_name()} "
          f"(compute capability {cap[0]}.{cap[1]})", flush=True)
    results: dict[str, tuple] = {}

    # ---- the side stream: engine processes (before this process holds the GPU's memory)
    if "prefill_side_stream" in a.only:
        from simpleloop.tuning import calibrate as cal

        probe = _engine(a.model, dummy=True)  # (the model key and its KV families)
        blocker = "the model has state slots" if any(f.state_slots for f in probe.runner.families) else None
        key_runner = _key_of(probe.runner)
        del probe
        gc.collect()
        torch.cuda.empty_cache()  # (the runs below are engine processes of their own)
        if blocker:
            print(f"== prefill_side_stream: not measured ({blocker})", flush=True)
        else:
            prior = ms.side_stream_rule(device)
            log_dir = a.log_dir or tempfile.mkdtemp(prefix="measure_settings_")
            workload = ["--mode", "online", "--num-prompts", str(a.online_prompts), "--request-rate", str(a.online_rate),
                        "--max-running", str(a.online_max_running), "--input-len", str(a.input_len),
                        "--output-len", str(a.output_len)]
            runner = cal.Runner(a.model, {"online": workload}, log_dir)
            runs: dict[bool, list[dict]] = {True: [], False: []}
            print(f"== prefill_side_stream: online A/B, {a.side_rounds} rounds (rule: {prior}); logs {log_dir}", flush=True)
            for i in range(a.side_rounds):
                for value in (prior, not prior):
                    m = runner.measure(f"side_stream={value}#{i + 1}", "online", {"prefill_side_stream": value})
                    if m is None:
                        raise SystemExit(f"a run failed: see {log_dir}")
                    runs[value].append(m)
            value, ev = decide_side(prior, runs, a.side_margin)
            summary = (f"online A/B, {a.side_rounds} runs each: {'on' if value else 'off'} "
                       f"(the other value {100 * ev['gain_of_other']:+.1f}% latency score, needed "
                       f"+{100 * ev['needed']:.1f}%)")
            print(f"== prefill_side_stream -> {value}: {summary}", flush=True)
            results["prefill_side_stream"] = (key_runner, value, summary, ev)

    # ---- tokens per prefill forward: one engine, the sizes alternating
    if "chunked_prefill_size" in a.only:
        eng = _engine(a.model)
        r = eng.runner
        if len(r.families) > 1:
            print("== chunked_prefill_size: not measured (windowed KV families: 8192 by rule)", flush=True)
        else:
            from bench_throughput import make_prompts

            prompts = make_prompts(a.chunk_batch, a.input_len, r.vocab_size, 7)
            sp = {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True}
            sch = eng.scheduler
            walls: dict[int, list[float]] = {8192: [], 16384: []}
            for size in walls:  # every size's shapes once
                sch.args.chunked_prefill_size = size
                eng.generate(input_ids=prompts, sampling_params=sp)
            for _ in range(a.chunk_rounds):
                for size in walls:
                    sch.args.chunked_prefill_size = size
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    eng.generate(input_ids=prompts, sampling_params=sp)
                    torch.cuda.synchronize()
                    walls[size].append(1e3 * (time.perf_counter() - t))
            value, ev = decide_chunk(walls, a.chunk_margin)
            summary = (f"{a.chunk_batch} x {a.input_len} prompts, {a.chunk_rounds} rounds: 16384-token forwards "
                       f"{100 * ev['median_change']:+.1f}% wall against 8192, faster in {ev['rounds_won_by_16384']}")
            print(f"== chunked_prefill_size -> {value}: {summary}", flush=True)
            results["chunked_prefill_size"] = (r, value, summary, ev)

    for name, (runner, value, summary, ev) in results.items():
        if a.dry_run:
            continue
        ok = ms.store_measured(runner, name, value, summary, ev)
        print(f"== kept {name} = {value} for this machine, build and model: {ok}", flush=True)
    print(f"== done in {time.time() - t0:.0f}s", flush=True)


def _key_of(runner):
    """What ``config/settings.model_key`` and ``store_measured`` read of a runner, without its memory."""
    from types import SimpleNamespace

    return SimpleNamespace(hf_config=runner.hf_config, dtype=runner.dtype, attn_backend_name=runner.attn_backend_name,
                           page_size=runner.page_size, default_loops=runner.default_loops, device=runner.device,
                           runtime=SimpleNamespace(kv_policy=runner.runtime.kv_policy),
                           args=SimpleNamespace(expert_precision=runner.args.expert_precision))


def _engine(model: str, dummy: bool = False):
    """An engine as a default start makes it (the measured settings are keyed by its model key);
    ``dummy``: random weights, no graphs, a small pool (only its decisions are read)."""
    from simpleloop import Engine

    if dummy:
        return Engine(model_path=model, load_format="dummy", skip_tokenizer_init=True, disable_cuda_graph=True,
                      max_total_tokens=4096, max_running_requests=8)
    return Engine(model_path=model, skip_tokenizer_init=True, disable_radix_cache=True)


if __name__ == "__main__":
    main()
