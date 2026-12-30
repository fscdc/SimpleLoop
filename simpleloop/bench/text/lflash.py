"""LFlash speculative decoding against greedy autoregression on one GPU.

Each prompt is one user message through the target's chat template (as the LFlash
reference decoder does), greedy, stopping at ``<|im_end|>`` / EOS or after
``--max-new-tokens``. Two measurements:

  --mode tau          per prompt set: tau = generated tokens per decoding round (the first
                      token comes from the prefill) and output tok/s, for each algorithm, plus
                      how often the output equals autoregression's token for token
                      (``--items-out``: every request's tokens and rounds)
  --mode throughput   output tok/s with C requests in flight (``--concurrency``), each
                      algorithm on the same prompts, after one untimed pass per C

  python -m simpleloop.bench text speed lflash MODEL_DIR --drafter DRAFTER_DIR --prompts prompts.json \\
      --mode tau --sets gsm8k,humaneval --items 32
  python -m simpleloop.bench text speed lflash MODEL_DIR --drafter DRAFTER_DIR --prompts prompts.json \\
      --mode throughput --sets gsm8k --items 64 --concurrency 1,2,4,8,16

``prompts.json``: {"set name": ["user message", ...], ...}. (python scripts/bench_lflash.py takes the same arguments)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from .. import schema
from ..common import OURS

ROOT = schema.REPO
SUITE = dict(track="text", kind="speed", suite="lflash")

ALGOS = ("ar", "lflash_single", "lflash")


def build_engine(a, algo: str):
    from simpleloop import Engine
    from simpleloop.speculative import lflash

    lflash.CAPTURE_AT_STARTUP = not a.no_startup_capture

    kw = dict(model_path=a.model, dtype=a.dtype, max_running_requests=max(a.concurrency), max_context_len=a.max_context_len,
              mem_fraction_static=a.mem_fraction, disable_radix_cache=True, disable_cuda_graph=a.disable_cuda_graph)
    if a.max_total_tokens:
        kw["max_total_tokens"] = a.max_total_tokens
    for k in ("prefill_refill_min", "prefill_interleave_waiting"):
        if getattr(a, k) is not None:
            kw[k] = getattr(a, k)
    if algo != "ar":
        kw.update(speculative_algorithm=algo, speculative_draft_model_path=a.drafter,
                  speculative_lflash_min_match=a.min_match, speculative_lflash_adaptive=not a.no_adaptive)
        if a.min_active is not None:
            kw["speculative_lflash_min_active"] = a.min_active
        if a.max_blocks is not None:
            kw["speculative_lflash_max_blocks"] = a.max_blocks
        if a.hierarchy_max_batch is not None:
            kw["speculative_lflash_hierarchy_max_batch"] = a.hierarchy_max_batch
        if a.adaptive_max_batch is not None:
            kw["speculative_lflash_adaptive_max_batch"] = a.adaptive_max_batch
        if getattr(a, "no_fold_prefill", False):
            kw["speculative_lflash_fold_prefill"] = False
    return Engine(**kw)


def encode(engine, texts: list[str]) -> list[list[int]]:
    tok = engine.tokenizer
    return [list(tok.apply_chat_template([{"role": "user", "content": t}], tokenize=True, add_generation_prompt=True,
                                         return_dict=False)) for t in texts]


def run(engine, prompts: list[list[int]], params: dict, concurrency: int, profile: tuple | None = None):
    """All prompts through the scheduler with ``concurrency`` requests in flight; returns
    (requests in prompt order, seconds). ``profile``: (first step, steps, trace path): those
    scheduler steps under torch.profiler, with the phases of the rounds named."""
    import torch

    from simpleloop.managers.io_struct import SamplingParams
    from simpleloop.managers.schedule_batch import Req, Unfinished

    sch, runner = engine.scheduler, engine.runner
    sch.args.max_running_requests = concurrency
    if hasattr(sch, "refill_min") and getattr(sch.args, "prefill_refill_min", None) is None:
        # the refill gate is derived from the bound at start-up: set it as an engine started
        # with this bound would
        from simpleloop.managers.scheduler import default_refill_min

        sch.refill_min = default_refill_min(concurrency)
    sp = SamplingParams.from_dict(params)
    reqs = [Req(f"b{i}", list(p), sp, runner.default_loops, runner.runtime.kv_policy) for i, p in enumerate(prompts)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    for r in reqs:
        sch.add_request(r)
    step, prof, undo, export = 0, None, [], 0.0
    left = Unfinished(reqs)
    while left:
        if profile and step == profile[0]:
            prof, undo = _profile_start(sch)
        if prof is not None:
            with torch.profiler.record_function("sch.step"):
                sch.step()
        else:
            sch.step()
        step += 1
        if prof is not None and step == profile[0] + profile[1]:
            export += _profile_stop(prof, undo, profile[2])
            prof = None
    if prof is not None:
        export += _profile_stop(prof, undo, profile[2])
    sch.flush()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return reqs, time.perf_counter() - t - export  # the trace's export and summary are not the run's


def _profile_start(sch):
    """torch.profiler on, the LFlash phases and the scheduler's commit / prefill named."""
    import torch

    from simpleloop.speculative import lflash

    undo = []
    for name, label in (("_finish_decode", "sch.finish"), ("_run_prefill", "sch.prefill"),
                        ("_get_prefill_batch", "sch.get_prefill")):
        f = getattr(sch, name)

        def g(*a, _f=f, _label=label, **k):
            with torch.profiler.record_function(_label):
                return _f(*a, **k)

        setattr(sch, name, g)
        undo.append(name)
    lflash.PROFILE_RANGES = True
    torch.cuda.synchronize()
    prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
    prof.__enter__()
    return prof, [(sch, n) for n in undo]


def _profile_stop(prof, undo, path: str) -> float:
    """Stop, export and summarize the trace; returns the seconds that took."""
    import torch

    from simpleloop.speculative import lflash

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prof.__exit__(None, None, None)
    lflash.PROFILE_RANGES = False
    for obj, name in undo:
        delattr(obj, name)  # the instance attribute: the method again
    prof.export_chrome_trace(path)
    sys.path.insert(0, os.path.join(ROOT, "scripts", "profile_compare"))
    from lflash_trace import summarize

    summarize(path)
    return time.perf_counter() - t0


def tau_of(reqs) -> tuple[float, float, int, int]:
    """(tau, drafter blocks per round, tokens, rounds) over requests that decoded past the first token."""
    toks = sum(len(r.output_ids) - 1 for r in reqs)
    rounds = sum(r.spec_verify_steps for r in reqs)
    blocks = sum(r.spec_draft_blocks for r in reqs)
    return (toks / rounds if rounds else float("nan"), blocks / rounds if rounds else float("nan"), toks, rounds)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--drafter", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--mode", default="tau", choices=["tau", "throughput"])
    p.add_argument("--algos", default=",".join(ALGOS), type=lambda s: s.split(","))
    p.add_argument("--sets", default=None, type=lambda s: s.split(","), help="default: every set in the file")
    p.add_argument("--items", type=int, default=32, help="prompts per set (the first ones)")
    p.add_argument("--waves", type=int, default=8, help="throughput: C x waves requests per concurrency level")
    p.add_argument("--min-requests", type=int, default=16, help="throughput: at least this many requests")
    p.add_argument("--min-active", type=float, default=None, help="default: the server's")
    p.add_argument("--max-blocks", type=int, default=None, help="default: the server's")
    p.add_argument("--no-adaptive", action="store_true", help="lflash: no chooser; rounds of batches up to --hierarchy-max-batch are hierarchical")
    p.add_argument("--hierarchy-max-batch", type=int, default=None, help="lflash: bigger batches run single-block rounds (default: the server's)")
    p.add_argument("--adaptive-max-batch", type=int, default=None, help="lflash: speculative_lflash_adaptive_max_batch")
    p.add_argument("--no-startup-capture", action="store_true", help="LFlash graphs on first use, not at start-up")
    p.add_argument("--no-fold-prefill", action="store_true",
                   help="LFlash: every prompt gets a prefill forward of its own (speculative_lflash_fold_prefill=False)")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--concurrency", default="16", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-context-len", type=int, default=4096)
    p.add_argument("--max-total-tokens", type=int, default=None)
    p.add_argument("--prefill-refill-min", type=int, default=None,
                   help="the scheduler's prefill_refill_min (default: the server's rule for a bound of C, at each level)")
    p.add_argument("--prefill-interleave-waiting", type=int, default=None, help="default: the server's")
    p.add_argument("--mem-fraction", type=float, default=0.6)
    p.add_argument("--min-match", type=int, default=8)
    p.add_argument("--disable-cuda-graph", action="store_true")
    p.add_argument("--phases", action="store_true", help="throughput: time per phase of the rounds (synchronizing; slower)")
    p.add_argument("--profile-steps", type=int, default=0,
                   help="throughput: profile this many scheduler steps of each timed run (the profiler slows those runs)")
    p.add_argument("--profile-start", type=int, default=40, help="throughput: the first profiled step")
    p.add_argument("--profile-dir", default=None, help="throughput: where the traces go (default: the current directory)")
    p.add_argument("--json-out", default=None)
    p.add_argument("--trace", default=None, help="tau: write (set, request, anchor position, tokens) per round here")
    p.add_argument("--items-out", default=None, help="tau: append one JSON line per request here: its output tokens, "
                   "decoding rounds and drafter blocks")
    p.add_argument("--ref", default=None, help="tau: AR's outputs per set; written by an ar run, read by the others "
                   "(each algorithm in its own process: an engine's KV pool is not freed within one)")
    p.add_argument("--warmup", type=int, default=2,
                   help="tau: untimed requests before the timed sets (the first set's first ones, 64 new tokens each)")
    a = p.parse_args(argv)

    import torch

    with open(a.prompts) as f:
        sets = json.load(f)
    names = a.sets or list(sets)
    rows = []
    ref: dict[str, list[list[int]]] = {}
    if a.ref and os.path.exists(a.ref) and "ar" not in a.algos:
        with open(a.ref) as f:
            ref = json.load(f)
    for algo in a.algos:
        t0 = time.time()
        engine = build_engine(a, algo)
        runner = engine.runner
        stop = [engine.tokenizer.convert_tokens_to_ids("<|im_end|>")]
        params = {"max_new_tokens": a.max_new_tokens, "temperature": 0.0, "stop_token_ids": stop}
        sa = engine.args
        print(f"== {algo}  startup_capture={not a.no_startup_capture}  adaptive={sa.speculative_lflash_adaptive}  min_active={sa.speculative_lflash_min_active}  "
              f"max_blocks={sa.speculative_lflash_max_blocks}  hier_max_batch={sa.speculative_lflash_hierarchy_max_batch}  adaptive_max_batch={sa.speculative_lflash_adaptive_max_batch}  "
              f"fold_prefill={sa.speculative_lflash_fold_prefill}  {os.path.basename(a.model.rstrip('/'))}  {torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'}"
              f"  attn={runner.attn_backend_name}  graphs={runner.graph_runner is not None}  kv_tokens={runner.max_total_tokens}"
              f"  init={time.time() - t0:.0f}s", flush=True)
        if a.mode == "tau":
            c = max(a.concurrency)
            if a.warmup:
                # untimed: first-call costs (kernel loads, allocator growth) stay out of the first set's time
                first = encode(engine, sets[names[0]][: a.warmup])
                first = [q for q in first if len(q) + a.max_new_tokens <= runner.max_context_len]
                run(engine, first, {**params, "max_new_tokens": 64}, c)
            for name in names:
                encoded = encode(engine, sets[name][: a.items])
                kept = [i for i, q in enumerate(encoded) if len(q) + a.max_new_tokens <= runner.max_context_len]
                prompts = [encoded[i] for i in kept]
                worker = engine.scheduler.spec_worker
                if a.trace and worker is not None:
                    worker.trace = []
                reqs, dt = run(engine, prompts, params, c)
                if a.items_out:
                    with open(a.items_out, "a") as f:
                        for i, r in zip(kept, reqs):
                            f.write(json.dumps(dict(algo=algo, set=name, idx=i, tokens=list(r.output_ids),
                                                    rounds=r.spec_verify_steps, blocks=r.spec_draft_blocks)) + "\n")
                if a.trace and worker is not None:
                    plen = {r.rid: len(r.origin_input_ids) for r in reqs}
                    with open(a.trace, "a") as f:
                        for rid, pos, k in worker.trace:
                            f.write(json.dumps([algo, name, rid, pos - plen[rid], k]) + "\n")
                    worker.trace = None
                n = sum(len(r.output_ids) for r in reqs)
                row = dict(mode="tau", algo=algo, set=name, items=len(reqs), tokens=n, seconds=dt, tok_s=n / dt)
                if algo == "ar":
                    ref[name] = [list(r.output_ids) for r in reqs]
                    print(f"  TAU {name:10s} {len(reqs):4d} items  {n:7d} tokens  mean length {n / len(reqs):6.1f}", flush=True)
                else:
                    tau, blocks, _, rounds = tau_of(reqs)
                    row.update(tau=tau, blocks_per_round=blocks, rounds=rounds)
                    msg = ""
                    if name in ref:
                        same = sum(list(r.output_ids) == o for r, o in zip(reqs, ref[name]))
                        row["equal_to_ar"] = same
                        msg = f"  equal to AR {same}/{len(reqs)}"
                    print(f"  TAU {name:10s} {len(reqs):4d} items  {n:7d} tokens  tau {tau:6.2f}  blocks/round {blocks:4.2f}"
                          f"  rounds {rounds:6d}{msg}", flush=True)
                rows.append(row)
        else:
            # round-robin over the sets, so every prefix of the list mixes them
            texts = [sets[nm][i] for i in range(a.items) for nm in names if i < len(sets[nm])]
            pool = [q for q in encode(engine, texts) if len(q) + a.max_new_tokens <= runner.max_context_len]
            worker = engine.scheduler.spec_worker
            for c in a.concurrency:
                # C x waves requests (at least --min-requests), cycling through the pool: the tail where
                # fewer than C requests remain stays a small part of the run
                prompts = [pool[i % len(pool)] for i in range(max(a.min_requests, a.waves * c))]
                run(engine, pool[-max(2 * c, 8):], params, c)  # untimed: graphs of this batch size
                if a.phases and worker is not None:
                    from simpleloop.speculative.lflash import Phases

                    worker.phases = Phases()
                prof = None
                if a.profile_steps:
                    tag = f"{algo}{'_noad' if a.no_adaptive else ''}_c{c}_{os.getpid()}"
                    prof = (a.profile_start, a.profile_steps, os.path.join(a.profile_dir or ".", f"trace_{tag}.json"))
                if worker is not None and hasattr(worker, "stats"):
                    worker.stats.clear()
                reqs, dt = run(engine, prompts, params, c, prof)
                n = sum(len(r.output_ids) for r in reqs)
                row = dict(mode="throughput", algo=algo, concurrency=c, items=len(reqs), tokens=n, seconds=dt, tok_s=n / dt)
                msg = ""
                if algo != "ar":
                    tau, blocks, _, rounds = tau_of(reqs)
                    row.update(tau=tau, blocks_per_round=blocks, rounds=rounds)
                    msg = f"  tau {tau:5.2f}  blocks/round {blocks:4.2f}"
                    if a.phases:
                        ph = worker.phases
                        per = {k: 1e3 * v / max(1, ph.count.get(k, 1)) for k, v in ph.seconds.items()}
                        row["phase_ms"] = per
                        msg += "  ms per call: " + ", ".join(f"{k} {v:.2f} x{ph.count[k]}" for k, v in per.items())
                        worker.phases = None
                ch = getattr(worker, "chooser", None)
                if ch is not None:
                    msg += f"  rounds hierarchy/single {ch.picked['hierarchy']}/{ch.picked['single']}"
                    row["picked"] = dict(ch.picked)
                    ch.picked = {"hierarchy": 0, "single": 0}
                st = getattr(worker, "stats", None)
                if st:
                    row["stats"] = dict(st)
                    msg += "  stats " + " ".join(f"{k}={v}" for k, v in sorted(st.items()))
                print(f"  RESULT C={c:<3d} {len(reqs):4d} requests  {n:7d} tokens  {dt:7.2f}s  {n / dt:8.1f} tok/s{msg}", flush=True)
                rows.append(row)
        if a.mode == "tau" and algo == "ar" and a.ref:
            with open(a.ref, "w") as f:
                json.dump(ref, f)
        gr = runner.graph_runner
        if gr is not None and algo != "ar":
            print(f"  graphs: extend {len(gr.extend_graphs)} (replays {gr.extend_replays}), drafter "
                  f"{len(engine.scheduler.spec_worker.drafter.graphs)}", flush=True)
        del engine, runner
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    schema.append(a.json_out, [schema.stamp(r, **SUITE, engine=OURS, model=a.model, settings=a) for r in rows])


if __name__ == "__main__":
    main()
