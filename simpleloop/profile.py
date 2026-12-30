"""Profile this machine, and choose a model's inference settings for it.

    python -m simpleloop.profile                       # the hardware profile (cached; --refresh measures again)
    python -m simpleloop.profile MODEL_DIR --goal latency [--thorough]
                                                        # + a settings search for MODEL_DIR, kept for later engines
    python -m simpleloop.profile MODEL_DIR --show      # what is kept for MODEL_DIR on this machine

The hardware profile measures the GPU (memory bandwidth, bf16 / fp8 / fp4 GEMM throughput, power cap and
clocks under load, kernel-launch and graph-replay costs), the host's cost per launch and, with several
GPUs, their links, peer bandwidth and multicast support: about 5 seconds per GPU (and about a second per GPU
pair), once per machine.

The settings search measures the engine's machine-dependent settings for one model through the engine
itself (``simpleloop/tuning/search.py``): a few minutes (``--quick``, the default) or 10-15 (``--thorough``),
resumable. Goals: ``throughput`` (an offline backlog's output tokens per second), ``latency`` (an online
load's first-token, inter-token and end-to-end times), ``balanced`` (both). What it chooses is kept in the
cache (``SIMPLELOOP_CACHE_DIR``); every later ``Engine`` and HTTP server for this model on this machine
takes its confirmed changes for the arguments not given explicitly, and says so in its start-up log
("measured"). ``SIMPLELOOP_TUNED=0`` ignores it; ``SIMPLELOOP_TUNED_GOAL`` picks a goal's result when several
were searched. See docs/user_guide/profiling.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys


def _conv(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() == "none":
        return None
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return v


def _depths(v: str) -> list[int]:
    try:
        out = [int(x) for x in v.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"depths are integers separated by commas, got {v!r}") from None
    if not out or min(out) < 1:
        raise argparse.ArgumentTypeError(f"depths must be >= 1, got {v!r}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m simpleloop.profile", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", help="a model directory: search its settings for this machine")
    g = p.add_argument_group("hardware profile")
    g.add_argument("--refresh", action="store_true", help="measure the hardware again (else the cached profile)")
    g.add_argument("--sustain", type=float, default=3.0, help="seconds a bf16 GEMM is held (power cap, clock under load)")
    g.add_argument("--no-peers", action="store_true", help="skip the GPU-pair measurements")
    g.add_argument("--json", action="store_true", help="print the profile (and the search's result) as JSON")
    s = p.add_argument_group("settings search")
    s.add_argument("--goal", default="balanced", choices=["throughput", "latency", "balanced"])
    m = s.add_mutually_exclusive_group()
    m.add_argument("--quick", dest="mode", action="store_const", const="quick", help="a few minutes (the default)")
    m.add_argument("--thorough", dest="mode", action="store_const", const="thorough", help="about 10-15 minutes")
    s.add_argument("--input-len", type=int, default=1024, help="prompt tokens of the workload (at most, with --range-ratio)")
    s.add_argument("--output-len", type=int, default=256, help="new tokens per request (at most, with --range-ratio)")
    s.add_argument("--range-ratio", type=float, default=1.0, help="< 1: lengths uniform in [ratio * len, len]")
    s.add_argument("--rate", type=float, default=None,
                   help="online requests per second (default: 60%% of the capacity the default engine measures)")
    s.add_argument("--prompts-file", default=None, help="token prompts (scripts/make_prompts_file.py) instead of random ones")
    s.add_argument("--depths", type=_depths, default=None, metavar="D,D,...",
                   help="the requests' depths (num_loops) in these proportions, e.g. 1,1,1,1,5: a load that mixes depths "
                        "(the search then also measures the depth schedule on models with stage steps, and the order of "
                        "an offline call); the engine needs max_loops >= the deepest (--set max_loops=N)")
    s.add_argument("--gpus", type=int, default=1, help="GPUs to serve with: tensor parallelism against the layer split")
    s.add_argument("--set", action="append", default=[], metavar="ARG=VALUE",
                   help="a server argument held fixed: no stage changes it, and the result applies only to engines "
                        "started with the same value, e.g. num_loops=2 or max_total_tokens=200000")
    s.add_argument("--work-dir", default=None, help="where the search keeps its journal and logs (default: in the cache)")
    s.add_argument("--restart", action="store_true", help="drop an unfinished search's journal and start afresh")
    s.add_argument("--no-store", action="store_true", help="measure and report, keep nothing for later engines")
    s.add_argument("--show", action="store_true", help="print what is kept for MODEL on this machine, measure nothing")
    p.set_defaults(mode="quick")
    return p


def _show(model: str, engine_args: dict) -> int:
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.tuning import tuned
    from simpleloop.tuning.cache import digest
    from simpleloop.utils.hf_config import load_hf_config

    args = ServerArgs(model_path=model, **engine_args)
    f = tuned._file(args)
    k = digest(tuned.key_of(args, load_hf_config(model)))
    found = False
    for goal in tuned.GOALS:
        rec = f.get(f"tuned/{k}/{goal}") if f is not None else None
        if rec:
            found = True
            print(f"{goal}: {rec.get('summary')} ({rec.get('mode')} search, {rec.get('measured_at')})")
            for name, value in sorted(rec["settings"].items()):
                print(f"  {name:28s} {value!s:10s} {rec.get('evidence', {}).get(name, '')}")
            for name, ev in sorted((rec.get("evidence") or {}).items()):
                if name not in rec["settings"]:
                    print(f"  {name:28s} {'(rule)':10s} {ev}")
            if rec.get("fixed"):
                print(f"  for engines started with {rec['fixed']}")
    latest = f.get(f"tuned/{k}") if f is not None else None
    if latest:
        print(f"engines use: the {os.environ.get(tuned.GOAL_ENV) or latest['goal']} result")
    if not found:
        print(f"nothing kept for {model} with these arguments on this machine ({f.path if f is not None else 'cache off'})")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    engine_args = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        engine_args[k] = _conv(v)
    if a.model and a.show:
        return _show(a.model, engine_args)

    import torch

    from simpleloop.tuning import hardware

    if not torch.cuda.is_available():
        print("no CUDA GPU: nothing to profile", file=sys.stderr)
        return 2
    prof, source = hardware.get(refresh=a.refresh, sustain=a.sustain, peers=not a.no_peers)
    if not a.json:
        print(hardware.report(prof, source), flush=True)
    if not a.model:
        if a.json:
            print(json.dumps(prof, indent=1))
        return 0

    from simpleloop.tuning.search import Search, store

    if a.gpus > torch.cuda.device_count():
        print(f"--gpus {a.gpus}: only {torch.cuda.device_count()} visible", file=sys.stderr)
        return 2
    search = Search(a.model, goal=a.goal, mode=a.mode, hw=prof, engine_args=engine_args, gpus=a.gpus,
                    input_len=a.input_len, output_len=a.output_len, range_ratio=a.range_ratio, rate=a.rate,
                    prompts_file=a.prompts_file, work_dir=a.work_dir, depths=a.depths,
                    log=(lambda *x: None) if a.json else (lambda msg: print(msg, flush=True)))
    if a.restart and os.path.exists(search.jpath):
        os.unlink(search.jpath)
        search.j = search._load_journal()
    print("", flush=True)
    result = search.run()
    where = None if a.no_store else store(search, result)
    if a.json:
        print(json.dumps({"hardware": prof, "search": result, "stored": where}, indent=1, default=str))
        return 0
    print("", flush=True)
    starts = (f", {result['startup_seconds'] / 60:.1f} of them starting {result['engines']} engines"
              if result.get("engines") else "")
    print(f"Settings for {os.path.basename(a.model.rstrip('/'))}, goal {a.goal} ({a.mode} search, "
          f"{result['seconds'] / 60:.1f} min of measurement{starts})")
    width = max((len(k) for k in result["settings"]), default=10)
    for name in sorted(result["settings"]):
        mark = "*" if name in result["changed"] else " "
        print(f" {mark} {name:<{width}}  {result['settings'][name]!s:<8} (default {result['defaults'].get(name)!s}): "
              f"{result['evidence'].get(name, '')}")
    print(f"{len(result['changed'])} of {len(result['settings'])} settings changed (*). {result['summary']}")
    if result.get("parallel"):
        flag = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in result["parallel"]["engine"].items())
        print(f"{a.gpus} GPUs: {result['parallel']['evidence']}. Start engines with {flag} to use these settings.")
    if where:
        kept = "its changes (*)" if result["changed"] else "nothing to change (the rules stay)"
        fixed = f", for engines started with {search.engine_args}" if search.engine_args else ""
        print(f"Kept in {where}: engines and the HTTP server for this model on this machine take {kept}{fixed} "
              f"(SIMPLELOOP_TUNED=0 to ignore).")
    elif not a.no_store:
        from simpleloop.tuning import tuned

        why = {"locked": "another process held the cache file's lock: run the same command again (the search resumes "
                         "from its journal and only stores)",
               "unwritable": "the cache directory is not writable (SIMPLELOOP_CACHE_DIR)",
               "off": "the cache is off (SIMPLELOOP_CACHE_DIR)"}.get(tuned.LAST_STORE_FAILURE, "see the log")
        print(f"Not kept: {why}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
