"""Compare official, eager and graphed LoopMap inference on one idle CUDA device.

Run from a SimpleLoop checkout with LoopMap installed:
    python -m scripts.bench_loopmap tests/data/loopmap/*.npz --runs 24 > timing.jsonl

Use --check-only on a shared GPU. Each NPZ must contain uint8 NHWC frames named rgb.
Each JSON line describes one scene and loop setting. Latency includes encoding, all
passes, stopping and geometry decoding. Loading, input transfer and output I/O are
outside the timed region. The first graph call includes capture and weight casting.
First-call peaks are isolated per backend. Steady-state peaks include shared caches.
"""
import argparse
import gc
import itertools
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from simpleloop.loop.runner import LoopRunner
from simpleloop.models.loopmap import LoopMapAdapter, clear_cache

BACKENDS = ("official", "eager", "graph")
ORDERS = tuple(itertools.permutations(BACKENDS))


def measure(run):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    result = run()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed, torch.cuda.max_memory_allocated()


def check(actual, ref):
    if actual.refinement_steps != ref["refinement_steps"]:
        raise AssertionError(f"Got {actual.refinement_steps} passes, expected {ref['refinement_steps']}")
    for field in ("camera_to_world", "intrinsics", "depth", "points"):
        torch.testing.assert_close(getattr(actual, field).cpu(), torch.from_numpy(ref[field]), rtol=0, atol=0,
                                   msg=lambda msg: f"{field}: {msg}")


def compare(mapper, images, adaptive, runs):
    import loopmap

    limit, cutoff = (16, 0.2) if adaptive else (4, None)
    policy = loopmap.AdaptiveStoppingConfig(max_steps=limit, cutoff=cutoff) if adaptive else False
    runner = LoopRunner()
    eager = LoopMapAdapter(mapper.model, cutoff)
    graph = LoopMapAdapter(mapper.model, cutoff, cuda_graph=True)
    methods = {
        "official": lambda: mapper.loop(images, max_steps=limit, adaptive_stopping=policy).stop_result,
        "eager": lambda: runner.run_refinement(eager, images, num_loops=limit),
        "graph": lambda: runner.run_refinement(graph, images, num_loops=limit),
    }
    # Start each case independently, including when two scenes share the same shape.
    clear_cache(mapper.model)
    gc.collect()
    official, _, official_peak = measure(methods["official"])
    steps = official.refinement_steps
    ref = official.to_numpy()  # keep the reference off the GPU during memory measurements
    del official
    first, _, eager_peak = measure(methods["eager"])
    check(first, ref)
    del first
    clear_cache(mapper.model)
    first, cold_ms, cold_peak = measure(methods["graph"])
    check(first, ref)
    del first
    # Exercise replay with the same graph cache that will be timed.
    check(methods["graph"](), ref)
    del ref
    stats = dict(mode="adaptive" if adaptive else "fixed4", steps=int(steps), runs=runs, exact_match=True)
    if not runs:
        return stats

    stats.update(first_graph_ms=cold_ms, first_peak_bytes=dict(official=official_peak, eager=eager_peak, graph=cold_peak))
    for order in ORDERS[:2]:
        for backend in order:
            methods[backend]()
    torch.cuda.synchronize()
    # All three paths share resident weights and graph buffers. Record the baseline
    # as well as the total peak so incremental allocations can be compared.
    stats["resident_bytes"] = torch.cuda.memory_allocated()
    times = {name: [] for name in BACKENDS}
    peaks = {name: 0 for name in BACKENDS}
    for i in range(runs):
        for name in ORDERS[i % len(ORDERS)]:
            result, ms, peak = measure(methods[name])
            if result.refinement_steps != steps:
                raise AssertionError(f"{name} changed the stopping depth at iteration {i}")
            del result
            times[name].append(ms)
            peaks[name] = max(peaks[name], peak)
    for name, values in times.items():
        stats[name] = dict(mean_ms=statistics.mean(values), median_ms=statistics.median(values),
                           peak_bytes=peaks[name], samples_ms=values)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--checkpoint", default="ckpts/model.safetensors")
    parser.add_argument("--accelerate", choices=("off", "balanced"), default="off",
                        help="LoopMap schedule for all three paths (default: off). Memory-efficient inference stays off.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runs", type=int, default=24, help="Steady-state calls per backend and setting")
    mode.add_argument("--check-only", action="store_true", help="Only check exact output and replay parity")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    import loopmap

    mapper = loopmap.LoopMapper.from_checkpoint(args.checkpoint, device="cuda",
                                                accelerate=args.accelerate, memory_efficient="off")
    for path in args.inputs:
        with np.load(path, allow_pickle=False) as sample:
            rgb = sample["rgb"]
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"{path}: expected uint8 RGB frames [views, height, width, 3]")
        images = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().float().div_(255).cuda()
        for adaptive in (False, True):
            stats = compare(mapper, images, adaptive, 0 if args.check_only else args.runs)
            row = dict(scene=path.stem, shape=list(images.shape), accelerate=args.accelerate,
                       memory_efficient="off", **stats)
            print(json.dumps(row, allow_nan=False), flush=True)
        del images


if __name__ == "__main__":
    main()
