"""Research: the GPU time of each stage of a mixed-depth decode step inside the depth graphs, and the bounds of
schedules in which shallow requests do not wait for deep ones (loop models with depth graphs, ours only).

For every batch size of ``--cost-sizes`` (every row at the deepest depth) and, at the sizes of ``--batch-sizes``,
with masked rows (k of B rows running the later passes, and each ``--mix``), the depth graph a scheduler step replays
carries CUDA events at its stage boundaries: embed + prelude, each loop pass, coda, LM head. The script also counts
the experts each pass's MoE layers touch (all rows against the running ones; TRT-LLM-gen MoE only), times the sampler,
and from these computes ``schedule_bounds`` (its docstring states the assumptions). ``--cost-profile all,k1`` breaks
one later pass of those vectors down by kernel (the PyTorch profiler on the step minus the step one pass shallower).

The events go in without engine hooks: while a depth graph is captured (``DepthGraphs.capture``), the model's stage
methods (embed, prelude, loop_step, coda, compute_logits) and ``trtllm_moe.trtllm_moe`` are wrapped on the instance
(``StageTimer.install``), and the scheduler's decode replays are redirected to the depth graph of the vector being
measured. A stage's time is the GPU time between two events of one replay (the sum of the stages matches the graph
within about 5% of wall time on B200).

  python scripts/depth_sched_costs.py MODEL_DIR [--mix 1,2,3,4,5 ...] [--cost-sizes 1,2,4,...,256]
      [--batch-sizes 16,64,256] [--cost-steps 8] [--cost-profile all,k1] [--json-out FILE]

The arguments are those of ``python -m simpleloop.bench text speed depth-sched`` and its own three above; it reads
those of the engine, ``--mix``, ``--batch-sizes``, ``--input-len``, ``--input-len-256``, ``--prompts-file``, ``--warm``,
``--seed``, ``--json-out`` and ``--tag``, not those of the timed windows and of the offline and online runs. One ``CELL``
line per measurement, ``RESULT`` lines and ``--json-out`` JSON lines hold everything.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simpleloop.bench.common import int_list  # noqa: E402
from simpleloop.bench.text import depth_sched as ds  # noqa: E402
from simpleloop.bench.workloads import assign_depths, mix_name, parse_depth_mix  # noqa: E402


# ------------------------------------------------------------------------------------------------ cost model
def interp(points: dict[int, float], n: float) -> float:
    """A stage's time at ``n`` rows from its times at the measured row counts: 0 at 0 rows, piecewise linear in
    between, the last segment's line past the largest count."""
    if n <= 0:
        return 0.0
    xs = sorted(points)
    if len(xs) == 1:
        return points[xs[0]] * (n / xs[0] if n > xs[0] else 1.0)
    i = min(max(bisect.bisect_left(xs, n), 1), len(xs) - 1)
    x0, x1 = xs[i - 1], xs[i]
    if n <= x0:
        return points[x0]
    return points[x0] + (points[x1] - points[x0]) * (n - x0) / (x1 - x0)


def schedule_bounds(cost, depths: list[int], masked_passes: dict[int, float] | None = None) -> dict:
    """Step costs and per-depth token rates of decode schedules for one batch (``depths``: each row's depth),
    from ``cost(stage, rows) -> ms``, the GPU time of a stage over that many rows (stages ``pre``: embed + prelude,
    ``pass0``, ``pass`` (a later pass), ``coda``, ``head``: the LM head, ``sample``: the sampler).

    Assumptions: a stage over n rows costs ``cost(stage, n)`` whatever other rows the forward holds (rows that do
    not run it cost nothing: an ideal forward of mixed stages, not one graph shape with masked rows); a pass slot
    whose rows include later passes costs a later pass; the host's work is hidden behind the GPU's (overlap
    scheduling); prompts and finished requests are not modelled (a steady batch).

    * ``sync``: the sync schedule's depth graphs: every row runs every pass to the deepest depth D, one token per row
      per step (masked rows at ``masked_passes[r]`` ms for pass r >= 1 where given, the measured cost; else as if
      every row ran them).
    * ``sync_free_masked``: ``sync`` with masked rows free (pass r costs ``cost("pass", rows still running)``).
    * ``period<p>`` (p = 1 .. D - 1): one pass slot per row per step, its pass count carried over steps; tokens start
      and finish only at slots that are multiples of p (a row of depth d takes ceil(d / p) * p slots per token, idle
      after its d passes), so the prelude, coda, LM head and sampler run every p slots: ``period1`` has no idle slot
      (the engine's ``carry`` with a boundary after every pass, ``stage_boundaries=None``, without the side stream, for
      the depths that gain by it: ``loop/stage.py`` ``choose_cycle``),
      p = D would be ``sync_free_masked``. Not the engine's ``carry`` with N boundaries per cycle of D passes
      (``loop/stage.py`` ``cycle_segments``: segments of D / N passes, whatever the depths of the rows). Rows of one
      depth in phase (they start and finish in the same slots), over a period of lcm(slots per token) slots.

    Returns {schedule: dict(step_ms (GPU per step, sync: per D slots, period<p>: per slot), tok_s,
    itl_ms {depth: ms between a request's tokens})}."""
    dmax = max(depths)
    counts = {d: depths.count(d) for d in sorted(set(depths))}
    b = len(depths)

    def finish(n):
        return sum(cost(s, n) for s in ("coda", "head", "sample")) if n else 0.0

    def slot(starters, runners, later, finishers):
        return cost("pre", starters) + cost("pass" if later else "pass0", runners) + finish(finishers)

    res = {}
    running = [sum(c for d, c in counts.items() if d > r) for r in range(dmax)]
    passes = [cost("pass0", b)] + [masked_passes[r] if masked_passes and r in masked_passes else cost("pass", b)
                                   for r in range(1, dmax)]
    t_sync = cost("pre", b) + sum(passes) + finish(b)
    res["sync"] = dict(step_ms=t_sync, tok_s=1e3 * b / t_sync, itl_ms={d: t_sync for d in counts})
    t_free = cost("pre", b) + cost("pass0", b) + sum(cost("pass", running[r]) for r in range(1, dmax)) + finish(b)
    res["sync_free_masked"] = dict(step_ms=t_free, tok_s=1e3 * b / t_free, itl_ms={d: t_free for d in counts})
    # period p: a row of depth d starts at slots j = 0 mod L (L = its slots per token), runs pass j mod L
    # while that is below d, and finishes (coda after the slot) at j = L - 1 mod L
    for p in range(1, dmax):
        span = {d: -(-d // p) * p for d in counts}
        period = math.lcm(*span.values())
        t_period = 0.0
        for j in range(period):
            phase = {d: j % span[d] for d in counts}
            starters = sum(c for d, c in counts.items() if phase[d] == 0)
            runners = sum(c for d, c in counts.items() if phase[d] < d)
            finishers = sum(c for d, c in counts.items() if phase[d] == span[d] - 1)
            t_period += slot(starters, runners, any(0 < phase[d] < d for d in counts), finishers)
        t_slot = t_period / period
        res[f"period{p}"] = dict(
            step_ms=t_slot, tok_s=1e3 * sum(c / span[d] for d, c in counts.items()) / t_slot,
            itl_ms={d: span[d] * t_slot for d in counts})
    return res


# ------------------------------------------------------------------------------------------------ stage events
class StageTimer:
    """CUDA events recorded into a depth graph at its stage boundaries while it is captured, and the routing (expert
    ids) of every MoE layer by the stage it runs in, per graph key (padded batch, depth). ``install`` wraps the
    engine's depth-graph capture, the model's stage methods and the TRT-LLM-gen MoE; ``uninstall`` restores them."""

    STAGE_METHODS = ("embed", "prelude", "loop_step", "coda", "compute_logits")

    def __init__(self):
        self.key = None  # the depth graph being captured, else None
        self.events: dict[tuple, list] = {}  # key -> [(mark, event)]
        self.routing: dict[tuple, list] = {}  # key -> [(stage, ids [rows, top_k])]
        self._stage = None
        self._undo: list = []

    def mark(self, name: str) -> None:
        """An event after the stage ``name`` (``start``: before the embedding), while a depth graph is captured
        (not in its eager warm-ups)."""
        import torch

        if self.key is None or not torch.cuda.is_current_stream_capturing():
            return
        if name == "start":
            self.events[self.key], self.routing[self.key] = [], []
        ev = torch.cuda.Event(enable_timing=True, external=True)
        ev.record()
        self.events[self.key].append((name, ev))
        self._stage = name

    def route(self, ids) -> None:
        """A MoE layer's expert ids, while a depth graph is captured (the stage after the last mark)."""
        import torch

        if self.key is None or not torch.cuda.is_current_stream_capturing() or self._stage is None:
            return
        nxt = {"start": "pre", "prelude": "pass0", "coda": "head"}.get(self._stage)
        if nxt is None:  # after pass r: pass r + 1, or the coda after the last pass
            r = int(self._stage[4:]) + 1
            nxt = f"pass{r}" if r < self.key[1] else "coda"
        self.routing[self.key].append((nxt, ids))

    def stages(self, key) -> dict[str, float]:
        """ms of each stage in the latest replay of ``key``'s graph (after a synchronize): pre (embed + prelude),
        pass0 .. pass{D-1}, coda, head (LM head), total."""
        ev = self.events[key]
        names = {"prelude": "pre", "logits": "head"}
        out = {names.get(n, n): a.elapsed_time(b) for (_, a), (n, b) in zip(ev, ev[1:])}
        out["total"] = ev[0][1].elapsed_time(ev[-1][1])
        return out

    def install(self, dg, model) -> None:
        from simpleloop.kernels import trtllm_moe as TM

        capture = dg.capture

        def captured(bs, depth, *args, **kw):
            self.key = (bs, depth)
            try:
                return capture(bs, depth, *args, **kw)
            finally:
                self.key = None

        dg.capture = captured
        self._undo.append(lambda: delattr(dg, "capture"))
        for name in self.STAGE_METHODS:
            setattr(model, name, self._wrap(name, getattr(model, name)))
            self._undo.append(lambda name=name: delattr(model, name))
        moe = TM.trtllm_moe

        def routed(*args, return_routing=False, **kw):
            down, rows, routing = moe(*args, return_routing=True, **kw)
            self.route(routing[0])
            return (down, rows, routing) if return_routing else (down, rows)

        TM.trtllm_moe = routed
        self._undo.append(lambda: setattr(TM, "trtllm_moe", moe))

    def _wrap(self, name: str, fn):
        def wrapped(*args, **kw):
            if name == "embed":  # (embed + prelude: one stage)
                self.mark("start")
                return fn(*args, **kw)
            out = fn(*args, **kw)
            self.mark(f"pass{args[1] if len(args) > 1 else kw['loop_idx']}" if name == "loop_step"
                      else "logits" if name == "compute_logits" else name)
            return out

        return wrapped

    def uninstall(self) -> None:
        while self._undo:
            self._undo.pop()()


# ------------------------------------------------------------------------------------------------ measurement
def _cost_vectors(b: int, dmax: int, mixes, masked: bool, seed: int) -> list[tuple[str, list[int]]]:
    """The depth vectors (non-increasing) replayed at batch b: every row at dmax; with ``masked``, k rows at dmax and
    the rest at depth 1 (loops >= 1 with k of b rows running), and each mix."""
    out = [("all", [dmax] * b)]
    if masked:
        for k in sorted({1, b // 8, b // 4, b // 2, 3 * b // 4} - {0, b}):
            out.append((f"k{k}", [dmax] * k + [1] * (b - k)))
        out += [(name, sorted(assign_depths(b, mix, seed), reverse=True)) for name, mix in mixes.items()]
    return out


def _kernel_ms(sch, steps: int) -> dict[str, float]:
    """GPU ms per scheduler step of each kernel name (PyTorch profiler over ``steps`` steps)."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            sch.step()
        ds._sync()
    out: dict[str, float] = {}
    for e in prof.key_averages():
        ms = getattr(e, "self_device_time_total", 0) / 1e3 / steps
        if ms > 0:
            out[e.key] = out.get(e.key, 0.0) + ms
    return out


def run_cost(serving, a, mixes) -> list[dict]:
    import torch

    from simpleloop.layers.sampler import SamplingBatchInfo
    from simpleloop.managers.io_struct import SamplingParams

    eng = serving.engine
    r, sch = eng.runner, eng.scheduler
    gr = r.graph_runner
    dg = gr.depth if gr is not None else None
    if dg is None:
        raise SystemExit("needs depth graphs (CUDA graphs, one device, several depths)")
    dmax = r.max_loops
    timer = StageTimer()
    timer.install(dg, r.model)
    dg.graphs.clear()  # every depth graph from here on carries the events (captured on first use)
    replay = gr.replay
    vec: list[int] = []

    def replay_as(fb):  # the scheduler's step, at the measured depths (every request runs the deepest depth)
        fb.num_loops = list(vec)
        return dg.replay(fb)

    gr.replay = replay_as

    def at(v: list[int]) -> tuple[int, int]:  # the next steps replay the depth graph of v
        vec[:] = v
        return dg.sizes[bisect.bisect_left(dg.sizes, len(v))], v[0]

    out = []
    try:
        sizes = sorted(set(s for s in a.cost_sizes + a.batch_sizes if s <= a.max_running))
        extra = 2 * (3 + a.cost_steps) * len([x for x in a.cost_profile.split(",") if x])
        for b in sizes:
            vectors = _cost_vectors(b, dmax, mixes, b in a.batch_sizes, a.seed + b)
            wall_steps = a.cost_steps
            max_new = len(vectors) * (2 + a.cost_steps + wall_steps) + a.warm + 8 + extra
            reqs = ds._requests(r, ds._prompts(a, b, ds._in_len(a, b), r.vocab_size, a.seed + b), [dmax] * b,
                                max_new, 0.0, False, f"cost-{b}")
            at([dmax] * b)
            ds._start(sch, reqs, a.warm)
            for label, v in vectors:
                key = at(v)
                samples, experts = [], {}
                for i in range(2 + a.cost_steps):
                    sch.step()
                    ds._sync()
                    if i < 2:  # (the first step captures the graph)
                        continue
                    samples.append(timer.stages(key))
                    for stage, ids in timer.routing.get(key, []):  # experts of every row, of the running rows
                        running = sum(1 for d in v if d > int(stage[4:])) if stage.startswith("pass") else b
                        experts.setdefault(stage, []).append((ids[:b].unique().numel(), ids[:running].unique().numel()))
                ds._sync()
                t = time.perf_counter()
                for _ in range(wall_steps):  # pipelined, as when serving
                    sch.step()
                ds._sync()
                wall = 1e3 * (time.perf_counter() - t) / wall_steps
                stages = {k: statistics.median(s[k] for s in samples) for k in samples[0]}
                res = dict(mode="cost", batch=b, graph_bs=key[0], label=label,
                           depths={d: v.count(d) for d in sorted(set(v))}, input_len=ds._in_len(a, b),
                           prompts=ds._prompts_label(a), stages=stages, wall_ms=wall,
                           experts={s: [statistics.fmean(x[0] for x in e), statistics.fmean(x[1] for x in e)]
                                    for s, e in experts.items()}, tag=a.tag)
                if label in a.cost_profile.split(","):  # one later pass by kernel: this step minus one pass less
                    full = _kernel_ms(sch, a.cost_steps)
                    at([d - 1 if d == v[0] else d for d in v])
                    for _ in range(2):  # (captures the shallower graph)
                        sch.step()
                    less = _kernel_ms(sch, a.cost_steps)
                    at(v)
                    diff = {k: full.get(k, 0.0) - less.get(k, 0.0) for k in full}
                    res["pass_kernels"] = dict(sorted(((k, round(x, 4)) for k, x in diff.items() if abs(x) >= 1e-3),
                                                      key=lambda kv: -kv[1]))
                    print(f"PROFILE B={b} {label} later pass by kernel, ms: {sum(diff.values()):.3f} | "
                          + " | ".join(f"{k[:50]} {x:.3f}" for k, x in list(res["pass_kernels"].items())[:12]),
                          flush=True)
                passes = " ".join(f"{stages[f'pass{i}']:.3f}" for i in range(v[0]))
                ex = " ".join(f"{s}:{e[0]:.0f}/{e[1]:.0f}" for s, e in res["experts"].items() if s.startswith("pass"))
                print(f"CELL cost B={b} {label} total {stages['total']:.3f} ms (wall {wall:.3f}) | "
                      f"pre {stages['pre']:.3f} passes {passes} coda {stages['coda']:.3f} head {stages['head']:.3f} | "
                      f"experts all/running {ex}", flush=True)
                out.append(res)
            ds._stop(sch, reqs)
        for b in sizes:  # the sampler on a [b, vocab] float32 logits block, greedy and at temperature 1
            logits = torch.randn(b, r.vocab_size, device=r.device) * 3
            for temp in (0.0, 1.0):
                info = SamplingBatchInfo.from_params([SamplingParams(temperature=temp)] * b, r.vocab_size, r.device)
                times = []
                for i in range(23):
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    s.record()
                    r.sampler.sample(logits, info)
                    e.record()
                    ds._sync()
                    if i >= 3:
                        times.append(s.elapsed_time(e))
                res = dict(mode="cost", batch=b, label=f"sample_t{temp:g}", sample_ms=statistics.median(times),
                           tag=a.tag)
                print(f"CELL cost B={b} sampler temperature {temp:g}: {res['sample_ms']:.3f} ms", flush=True)
                out.append(res)
    finally:
        gr.replay = replay
        timer.uninstall()
        dg.graphs.clear()  # (graphs with events: later replays capture plain ones)
    out += cost_bounds(out, a, mixes)
    return out


def cost_tables(records: list[dict]) -> tuple[dict, dict]:
    """From the cost records: ({stage: {rows: ms}} of the batches with every row at the deepest depth (stages pre,
    pass0, pass (the later passes' mean), coda, head, sample (greedy)), {(batch, label): record})."""
    curves: dict[str, dict[int, float]] = {}
    by = {}
    for rec in records:
        if rec.get("mode") != "cost":
            continue
        by[(rec["batch"], rec["label"])] = rec
        if rec["label"] == "all":
            st = rec["stages"]
            later = [v for k, v in st.items() if k.startswith("pass") and k != "pass0"]
            for k, v in (("pre", st["pre"]), ("pass0", st["pass0"]), ("pass", statistics.fmean(later)),
                         ("coda", st["coda"]), ("head", st["head"])):
                curves.setdefault(k, {})[rec["batch"]] = v
        elif rec["label"] == "sample_t0":
            curves.setdefault("sample", {})[rec["batch"]] = rec["sample_ms"]
    return curves, by


def cost_bounds(records: list[dict], a, mixes) -> list[dict]:
    """``schedule_bounds`` of every mix at every batch size of ``--batch-sizes`` from the measured costs (masked passes
    as measured in the mix's own replay)."""
    curves, by = cost_tables(records)
    out = []
    for b in a.batch_sizes:
        for name in mixes:
            rec = by.get((b, name))
            if rec is None:
                continue
            depths = [d for d, c in rec["depths"].items() for _ in range(c)]
            masked = {i: rec["stages"][f"pass{i}"] for i in range(1, max(depths))}
            bounds = schedule_bounds(lambda s, n: interp(curves[s], n), depths, masked)
            res = dict(mode="bound", mix=name, batch=b, measured_graph_ms=rec["stages"]["total"],
                       wall_ms=rec["wall_ms"], bounds=bounds, tag=a.tag)
            itl = {k: " ".join(f"d{d} {x:.2f}" for d, x in v["itl_ms"].items()) for k, v in bounds.items()}
            print(f"CELL bound mix={name} B={b} (graph {rec['stages']['total']:.2f} ms, wall {rec['wall_ms']:.2f}) "
                  + " | ".join(f"{k} {v['tok_s']:.0f} tok/s ITL {itl[k]}" for k, v in bounds.items()), flush=True)
            out.append(res)
    return out


def parser():
    p = ds.parser()
    p.description = __doc__
    p.add_argument("--cost-sizes", default="1,2,4,8,16,32,64,128,256", type=int_list,
                   help="batch sizes of the stage curves (every row at the deepest depth)")
    p.add_argument("--cost-steps", type=int, default=8)
    p.add_argument("--cost-profile", default="",
                   help="comma-separated vector labels (all, k1, k8, a mix name, ...) whose later pass is broken down "
                        "by kernel (PyTorch profiler: the step minus the step one pass shallower)")
    return p


def main(argv=None) -> None:
    a = parser().parse_args(argv)
    mixes = {mix_name(s): parse_depth_mix(s) for s in (a.mix or ds.DEFAULT_MIXES)}
    t0 = time.perf_counter()
    serving = ds.make_engine(a, mixes)
    r = serving.engine.runner
    print(f"== {a.model.rstrip('/').split('/')[-1]}  max depth {r.max_loops}  {serving.info}  start-up "
          f"{time.perf_counter() - t0:.1f}s  sets {a.set}", flush=True)
    with r.device_scope():
        results = run_cost(serving, a, mixes)
    for res in results:
        print("RESULT " + json.dumps(res), flush=True)
    if a.json_out:
        with open(a.json_out, "a") as f:
            f.writelines(json.dumps(res) + "\n" for res in results)


if __name__ == "__main__":
    main()
