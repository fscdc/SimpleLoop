"""One engine of the settings search, in a process of its own.

    python -m simpleloop.tuning.trial SPEC.json

The spec names the model, the engine's arguments (what needs an engine of its own: the prefill
layout, the running bound the graphs are captured for, the memory fraction, the attention backend,
the parallel layout), the workloads, and the runs: each a workload, a seed and a *variant*, the
scheduler arguments switched inside this engine for that run (the scheduler reads them at every
step, so a run with a variant schedules as an engine started with those arguments would). Every
run's metrics are appended to the spec's ``out`` file as one JSON line as soon as it ends, after a
header line with what the engine resolved; a run that cannot be made (a variant this engine cannot
run) gets a ``skipped`` line. The search reads the lines back (``tuning/search.py``).
"""

from __future__ import annotations

import json
import sys
import time
import traceback

# scheduler arguments a run may switch inside one engine (read at every step; ``prefill_refill_min``
# and the running bound also reset the scheduler's refill gate, which it computes once; ``stage_boundaries``
# the stage steps' cycle, which an idle engine starts afresh anyway; ``batch_order`` is read when an offline
# call's requests are queued)
RUNTIME = ("chunked_prefill_size", "max_running_requests", "prefill_refill_min", "prefill_interleave_waiting",
           "prefill_drain_tokens", "prefill_mixed_burst", "prefill_mixed_tokens", "prefill_mixed_max_running",
           "prefill_mixed_share", "prefill_side_max_running", "prefill_side_gate", "stage_boundaries", "batch_order")


def engine_facts(engine) -> dict:
    """What the search needs to know of an engine it started."""
    import torch

    r, a = engine.runner, engine.args
    gr = r.graph_runner
    sch = engine.scheduler
    facts = {
        "settings": r.settings.as_dict(),
        "startup_s": round(r.startup.get("total", 0.0), 2),
        "kv_tokens": r.max_total_tokens,
        "families": len(r.families),
        "state_slots": bool(r.state_family),
        "backend": r.attn_backend_name,
        "page_size": r.page_size,
        "graph_max_bs": gr.max_bs if gr is not None else 0,
        "side_stream": sch._side is not None,
        "mixed_steps": sch._mixed is not None,
        "chunk_graphs": bool(gr is not None and getattr(gr, "chunk", None) is not None),
        "args": {k: getattr(a, k) for k in RUNTIME + ("mem_fraction_static", "cuda_graph_max_bs", "prefill_side_stream",
                                                      "prefill_mixed_step", "attention_backend", "tp_size", "device_map")},
        "default_loops": r.default_loops,
        "max_loops": r.max_loops,
        "depth_schedule": a.depth_schedule,
        "stage_blocker": _stage_blocker(r, a),
        "vocab": r.vocab_size,
        "kv_bytes_per_token": _kv_bytes(r),
    }
    if r.device.type == "cuda":
        free, total = torch.cuda.mem_get_info(r.device)
        facts.update(free_gib=round(free / 2**30, 2), total_gib=round(total / 2**30, 2))
    return facts


def _stage_blocker(r, a) -> str | None:
    """Why the engine's model and arguments cannot run stage steps (``depth_schedule="carry"``), None if they can."""
    if r.max_loops == 1:
        return "max_loops 1"
    try:
        from simpleloop.config.settings import stage_steps_blocker

        return stage_steps_blocker(r, a)
    except Exception as e:  # noqa: BLE001 - informational: the search then leaves the schedule alone
        return f"unknown ({type(e).__name__}: {e})"


def _kv_bytes(r) -> int | None:
    """KV bytes of one token of family 0 at the engine's depth (all loops' slots)."""
    try:
        import torch

        size = torch.empty((), dtype=r.dtype).element_size()
        return int(r.families[0].bytes_per_token(r.cache_layout, size))
    except Exception:  # noqa: BLE001 - informational
        return None


class Variants:
    """Switches scheduler arguments of one engine between runs; ``reset`` restores the engine's own."""

    def __init__(self, engine):
        self.engine = engine
        self.base = {k: getattr(engine.args, k) for k in RUNTIME}
        self.base_refill = engine.scheduler.refill_min

    def reset(self) -> None:
        for k, v in self.base.items():
            if k == "stage_boundaries":
                self._boundaries(v)
            else:
                setattr(self.engine.args, k, v)
        self.engine.scheduler.refill_min = self.base_refill

    def _boundaries(self, value) -> None:
        """``stage_boundaries`` and the cycle the scheduler built from it (only where the value changes)."""
        from simpleloop.loop.stage import CarryCycle

        a, sch = self.engine.args, self.engine.scheduler
        if a.stage_boundaries != value:
            a.stage_boundaries = value
            if sch._cycle is not None:
                sch._cycle = CarryCycle(value, a.stage_side_stream)

    def check(self, variant: dict) -> str | None:
        """Why this engine cannot run ``variant`` (None: it can)."""
        r = self.engine.runner
        for k, v in variant.items():
            if k not in RUNTIME:
                return f"{k} is not switched at run time"
            if k == "max_running_requests" and v > self.base[k]:
                return f"running bound {v} above the engine's {self.base[k]}"
            if k == "chunked_prefill_size" and len(r.families) > 1 and v > self.base[k]:
                return "windowed KV pools are sized for the engine's own chunk"
            if k == "stage_boundaries" and (self.engine.scheduler._cycle is None or v == 1):
                return "stage boundaries need an engine with stage steps (1: sync steps, an engine of their own)"
            if k == "batch_order" and v not in ("given", "longest"):
                return f"batch_order {v!r}"
        return None

    def apply(self, variant: dict) -> None:
        from simpleloop.managers.scheduler import default_refill_min

        self.reset()
        a, sch = self.engine.args, self.engine.scheduler
        for k, v in variant.items():
            if k == "stage_boundaries":
                self._boundaries(v)
            else:
                setattr(a, k, v)
        if "prefill_refill_min" in variant:
            sch.refill_min = variant["prefill_refill_min"]
        elif "max_running_requests" in variant and self.base["prefill_refill_min"] is None:
            sch.refill_min = default_refill_min(variant["max_running_requests"])


def resolve_workloads(engine, specs: dict, emit) -> dict:
    """The spec's workloads, with ``"auto:<fraction>"`` rates and ``"auto:<seconds>"`` prompt counts
    resolved here: the rate a fraction of this engine's measured capacity (requests per second of an
    offline wave of the workload's lengths at the running bound, at most 256), the count what that rate
    brings in about so many seconds (64 to 512)."""
    from simpleloop.tuning import workload as W

    out, resolved = {}, {}
    for name, d in specs.items():
        d = dict(d)
        deep = max(d.get("depths") or [0])
        if deep > engine.runner.max_loops:
            raise ValueError(f"the workload's depths reach {deep}, beyond this engine's max_loops "
                             f"{engine.runner.max_loops}: give the search --set max_loops={deep}")
        rate, count = d.get("rate"), d.get("num_prompts")
        if isinstance(rate, str) and rate.startswith("auto:"):
            n = min(engine.args.max_running_requests, 256)
            probe = W.Workload.from_dict({**d, "kind": "offline", "num_prompts": n, "rate": 0.0})
            W.run(engine, probe, seed=997)  # (warm-up of the shapes)
            m = W.run(engine, probe, seed=996)
            capacity = n / m["wall_s"]
            rate = float(f"{float(rate[5:]) * capacity:.2g}")
            d["rate"] = rate
            resolved[f"{name}.capacity_rps"] = round(capacity, 2)
        if isinstance(count, str) and count.startswith("auto:"):
            d["num_prompts"] = int(min(512, max(64, round(float(count[5:]) * float(d.get("rate") or 0)))))
        out[name] = W.Workload.from_dict(d)
        resolved[name] = out[name].as_dict()
    emit({"type": "resolved", "workloads": resolved})
    return out


def resolve_variant(engine, variant: dict, wl) -> None:
    """``"fit"`` as a running bound: the largest multiple of 8 whose requests (the workload's lengths) all
    fit the KV pool at once; dropped where that is not below the engine's own bound."""
    v = variant.get("max_running_requests")
    if v == "fit":
        per = (wl.input_len + wl.output_len) if wl is not None else 2048
        fit = max(8, engine.runner.max_total_tokens // per // 8 * 8)
        if fit >= engine.args.max_running_requests:
            variant["max_running_requests"] = engine.args.max_running_requests + 1  # (skipped: above the bound)
        else:
            variant["max_running_requests"] = fit


def main(spec_path: str, freeze_gc: bool = False) -> int:
    """``freeze_gc``: after the warm-up, what is alive goes out of the garbage collector's sight (``gc.freeze``, process-wide:
    a trial's own process does it)."""
    with open(spec_path) as f:
        spec = json.load(f)
    out = open(spec["out"], "a", buffering=1)

    def emit(obj: dict) -> None:
        out.write(json.dumps(obj) + "\n")
        out.flush()

    import torch

    from simpleloop import Engine
    from simpleloop.entrypoints.engine_loop import GcWatch
    from simpleloop.tuning import workload as W

    t0 = time.time()
    try:
        engine = Engine(model_path=spec["model"], **spec.get("engine", {}))
    except Exception as e:  # noqa: BLE001 - reported to the search, which drops this configuration
        emit({"type": "error", "stage": "start", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
        return 3
    engine.runner.bind_device()  # (this process only drives this engine: its device for good, the memory figures too)
    facts = engine_facts(engine)
    facts["wall_startup_s"] = round(time.time() - t0, 2)
    emit({"type": "engine", **facts})
    var = Variants(engine)
    try:
        from simpleloop.tuning.search import layout_of, plan_runs

        wls = resolve_workloads(engine, spec["workloads"], emit)
        variants = spec.get("variants")
        if variants is None:  # by prefill layout: this engine's own
            variants = (spec.get("layout_variants") or {}).get(layout_of(facts), [])
        done = set(spec.get("done", []))
        plan = [p for p in plan_runs(list(wls), variants, spec.get("rounds", 1)) if p[0] not in done]
        for _, _, wl, v in plan:
            resolve_variant(engine, v, wls.get(wl))
        # warm-up: each workload once, short, at the engine's own settings, and each distinct chunk size once
        # (first uses of shapes, Triton kernels, allocator growth stay out of the timed runs)
        t = time.time()
        for name, wl in wls.items():
            short = W.Workload.from_dict({**wl.as_dict(), "num_prompts": max(8, min(wl.num_prompts, spec.get("warmup_prompts", 64)))})
            W.run(engine, short, seed=999)
        chunks = sorted({v["chunked_prefill_size"] for _, _, _, v in plan
                         if "chunked_prefill_size" in v and var.check(v) is None})
        off = next((wl for wl in wls.values() if wl.kind == "offline"), None)
        for c in chunks:
            var.apply({"chunked_prefill_size": c})
            if off is not None:
                W.run(engine, W.Workload.from_dict({**off.as_dict(), "num_prompts": max(8, min(off.num_prompts, 32))}), seed=998)
        var.reset()
        # what start-up and the warm-up left alive goes out of the collector's sight (as the server does after
        # start-up, ``EngineLoop``'s gc_freeze): a full collection walked the engine's heap in the middle of a run,
        # 0.22-0.29 s every few runs (TML, B200), noise that a choice must beat
        gcw = GcWatch.get()
        if freeze_gc:
            gcw.freeze()
        emit({"type": "warmup", "seconds": round(time.time() - t, 1), "runs": len(plan)})
        for n, (rid, label, wl, v) in enumerate(plan):
            why = var.check(v)
            if why is not None:
                emit({"type": "skipped", "id": rid, "label": label, "variant": v, "why": why})
                continue
            var.apply(v)
            gc0, gcw.longest = gcw.seconds, 0.0
            m = W.run(engine, wls[wl], seed=1, salt=len(done) + n)
            m["gc_s"], m["gc_longest_s"] = round(gcw.seconds - gc0, 4), round(gcw.longest, 4)
            var.reset()
            if torch.cuda.is_available():  # (the allocator keeps what a run reserved: free now is the run's headroom)
                m["max_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                m["free_gib_after"] = round(torch.cuda.mem_get_info()[0] / 2**30, 2)
            emit({"type": "run", "id": rid, "label": label, "variant": v, "metrics": m})
    except Exception as e:  # noqa: BLE001 - what ran is kept; the search drops what did not
        emit({"type": "error", "stage": "run", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})
        return 4
    emit({"type": "end", "seconds": round(time.time() - t0, 1)})
    out.close()
    return 0


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(prog="python -m simpleloop.tuning.trial",
                                 description="One trial of the settings search (simpleloop.tuning.search starts it): "
                                             "builds the engine of a JSON spec, runs its workloads and variants, and "
                                             "appends JSON lines to the spec's output file.")
    ap.add_argument("spec", help="the trial's JSON spec")
    sys.exit(main(ap.parse_args().spec, freeze_gc=True))
