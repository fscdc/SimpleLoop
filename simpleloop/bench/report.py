"""Result files -> markdown tables in the style of ``docs/performance/benchmarks.md``.

    python -m simpleloop.bench report results/*.jsonl [--suite throughput] [--baseline best|vllm|sglang] [--out FILE]

One table per suite and metric: a row per model and cell (batch, workload, task, ...), and per GPU our value, the
baseline's (``best``: the better baseline of each cell, named) and the ratio, ours over the baseline for
throughputs and accuracies and the baseline over ours for latencies, so that a ratio above 1 means ours is ahead
(bold from 1.02). Accuracy tables give the difference in points instead. Several records of one cell (repeated
runs) are averaged, and the table says how many. Rows written before the shared schema (no ``suite`` field) are
recognized by their fields (``registry.suite_of_record``); ``--gpu`` names the GPU of records that do not.

Records are averaged and compared only within one experimental condition: besides the cell, a row is one model
(two checkpoints of one directory name are told apart by their paths), one GPU (by its full name where two share a
short one) and one value of each of the suite's ``conditions`` (``registry.Suite``: dtype, tensor-parallel size,
depth, the GSM8K split, the items scored, ...). Conditions that differ between the records of a table show in a
``setup`` column, each value in its own row; a record that does not state one (an older file) has a row of its own.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

from . import registry, schema
from .common import OURS
from .workloads import workload_label

ENGINE_NAMES = {OURS: "ours", "vllm": "vLLM", "sglang": "SGLang"}
_LATENCY_ONLINE = ("ttft_p50_ms", "itl_p50_ms")


def _gpu_labels(rows: list[dict]) -> dict:
    """GPU name -> its column label: the short name (``B200``), or the full one where two GPUs share a short name
    (an H100 PCIe and an H100 SXM are not one condition)."""
    names = {r.get("gpu") for r in rows}
    shared: dict = {}
    for name in names:
        shared.setdefault(gpu_short(name), set()).add(name)
    return {name: gpu_full(name) if len(shared[gpu_short(name)]) > 1 and name else gpu_short(name) for name in names}


def gpu_full(name) -> str:
    name = str(name)
    for prefix in ("NVIDIA ", "Tesla "):
        name = name.replace(prefix, "")
    return name


def gpu_short(name) -> str:
    if not name:
        return "GPU ?"
    name = gpu_full(name)
    return name.split()[0] if name.split() else name


def engine_label(r: dict) -> str:
    name = ENGINE_NAMES.get(r.get("engine"), str(r.get("engine")))
    v = str(r.get("engine_version") or "").split("+")[0]  # (a local build tag such as +g<commit> left out)
    return f"{name} {v}" if v and r.get("engine") != OURS else name


def fmt(v, metric: str) -> str:
    if v is None or v != v:
        return "—"
    if metric in ("score", "acc", "acc_norm", "relaxed_acc"):
        return f"{100 * v:.1f}"
    if metric.endswith("_ms"):
        return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"
    if v >= 20000:
        return f"{v / 1000:.1f}k"
    return f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def ratio_text(x) -> str:
    if x is None:
        return "—"
    return f"**{x:.2f}**" if x >= 1.02 else f"{x:.2f}"


def _model_labels(records: list[dict]) -> dict:
    """(model name, checkpoint path) -> the model's label: its name, or where checkpoints in two directories share
    the name (``hf`` of two training runs), the shortest tail of each path that tells them apart."""
    paths: dict = {}
    for r in records:
        paths.setdefault(r.get("model"), set()).add(_model_path(r))
    out = {}
    for name, ps in paths.items():
        known = sorted(p for p in ps if p)
        for p in ps:
            out[(name, p)] = name
        if len(known) < 2:
            continue
        parts = {p: p.strip(os.sep).split(os.sep) for p in known}
        for k in range(1, max(len(x) for x in parts.values()) + 1):
            tails = {p: "/".join(x[-k:]) for p, x in parts.items()}
            if len(set(tails.values())) == len(tails):
                break
        out.update({(name, p): tails[p] for p in known})
    return out


def _model_path(r: dict) -> str | None:
    p = (r.get("settings") or {}).get("model")
    return os.path.normpath(p) if isinstance(p, str) and p else None


def _prepare(records: list[dict], gpu: str | None) -> dict:
    """{suite: [records]} with derived cell fields (workload, depth labels), the model labels and the GPU of rows
    that lack one."""
    by: dict[str, list[dict]] = {}
    labels = _model_labels(records)
    for r in records:
        s = registry.suite_of_record(r)
        if s is None or s.kind == "accuracy" and "score" not in r:
            continue
        r = dict(r)
        r["model"] = labels[(r.get("model"), _model_path(r))]
        if not r.get("gpu"):
            r["gpu"] = gpu
        if s.record_name in ("serving", "http"):
            r["workload"] = workload_label(r)
            if r.get("mode") != "online":
                r["request_rate"] = None
        if s.kind == "accuracy" and s.track == "multimodal":
            r["generation"] = generation_label(r)
        by.setdefault(s.record_name, []).append(r)
    acc = [r for r in by.get("tasks", []) if r.get("track", "text") == "text"]
    defaults = {(r.get("model"), r.get("task")): r.get("default_depth") for r in acc if r.get("engine") == OURS}
    for r in acc:  # a baseline's row (the default depth) sits on ours at the default depth
        d = r.get("depth")
        if r.get("engine") != OURS:
            d = defaults.get((r.get("model"), r.get("task"))) or "default"
        r["depth"] = d
    return by


def generation_label(r: dict) -> str:
    """A multimodal accuracy record's decoding setting: the chat template's variables and the token budget."""
    kw = r.get("chat_kwargs") or {}
    head = ", ".join(f"{k}={v}" for k, v in sorted(kw.items())) or "template defaults"
    return f"{head}, max {r['max_new_tokens']} new" if r.get("max_new_tokens") else head


def _cells(suite: registry.Suite) -> tuple:
    return tuple(c for c in suite.cells if c != "max_running") + (("max_running",) if "max_running" in suite.cells else ())


_UNSTATED = object()  # a condition a record does not state (an older file): a value of its own


def _condition(r: dict, field: str):
    """A record's value of a condition: its own field, else the run's setting of that name (lists as JSON)."""
    settings = r.get("settings") or {}
    if field not in r and field not in settings:
        return _UNSTATED
    v = r[field] if field in r else settings[field]
    return json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v


def _setups(rows: list[dict], suite: registry.Suite, cells: list[str]) -> tuple[list, str | None]:
    """Each row's setup label: the conditions that differ between the records of its cell, as ``name=value``
    ("unset": the setting's default, "?": not recorded), None where they agree; and the column's name, None when
    every cell's records agree."""
    vals = [tuple(_condition(r, f) for f in suite.conditions) for r in rows]
    by_cell: dict = {}
    for i, r in enumerate(rows):
        by_cell.setdefault((r.get("model"),) + tuple(r.get(c) for c in cells), []).append(i)
    labels: list = [None] * len(rows)
    for idx in by_cell.values():
        varying = [j for j in range(len(suite.conditions)) if len({vals[i][j] for i in idx}) > 1]
        for i in idx:
            labels[i] = ", ".join(f"{suite.conditions[j]}={_shown(vals[i][j])}" for j in varying) or None
    return labels, ("setup" if any(labels) else None)


def _shown(v) -> str:
    return "?" if v is _UNSTATED else "unset" if v is None else _cell(v)


def table(rows: list[dict], suite: registry.Suite, metric: str, title: str, paren: str | None,
          baseline: str = "best") -> str:
    rows = [r for r in rows if r.get(metric) is not None]
    if metric in _LATENCY_ONLINE:
        rows = [r for r in rows if r.get("mode") in (None, "online")]
    if not rows:
        return ""
    cells = [c for c in _cells(suite) if any(r.get(c) is not None for r in rows)]
    setups, setup_col = _setups(rows, suite, cells)
    gpu_of = _gpu_labels(rows)
    gpus = sorted(set(gpu_of.values()))
    up = metric in suite.higher_is_better
    accuracy = suite.kind == "accuracy"
    # (model, cells, setup) -> gpu -> engine label -> [records]: one condition per row, so neither a mean nor a
    # ratio spans two
    grid: dict = {}
    for r, setup in zip(rows, setups):
        key = (r.get("model"),) + tuple(r.get(c) for c in cells) + ((setup,) if setup_col else ())
        grid.setdefault(key, {}).setdefault(gpu_of[r.get("gpu")], {}).setdefault(
            OURS if r.get("engine") == OURS else engine_label(r), []).append(r)
    repeated = any(len(v) > 1 for g in grid.values() for e in g.values() for v in e.values())
    has_base = any(e != OURS for g in grid.values() for byg in g.values() for e in byg)

    head = ["Model", *[c.replace("_", " ") for c in cells], *([setup_col] if setup_col else [])]
    for g in gpus:
        head += [f"{g} ours"] + ([f"{g} baseline", "Δ points" if accuracy else "Ratio"] if has_base else [])
    lines = [f"**{suite.track.capitalize()} {suite.kind}: {suite.name}, {title}**", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def mean(rs, m):
        xs = [r[m] for r in rs if isinstance(r.get(m), (int, float))]
        return statistics.fmean(xs) if xs else None

    def show(rs, prefix=""):
        v = mean(rs, metric)
        s = fmt(v, metric)
        if paren and mean(rs, paren) is not None:
            s += f" ({fmt(mean(rs, paren), paren)})"
        return prefix + s, v

    prev_model = None
    for key in sorted(grid, key=lambda k: tuple((0, x) if isinstance(x, (int, float)) else (1, str(x)) for x in k)):
        model = key[0] or "?"
        out = [model if model != prev_model else "", *[_cell(x) for x in key[1:]]]
        prev_model = model
        for g in gpus:
            per = grid[key].get(g, {})
            ours_txt, ours_v = show(per[OURS]) if OURS in per else ("—", None)
            out.append(ours_txt)
            if not has_base:
                continue
            bases = {e: mean(rs, metric) for e, rs in per.items() if e != OURS and mean(rs, metric) is not None}
            if baseline != "best":
                bases = {e: v for e, v in bases.items() if e.split()[0].lower() == baseline.lower()}
            if not bases:
                out += ["—", "—"]
                continue
            pick = (max if up else min)(bases, key=bases.get)
            txt, bv = show(per[pick], prefix=f"{pick} ")
            out.append(txt)
            if accuracy:
                out.append(f"{100 * (ours_v - bv):+.1f}" if ours_v is not None else "—")
            elif ours_v and bv:
                out.append(ratio_text(ours_v / bv if up else bv / ours_v))
            else:
                out.append("—")
        lines.append("| " + " | ".join(out) + " |")
    if repeated:
        lines += ["", "Cells with several records show their mean."]
    return "\n".join(lines)


def _cell(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


def render(records: list[dict], suites: list[str] | None = None, baseline: str = "best", gpu: str | None = None) -> str:
    by = _prepare(records, gpu)
    parts = []
    for (track, kind, name), suite in registry.SUITES.items():
        key = "tasks" if kind == "accuracy" else suite.record_name
        if suites and name not in suites and suite.record_name not in suites:
            continue
        rows = [r for r in by.get(key, []) if r.get("track", track) == track]
        for metric, title, paren in suite.tables:
            t = table(rows, suite, metric, title, paren, baseline)
            if t:
                parts.append(t)
    return "\n\n".join(parts) + ("\n" if parts else "")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m simpleloop.bench report", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="result files (JSON lines)")
    p.add_argument("--suite", action="append", default=None, help="only these suites (repeatable)")
    p.add_argument("--baseline", default="best", help="best (default), vllm or sglang")
    p.add_argument("--gpu", default=None, help="the GPU of records that do not name one")
    p.add_argument("--out", default=None, help="write the markdown here (default: print it)")
    a = p.parse_args(argv)
    records = schema.read(a.files)
    text = render(records, a.suite, a.baseline, a.gpu)
    if not text:
        raise SystemExit(f"no table: none of the {len(records)} records has a value of a table of the suites asked for")
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
