"""``python -m simpleloop.bench``: the command line of the benchmark framework.

    python -m simpleloop.bench list                                   the suites and accuracy tasks
    python -m simpleloop.bench text speed SUITE ARGS...               throughput | serving | long-context | http |
                                                                       depth-mix | depth-sched | lflash
    python -m simpleloop.bench text accuracy MODEL ARGS...            gsm8k, mmlu, hellaswag, arc (--tasks)
    python -m simpleloop.bench text prompts MODEL --texts ... --out   token prompts of real text (--prompts-file)
    python -m simpleloop.bench multimodal speed SUITE ARGS...         images | http
    python -m simpleloop.bench multimodal accuracy MODEL ARGS...      mmmu, chartqa (--tasks)
    python -m simpleloop.bench data prepare TASK --src DIR --out DIR  the multimodal datasets
    python -m simpleloop.bench report FILES...                        result files -> markdown tables
    python -m simpleloop.bench compare A B                            paired accuracy comparison

``SUITE ARGS...`` are the suite's own arguments (``... text speed throughput --help``); every suite takes
``--engine`` (where baselines exist) and ``--json-out FILE`` (result records, ``schema.py``).
"""

from __future__ import annotations

import importlib
import sys

from . import registry

TRACKS = ("text", "multimodal")
KINDS = ("speed", "accuracy")


def _list() -> str:
    lines = []
    for track in TRACKS:
        lines.append(f"{track}")
        for kind in KINDS:
            for (t, k, name), s in registry.SUITES.items():
                if (t, k) != (track, kind):
                    continue
                label = f"{kind} {name}" if kind == "speed" else kind
                script = f"  [scripts/{s.script}]" if s.script else ""
                lines.append(f"  {label:22s} {s.summary}  (engines: {', '.join(s.engines)}){script}")
                if kind == "accuracy":
                    for task in registry.tasks(track).values():
                        lines.append(f"      {task.name:18s} {task.dataset}; {task.metric}: {task.rule}")
    return "\n".join(lines)


def _run(module: str, argv: list[str]):
    return importlib.import_module(f"{__package__}.{module}").main(argv)


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "list":
        print(_list())
        return
    if cmd == "report":
        return _run("report", rest)
    if cmd == "compare":
        return _run("compare", rest)
    if cmd == "data":
        return _run("multimodal.data", rest)
    if cmd not in TRACKS:
        raise SystemExit(f"unknown command {cmd!r}: python -m {__package__} --help")
    if not rest:
        raise SystemExit(f"python -m {__package__} {cmd} speed SUITE ... | {cmd} accuracy MODEL ..."
                         + (" | text prompts MODEL ..." if cmd == "text" else ""))
    kind, rest = rest[0], rest[1:]
    if cmd == "text" and kind == "prompts":
        return _run("text.prompts", rest)
    if kind == "accuracy":
        return _run(registry.suite(cmd, "accuracy", "tasks").module, rest)
    if kind != "speed":
        raise SystemExit(f"unknown kind {kind!r}: speed or accuracy")
    if not rest or rest[0].startswith("-"):
        names = ", ".join(n for (t, k, n) in registry.SUITES if (t, k) == (cmd, "speed"))
        raise SystemExit(f"python -m {__package__} {cmd} speed SUITE ...  (SUITE: {names})")
    return _run(registry.suite(cmd, "speed", rest[0]).module, rest[1:])
