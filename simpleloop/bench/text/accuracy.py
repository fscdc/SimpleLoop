"""Text accuracy: few-shot evals of a (looped) base model through an engine, at given depths, with
lm-evaluation-harness's task definitions (``text/tasks.py``).

* GSM8K (default 8-shot, greedy generation through ``Engine.generate``; strict match of the number after "####")
* MMLU (default 5-shot from the subject's dev split, a seeded subset; the answer letter's logit at the last
  prompt token)
* HellaSwag, ARC-Challenge, ARC-Easy (default zero-shot; the length-normalized log-likelihood of each ending, acc_norm)
* Winogrande (partial scoring, acc) and CommonsenseQA (letters, acc), default zero-shot
* HumanEval(+) and MBPP(+) as evalplus evaluates a base model (``humaneval``, ``mbpp``: greedy completions of the
  raw prompts; ``humaneval_chat``, ``mbpp_chat``: evalplus's instruction prompt in the chat template), pass@1 by
  evalplus's own sanitizer and tests in its interpreter (``--evalplus PYTHON``; ``text/codegen.py``). The solutions
  are executed: run these on a compute node

``--shots gsm8k=3,arc=25`` sets a task's few-shot count; ``--preset ouro-paper`` the settings of the Ouro paper's
base-model tables (arXiv 2510.25741, Tables 10 and 16: GSM8K 3, MMLU 5, ARC-C 25, ARC-E 8, HellaSwag 10,
Winogrande 5, CommonsenseQA 10 shots; the full MMLU and HellaSwag sets); ``--preset dory-paper`` those of the Dory
paper's base-model table (arXiv 2611.03998, Table 1: NVIDIA ADLR's tasks ``mmlu_str`` 5, ``adlr_gsm8k`` 8,
``adlr_arc_challenge`` 25, HellaSwag 10, Winogrande 5 shots, ``adlr_race``). A preset also gives the default ``--tasks``. A k-shot result is stored under
``<task>_<k>shot`` unless k is the task's default (``registry.Task.key``: gsm8k_8shot, mmlu_5shot, hellaswag, ...).

Log-likelihoods come from the engine's own prefill forwards (``ModelRunner.forward``, batched, the
serving kernels), each request at the depth being evaluated. The tasks are listed in ``registry.TASKS``
(prompts and scoring rules in ``text/tasks.py``).

    python -m simpleloop.bench text accuracy MODEL --data-dir /data/eval --depths 1,2,3 --out results.json
    python -m simpleloop.bench text accuracy MODEL --data-dir /data/eval --preset ouro-paper \\
        --tasks gsm8k,mmlu,hellaswag,arc,winogrande --per-item --out results.json
    python -m simpleloop.bench text accuracy MODEL --data-dir /data/eval --tasks humaneval,mbpp \\
        --evalplus /envs/evalplus/bin/python --per-item --out results.json
    (python scripts/eval_loop_lm.py takes the same arguments)

``--per-item`` also records each item's correctness (a string of 0 / 1 in the data's order) per task and depth,
for paired comparisons between two checkpoints (``python -m simpleloop.bench compare``, ``scripts/compare_evals.py``).

``--engine vllm|sglang`` runs the same tasks on a baseline at the checkpoint's default depth: text prompts through
the checkpoint's tokenizer (no remote code), log-likelihoods from the engine's prompt log-probabilities.
``--json-out`` appends one result record (``schema.py``) per task and depth.
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .. import registry, schema
from ..common import OURS
from ..engines import ENGINES, module
from ..engines.ours import Scorer
from . import codegen
from .tasks import _find, _parquet, arc, gsm8k, hellaswag, mmlu, multiple_choice

SUITE = dict(track="text", kind="accuracy", suite="tasks")

# --preset: few-shot counts and subset sizes (0: the whole set) of published settings
PRESETS = {
    # Ouro (arXiv 2510.25741) base models, lm-evaluation-harness: Table 16 (GSM8K, MMLU, ARC-C, HellaSwag, Winogrande)
    # and Table 10 (per recurrent step: also ARC-E and CommonsenseQA)
    "ouro-paper": dict(shots={"gsm8k": 3, "mmlu": 5, "hellaswag": 10, "arc": 25, "arc_easy": 8, "winogrande": 5,
                              "commonsense_qa": 10}, mmlu_n=0, hellaswag_n=0,
                       tasks="gsm8k,mmlu,hellaswag,arc,winogrande,arc_easy,commonsense_qa"),
    # Dory1.0-4B Base (arXiv 2611.03998), Table 1: NVIDIA's lm-evaluation-harness fork, raw base-model prompts, full
    # splits: MMLU (Str) 5-shot, GSM8K 8-shot CoT, ARC-Challenge (Llama) 25-shot, HellaSwag 10-shot, WinoGrande 5-shot,
    # RACE-H (last question per passage) zero-shot
    "dory-paper": dict(shots={"mmlu_str": 5, "adlr_gsm8k": 8, "adlr_arc_challenge": 25, "hellaswag": 10, "winogrande": 5},
                       mmlu_n=0, hellaswag_n=0, tasks="mmlu_str,adlr_gsm8k,adlr_arc_challenge,hellaswag,winogrande,adlr_race"),
}
DEFAULT_N = dict(mmlu_n=2000, hellaswag_n=2000)

__all__ = ["Scorer", "gsm8k", "mmlu", "multiple_choice", "hellaswag", "arc", "_parquet", "_find", "parser", "adapter",
           "main", "SUITE", "PRESETS", "task_shots"]


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--depths", default=None,
                    help="simpleloop: comma-separated loop depths (default: the checkpoint's default depth)")
    ap.add_argument("--tasks", default=None, help="comma-separated (default: the preset's, else gsm8k,mmlu,hellaswag,arc)")
    ap.add_argument("--preset", default=None, choices=sorted(PRESETS),
                    help="published settings: ouro-paper = the Ouro paper's few-shot counts, full MMLU and HellaSwag")
    ap.add_argument("--shots", default=None, metavar="TASK=K,...",
                    help="few-shot counts, e.g. gsm8k=3,arc=25 (over the preset's and the tasks' defaults)")
    ap.add_argument("--gsm8k-n", type=int, default=0, help="the first N test problems (0: all)")
    ap.add_argument("--gsm8k-split", default="test", choices=["test", "train"])
    ap.add_argument("--mmlu-n", type=int, default=None, help="a seeded subset of N test items (0: all; default 2000)")
    ap.add_argument("--hellaswag-n", type=int, default=None,
                    help="a seeded subset of N validation items (0: all; default 2000)")
    ap.add_argument("--out", default=None, help="the results as one JSON file (depths -> tasks -> metrics)")
    ap.add_argument("--per-item", action="store_true", help="keep each item's correctness in the results")
    ap.add_argument("--engine", default=OURS, choices=ENGINES,
                    help="vllm / sglang: a baseline at the checkpoint's default depth")
    ap.add_argument("--json-out", default=None, help="append one result record per task and depth (JSON lines)")
    ap.add_argument("--evalplus", default=None, metavar="PYTHON",
                    help="humaneval / mbpp: a Python with evalplus installed, which sanitizes and tests the solutions "
                         "(it executes them)")
    ap.add_argument("--code-dir", default=None,
                    help="humaneval / mbpp: where the solutions and evalplus's results go (default: --out's directory)")
    ap.add_argument("--chat-template", default=None, metavar="FILE",
                    help="humaneval_chat / mbpp_chat: a Jinja chat template instead of the tokenizer's own")
    ap.add_argument("--code-sampling", default=None, metavar="KEY=VALUE,...",
                    help="humaneval / mbpp: n, temperature, top_p, max_new_tokens instead of evalplus's greedy 768 "
                         "tokens, e.g. n=64,temperature=0.6,top_p=0.95,max_new_tokens=512 (pass@1: the mean over "
                         "the samples)")
    ap.add_argument("--code-protocol", default="evalplus", choices=["evalplus", "adlr"],
                    help="humaneval: adlr = NVIDIA ADLR's adlr_humaneval (the Dory paper's): the prompt unstripped, no "
                         "stop string but </s>, the whole completion sanitized")
    ap.add_argument("--max-running", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096, help="vllm: the context window")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="simpleloop: any other ServerArgs field (repeatable)")
    return ap


def adapter(a, depths):
    """The engine's ``Accuracy`` adapter: ``generate`` (``Engine.generate``'s interface), ``tokenizer``, ``scorer``."""
    if a.engine == OURS:
        return module(OURS).Accuracy(a.model, depths=depths, max_running=a.max_running, sets=a.set)
    from .prompts import eos_ids

    from ...utils.tokenizer import load_tokenizer

    stops = eos_ids(a.model, load_tokenizer(a.model), [])
    return module(a.engine).Accuracy(a.model, max_running=a.max_running, max_model_len=a.max_model_len, stop_ids=stops)


def main(argv=None) -> None:
    ap = parser()
    args = ap.parse_args(argv)
    preset = PRESETS.get(args.preset, {})
    names = (args.tasks or preset.get("tasks", "gsm8k,mmlu,hellaswag,arc")).split(",")
    known = registry.tasks("text")
    for t in names:
        if t not in known:
            ap.error(f"unknown text task {t!r} (have: {', '.join(known)})")
        if known[t].run.startswith("text.codegen:") and not args.evalplus:
            ap.error(f"{t}: --evalplus PYTHON (an interpreter with evalplus installed) scores the solutions")
    try:
        codegen.sampling(args.code_sampling)
    except ValueError as e:
        ap.error(str(e))
    if args.code_protocol == "adlr" and any(known[t].run.startswith("text.codegen:") and t != "humaneval"
                                            for t in names):
        ap.error("--code-protocol adlr: the humaneval task only (NVIDIA ADLR's adlr_humaneval)")
    if args.chat_template and not os.path.isfile(args.chat_template):
        ap.error(f"--chat-template: no file {args.chat_template}")
    for k, v in DEFAULT_N.items():
        if getattr(args, k) is None:
            setattr(args, k, preset.get(k, v))
    try:
        args.task_shots = task_shots(known, preset.get("shots", {}), args.shots)
    except ValueError as e:
        ap.error(str(e))
    if args.engine == OURS:
        depths = _depths(ap, args.depths)
    else:
        if args.depths:
            ap.error("--depths: a baseline runs the checkpoint's default depth only")
        depths = ["default"]
    # (ours: the adapter checks every depth against the checkpoint's trained range and the engine's max_loops by the
    # scheduler's rules for a request, before any task runs: the scoring tasks' forwards do not pass the scheduler)
    ev = adapter(args, depths if args.engine == OURS else None)
    if depths is None:  # the depth the checkpoint runs by default, which a baseline's rows sit on
        depths = [ev.default_depth]
    res = {"model": args.model, "depths": {}}
    if args.engine != OURS:
        res["engine"] = args.engine
    for d in depths:
        r = {}
        t0 = time.time()
        depth = d if args.engine == OURS else None
        for name in [n for n in known if n in names]:  # in the registry's order (that of earlier result files)
            task = known[name]
            t1 = time.time()
            out = r[task.key(args.task_shots[name])] = registry.resolve(task.run)(ev, depth, args)
            out["seconds"] = time.time() - t1
            print(f"EVAL depth {d} {task.key(args.task_shots[name])}: " + json.dumps(_brief(out)), flush=True)
        r["seconds"] = time.time() - t0
        res["depths"][d] = r
        printed = {k: _brief(v) if isinstance(v, dict) else v for k, v in r.items()}
        records = [_record(args, ev, known[n], d, r[known[n].key(args.task_shots[n])]) for n in known if n in names]
        if not args.per_item:
            r = res["depths"][d] = printed
        if args.out:  # (after every depth: a later failure keeps what is done)
            with open(args.out, "w") as f:
                json.dump(res, f, indent=1)
        schema.append(args.json_out, records)
        print(f"EVAL depth {d}: " + json.dumps(printed), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    print("EVAL done " + json.dumps({"model": args.model, "depths": sorted(res["depths"])}), flush=True)


def _depths(ap, text: str | None) -> list[int] | None:
    """``--depths`` as integers >= 1 (None: not given). Depth 0 is refused: a generation request reads it as the
    default depth, a scoring forward as no loop at all, and both would be recorded as 0."""
    if text is None:
        return None
    try:
        depths = [int(x) for x in text.split(",")]
    except ValueError:
        ap.error(f"--depths: comma-separated integers, got {text!r}")
    if any(d < 1 for d in depths):
        ap.error(f"--depths: loop depths are at least 1, got {text!r}")
    return depths


def _brief(result: dict) -> dict:
    """A result without its per-item strings (``items_digest`` stays)."""
    return {k: v for k, v in result.items() if not k.startswith("items") or k == "items_digest"}


def task_shots(known: dict, preset: dict, text: str | None) -> dict[str, int]:
    """Each task's few-shot count: its default (``registry.Task.shots``), then the preset's, then ``--shots``."""
    shots = {n: preset.get(n, t.shots) for n, t in known.items()}
    for part in [p for p in (text or "").split(",") if p.strip()]:
        name, _, k = part.partition("=")
        name = name.strip()
        if name not in known or not k.strip().isdigit():
            raise ValueError(f"--shots: TASK=K with a text task ({', '.join(known)}) and K >= 0, got {part!r}")
        shots[name] = int(k)
    return shots


def _record(a, ev, task, depth, result: dict) -> dict:
    row = dict(engine=a.engine, task=task.name, result_key=task.key(a.task_shots[task.name]), depth=depth,
               default_depth=getattr(ev, "default_depth", None), metric=task.metric, score=result.get(task.metric))
    row.update({k: v for k, v in result.items() if not k.startswith("items") or k == "items_digest" or a.per_item})
    return schema.stamp(row, **SUITE, model=a.model, settings=a)


if __name__ == "__main__":
    main()
