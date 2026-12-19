"""The suites of both tracks and the accuracy tasks. Adding a suite or a task is one entry here plus its module
(standard library only: the CLI's ``list`` reads this in any environment)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .common import OURS


@dataclass(frozen=True)
class Suite:
    """One benchmark: ``python -m simpleloop.bench TRACK KIND NAME ...`` runs ``module.main(argv)``."""

    track: str  # text | multimodal
    kind: str  # speed | accuracy
    name: str  # the CLI name (record field ``suite``: the same with "_" for "-")
    module: str  # relative to this package
    summary: str
    engines: tuple = (OURS, "vllm", "sglang")
    script: str | None = None  # the wrapper under scripts/ with the same arguments
    cells: tuple = ()  # the record fields that identify a cell (with model, engine, GPU) for the report
    metrics: tuple = ()  # the record fields the report tabulates, in order
    higher_is_better: tuple = ()  # which of ``metrics`` count up (the others are latencies)
    # the conditions two records of a cell must share to be averaged or compared: record fields, else the run's
    # settings of that name (precision, parallelism, depth, and the workload or items beyond the cells)
    conditions: tuple = ()

    @property
    def record_name(self) -> str:
        return self.name.replace("-", "_")


@dataclass(frozen=True)
class Task:
    """One accuracy task: its data, prompt and scoring rule, and the function that runs it."""

    track: str
    name: str
    result_key: str  # the key in ``--out`` result files (``eval_loop_lm.py``'s names)
    metric: str  # acc | acc_norm | relaxed_acc | pass@1
    method: str  # generate | loglikelihood
    dataset: str  # the public Hugging Face dataset (and split)
    rule: str  # the scoring rule, in one sentence
    run: str = ""  # "module:attribute" of the runner's call
    images: bool = False
    extra: dict = field(default_factory=dict)
    shots: int = 0  # the default few-shot count (text tasks; ``--shots`` / ``--preset`` change it)

    def key(self, shots: int | None = None) -> str:
        """The result key at ``shots`` few-shot examples: ``result_key`` at the default count, else the key's stem
        (without its ``_<k>shot``) and ``_<shots>shot`` (zero-shot: the stem), e.g. gsm8k_3shot, hellaswag_10shot."""
        shots = self.shots if shots is None else shots
        if shots == self.shots:
            return self.result_key
        tail = f"_{self.shots}shot"
        stem = self.result_key[: -len(tail)] if self.shots and self.result_key.endswith(tail) else self.result_key
        return f"{stem}_{shots}shot" if shots else stem


_SERVING_METRICS = ("output_tok_s", "total_tok_s", "req_s", "ttft_p50_ms", "ttft_p99_ms", "itl_p50_ms", "itl_p99_ms",
                    "e2e_p50_ms")
_UP = ("output_tok_s", "total_tok_s", "req_s", "prefill_tok_s", "decode_tok_s", "decode_tok_s_best",
       "prefill_prompts_s", "score", "acc", "acc_norm")
_ENGINE = ("dtype", "tp_size", "device_map", "num_loops", "kv_policy")
_WORKLOAD = ("tag", "temperature", "num_prompts", "range_ratio", "prompts_file", "stop_at_eos", "prefix_len",
             "suffix_len", "group_size", "num_groups")

SUITES: dict[tuple[str, str, str], Suite] = {}
for _s in (
    Suite("text", "speed", "throughput", "text.throughput",
          "fixed batches of random-token prompts: prefill, decode, output tok/s and ITL per batch size",
          script="bench_throughput.py", cells=("batch", "input_len", "output_len"),
          metrics=("decode_tok_s", "itl_ms", "prefill_tok_s", "output_tok_s"), higher_is_better=_UP,
          conditions=_ENGINE),
    Suite("text", "speed", "serving", "text.serving",
          "many requests through one engine: offline, shared prefixes, Poisson arrivals (fixed / variable / real text)",
          script="bench_serving.py", cells=("mode", "workload", "input_len", "output_len", "request_rate", "max_running"),
          metrics=_SERVING_METRICS, higher_is_better=_UP, conditions=_ENGINE + ("depth_mix",) + _WORKLOAD),
    Suite("text", "speed", "long-context", "text.long_context",
          "bursts of long prompts: first-token latency and the decode step at long contexts",
          script="bench_long_context.py", cells=("context", "batch", "output_len"),
          metrics=("ttft_max_ms", "itl_steady_ms", "prefill_tok_s", "decode_tok_s"), higher_is_better=_UP,
          conditions=_ENGINE + ("tag",)),
    Suite("text", "speed", "http", "text.http",
          "the serving workloads against a running OpenAI-compatible server (any engine's)",
          engines=(OURS, "vllm", "sglang"), script="bench_http.py",
          cells=("mode", "workload", "input_len", "output_len", "request_rate", "max_running"),
          metrics=_SERVING_METRICS, higher_is_better=_UP, conditions=_WORKLOAD),
    Suite("text", "speed", "depth-mix", "text.depth_mix",
          "decode steps of batches that mix per-request depths against one depth (loop models; ours only)",
          engines=(OURS,), script="bench_depth_mix.py", cells=("batch", "config", "input_len"),
          metrics=("wall_ms",), higher_is_better=(), conditions=("dtype", "steps")),
    Suite("text", "speed", "lflash", "text.lflash",
          "LFlash speculative decoding against plain decoding (ours only; LFlash work is paused)",
          engines=(OURS,), script="bench_lflash.py"),
    Suite("text", "accuracy", "tasks", "text.accuracy",
          "few-shot tasks through the engine at given depths: gsm8k, mmlu, hellaswag, arc, arc_easy, winogrande, "
          "commonsense_qa; code generation scored by evalplus: humaneval, mbpp (+ _chat)",
          script="eval_loop_lm.py", cells=("task", "depth"), metrics=("score",), higher_is_better=_UP,
          conditions=("split", "n", "shots", "seed", "items_digest")),
    Suite("multimodal", "speed", "images", "multimodal.images",
          "fixed batches of chat prompts with one image each: prefill prompts/s, decode tok/s",
          engines=(OURS, "vllm"), script="bench_images.py", cells=("batch", "size", "output_len"),
          metrics=("prefill_prompts_s", "prefill_tok_s", "decode_tok_s", "itl_ms", "output_tok_s"),
          higher_is_better=_UP,
          conditions=("images",)),
    Suite("multimodal", "speed", "http", "multimodal.http",
          "image chat requests (one image each) against a running server: the http suite with --images",
          engines=(OURS, "vllm"), script="bench_http.py --images DIR",
          cells=("mode", "images", "image_size", "output_len", "request_rate", "max_running"),
          metrics=_SERVING_METRICS, higher_is_better=_UP, conditions=_WORKLOAD),
    Suite("multimodal", "accuracy", "tasks", "multimodal.accuracy",
          "public image benchmarks through the engine (chat prompts with images): mmmu, chartqa",
          engines=(OURS, "vllm"), cells=("task", "subset", "generation"), metrics=("score",), higher_is_better=_UP,
          conditions=("temperature",)),
):
    SUITES[(_s.track, _s.kind, _s.name)] = _s

TASKS: dict[str, Task] = {}
for _t in (
    Task("text", "gsm8k", "gsm8k_8shot", "acc", "generate", "openai/gsm8k main (train: shots, test)",
         "lm-eval gsm8k: k-shot (the first k training problems), greedy, at most 256 new tokens cut at 'Question:'; "
         "strict match: the number after '#### ' must equal the reference's (commas, '$' and a final '.' removed); "
         "acc_flexible: the answer's last number", run="text.tasks:RUNS.gsm8k", shots=8),
    Task("text", "mmlu", "mmlu_5shot", "acc", "loglikelihood", "cais/mmlu all (dev: shots, test)",
         "lm-eval mmlu: k-shot from the subject's dev split on a seeded subset of --mmlu-n test items; the letter "
         "(A-D) with the highest log-probability at the last prompt token", run="text.tasks:RUNS.mmlu", shots=5),
    Task("text", "hellaswag", "hellaswag", "acc_norm", "loglikelihood", "Rowan/hellaswag validation (train: shots)",
         "lm-eval hellaswag: a seeded subset of --hellaswag-n items, k-shot; the ending with the highest "
         "log-likelihood per character", run="text.tasks:RUNS.hellaswag"),
    Task("text", "arc", "arc_challenge", "acc_norm", "loglikelihood", "allenai/ai2_arc ARC-Challenge test (train: shots)",
         "lm-eval arc_challenge: k-shot 'Question: ...\\nAnswer:'; the choice with the highest log-likelihood per "
         "character", run="text.tasks:RUNS.arc"),
    Task("text", "arc_easy", "arc_easy", "acc_norm", "loglikelihood", "allenai/ai2_arc ARC-Easy test (train: shots)",
         "lm-eval arc_easy: as arc", run="text.tasks:RUNS.arc_easy"),
    Task("text", "winogrande", "winogrande", "acc", "loglikelihood",
         "allenai/winogrande winogrande_xl validation (train: shots)",
         "lm-eval winogrande (partial scoring): k-shot; the option after which the rest of the sentence is likelier",
         run="text.tasks:RUNS.winogrande"),
    Task("text", "commonsense_qa", "commonsense_qa", "acc", "loglikelihood", "tau/commonsense_qa validation (train: shots)",
         "lm-eval commonsense_qa: k-shot 'Question: ...\\nA. ...\\nE. ...\\nAnswer:'; the letter (A-E) with the highest "
         "log-probability at the last prompt token", run="text.tasks:RUNS.commonsense_qa"),
    Task("text", "mmlu_str", "mmlu_str_5shot", "acc", "generate", "cais/mmlu all (dev: shots, test)",
         "NVIDIA lm-eval mmlu_str: mmlu's k-shot prompts, greedy, at most 2 new tokens; the first character after "
         "leading whitespace must be the answer letter", run="text.tasks:RUNS.mmlu_str", shots=5),
    Task("text", "adlr_gsm8k", "adlr_gsm8k_8shot", "acc", "generate", "openai/gsm8k main test",
         "NVIDIA lm-eval adlr_gsm8k_fewshot_cot: k fixed 'Problem: ...\\nSolution: ... \\boxed{N}.' examples, greedy, at "
         "most 1024 new tokens cut at 'Problem:' / 'Question:' / 'Q:'; the last \\boxed{} number (else the last number) "
         "must equal the reference", run="text.tasks:RUNS.adlr_gsm8k", shots=8),
    Task("text", "adlr_arc_challenge", "adlr_arc_challenge", "acc_norm", "loglikelihood",
         "allenai/ai2_arc ARC-Challenge test (train: shots)",
         "NVIDIA lm-eval adlr_arc_challenge_llama: k-shot 'Question: ...\\nA. ...\\nAnswer:'; the letter with the highest "
         "log-likelihood", run="text.tasks:RUNS.adlr_arc_challenge"),
    Task("text", "adlr_race", "adlr_race", "acc", "loglikelihood", "EleutherAI/race high test (1045 passages)",
         "NVIDIA lm-eval adlr_race: the article, its earlier questions with answers, its last question; the answer "
         "letter with the highest log-likelihood", run="text.tasks:RUNS.adlr_race"),
    Task("text", "humaneval", "humaneval", "pass@1", "generate", "evalplus HumanEval+ v0.1.10 (164 tasks)",
         "evalplus, base model: the prompt (signature and docstring), greedy, at most 768 new tokens cut at evalplus's "
         "stop strings; pass@1 of evalplus's sanitized solution on the original tests (pass@1_plus: and HumanEval+'s)",
         run="text.codegen:RUNS.humaneval"),
    Task("text", "mbpp", "mbpp", "pass@1", "generate", "evalplus MBPP+ v0.2.0 (378 tasks)",
         "evalplus, base model: the prompt (a docstring with the problem and one assert), as humaneval; pass@1 on the "
         "original tests (pass@1_plus: and MBPP+'s)", run="text.codegen:RUNS.mbpp"),
    Task("text", "humaneval_chat", "humaneval_chat", "pass@1", "generate", "evalplus HumanEval+ v0.1.10 (164 tasks)",
         "evalplus, chat model: its instruction prompt in the chat template, the answer's code block; as humaneval",
         run="text.codegen:RUNS.humaneval_chat"),
    Task("text", "mbpp_chat", "mbpp_chat", "pass@1", "generate", "evalplus MBPP+ v0.2.0 (378 tasks)",
         "evalplus, chat model: as humaneval_chat; pass@1 as mbpp", run="text.codegen:RUNS.mbpp_chat"),
    Task("multimodal", "mmmu", "mmmu_val", "acc", "generate", "MMMU/MMMU validation (900 items, 30 subjects)",
         "MMMU's own prompt (options as '(A) ...', 'Answer with the option's letter from the given choices directly.' / "
         "'Answer the question using a single word or phrase.') and its rule-based parsing of the final answer "
         "(multiple choice: the letter or option text named last, a seeded pick when none; open: numbers and key "
         "phrases matched against the references)", run="multimodal.tasks:mmmu", images=True,
         extra={"prepared": "mmmu_validation", "source": "MMMU"}),
    Task("multimodal", "chartqa", "chartqa_test", "relaxed_acc", "generate",
         "HuggingFaceM4/ChartQA test (2500 items: 1250 human, 1250 augmented)",
         "'<question>\\nAnswer the question with a single word.'; relaxed accuracy: a number within 5% of the "
         "reference, any other answer equal to it ignoring case (also relaxed_acc_bare: a number with % or a unit "
         "cut to the number first)", run="multimodal.tasks:chartqa", images=True,
         extra={"prepared": "chartqa_test", "source": "ChartQA"}),
):
    TASKS[_t.name] = _t


def suite(track: str, kind: str, name: str) -> Suite:
    try:
        return SUITES[(track, kind, name)]
    except KeyError:
        names = ", ".join(n for (t, k, n) in SUITES if (t, k) == (track, kind)) or "none"
        raise SystemExit(f"no {track} {kind} suite {name!r} (have: {names})") from None


def suite_of_record(r: dict) -> Suite | None:
    """The suite a result record belongs to: its ``track`` / ``kind`` / ``suite`` fields, or, for rows written
    before the shared schema, the fields only one suite writes."""
    if r.get("suite"):
        name = r["suite"].replace("_", "-")
        return SUITES.get((r.get("track", "text"), r.get("kind", "speed"), name))
    if r.get("transport") == "http":
        return SUITES[("text", "speed", "http")]
    if "prefill_prompts_s" in r:
        return SUITES[("multimodal", "speed", "images")]
    if "context" in r and "ttft_max_ms" in r or r.get("fits") is False:
        return SUITES[("text", "speed", "long-context")]
    if "mode" in r and "output_tok_s" in r:
        return SUITES[("text", "speed", "serving")]
    if "t_prefill" in r and "decode_tok_s" in r:
        return SUITES[("text", "speed", "throughput")]
    if "config" in r and "wall_ms" in r:
        return SUITES[("text", "speed", "depth-mix")]
    return None


def tasks(track: str) -> dict[str, Task]:
    return {n: t for n, t in TASKS.items() if t.track == track}


def resolve(ref: str):
    """``module:attr[.key]`` of this package -> the object (a module-level dict entry with ``.key``)."""
    import importlib

    mod, _, attr = ref.partition(":")
    obj = importlib.import_module(f"{__package__}.{mod}")
    name, _, key = attr.partition(".")
    obj = getattr(obj, name)
    return obj[key] if key else obj
