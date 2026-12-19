# Benchmarking and profiling

All benchmarks live in one framework, the package `simpleloop/bench/`, with one command line, `python -m simpleloop.bench`. It has two tracks, **text** and **multimodal**, and each track has **speed** and **accuracy** suites. The engine adapters (SimpleLoop, vLLM, SGLang), the workloads, the result records and the report are shared by all of them.

| Track | Speed | Accuracy |
|---|---|---|
| Text | [throughput](#throughput), [serving](#high-concurrency), [long-context](#long-context), [http](#over-http), [depth-mix](#mixed-depths), [lflash](#speculative-decoding) | [gsm8k, mmlu, hellaswag, arc, arc_easy, winogrande, commonsense_qa](#text-accuracy), [humaneval, mbpp](#code-generation), at any loop depth |
| Multimodal | [images](#fixed-image-batches), [http with images](#image-chat-over-http) | [mmmu, chartqa](#multimodal-accuracy) |

## The framework

```bash
python -m simpleloop.bench list                                   # every suite and accuracy task
python -m simpleloop.bench text speed throughput MODEL_DIR --batch-sizes 1,16,64 --json-out results.jsonl
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --depths 1,4 --json-out results.jsonl
python -m simpleloop.bench multimodal speed images MODEL_DIR --images DIR --json-out results.jsonl
python -m simpleloop.bench multimodal accuracy MODEL_DIR --data-dir DATA/bench --tasks mmmu --json-out results.jsonl
python -m simpleloop.bench report results.jsonl                   # markdown tables
```

`python -m simpleloop.bench TRACK speed SUITE --help` lists a suite's options. Every suite takes `--engine` (where baselines exist) and `--json-out FILE`.

**Scripts.** The scripts under `scripts/` are thin wrappers over the framework. They take the same arguments, print the same lines and write the same result fields as before, so older commands still run as they are:

| Script | Framework command | Module |
|---|---|---|
| `scripts/bench_throughput.py` | `text speed throughput` | `bench/text/throughput.py` |
| `scripts/bench_serving.py` | `text speed serving` | `bench/text/serving.py` |
| `scripts/bench_long_context.py` | `text speed long-context` | `bench/text/long_context.py` |
| `scripts/bench_http.py` | `text speed http`; with `--images`, `multimodal speed http` | `bench/text/http.py` |
| `scripts/bench_depth_mix.py` | `text speed depth-mix` | `bench/text/depth_mix.py` |
| `scripts/bench_lflash.py` | `text speed lflash` | `bench/text/lflash.py` |
| `scripts/bench_images.py` | `multimodal speed images` | `bench/multimodal/images.py` |
| `scripts/eval_loop_lm.py` | `text accuracy` | `bench/text/accuracy.py` |
| `scripts/compare_evals.py` | `compare` | `bench/compare.py` |
| `scripts/make_prompts_file.py` | `text prompts` | `bench/text/prompts.py` |

**Engines.** `--engine` selects `simpleloop` (default), `vllm` or `sglang`. A baseline is imported only when it is selected, so each one runs from its own environment (`bench/engines/vllm.py`, `bench/engines/sglang.py`). Importing the framework does not import our engine either. Baselines get the same token prompts and lengths and run at the checkpoint's default depth. They only run models they support natively: checkpoint remote code is never executed, for the baselines either. The one program that loads a checkpoint's model code is the LFlash reference decoder, which is not a throughput baseline: it ran outside the engine to compare tokens per round ([Benchmarks](../performance/benchmarks.md#per-prompt-set-in-the-setting-of-the-papers-table-1)).

**Result records.** `--json-out` appends one JSON line per measured cell or scored task (`bench/schema.py`). A record keeps the suite's own fields, under the names the scripts have always used (cells such as `batch`, `input_len`, `mode` or `task`; metrics such as `decode_tok_s`, `ttft_p99_ms` or `acc`), and adds the fields that every record shares:

| Field | Meaning |
|---|---|
| `schema` | the record layout's version (`bench-v1`) |
| `track`, `kind`, `suite` | for example `text`, `speed`, `throughput` |
| `model`, `engine`, `engine_version` | the checkpoint directory's name, `simpleloop` / `vllm` / `sglang`, and the engine's package version |
| `gpu`, `gpu_count`, `host`, `job` | the first visible device's name, the visible device count, the node and the PBS job id |
| `commit`, `tree` | the git commit (`+dirty` with local changes) and a digest of the package's sources, which also identifies a checkout without git |
| `time`, `settings` | when the record was written (UTC) and the run's arguments |

**Report.** `python -m simpleloop.bench report FILES... [--suite NAME] [--baseline best|vllm|sglang] [--gpu NAME] [--out FILE]` turns result files into markdown tables in the style of [Benchmarks](../performance/benchmarks.md). It makes one table per suite and metric, with one row per model and cell, and per GPU our value, the baseline's and their ratio. The ratio is ours over the baseline for throughputs and the baseline over ours for latencies, so a value above 1 always means ours is ahead (bold from 1.02). `best` (default) takes the better baseline of each cell and names it. Accuracy tables show the difference in points; a baseline sits on the row of our default depth. Repeated records of one cell are averaged, and the table says so. Rows written before the shared fields existed are recognised by their own fields, and `--gpu` names the GPU of records that lack one.

The report averages and compares records only within one condition. Besides the cell, a row is one model, one GPU and one value of each of the suite's `conditions` (`bench/registry.py`): the dtype, tensor-parallel size, layer split, depth and KV policy for the in-process speed suites, the workload settings outside the cells (tag, temperature, number of prompts, length range, prompts file, `--stop-at-eos`, the prefix shape), and for text accuracy the GSM8K split, `n`, shots, seed and the digest of the items scored. When the records of one cell differ in a condition, a `setup` column names it, and each value gets its own row: a TP=2 run is not averaged with a TP=1 run, and its ratio is not taken against a TP=1 baseline. `unset` is a setting left at its default, `?` a record that does not state it (an older file). Two checkpoints with the same directory name (the `hf/` of two training runs) are told apart by the shortest tail of their paths, and two GPUs with the same short name (an H100 PCIe and an H100 SXM) by their full names.

**Adding a suite or a task.** Suites and accuracy tasks are entries in `bench/registry.py`: a suite names its module (which has a `main(argv)`), its engines, its cell fields and its metrics; a task names its dataset, its metric, its scoring rule and the function that runs it. `list`, the command line and the report read the registry, so they pick up a new entry with no other change.

## Text

### Text speed

#### Throughput

`text speed throughput` (`scripts/bench_throughput.py`) is an offline throughput benchmark: random prompts of fixed length, greedy decoding, `ignore_eos`.

```bash
python -m simpleloop.bench text speed throughput MODEL_DIR --batch-sizes 1,16,64 --input-len 1024 --output-len 256
python -m simpleloop.bench text speed throughput MODEL_DIR --engine vllm      # or sglang: the same prompts on a baseline
```

For each batch size B, it runs:

1. one untimed warm-up at that batch size (`max_new_tokens=8`), since engines may compile, autotune or capture per batch shape on first use;
2. two prefill-only runs (`max_new_tokens=1`), of which the faster counts;
3. one full run (`max_new_tokens=OUT`).

Decode is derived by subtraction, so a one-time cost left in either timed run would skew it. When there is no decode step (`--output-len 1`) or the full run was not slower than the prefill-only one, decode and the inter-token latency are recorded as null rather than as an arbitrarily high rate:

| Metric | Formula |
|---|---|
| prefill tok/s | B × IN / t_prefill |
| decode tok/s | B × (OUT − 1) / (t_full − t_prefill) |
| output tok/s (what an offline job sees) | B × OUT / t_full |
| inter-token latency | (t_full − t_prefill) / (OUT − 1) |

| Option | Meaning |
|---|---|
| `--engine` | `simpleloop` (default), `vllm` or `sglang`. Baselines run with prefix caching off |
| `--batch-sizes`, `--input-len`, `--output-len` | the workload (defaults `1,16,64`, 1024, 256) |
| `--num-loops` | depth for SimpleLoop (default: the checkpoint's) |
| `--dtype`, `--max-total-tokens` | engine dtype and KV capacity |
| `--attention-backend`, `--disable-cuda-graph` | SimpleLoop only |
| `--vllm-eager`, `--vllm-text-only`, `--vllm-load-tokenizer` | vLLM only |
| `--json-out` | append the results as JSON lines |

#### High concurrency

`text speed serving` (`scripts/bench_serving.py`) drives many requests through one engine, in three modes:

| Mode | Workload | Reports |
|---|---|---|
| `offline` | `--num-prompts` requests submitted at once; the engine keeps up to `--max-running` in flight | output and total tok/s; for SimpleLoop also the peak and mean running batch, retractions and prefix hits |
| `prefix` | `--num-groups` groups of `--group-size` requests that share a `--prefix-len` prompt prefix, then a `--suffix-len` unique suffix (0: the same prompt n times, as RL rollouts sample a prompt); prefix caching on, temperature 1 | as `offline` |
| `online` | requests arrive as a Poisson process of `--request-rate` requests per second | TTFT, inter-token latency (between consecutive tokens of a request) and end-to-end latency at p50 / p90 / p99, plus throughput |

```bash
python -m simpleloop.bench text speed serving MODEL_DIR --mode offline --num-prompts 1024 --max-running 256
python -m simpleloop.bench text speed serving MODEL_DIR --mode prefix --num-groups 64 --group-size 8 --prefix-len 1024 --engine vllm
python -m simpleloop.bench text speed serving MODEL_DIR --mode online --num-prompts 512 --request-rate 16 --engine sglang
```

**Workloads.** By default the prompts are random tokens of fixed lengths, with `ignore_eos`. Three options move a run toward real traffic (offline and online modes):

| Option | Workload |
|---|---|
| `--range-ratio R` | input and output lengths uniform in [R × length, length], still random tokens with `ignore_eos` |
| `--prompts-file FILE` | real text: token prompts made once with the model's own tokenizer by `text prompts` (`scripts/make_prompts_file.py`). The measured run takes the first `--num-prompts` prompts that fit `--input-len` (repeating the file when it has fewer), the warm-up the ones after them. The warm-up never takes a measured prompt, which a server's prefix cache could then serve: past the file's end it gets random tokens of the measured prompts' lengths. The record counts `warmup_overlap` (measured prompts the warm-up also ran, which only a file that repeats a prompt has) and `duplicate_prompts` (measured prompts that repeat an earlier one) |
| `--stop-at-eos` | a request ends at one of the file's EOS / stop tokens (or `--stop-token-ids`), which every engine receives as stop token ids, or at `--output-len` tokens |

```bash
# once per model, where its tokenizer files are (compute nodes may be offline)
python -m simpleloop.bench text prompts MODEL_DIR --texts prompts.jsonl --fields instruction,context --out prompts_model.json
python -m simpleloop.bench text speed serving MODEL_DIR --mode online --prompts-file prompts_model.json --stop-at-eos --output-len 512
```

- `text prompts` reads JSON lines, joins each record's `--fields`, and encodes the text through the tokenizer's chat template (one user turn, generation prompt added), a ChatML wrapper for tokenizers that have `<|im_start|>` / `<|im_end|>` but ship no template, or the plain encoding (`--template`). The tokenizer loads through transformers without remote code. The file records the stop ids: the eos ids of `generation_config.json` and `config.json`, the tokenizer's eos token, and any `--stop-token`.
- With `--stop-at-eos`, output lengths are each engine's own: a different rounding or sampler ends a request at another token. `RESULT` then prints `output_tokens` and `eos_stopped` (requests that ended before `--output-len`), and tok/s counts the tokens an engine produced. Compare requests per second and the latencies as well as tok/s.

**Common to all runs.**

- Every engine gets the same token prompts and lengths, the same `--max-running` bound (`max_num_seqs` / `max_running_requests`, and the decode-graph bound for SGLang and SimpleLoop), and an untimed warm-up of the same shapes on other prompts.
- Online mode runs each engine in-process: SimpleLoop's scheduler stepped by the benchmark loop, vLLM's `AsyncLLM`, SGLang's `Engine.async_generate`; token times are taken when a token reaches the caller.
- SimpleLoop options for A/B runs: `--kv-policy`, `--enable-mixed-chunk`, `--prefill-interleave-waiting` (0: prefill always first), `--prefill-refill-min` (1: refill freed slots at once), `--disable-windowed-kv`, `--schedule-conservativeness`, `--chunked-prefill-size`, `--page-size`, and `--set KEY=VALUE` (repeatable) for any other [server argument](../reference/server_args.md), for example `--set prefill_mixed_step=False --set decode_late_commit=False`.
- Online mode hands SimpleLoop its arrivals as a server does: between steps and, through the scheduler's `arrival_hook`, while a decode step is waited for (late commit). `--no-arrival-hook` hands them over between steps only, which is what the scheduler saw before the hook existed.
- `--slow-steps N` (online, SimpleLoop) prints the N slowest steps with the running and waiting counts around them, every Triton kernel compiled or loaded during the run (with its constexprs and specialization), and the graphs captured on first use; `--trace-gc` adds Python GC pauses over 20 ms.
- **Measure after a warm run.** Triton's cache key includes a kernel's line number, so after an edit to a kernel file every kernel below the edit compiles again on first use. A specialization that only the measured run reaches (an online run's first two-request prefill, say) then compiles inside it: a TTFT tail of seconds that the next run of the same code does not show.

#### Long context

`text speed long-context` (`scripts/bench_long_context.py`) measures first tokens and decode speed at long prompts, one engine per process. For every prompt length L of `--contexts` and batch size B of `--batches`, B requests of L random tokens arrive at once (greedy, `ignore_eos`, `--output-len` tokens each), driven by the serving suite's online drivers, so every token is timed when it reaches the caller. Before the first batch of a length, one untimed request of that length runs.

```bash
python -m simpleloop.bench text speed long-context MODEL_DIR --contexts 8192,32768,131072 --batches 1,4,8 --output-len 128
python -m simpleloop.bench text speed long-context MODEL_DIR --engine vllm --contexts 261888 --batches 1 --max-context 262144
```

| Reported | Meaning |
|---|---|
| `ttft_first`, `ttft_p50`, `ttft_max` | first-token latency of the first, median and last request: B = 1 is a single request's TTFT, B > 1 the queue a burst of long prompts makes |
| `itl_steady` | median gap between tokens once every request decodes (after the last first token): the decode step at batch B and context about L |
| `concurrent` | requests decoding when the last first token arrives; below B the engine did not hold all B at once |
| `decode_tok_s` | B / `itl_steady`, only when `concurrent` is B; otherwise null, and `window_tokens` / `window_s` give the tokens that arrived between the last first token and the last token |
| does not fit | the engine's KV pool holds fewer than B × (L + output) tokens; the cell is skipped (`--no-skip` runs it) |

- `--max-context`: the context window, as SimpleLoop's `max_context_len`, vLLM's `max_model_len` (default: the longest prompt plus the output plus 16) and SGLang's `context_length`. SimpleLoop and SGLang default to what the checkpoint declares.
- `--max-running` (default: the largest batch) bounds every engine; SimpleLoop's other server arguments go through `--set KEY=VALUE`.
- For long prompts in the serving suite, `--warmup-prompts N` shortens the untimed warm-up (default: 2 × `--max-running`, at least 64 requests of the measured shapes), and `--times-out FILE` (online) appends every request's arrival, prompt length and token times as JSON. Offline runs of SimpleLoop report `pipelined`: backlog prefill forwards launched before the previous one was read back.
- To measure another checkout with the same scripts, run a copy of them from a directory without `simpleloop` and put the checkout on `PYTHONPATH` (the scripts put their own repository first on `sys.path`).

#### Over HTTP

`text speed http` (`scripts/bench_http.py`) runs the serving suite's workloads against a running OpenAI-compatible server: `simpleloop.launch_server`, `vllm serve` or SGLang's server. It sends token prompts to `/v1/completions` with streaming, one connection per request, and times each token when the event that first counts it arrives ([HTTP server](../user_guide/http_server.md)).

```bash
python -m simpleloop.bench text speed http --base-url http://127.0.0.1:30000 --mode online --num-prompts 512 --request-rate 16
```

The prompts, lengths and warm-up are those of the serving suite with the same arguments and seed (`--vocab` or `--model-dir` sizes the random tokens when the server is not ours). The server enforces the bound on running requests.

#### Mixed depths

`text speed depth-mix` (`scripts/bench_depth_mix.py`, loop models, ours only) times decode steps of batches whose requests run different depths (`--mix 1,2,3,4`, equal shares) against the same requests all at one depth (`--uniform`), and optionally each depth group alone (`--groups`) or under the profiler (`--profile`).

#### Speculative decoding

`text speed lflash` (`scripts/bench_lflash.py`) measures LFlash against plain decoding (AR) on one GPU. Each prompt is one user message through the target's chat template, decoded greedily until `<|im_end|>` / EOS or `--max-new-tokens` (2048).

```bash
python -m simpleloop.bench text speed lflash MODEL_DIR --drafter DRAFTER_DIR --prompts prompts.json \
    --mode throughput --sets gsm8k --items 128 --concurrency 1,4,16 --algos lflash
```

- `--mode throughput`: output tok/s with C requests in flight: C × `--waves` requests per level (at least `--min-requests`), with the scheduler's bound set to C, after one untimed pass per level. `--mode tau`: tokens per round and output tok/s for each prompt set, with the largest `--concurrency` level in flight, after `--warmup` untimed requests (default 2); with `--ref`, also how often an output equals AR's token for token (run `ar` first); `--items-out FILE` appends each request's output tokens, rounds and drafter blocks as JSON lines, and `--trace FILE` the tokens of every round.
- The setting of the paper's Table 1 ([Benchmarks](../performance/benchmarks.md#per-prompt-set-in-the-setting-of-the-papers-table-1)) is `--mode tau --concurrency 1 --items 64`, once with `--algos ar` and once with `--algos lflash --no-adaptive`.
- `prompts.json` maps set names to user messages: `{"gsm8k": ["...", ...], ...}`.
- Run one configuration per process (one entry in `--algos`): engines built in one process do not free their KV pools, so later ones get smaller pools.
- `--phases` times the phases of a round (drafting, verification, commit). It synchronizes at every boundary, so those runs are slower than plain ones.
- `RESULT` lines end with the worker's counters for the run: rounds of each type, extension iterations and the requests in them, rows the deeper loops verified.
- `--profile-steps N` (with `--profile-start S`, `--profile-dir DIR`) records scheduler steps S to S + N of each timed run with `torch.profiler` and names the phases of a round (`lf.draft#n`, `lf.loop1#n`, `lf.decide`, `lf.deep#n`, `lf.verify#n`, `sch.finish`, `sch.prefill`; `#n`: requests in the pass). `scripts/profile_compare/lflash_trace.py TRACE` then attributes each kernel's GPU time to the phase that launched it and each idle stretch of the GPU to what the host was doing meanwhile. The tracer itself slows the host (a CUDA graph launch takes about 1.4 us per kernel node under CUPTI, a few microseconds without it), so read host-side numbers as relative.

### Text accuracy

`text accuracy` (`scripts/eval_loop_lm.py`) runs few-shot evaluations of a base model through the engine, at every loop depth of `--depths` (default: the checkpoint's default depth) in one engine, which is built with `max_loops` = the deepest of them. Every depth is checked before the engine loads, by the rules the scheduler applies to a request: an integer of at least 1, inside the checkpoint's trained range (unless `--set allow_untrained_loop_config=True`) and at most `max_loops`. The scoring tasks do not pass the scheduler, so without this check a depth that GSM8K refuses (depth 1 for Nanbeige, which runs two loops only) reached MMLU, and depth 0 meant the default depth for GSM8K but no loop at all for the scoring tasks:

```bash
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --depths 1,2,3,4 --out results.json --json-out results.jsonl
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --preset ouro-paper \
    --tasks gsm8k,mmlu,hellaswag,arc,winogrande,arc_easy,commonsense_qa --per-item --out results.json   # published settings
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --preset dory-paper --depths 1,2,4 \
    --per-item --out results.json   # the Dory paper's settings and tasks (the preset's task list)
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --tasks gsm8k,arc --shots gsm8k=5,arc=25
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/eval --tasks gsm8k,arc --engine sglang    # a baseline, default depth
python -m simpleloop.bench compare arm.json twin.json --b-depth 4        # paired comparison of two --per-item results
```

Each task is a port of the lm-evaluation-harness task of the same name: its prompt, its preprocessing (in its order), its target delimiter (`" "`), its few-shot examples and its scoring rule. Few-shot examples come from the training split (MMLU: the subject's dev split) and are the ones the harness draws: the first k for GSM8K and MMLU; for the others one `random.Random(1234)` per task (the harness's default `--fewshot_random_seed`) draws k examples per eval doc in the data's order, k + 1 where the harness's few-shot split equals its test split (HellaSwag, Winogrande, CommonsenseQA: both unset; the eval doc is then dropped, and the first k kept). An example is the doc's prompt, `" "`, its answer and `"\n\n"`. `--shots TASK=K,...` sets a task's count; `--preset ouro-paper` sets the counts of the Ouro paper's base-model tables (arXiv 2510.25741, Table 16 and, per recurrent step, Table 10: GSM8K 3, MMLU 5, ARC-Challenge 25, ARC-Easy 8, HellaSwag 10, Winogrande 5, CommonsenseQA 10) and the full MMLU and HellaSwag sets; `--preset dory-paper` the Dory paper's base-model table (arXiv 2611.03998, Table 1, run with NVIDIA's fork of the harness: `mmlu_str` 5, `adlr_gsm8k` 8, `adlr_arc_challenge` 25, HellaSwag 10, Winogrande 5 shots, `adlr_race`, full sets). A preset also sets the default `--tasks`. A k-shot result is stored under `<task>_<k>shot` unless k is the task's default count (`gsm8k_8shot`, `mmlu_5shot`, `hellaswag`, `arc_challenge`, ...), so results of different counts are never paired.

| Task | Data (`--data-dir`, Hugging Face parquet) | Default shots | Metric and rule |
|---|---|---|---|
| `gsm8k` | `openai/gsm8k` main: the first k training problems as examples, the test split (`--gsm8k-split train`: the training problems after the examples) | 8 | `acc`: strict match (lm-eval's `strict-match`): greedy, at most 256 new tokens cut at `Question:` (or `</s>`, `<|im_end|>`), the number after `#### ` must equal the reference's after removing commas, `$` and a final `.`; `acc_flexible`: the answer's last number instead (`flexible-extract`) |
| `mmlu` | `cais/mmlu` all: the subject's description and first k dev questions, a seeded subset of `--mmlu-n` test items (0: all) | 5 | `acc`: the letter (A to D) with the highest log-probability at the last prompt token, over all items (the harness's group average, weighted by size); `acc_macro`: the mean over subjects |
| `hellaswag` | `Rowan/hellaswag` validation, a seeded subset of `--hellaswag-n` items (0: all), examples from train | 0 | `acc_norm`: the ending with the highest log-likelihood per character of the ending; `acc`: per ending |
| `arc` | `allenai/ai2_arc` ARC-Challenge test, `Question: ...\nAnswer:`, examples from train | 0 | `acc_norm` and `acc` as HellaSwag |
| `arc_easy` | `allenai/ai2_arc` ARC-Easy test, as `arc` | 0 | as `arc` |
| `winogrande` | `allenai/winogrande` winogrande_xl validation, examples from train | 0 | `acc` (partial scoring): the sentence up to the blank with each option filled in is a context, `" "` + the rest of the sentence the continuation scored after both; an example is the sentence with its right option |
| `commonsense_qa` | `tau/commonsense_qa` validation, `Question: ...\nA. ...\nE. ...\nAnswer:`, examples from train | 0 | `acc`: the letter (A to E) with the highest log-probability at the last prompt token |
| `mmlu_str` | as `mmlu` (NVIDIA's fork: `mmlu_str`) | 5 | `acc`: string generation: greedy, at most 2 new tokens, the first character after leading whitespace must be the answer letter (case-sensitive), so a reply that is not a letter is wrong; `acc_macro` as `mmlu` |
| `adlr_gsm8k` | `openai/gsm8k` main test; the first k of NVIDIA ADLR's eight fixed chain-of-thought examples (`adlr_gsm8k_fewshot_cot`), `Problem: ...\nSolution: ... So the answer is \boxed{N}.` | 8 | `acc`: greedy, at most 1024 new tokens cut at `Problem:`, `Question:`, `Q:`, `</s>`, `<|im_end|>`; the number in the last `\boxed{}` (else the answer's last number) must equal the reference. The fork scores with math_verify, which also parses LaTeX; GSM8K's references are plain numbers |
| `adlr_arc_challenge` | `allenai/ai2_arc` ARC-Challenge test (`adlr_arc_challenge_llama`): `Question: ...\nA. ...\nB. ...\nAnswer:`, examples from train | 0 | `acc_norm` (= `acc`: every choice is one letter): the letter with the highest log-likelihood |
| `adlr_race` | `EleutherAI/race` high test, 1045 passages (`adlr_race`): the article, its earlier questions with their answers (`Question: ...\nA: ...\nAnswer: B`), then its last question | 0 | `acc`: the answer letter with the highest log-likelihood |

- A subset (`--mmlu-n`, `--hellaswag-n`) is a seeded sample in the data's order, not the first items: HellaSwag's validation split holds its 3243 ActivityNet items first and its 6799 WikiHow items after them, and the old default of the first 2000 items read ActivityNet only (Ouro-1.4B zero-shot: see the validation below). Few-shot examples are drawn for the whole split first, so an item has the same examples in a subset as in the full set.

- `--out` writes one JSON file (depths, then tasks, then metrics), as `eval_loop_lm.py` always has; `--json-out` appends one record per task and depth (`depth`, `default_depth`, `score` and the task's own fields). `--per-item` keeps each item's correctness under the task's metric as a string of 0 and 1 (`items`; also `items_acc` for the `acc` of HellaSwag and ARC, `items_flexible` for GSM8K), which `compare` needs: it counts the items only one side got right and tests the difference with an exact sign test.
- Every result also has `items_digest`, a digest of the scored items in order: their whole prompts (few-shot examples included), choices and references (MMLU: subject, question, choices and answer). `compare` pairs two results only when their digests are equal; results written before the field existed must agree on the count, split, seed and shots, and the table marks the items as not verified. A file of records is read as one run of one model on one engine: `--a-model` / `--b-model` and `--a-engine` / `--b-engine` pick one where a file holds several, two records of one task and depth are refused, and multimodal records are not paired.
- **Scoring a continuation.** HellaSwag, ARC and Winogrande score each continuation after its context the way lm-evaluation-harness does: context and ending are encoded as one text, without the special tokens a tokenizer adds by itself, and the ending's tokens are those after the context's own encoding (`continuation_pair` in `bench/text/tasks.py`). Encoded on its own, an ending can start with a token that is not its own: Nanbeige's tokenizer adds `<|im_start|>` as a BOS, and IQuest's SentencePiece tokenizer adds a word-start piece. A token that merges across the boundary is scored with the ending. MMLU reads the letters' log-probabilities at the prompt's last token, so each letter must be one token after the prompt, and a different one; a tokenizer for which that does not hold is refused.
- Log-likelihoods come from the engine's own forward at the requested depth (`Scorer` in `bench/engines/ours.py`). Its batches take at most the request rows that are free (`--max-running` sizes the request table) and the KV pool's tokens; a sequence that does not fit the context window is refused before anything is allocated. The baselines run at the checkpoint's default depth only (`--depths` is refused) and compute log-likelihoods from prompt log-probabilities (vLLM's `prompt_logprobs`, SGLang's `input_token_logprobs`). Their text prompts are encoded with the same tokenizer as ours.
- A task is an entry of `bench/registry.py` with a function in `bench/text/tasks.py` that takes the engine view and returns its metrics.

#### Code generation

`humaneval` and `mbpp` evaluate a base model as evalplus does (`evalplus.evaluate --greedy --force-base-prompt`; evalplus 0.3.1 with HumanEval+ v0.1.10, 164 tasks, and MBPP+ v0.2.0, 378 tasks). The solutions are generated through the engine at each depth and scored by evalplus itself, in an interpreter of its own (`--evalplus PYTHON`: any virtual environment with `pip install evalplus`; SimpleLoop's environment does not need it). evalplus runs offline on the dataset files under `--data-dir` (`HumanEvalPlus-v0.1.10.jsonl` and `MbppPlus-v0.2.0.jsonl` as evalplus caches them, or the releases' `.jsonl.gz`), the same files the prompts are built from:

```bash
python -m simpleloop.bench text accuracy MODEL_DIR --data-dir DATA/evalplus --tasks humaneval,mbpp \
    --evalplus EVALPLUS_ENV/bin/python --per-item --out results.json
```

- **Generation** (`bench/text/codegen.py`): the task's prompt stripped, plus `"\n"` (HumanEval: the function's signature and docstring; MBPP+: a docstring with the problem and one of its asserts); greedy, at most 768 new tokens; the text decoded without special tokens and cut at the first of evalplus's stop strings for a direct completion (`<|endoftext|>`, `</s>`, `\nif __name__`, `\ndef main(`, `\nprint(`, and for HumanEval `\ndef `, `\nclass `, `\nimport `, `\nfrom `, `\nassert `, for MBPP `\n"""`, `\nassert`), tabs as four spaces. The engine has no stop strings: it generates to the EOS token or the token budget and the text is cut afterwards, which gives the same greedy text. The solution is the prompt and the completion.
- `humaneval_chat` and `mbpp_chat` use evalplus's prompt for a model with a chat template (its default without `--force-base-prompt`): an instruction and the task in a user turn and the assistant turn opened up to `` ```python ``; the text is also cut at `` \n```\n `` and the solution is the completion alone.
- `--chat-template FILE` renders the chat tasks with a Jinja template file instead of the tokenizer's own (a checkpoint's tokenizer may come without one). evalplus's chat prompt writes the start of the assistant's answer itself and renders it as a finished assistant turn, so the template's generation prompt is never used: Dory1.0-4B's official template gives `<think></think>` before the answer whether its thinking switch is on or off. `--code-sampling n=64,temperature=0.6,top_p=0.95,max_new_tokens=512` draws n solutions per task instead of one greedy solution of at most 768 tokens; `pass@1` is then the mean share of passing samples per task, averaged over the tasks, and `--per-item` keeps each task's number of passing samples (`items_passes`, `items_passes_plus`) instead of the 0 / 1 strings.
- `--code-protocol adlr` (`humaneval` only) follows NVIDIA ADLR's `adlr_humaneval` tasks of NVIDIA's lm-evaluation-harness fork (nvidia-lm-eval 26.3), the Dory paper's HumanEval: the prompt as it is (not stripped), no stop string but `</s>` (a completion runs to the EOS token or the token budget), tabs kept, and the prompt with the whole completion sanitized; that task also runs the original HumanEval tests through `code_eval` instead of evalplus's base tests. With `--code-sampling n=64,temperature=0.6,top_p=0.95,max_new_tokens=512` it is the paper's setting.
- **Scoring**: evalplus's sanitizer (the imports and the definitions the entry point reaches, from the longest part of the text that parses), then `evalplus.evaluate` on the sanitized solutions. Every solution runs in a process of its own under evalplus's reliability guard (4 GiB of address space, destructive `os` calls disabled), each test with a time limit of max(1 s, 4 x the reference solution's time measured on the same machine), with one worker process per CPU the runner may use. `pass@1` is the share of tasks whose solution passes the original tests (HumanEval, MBPP), `pass@1_plus` the share that passes those and evalplus's added tests (HumanEval+, MBPP+); `items` / `items_plus` hold each task's result. The raw and sanitized solutions and evalplus's results file are written to `--code-dir` (default: the directory of `--out`) as `<task>_d<depth>.*`.
- The generated code is executed: run these tasks on a compute node, not on a shared machine.
- **Which prompt.** evalplus uses the base prompt only for a tokenizer without a chat template (or with `--force-base-prompt`). Ouro's tokenizer has one, so evalplus's default run of Ouro-1.4B is `humaneval_chat` / `mbpp_chat`, and that is what the Ouro paper's base-model numbers match (arXiv 2510.25741, Table 7: 74.40 / 67.40 / 73.00 / 62.70). Through SimpleLoop at depth 4 on a B200: 71.34 / 66.46 / 73.28 / 60.85 (HumanEval, HumanEval+, MBPP, MBPP+), each within about one standard error (HumanEval: 3.5 points, MBPP: 2.3). The raw base prompt gives HumanEval 1.2: the model answers the bare function as a chat turn (a closing code fence and an explanation, or a new `def`) instead of continuing its body. Greedy text depends on the kernels: with one request at a time instead of batches of up to 256, 34 of the 164 HumanEval solutions read differently and two of them flip (70.12).
- evalplus 0.3.1 (PyPI) never passes HumanEval/32 (its `find_zero` oracle skips counting the test), so no model scores above 163/164 there; the evalplus repository (0.4 development versions) has the fix and a minimum time limit of 4 s instead of 1 s. Both read the same solutions: `--evalplus` takes either interpreter.

## Multimodal

### Multimodal speed

#### Fixed image batches

`multimodal speed images` (`scripts/bench_images.py`) is the throughput protocol with images: B chat prompts with one image each (from `--images DIR`, as stored or resized to `--size WxH`) and one of six questions, greedy, `ignore_eos`, `--output-len` tokens. One untimed warm-up, the faster of two prefill-only runs (decoding nothing: preprocessing, the vision encoder and the prompts' prefill), then a full run. Every run gets images it has not seen before, so no cache of decoded images, encoder outputs or KV can serve them: prefix caching is off in both engines and vLLM's processor cache is off. The runs of one batch size take the same image files in new pixels (a flip and a shift), so the prefill-only and full runs have the same prompt tokens even when the photos are stored at different sizes; the record has both runs' counts (`prompt_tokens`, `prompt_tokens_full`). Images are handed over decoded (uint8 arrays to SimpleLoop, PIL images to vLLM), so neither engine pays for decoding the files.

```bash
python -m simpleloop.bench multimodal speed images MODEL_DIR --images DIR --batch-sizes 1,8,32 --output-len 128
python -m simpleloop.bench multimodal speed images MODEL_DIR --images DIR --engine vllm
```

It reports prefill prompts/s and tok/s (prompt tokens include the image's), decode tok/s with the inter-token latency, and output tok/s. Decode is null when there is no decode step, when the full run was not slower than the prefill-only one, or when the two runs' prompt tokens differ.

#### Image chat over HTTP

`multimodal speed http` (`scripts/bench_http.py --images DIR`) runs the HTTP suite with chat completions instead of token prompts: one user message with an image from DIR (an `image_url` holding a JPEG data URL, resized to `--image-size` when given, each request its own image while DIR has enough) and a question; the output lengths are those of the workload. Each server renders the chat template and decodes and expands the image itself.

```bash
python -m simpleloop.bench multimodal speed http --base-url http://127.0.0.1:30000 --images DIR --mode online \
    --num-prompts 256 --request-rate 8 --output-len 256 --range-ratio 0.5
```

### Multimodal accuracy

`multimodal accuracy` scores public image benchmarks through an engine: SimpleLoop or vLLM (`--engine vllm`).

```bash
# once, on a machine with internet access (public datasets, no token is read or stored; reading parquet needs pyarrow)
python -m simpleloop.bench data prepare mmmu --download --src DATA/MMMU --out DATA/bench
python -m simpleloop.bench data prepare chartqa --download --src DATA/ChartQA --out DATA/bench
# then
python -m simpleloop.bench multimodal accuracy MODEL_DIR --data-dir DATA/bench --tasks mmmu [--engine vllm] \
    [--limit 100] [--max-images 1] [--max-new-tokens 8192] [--chat-kwargs '{"reasoning_effort": "none"}']
```

`data prepare` converts the downloaded parquet files into `DIR/<task>/items.jsonl` plus the images' bytes as stored (never re-encoded), which every engine's environment reads with the standard library. An image file is named after its item and a digest of its bytes, so preparing a dataset again into the same directory pairs every item with this preparation's image, never with an older version's file of the same name.

| Task | Data | Prompt | Metric and rule |
|---|---|---|---|
| `mmmu` | `MMMU/MMMU` validation: 900 college-level questions over 30 subjects with diagrams, charts, tables and photos (847 multiple choice, 53 open; 857 with one image) | the MMMU authors' own: the question, then for multiple choice `(A) option` lines and "Answer with the option's letter from the given choices directly.", for open questions "Answer the question using a single word or phrase." | `acc` by MMMU's rule-based parsing. Multiple choice: the letter in parentheses, else the bare letter, else (for answers over five words) the option text, whichever is named last; when none is found, the official rule picks a random letter, here seeded by the item's id (counted as `unparsed`). Open: an answer is correct when a number or key phrase parsed from it matches a reference (numbers rounded to two decimals, text contained in it) |
| `chartqa` | `HuggingFaceM4/ChartQA` test: 2500 questions about charts (1250 human-written, 1250 generated) | the question, then "Answer the question with a single word." | `relaxed_acc`: a numeric answer within 5% of the reference (a trailing `%` divides by 100), any other answer equal to it ignoring case. The records add `relaxed_acc_bare`, the same rule after an answer made of a number and `%` or a unit ("23%", "37 million") is cut to the number: the references are bare numbers, and the official rule counts such answers wrong |

- **Prompts.** Each item is one user turn through the checkpoint's chat template: its images first, one image part each, then the task's prompt. Both engines get the same token prompt and the same image files: SimpleLoop the encoded bytes, which it decodes as its server does; vLLM PIL images of the same bytes, which its processor converts. `--chat-kwargs` passes variables to the chat template (Inkling 2: `reasoning_effort`, default 0.9).
- **Answers.** Decoding is greedy up to `--max-new-tokens` or the end-of-turn token. Only the final answer is scored: a reasoning model's thinking (Inkling 2's `<|content_thinking|>` part, `<think>...</think>`) is dropped, and an output cut off inside its thinking has no answer (counted as `no_answer`; raise `--max-new-tokens` or lower the effort when it is not small).
- **Subsets.** `--max-images N` keeps the items with at most N images (default 1). `--limit N` takes a seeded random subset of N of them (`--seed`, default 0), the same for every engine. The record states the subset; quote the full split for headline numbers.
- **Output.** One `EVAL` line and one record per task: the score, `n`, `correct`, `no_answer`, `unparsed`, the score per question type (MMMU) or source (ChartQA), the prompt tokens (each image's included, as the engine counted them) and output tokens per item, and with `--per-item` each item's correctness. `--items-out FILE` appends every item's prompt length, raw output and verdict. The report gives each decoding setting (`--chat-kwargs`, `--max-new-tokens`) its own row.
- MMMU is the standard headline benchmark for vision-language models, and most of its items carry one image, which suits Inkling 2 Mini. ChartQA tests reading values off charts, with short answers. Other tasks plug in as `bench/registry.py` entries with a prompt and a scoring function in `bench/multimodal/tasks.py` and a converter in `bench/multimodal/data.py`.

## Profiling a decode step

| Script | What it measures |
|---|---|
| `scripts/profile_decode.py MODEL_DIR` | SimpleLoop: GPU busy time vs. wall time, kernel count, and the top ops of a decode step |
| `scripts/profile_compare/prof_ours.py MODEL_DIR` | SimpleLoop's decode step as benchmarked (CUDA graphs): wall vs. kernel time by category. It steps the engine until every prefill is done, then profiles a window of decode steps with `torch.profiler` |
| `scripts/profile_compare/prof_vllm.py MODEL_DIR` | the same for vLLM, with the engine core in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) so the profiler sees its kernels |
| `scripts/profile_compare/kernel_table.py FILE ...` | every kernel of a profiled step, from the JSON lines that `prof_ours.py` / `prof_vllm.py` write with `--json-out FILE`: launches per step, critical-path and span time, ranked; `--seq N` prints one step's first N kernels in launch order (to count the kernels of a layer visit) |
| `scripts/profile_compare/prof_sglang.py MODEL_DIR --trace-dir DIR` | the same for SGLang, from its own profiler traces: the decode step is (generate 1 + N tokens − generate 1) / N |

The three `prof_*` scripts share one kernel categorization (`prof_common.py`): attention, GEMM, KV write, norms, RoPE, and so on. That makes their reports directly comparable.

**Exclusive time.** Under programmatic dependent launch, a kernel starts early and waits for its predecessor, so its span includes its predecessor's time. `prof_common.exclusive_times` reports each kernel's exclusive (critical-path) time instead: the part of its span not overlapped by the kernels before it. Rank optimization targets by exclusive time.

## On a cluster

Each baseline's Python runs the scripts from its own environment, and the scripts put their own repository first on `sys.path`, so no `PYTHONPATH` is needed for them. Compute nodes are often offline: prepare prompt files and datasets on a login node.
