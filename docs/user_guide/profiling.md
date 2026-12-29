# Profiling and automatic settings

Many of the engine's defaults depend on the machine: whether a fresh prompt runs on a stream of its own beside the decode steps, how the queue drains a burst, how many requests decode at once, how much memory the KV pool takes. They were tuned by hand on H200 and B200. On another GPU, under another load or for another goal, other values can serve better. One command profiles the machine and measures them for a model:

```bash
python -m simpleloop.profile                                         # the hardware profile
python -m simpleloop.profile /models/Nanbeige4.2-3B --goal latency   # + the model's settings for this machine
```

What the search chooses is kept in the engine's cache. From then on, every `Engine` and every [HTTP server](http_server.md) for that model on that machine uses it, with no flag to pass. The start-up log says which settings were measured and what the measurement found.

## The hardware profile

`python -m simpleloop.profile` measures, in about 5 seconds per GPU (a second more per GPU pair):

| What | How |
|---|---|
| GPU model, compute capability, SMs, memory, L2 | CUDA device properties |
| SM clock (now, maximum), power limit and its range, PCIe link, NVLinks, other processes on the GPU, an MPS share | NVML |
| HBM bandwidth | a 4 GiB read (a sum) and a 2 GiB copy (read + write), against the peak from the memory clock and bus width |
| Dense GEMM throughput | 8192³ in bf16, fp8 (compute capability 8.9 or newer) and NVFP4 (10.0 or newer); bf16 also held for `--sustain` seconds (default 3), with the SM clock and power sampled meanwhile: compute-bound phases run at the power cap |
| Launch costs | the host's time per eager kernel launched from Python, the device's time per kernel inside a CUDA graph, the host's time per graph replay, a launch + synchronize round trip, a 64-value read-back, interpreter speed |
| Several GPUs | per pair: NVLink or PCIe, peer access, copy bandwidth one way and both ways at once, a small copy's latency; whether the GPUs can share a multicast object (what [tensor parallelism](multi_gpu.md)'s multicast all-reduce needs) |

The report ends with this machine against the two the defaults were tuned on: the ratios of compute, bandwidth and launch cost, and whether it counts as one of them (same compute capability and SM count, compute and bandwidth within 15%). B200, one GPU:

```text
Hardware profile (measured, measured 2026-12-09 12:49:02 on gpu-node-01, 4.9 s)
GPU       NVIDIA B200 x2  (compute capability 10.0, 148 SMs)
memory    178.3 GiB (177.7 free), L2 126.5 MiB, peak 7.67 TB/s
clocks    SM 1965 MHz now, 1965 max; memory 3996 MHz
power     limit 1000 W (default 1000, range 200-1000 W)
driver    595.91.07, PCIe gen5 x16, NVLinks 18, other processes on the GPU: 0
host      INTEL(R) XEON(R) PLATINUM 8570, 24 of 112 cores, load [18.0, 13.7, 6.7]

Measured (device 0)
  HBM bandwidth     read 6.19 TB/s, copy (read + write) 6.63 TB/s  (81% of peak)
  GEMM 8192^3       bf16 1594 TFLOPS, held 1333 (SM clock 1132 MHz, 1004 W)
                    fp8 3226 TFLOPS
                    fp4 6325 TFLOPS
  launch            5.48 us host per eager kernel, 1.316 us per kernel in a graph, 3.27 us host per graph replay
  host              12.4 us launch + sync, 24.8 us read-back of 64 values, 34.1 us per 1k interpreter steps

Several GPUs (2)
  0 <-> 1  NVLink, peer access yes, 733 / 732 GB/s one way, 1223 GB/s both, small copy 15.5 us
  multicast objects: yes

Against the machines the defaults were tuned on
  B200: bf16_tflops x1.02, bf16_sustained_tflops x1.0, copy_gb_s x1.0, read_gb_s x1.0, host_launch_us x1.05, graph_kernel_us x0.94
  counts as a B200: the rules were measured on this kind of machine
```

An H200 node with its power limit set to 600 W (default 700) shows it in the `power` line, and its GEMM held at 617 TFLOPS against 736 in a burst; a B200 limited to a quarter of its SMs through MPS reports 36 SMs, bf16 ×0.35 and HBM reads ×0.33 of a B200, and "not a reference machine".

The profile is measured once per machine and kept in the cache: its key is the kernel cache's identity (every GPU's model, compute capability, SM count, memory and MPS share, the driver, the CUDA runtime and the library versions). `--refresh` measures again; `--json` prints it as JSON.

## The settings search

`python -m simpleloop.profile MODEL --goal GOAL` runs the hardware profile (from the cache when it is there), then measures the model's settings on this machine through the engine itself: real requests through the scheduler and the CUDA graphs, as the HTTP server runs them. Short benchmarks of parts of the engine (a bare prefill beside decode steps, forwards without the scheduler) did not predict the engine's behaviour when that was tried, so the search does not use them.

**Goals** (`--goal`):

| Goal | Workload | Score |
|---|---|---|
| `throughput` | an offline backlog: 768 (quick) or 1024 (thorough) requests submitted at once, at least three times the running bound | output tokens per second |
| `latency` | an online load: Poisson arrivals at `--rate` requests per second, by default 60% of the capacity the default engine measures on this machine, for about 15 (quick) or 20 (thorough) seconds | TTFT p50 and p90, ITL p50 and p99, end-to-end p50, equally weighted (a load of several depths: each depth's, [below](#loads-of-several-depths)) |
| `balanced` (default) | both | the mean of the two |

Prompts are random tokens of `--input-len` (default 1024) with `--output-len` new tokens (default 256), or real token prompts from `--prompts-file` ([`scripts/make_prompts_file.py`](../developer_guide/benchmarking.md)); `--range-ratio` below 1 makes lengths vary. Describe your real load with these flags; the choice depends on it. The offline backlog is queued as one `Engine.generate` call queues its requests (by `batch_order`). Every run starts with the prefix cache emptied: random prompts never hit each other, but left in the cache they slowed later runs (a TML engine's offline runs by 4–10%), noise a choice would have had to beat.

**Modes**: `--quick` (the default) takes a few minutes per model; `--thorough` takes about 10–15 and tries more values and stages, each twice, and confirms twice. A search that is interrupted resumes where it stopped when run again with the same arguments (`--restart` starts afresh); a stage whose engine has changed since (a confirmation of other values, a stage built on the carry engine) is measured again rather than continued. Its journal records what the measurements belong to besides the arguments: the model's config and tokenizer files (by content) and weight files (by name and size), the prompts file's content, and the GPU, driver, libraries and engine build. If any of them changed under the same paths (a model replaced in place, an edited prompts file, a `--work-dir` reused on another machine), the search says what differs and starts afresh instead of keeping the old numbers as this model's or this machine's.

**What it measures**, pruned by the hardware profile and by what each stage finds:

| Setting | When | How |
|---|---|---|
| Queue rules of the prefill layout in use: `prefill_side_max_running`, `prefill_interleave_waiting`, `prefill_drain_tokens`, `prefill_side_gate` (side stream); `prefill_mixed_max_running`, `prefill_mixed_burst`, `prefill_mixed_tokens` (mixed steps) | latency, balanced | inside the default engine, alternating with its own values |
| `chunked_prefill_size` | throughput, balanced; quick mode only where the rule is a close call (H200-class GPUs) or the machine is not a reference one | inside the default engine (not for KV layouts with windowed families) |
| `max_running_requests` (and `cuda_graph_max_bs` with it) | throughput, balanced | a larger bound where the KV pool holds that many requests of the workload (an engine with graphs for it, its runs at 256 and above alternating); a smaller one where it does not |
| `mem_fraction_static` | throughput, balanced | only where the chosen bound is limited by KV (fewer requests ran at once than it allows, or some were retracted) and the layout has no windowed KV pools: the largest fraction (at most 0.95) that leaves 4 GiB free at the default engine's measured peak, kept only if it then runs with 2 GiB or more left |
| Prefill layout: `prefill_side_stream`, `prefill_mixed_step` | latency, balanced; quick mode only on a machine that is not a reference one, or for models with state slots (their side stream, which the rules' A/Bs never measured) | an engine with the other layout (and its queue rules) against the default one; for models with state slots (Inkling 2 Mini) the side stream, which they use only when asked for |
| `prefill_refill_min` | thorough, throughput | inside the default engine |
| `depth_schedule` | a load of several depths (`--depths`) on a model with stage steps (one GPU, Inkling 2 / TML-d24-varloop-research), whose default engine runs sync steps; not where the caller fixed `depth_schedule` or `stage_boundaries` | an engine with `depth_schedule="carry"` against the default engine, at two stage boundaries and at `"auto"` (thorough: also 3); carry is taken where any of these, measured in full (every workload of the goal, every metric, the carry engine's runs not cut short), beats the default engine by the margin across engines. The stages after it then build on carry engines, and the carry engine's own runs of the default engine's variants make the choices those variants made in the default engine (measured there with sync steps) |
| `stage_boundaries` | with `depth_schedule="carry"` chosen | those of the carry run that justified carry; where two boundaries did, `"auto"` (thorough: also 3) against two inside the carry engine |
| `batch_order` | throughput, balanced, where the requests differ in work: `--range-ratio` below 1, a prompts file, or several depths | `"longest"` against `"given"`, inside the default engine (and the carry engine) |
| `attention_backend` | thorough, on a machine that is not a reference one | an engine with the other backend |
| `prefill_chunk_graph` | thorough, one GPU, where the rule leaves it off: short prompts (a prompts file, or inputs of at most 512 tokens) or a host slow against the GPU (the profile) | an engine with [chunk graphs](cuda_graphs.md#chunk-graphs) |
| `tp_size` against `device_map` | `--gpus N` | an engine with each, over the N GPUs; tensor parallelism only where the GPUs have peer access |

A value replaces the rule's only if it beats the default by a margin (1% for throughput, 2% for latency, 1.5% balanced) and by twice the spread between the default's own runs (1.5 times that when the two ran in different engines). The values that pass are then **confirmed** together: engines with the defaults and with the new values, in fresh processes, alternating (once in quick mode, twice in thorough). Only a confirmed gain is kept; otherwise every setting keeps its rule's value. A value that passed its stage narrowly (by less than twice what it needed) or was measured in an engine built for another value (a larger running bound: its stage's engine has graphs and tables for the largest candidate) is then confirmed **on its own**, weakest first: an engine with the confirmed values without it, in a fresh process, against the engine that measured them. It stays only if it adds the whole margin there; otherwise it keeps its rule's value (with the settings that run only beside it: stage boundaries with carry), and the values confirmed beside it, or measured on top of it (everything measured on the carry engine, a memory fraction at a larger bound), are tested again against what is left. What a dropped value had set aside (carry all of the default engine's choices, measured with sync steps; another layout the base engine's queue choices) is tried again beside what is left, unless what is left holds something that sets it aside too (a queue choice of the default layout beside another layout); whatever comes back, the values confirmed beside the set before are tested again too, until nothing more changes. A test whose engine does not start, ends early or misses a metric is no evidence against a value: it stays on what was measured before, and the record says it was not measured on its own. What is left must still pass the confirmation against the defaults by its own engines. That costs one engine per such value and confirmation round, none where it was the only change (its confirmation is that test), and a few more where something is dropped. A throughput search on TML-d24-varloop-research had kept a running bound of 384 taken at +5.9% against +5.8% needed, on the strength of carry's +43% (on its own: -2.5 to +2.9% on held-out loads). A confirmation counts only when every round ran in full: an engine that does not start, runs that end early, or a workload of the goal without its metrics (the offline output rate; the online latencies, the same ones on both sides) leaves the defaults, and the summary names the round and the reason. (Screening counts a workload a variant was not measured on as no change; the decision that changes a setting does not.) Exactness is never in question: the search only chooses between paths that compute the same results within the engine's tests, and never touches numerics (`swiglu_math`, `expert_precision`). The depth schedule and an offline call's order change which requests share a step, as the queue rules do; requests that sample (`temperature > 0`) draw other values with `depth_schedule="carry"` (a draw per token boundary).

At the end it prints each setting with its default, its value and the numbers behind it, and how many changed. The first line says how long the search measured and how much of that went to starting its engines (most of a quick search: an engine starts in a minute or more; the first one on a machine also reads the weights from disk, compiles kernels and times GEMM shapes, which later starts take from the caches), for example `Settings for TML-d24-varloop-research, goal latency (quick search, 6.5 min of measurement, 3.3 of them starting 3 engines)`. The example below is from a search made before the line gave that share:

```text
Settings for Dory1.0-4B-BF16, goal latency (quick search, 3.2 min of measurement)
   prefill_drain_tokens        4096     (default 4096): kept 4096: alternatives 8192 -1.1%, needed +2.0%
   prefill_interleave_waiting  4        (default 4): kept 4: alternatives 2 +0.9%, needed +2.0%
 * prefill_side_max_running    64       (default 32): 64 (default 32): +3.9% latency score in one engine, needed +2.0%
     (TTFT P50 18.8 vs 19.0 ms, TTFT P90 33.2 vs 37.1 ms, ITL P50 6.5 vs 6.4 ms, ITL P99 18.7 vs 18.8 ms,
     e2e P50 2049.3 vs 2211.8 ms); confirmed +3.4% in fresh engines
1 of 3 settings changed (*). prefill_side_max_running=64: +3.4% latency score against the defaults, confirmed
Kept in ~/.cache/simpleloop/settings-077704c494b34219.json: engines and the HTTP server for this model on this
machine take its changes (SIMPLELOOP_TUNED=0 to ignore).
```

### Loads of several depths

`--depths 1,1,1,1,5` gives the requests depths (`num_loops`) in these proportions: four of five at depth 1, one at 5, exactly as far as the request count allows, in an order each run's seed picks (lengths and arrival times stay those of the same run without depths). Without it every request runs at the model's default depth. The engines have to serve the deepest: give `--set max_loops=N` (the result then applies to engines started with that `max_loops`, which is part of its key). A `--set max_loops` below the deepest depth is refused before any engine starts; without one, a search whose default engine cannot serve the depths stops once that engine has started, and says which `max_loops` it needs.

With several depths:

- **The latency score is taken per depth**: each depth's TTFT p50 and p90, time per output token p50, ITL p99 and end-to-end p50, each combined over the depths as a geometric mean weighted by the depth's share of the requests. A depth that lacks a metric (none of its requests got a token) leaves the combined metric missing, not the mean of the other depths: a run that starved its deep requests scores no better than one that served them, and fails a confirmation. Percentiles over all requests would mostly measure the most common depth. Time per output token (a request's time from its first token to its last, per token after the first) stands in for ITL p50: a [stage step](loop_depth.md#mixed-stage-steps-depth_schedule) commits a shallow request's tokens a few at a time, so most of its gaps are 0 and their median says nothing of its speed; ITL p99 still sees the gaps between such commits. A load of one depth is scored as before.
- **The online rate** is set from the capacity of the default engine on the same depths.
- **The search also measures** the depth schedule (on models with stage steps) and the order of an offline call (the table above).

## How engines use it

The result is kept in the cache directory (`SIMPLELOOP_CACHE_DIR`, default `~/.cache/simpleloop`), in the file of measured settings. That file is named by the GPU, driver, library versions and the engine's source, so a result is never applied on another machine or by another build. Within it, the result is keyed by the model's config and by the arguments that shape its computation (dtype, loop depth, KV policy, expert precision, the parallel layout, speculative decoding, the features turned off, an explicit `max_total_tokens`, and for an engine started with `depth_schedule="carry"` the schedule and its `stage_*` options), and by every argument the search was given with `--set`: those are held fixed during the search (no stage or variant changes them) and the result applies only to engines started with the same values. What the result holds is **the changes the search confirmed**, with the settings they depend on; what it kept stays with its rule, or with an earlier `scripts/measure_settings.py` measurement (the search's engines run with those measurements, so its baseline is what the engine does without the search). An engine started for the same model with the same such arguments uses it:

- **for every argument the caller did not give.** An explicit argument always wins: the keyword arguments given to `Engine`, the flags given to the HTTP launcher (`--max-running-requests 64` keeps 64), or, for a `ServerArgs` built by hand, the fields that differ from their defaults. Settings that go together are filled together: the decode graphs' bound and the refill gate only with the running bound they were measured at, the page size only with its attention backend and the other way round, the stage boundaries only with the depth schedule, and a running bound not for a caller's own `mem_fraction_static` (the bound was chosen for the search's KV pool);
- **with the numbers in the start-up log** and in `Engine.settings`: each such setting is reported as `measured`, with what the search found, and a `settings_search` entry names the search:

```text
settings (value, who decided):
  prefill_side_stream       on         rule: compute capability 10.0 >= 10.0
  ...
  prefill_side_max_running  64         measured: 64 (default 32): +3.9% latency score in one engine, needed +2.0% (...); confirmed +3.4% in fresh engines
  settings_search           latency    measured: quick search 2026-12-09 09:35:11, 3.2 min: prefill_side_max_running=64: +3.4% latency score against the defaults, confirmed
```

- **the depth schedule with what was measured with it**: a search of a default engine (sync steps) that chose `depth_schedule="carry"` keeps it under the default engine's key, with the other changes it confirmed, measured in carry engines (stage boundaries, an offline call's order, queue rules). An engine whose caller set `depth_schedule` or an option stage steps depend on (`stage_boundaries`, `stage_side_stream`, `stage_side_sms`, `page_size`, `attention_backend`) explicitly (as in the first point: a keyword argument or flag, `"sync"` included) takes nothing of such a result: those options with carry were not measured, and some (other page sizes) stop carry from starting. An option the search itself held fixed with `--set` (say `--set page_size=1`) is the exception: the result is for engines started with that value, so passing it is what makes the result apply;
- **for one goal at a time**: the most recent search's, or the goal named by `SIMPLELOOP_TUNED_GOAL` when several were searched;
- **never when it cannot help**: no result, another key, a malformed or unreadable record, `SIMPLELOOP_TUNED=0` or `SIMPLELOOP_MEASURED=0` all leave the rules in charge, as without a search. With several GPUs (`--gpus N`) the search reports whether tensor parallelism or the layer split serves better; the result applies to engines started with that layout (`--tp-size N` or `--device-map auto:N`).

`python -m simpleloop.profile MODEL --show` prints what is kept for a model on this machine, and the numbers behind the settings the search kept at their rules. Without a cache directory (`SIMPLELOOP_CACHE_DIR=off`) nothing is kept for engines; the search's journal is then in `<temp dir>/simpleloop-search/`, one directory per model, goal, mode and arguments, so it still resumes.

## What it found

On B200 and H200, with held-out loads on the same node ([details](../design/autotuning.md#what-it-found-round-8)):

- an offline backlog of a small model gains from a larger running bound (Nanbeige: B200 384, held-out +2.5% to +7.6%; H200 512, +1.8% to +6.8%);
- Dory's online load on B200 gains from a higher side-stream bound (64: +4.5% to +5.3% on fixed lengths and a higher rate, level on variable lengths and real text);
- a B200 limited to a quarter of its SMs takes a shallower interleave (`prefill_interleave_waiting` 2: +0.7% to +2.8%), which the full B200 does not;
- where the rules were already right (Nanbeige's online load on both GPUs, including the side stream on B200 against mixed steps; Dory's backlog on both GPUs, where larger bounds only add retractions; Inkling 2 Mini's online load on B200), the search kept them;
- with two NVLink-connected B200s, tensor parallelism beat the layer split on every held-out load (end to end 1.06 against 1.82 s on fixed lengths).

On TML-d24-varloop-research with loads of several depths (one B200, `--set max_loops=5`; [details](../design/autotuning.md#what-it-found-round-20)):

- an offline backlog of mostly shallow requests (`--depths 1,1,1,1,5`, prompts of 64–1024 tokens, 32–512 output tokens) takes `depth_schedule="carry"`, `stage_boundaries="auto"` and `batch_order="longest"`: confirmed +43.9% (12878 against 8303 output tok/s), held-out +24.7% to +54.1%;
- online loads take carry too: depths 1–5 evenly with `prefill_interleave_waiting` 2 (confirmed +13.9%, held-out +3.9% to +17.5%), mostly shallow requests with automatic boundaries and `prefill_mixed_burst` 2 (confirmed +33.0%, held-out +9.0% to +37.4%). Carry costs TTFT p50 10–20% in every latency run; time per token and end-to-end time more than make up for it;
- a load of one depth runs no schedule stage, and the search kept the defaults.

A quick search took 2–8 minutes, a thorough one 15; on TML with a load of several depths 16.1–16.5 minutes of measurement (its first engine starts in about 390 s, the later ones in 62–82 s).
