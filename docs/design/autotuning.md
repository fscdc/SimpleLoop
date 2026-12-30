# Settings for the machine

Many of the engine's defaults depend on the GPU: which attention backend, whether a prompt may run beside the decode steps, how many tokens a prefill forward takes, which kernel a decode-size GEMM uses. They were tuned by hand on H200 and B200, and a GPU nobody tuned for (an H20 has a seventh of an H200's compute and most of its bandwidth) would want other trade-offs. Three pieces handle this:

- **A registry** (`simpleloop/config/settings.py`) lists every machine-dependent default in one place: its rule today, what decides it, and the measurement behind it or the one that could replace it. Each engine records who decided each setting and prints it at start-up.
- **A kernel cache** (`simpleloop/tuning/cache.py`) keeps what the engine measures about the machine across starts: the decode-size GEMM kernels it times at first use, and measured settings. A later start skips the timing.
- **Measured settings** replace a rule by GPU type with a measurement of this machine, where round 3 found that the best value flips between GPUs: side-stream prefill and the tokens per prefill forward. `scripts/measure_settings.py` measures them (minutes, once per machine and model); every later start uses them.
- **A hardware profile and a settings search** (`python -m simpleloop.profile [MODEL --goal ...]`, [user guide](../user_guide/profiling.md)): the profile measures the GPU, the host and the GPUs' links in seconds; the search measures a model's machine-dependent settings for a goal through the engine, pruned by the profile, confirms them against the defaults and keeps them for every later engine ([below](#the-settings-search)).

## The registry

| Setting | Switch | Default rule | Decided by | Measurement |
|---|---|---|---|---|
| `attention_backend` | `attention_backend` | the model's own attention (Inkling 2 Mini: `rel_bias`); else trtllm where FlashInfer has the trtllm-gen kernels (compute capability 10), FlashInfer on other CUDA GPUs, `torch_native` elsewhere | installed libraries, compute capability | decode and prefill graphs per backend (B200: trtllm-gen 11–13% ahead of FlashInfer; H200: FlashInfer 9.8% ahead of FA3); minutes, not taken |
| `page_size` | `page_size` | 64 tokens for trtllm, 1 for the others | the backend | B200: 32 / 64 / 128 within 1% |
| `chunked_prefill_size` | `chunked_prefill_size` | 8192 for KV layouts with windowed families (their pools are sized for two forwards), except the model's own size (`windowed_chunk_tokens`, Inkling 2 Mini 16384) from compute capability 9.0 where its state rows are checkpointed (`state_checkpoint_stride`); else the measured size; else 16384 from compute capability 10.0, 8192 below | KV layout, measurement, compute capability | the scheduler's prefill of 64 × 1024-token prompts with 8192- and 16384-token forwards, alternating in one engine ([below](#measured-settings)). H200: 16384 measured 0.8% faster for Nanbeige (6 of 6 rounds), yet the rule below compute capability 10 stays 8192: +0.8% on one model is inside what other changes move, backlog and chunk scheduling are being reworked, and a machine where the script finds 16384 better takes it through the measured path |
| `prefill_side_stream` | `prefill_side_stream` | off with a layer split or tensor parallelism; else the measured value; else on from compute capability 10.0. The scheduler cannot use it with speculative decoding, without overlap scheduling or prefill graphs, or with `enable_mixed_chunk`; for models with state slots only when asked for (`True`) | features in use, measurement, compute capability | an online load with and without it, alternating ([below](#measured-settings)) |
| `stage_side_stream` | `stage_side_stream` | with `depth_schedule="carry"` (and stage steps: `stage_boundaries` and `max_loops` other than 1, else the schedule becomes `"sync"`): on where the stage graphs run (CUDA graphs on a CUDA device); off otherwise | the features in use (CUDA graphs, the schedule) | fixed batches and an online load of depths 1–5 with and without it (TML-d24-varloop-research, B200; the numbers: [mixed-stage steps](../user_guide/loop_depth.md#mixed-stage-steps-depth_schedule)) |
| `prefill_mixed_step` | `prefill_mixed_step` | mixed graphs from compute capability 9 where the scheduler does not use the side stream (H200: every model; B200: models with state slots); with a layer split or tensor parallelism only on request; never with speculative decoding, no overlap scheduling or `enable_mixed_chunk` | compute capability, the side-stream decision, features | online A/Bs per GPU; the earlier 3–4% cost of captured mixed graphs on H200 was a launch-latency state from eager warm-ups on another stream, now avoided ([CUDA graphs](../user_guide/cuda_graphs.md#mixed-graphs)) |
| `prefill_split_loops` | `prefill_split_loops` | on with tensor parallelism, off on one GPU and for models with state slots; never with a layer split, without CUDA or prefill graphs, with speculative decoding, without overlap scheduling, with `enable_mixed_chunk`, for a model of one loop or one that takes images, or beside the side stream | the features in use (the number of devices) | online A/Bs of IQuest-40B TP=2 at 2 and 4 requests/s against SGLang 0.5.23 and vLLM 0.34 (round 14: ITL p99 95 -> 59 ms at 2 requests/s, TTFT p50 86 -> 105 ms, outputs bit for bit) | `config/settings.py` `resolve_split_loops` |
| `prefill_queue_rules` | `prefill_interleave_waiting`, `prefill_drain_tokens`, `prefill_mixed_burst`, `prefill_mixed_tokens` | compute capability 9 (H200): 2 / 4096 / 2 / 896 (chunks outside a burst); elsewhere 4 / 4096 / 0 / whole prompts | compute capability (where no side stream takes prompts beside the decode steps) | online A/Bs of the H200 cells (round 4); B200 keeps the values it was measured with |
| `swiglu_math` | `swiglu_math`, `SIMPLELOOP_SWIGLU_MATH` | `approx` on compute capability 9 and 10, `exact` elsewhere | numerics, validated per architecture | none: a numerics class is the user's choice, never a tuner's |
| `cuda_graph_max_bs` | `cuda_graph_max_bs` | `max_running_requests` (256 at most with speculative decoding); graphs for 1, 2, 4, 8, then every 8 | the running bound | a step past the largest graph runs eagerly (B200, TML at a bound of 512 with graphs up to 256, up to 294 running: 1.9× the time with `sync`, 2.6–3.2× with stage steps); the graphs above 256 cost start-up time and memory (+12–20 s, 1.4–2.2 GiB) |
| `max_running_requests` | `max_running_requests` (`cuda_graph_max_bs` with it) | 256 | a constant: the load and the KV pool's size decide what serves best | the [settings search](#the-settings-search), goal throughput: a larger bound where the KV pool holds that many requests of the workload, a smaller one where it does not, confirmed in fresh engines |
| `max_total_tokens` | `max_total_tokens`, `mem_fraction_static` | 0.85 of the GPU memory free after the weights | GPU memory | read at start-up |
| `prefill_refill_min` | `prefill_refill_min` | `max_running_requests // 8` from a bound of 128, else 1 | the running bound (the load) | gates 8 to 64 at a bound of 256 on B200 (round 4: 1/8 beat 1/16 offline) |
| `tensor_parallel` | `tp_size`, `tp_devices`, `device_map` | the caller's; `device_map` auto balances layers for the largest KV pool; the all-reduce runs in its own kernels where peers can write each other's memory (a one-shot Lamport kernel at decode sizes, a two-shot one from 1 MiB with 3–8 ranks at 7 CTAs per SM; `SIMPLELOOP_TP_LAMPORT`, `SIMPLELOOP_TP_PDL`, `SIMPLELOOP_TP_TWO_SHOT_MIN`, `SIMPLELOOP_TP_TWO_SHOT_CTAS`, `SIMPLELOOP_TP_FUSE`; the fused all-reduce + norm runs a row's CTAs as one cluster from 3 ranks, `SIMPLELOOP_TP_CLUSTER_MIN_RANKS`, and with more than 4 ranks from 56 rows, `SIMPLELOOP_TP_FUSE_MIN_ROWS`; where the devices share a multicast object, a multicast two-shot kernel for decode batches, with more than 4 ranks from 24 rows, `SIMPLELOOP_TP_MULTICAST`, `SIMPLELOOP_TP_MC_MIN_RANKS`, `SIMPLELOOP_TP_MC_MIN_ROWS`, `SIMPLELOOP_TP_MC_BY_ROW_MIN_RANKS`), on the host otherwise; a process with a multi-device engine keeps the GEMM choice without the cuBLASLt candidate | GPU count, peer access | all-reduce kernels against NCCL: 5.8–10.5 against 26–34 µs (round 3); the Lamport kernel about 4.5 µs per call at TP = 2 (round 4) |
| `prefill_chunk_graph` | `prefill_chunk_graph` | on with tensor parallelism over more than two ranks, and on one GPU for a model whose eager prefill is launch-bound (Inkling 2 Mini, token buckets up to 4096 on compute capability 10 and 1024 otherwise), off otherwise (not with a layer split, speculative decoding or a backend without chunk graphs) | the rank count, the model and the attention backend; the token cap by compute capability | IQuest-40B, 16 × 1024 eagerly: the rank threads' host work was 85% (TP=8) / 90% (TP=4) of the forwards' time; with [chunk graphs](../user_guide/cuda_graphs.md#chunk-graphs) prefill went from 9.2k to 39.2k tok/s at TP=8 and from 21.4k to 24.6–24.9k at TP=4. Inkling 2 Mini on B200: eager forwards 63–78 ms up to 4096 tokens, graphs 10.7 (256 tokens) to 50.1 ms (4096), 93.2 against 93.6 at 8192; H200: eager 57–62 ms up to 1024 tokens, graphs 18.3 to 43.9 ms, 73.5 against 75.8 at 2048; the cap could be measured per machine |
| `prune_final_layer` | `SIMPLELOOP_PRUNE_FINAL`, `SIMPLELOOP_PRUNE_MIN_TOKENS` | eager prefill forwards of 2048+ tokens with last-token logits run the final loop's last layer's o_proj, MLP and final norm on the LM head's rows (Nanbeige, Dory, IQuest; one CUDA device, bf16, fused kernels, no speculative decoding) | a start-up check: every kernel of the pruned layer bit-equal to the full forward's on this GPU | prefill A/B against the unpruned layer ([Final-layer pruning](../user_guide/cuda_graphs.md#final-layer-pruning)) |
| `prune_final_attention` | `SIMPLELOOP_PRUNE_ATTN` | with `prune_final_layer` on the trtllm backend (Nanbeige; `LoopCausalLM.prunes_final_attention`): that layer's attention runs the context kernel on each request's last block of 256 queries alone (every row's K/V still written) | a start-up check: the last rows bit-equal to the whole call's on this GPU | TTFT A/B, Nanbeige on B200: 32k / 128k / 256k −1.2% / −1.9% / −2.2% ([Final-layer pruning](../user_guide/cuda_graphs.md#final-layer-pruning)) |
| `prefill_gemm_algos` | `SIMPLELOOP_PREFILL_ALGOS`, `SIMPLELOOP_PREFILL_ALGOS_MIN_M` | bf16 GEMMs of 4096+ rows: the cuBLASLt algorithm listed for the weight shape, GPU and cuBLASLt version (H200 Nanbeige / IQuest, B200 Nanbeige), else cuBLAS's default; taken after its first product equals the default's bit for bit | a table measured per GPU (algorithms that do not split K: the default's bits) | every heuristic candidate against the default in loops of a second at the power cap ([Prefill GEMM algorithms](../user_guide/cuda_graphs.md#prefill-gemm-algorithms)); a sweep per machine could fill the table |
| `small_m_gemm` | `SIMPLELOOP_SMALL_M_GEMM`, `SIMPLELOOP_CUBLASLT_ALGOS`, `SIMPLELOOP_DECODE_ALGOS` | decode-size GEMMs (M ≤ 32): the fastest accurate of cuBLAS and FlashInfer's low-M kernels per shape (listed shapes whose choice is cuBLAS: a measured cuBLASLt algorithm with the default's bits, `gemm.DECODE_ALGOS`; on B200 Nanbeige's and Dory's listed shapes at 48–256 rows, measured against the choice, take theirs without timing, `gemm.UNTIMED`); on compute capability 10 also 16–256 rows with cuBLASLt's other algorithms as a candidate (a cuBLASLt pick is kept with TunableOp's result row, which a later start hands back to TunableOp) | a measurement per shape at first use, kept in the cache | graph-timed candidates ([the kernel cache](#the-kernel-cache)) |
| `triton_decode_gemm` | `SIMPLELOOP_TRITON_DECODE_GEMM` | decode-size GEMMs whose choice is cuBLAS (and H200's 33–256 rows): a Triton GEMM with cuBLAS's bits (one fp32 chain over K per output; cuBLAS's split-K factor with the partials summed in order), launched with PDL and an L2 prefetch of its first weight columns before the wait, where `decode_gemm.TABLE` lists the shape for the GPU (H200: Nanbeige4.2-3B and IQuest-40B); taken after its first product equals cuBLAS's bit for bit | a table measured per GPU (tile, stages, warps, split, prefetch) | Triton configurations bit-checked and timed against cuBLAS in CUDA graphs (fork h200-dense, `hd_tgemm.py`); a sweep per machine could fill the table |
| `sandwich_norm` | `SIMPLELOOP_SANDWICH_NORM` | Ouro's norm + add + norm as one Triton kernel up to 32 rows | a constant tuned on B200 | the limit moves with the SM count (below 16 rows at 15% of a B200's SMs): a per-shape timing could replace it |
| `silu_triton_rows` | `SIMPLELOOP_SILU_TRITON_ROWS` | SiLU × mul as a Triton kernel up to 64 rows on compute capability 9 and 10, and on 10 up to 256 rows (above 64 rows up to 160 × 27648 outputs) | compute capability, constants | B200 graphs: 64 × 10752 in 1.55 against 1.86 µs, 256 × 13824 in 4.00 against 4.35 µs |
| `pdl_preload` | `SIMPLELOOP_PDL_PRELOAD` | Inkling's decode kernels load before the PDL wait on compute capability 10, all but the message gates' up GEMV, the single-load AttnRes and the convs' residual row on 9 too; the dense models' rope + K/V store and Dory's nGPT kernels on both | exactness, per architecture | none: bit identity decides |
| `trtllm_moe` | `SIMPLELOOP_TRTLLM_MOE` | Inkling's expert GEMMs on TRT-LLM-gen batched GEMMs on compute capability 10 (bf16 engines), their configs ranked by timing at load | compute capability, a measurement per shape | the ranking at load |
| `fused_route` | `SIMPLELOOP_FUSED_ROUTE` | MoE routing of up to 64 tokens as one launch on compute capability 10 | compute capability | B200 batch 1: 0.96 → 0.32 ms |
| `conv_mix` | `SIMPLELOOP_CONV_MIX`, `SIMPLELOOP_CONV_MIX_PDL` | Inkling's conv + AttnRes as one CUDA kernel from 512 tokens on compute capability 9 and 10, without PDL | compute capability, constants | it lost below 512 tokens inside the decode graph (B200) |
| `tma_prefill` | `SIMPLELOOP_TMA_PREFILL`, `SIMPLELOOP_STAG_BIAS`, `SIMPLELOOP_BIAS_PREFETCH`, `SIMPLELOOP_STAG_TWO_PER_SM` | Inkling's prefill attention through TMA with a staggered bias table; the bias prefetched 8 key blocks ahead on compute capability 10; there, two staggered-kernel programs per SM (2 stages, 128 registers) in calls of 2048 tokens or more | compute capability, constants | prefetch distance 0 / 4 / 16 within 0.7% (B200); two programs per SM: 243 → 228 µs per 8 × 1024 call in the engine, the same bits, one 1024-token prompt +10–16% (B200) |
| `hopper_nib4` | `SIMPLELOOP_HOPPER_NIB4`, `SIMPLELOOP_HOPPER_PACK4` | Hopper NVFP4 experts as the 4-bit stream alone | compute capability 9, a constant | H200 decode at batch 16: 8.32 against 9.19 ms per step |
| `hopper_c8` | `SIMPLELOOP_HOPPER_C8` | Hopper MXFP8 experts on the CUDA byte-code GEMMs, their codes in that kernel's order alone (bit-identical to the Triton GEMMs, NaN codes aside) | compute capability 9, a constant | H200, a forward's MXFP8 calls at 512 tokens: 1.89 against 2.67 ms |
| `mixed_attention` | `SIMPLELOOP_MIXED_ATTN` | a mixed graph's attention as one ragged call (FlashInfer, compute capability 10) or split | backend, compute capability | the faster of the two per backend |

The kernel switches keep being decided in their modules; the registry describes them, and the engine-level settings are resolved through it.

### The start-up report

Every engine logs the resolved settings once it is built, each with who decided it. A B200 with nothing measured yet:

```text
settings (value, who decided):
  attention_backend     trtllm     rule: trtllm-gen kernels on compute capability 10.0
  page_size             64         rule: trtllm's pages
  prefill_side_stream   on         rule: compute capability 10.0 >= 10.0
  chunked_prefill_size  16384      rule: compute capability 10.0 >= 10.0
  prefill_mixed_step    off        rule: the side stream takes fresh prompts
  cuda_graph_max_bs     256        default: 35 decode graphs (1..256)
  max_total_tokens      202944     rule: 0.85 of the free GPU memory
  prefill_refill_min    16         rule: running bound 256
  small_m_gemm          on         measured: 60 shapes from the cache, 0 timed now (0.0s); cache ~/.cache/simpleloop/gemm-f260cad70da312fc.json
```

Who decides, strongest first: `argument` (the caller's server argument), `profile` (a [tuning profile](#tuning-profiles-prototype)), `environment` (an `SIMPLELOOP_*` variable), `fixed` (another setting leaves one value: tensor parallelism has no side stream), `measured` (measured on this machine for this model and build: by a [settings search](#the-settings-search), which fills the arguments the caller left unset, or by `scripts/measure_settings.py`), `rule` (a rule over static facts: compute capability, libraries, the KV layout) and `default` (a constant). `Engine.settings` holds the same as `{name: Decision(value, source, reason)}`.

## The kernel cache

`kernels/gemm.py` chooses a kernel for each decode-size bf16 GEMM shape (M ≤ 32) by timing cuBLAS and FlashInfer's low-M kernels at first use ([Small-M GEMMs](../user_guide/cuda_graphs.md#small-m-gemms)). That timing used to happen in every process: 35–67 shapes in an engine's start-up, 0.2–0.5 s each on B200, a third of a dense model's start-up. Now the choices are kept:

- **Where.** `SIMPLELOOP_CACHE_DIR`, by default `$XDG_CACHE_HOME/simpleloop`, else `~/.cache/simpleloop`. `SIMPLELOOP_CACHE_DIR=off` keeps nothing. The files are small JSON and may be deleted at any time.
- **What.** For each (M, N, K): the kernel and every candidate's time in µs; for a cuBLASLt pick also TunableOp's result row for the shape (the algorithm's configuration, as TunableOp names it) and the validators it was tuned under (torch 2.15: the PyTorch and cuBLASLt versions and the GPU). TunableOp keeps its picks in memory, so a later process hands it the file's rows through `torch.cuda.tunable.read_file` (a results file in TunableOp's CSV format, written to the cache directory and removed at once; TunableOp's own results file stays `os.devnull`, so the working directory gets none) and uses a cuBLASLt record only if TunableOp then has the shape with that algorithm. TunableOp refuses a file whose validators differ from the process's; an algorithm it cannot run there falls back to cuBLAS's default (checked on B200 with invalid algorithm names: the default's output, bit for bit).
- **Invalidation.** A file holds the records of one identity, hashed into its name (`gemm-<hash>.json`): the GPU (model, compute capability, SM count, memory, an MPS share), the driver, the CUDA runtime, the versions of torch, FlashInfer, cuBLAS, CuTe DSL and Triton, the candidate list and the tuner's own code. A change of any of them names another file: a new driver or library version measures again, and stale records are never read.
- **Never worse than without it.** A missing or unreadable file reads as empty, a corrupt one too (with one warning), and the next save replaces it. A record naming a kernel this build does not offer, one whose first run fails, or a cuBLASLt record TunableOp does not take, is ignored: the shape is timed as before, and the new choice replaces the record. A directory that cannot be written turns saving off for the process, with one warning.
- **Concurrent processes.** A save takes an exclusive lock on `<file>.lock` (up to a few seconds; then it gives up and the shapes are timed again at a later start), merges with what is on disk and replaces the file atomically. A record already on disk stays, so every later start reads the one the first measurement wrote, and processes of one machine run the same kernels (before, two processes could time their way to different kernels, and their outputs differed in the last bits without graphs).
- **Batched saves.** An engine's start-up saves once, at its end; a shape first seen while serving is saved at once.

An engine whose eager forwards time new shapes (without CUDA graphs, on several devices, or with speculative decoding) also chooses the LM head's kernel for every M from 1 to 32 at start-up (`ModelRunner._warm_logits`): an eager prefill of a few requests computes logits for M = its request count, and a kernel timed at first use there stalled every running request (0.1–0.3 s on B200). The HTTP server used to do this for itself; every caller now gets it, from the cache when it has the shapes. A one-device engine with CUDA graphs and no speculative decoding does not need it: its eager prefills run cuBLAS for a row count not chosen yet (`gemm.no_tuning`), and the decode graphs' warm-up chooses the LM head's kernel for their batch sizes (the other 25 row counts took 4.3 s of a first start on B200).

**FlashAttention 4's kernels** (round 14) are kept too, by FA4's own file cache, which an engine's start (`ModelRunner`, before any FA4 import; not `import simpleloop`, which training and scripts share) turns on in the folder `fa4/` of the cache directory (`FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1`, `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`; a value the user set wins, [environment variables](../reference/environment_variables.md#other-libraries-variables-the-engine-sets)). FA4 compiles each kernel configuration at its first call in a process, 2.3–3.3 s on B200, and kept it in memory only: Inkling 2 Mini compiled four at every start (its vision tower's two, the far-key calls' two), 10.9 s.

- **Key.** An entry is named by a hash of FA4's whole in-memory key (the kernel configuration FA4 chose, dtypes, head dims, the compute capability, the call's features: causal, varlen, LSE, packed heads ...), in a folder named by a hash of FA4's sources and the Python, CUTLASS DSL and TVM-FFI versions: another GPU architecture, FA4 or compiler version reads other entries.
- **The same binary.** An entry is the compiled module itself (`export_to_c`: the host code and the device binary the compiling process ran), loaded with the CUTLASS DSL's runtime. With entries loaded the outputs are those of fresh compiles, bit for bit: Inkling 2 Mini end to end, with images, and in the long-context check; the far-key calls one by one, also loaded on the second GPU of a process first; Nanbeige4.2-3B with `attention_backend="fa4"` split over two GPUs and with `tp_size=2`. Two cold starts wrote byte-identical entries.
- **Concurrent processes.** An entry is written under a temporary name and renamed into place, under an exclusive lock on its `.lock` file; a load takes a shared lock; a process that finds an entry written meanwhile skips its own export. A process that cannot take a lock within 15 s fails FA4's call, so the engine leaves the cache off where the directory has no file locks (it tries one when the package is imported). NFS v3 that forwards locks to the server (`local_lock=none`, the B200 cluster's /scratch) has them.
- **Cost.** The first start writes the entries (0.5–0.7 s for Inkling's four, not measurable in its start-up); a later start loads them in 0.02 s. B200, one job, alternating twice, Triton, GEMM and FlashInfer caches warm: Inkling 2 Mini 60.6 / 59.3 s without FA4's cache, 60.3 / 60.2 s with an empty one, 49.1 / 48.7 s with it filled (base-r14 with the same variables: 60.0 / 59.0, 59.6 / 58.3, 49.4 / 48.7); Nanbeige4.2-3B, which runs no FA4 kernel by default, 15.4 / 15.4, 15.6 / 15.2, 15.2 / 15.1 s.

What the cache does not save: FlashInfer's CuTe DSL kernels are built in each process at their first call (about 0.15 s per chosen kernel on B200, with or without CuTe DSL's own file cache), and the CUDA graphs are captured at every start.

Start-up (`Engine(...)`, seconds, B200 unless noted; the HTTP server used to add its own LM-head warm-up to the old start-up):

| Model | before | before + LM-head warm-up (HTTP) | first start (empty cache) | later starts |
|---|---|---|---|---|
| Ouro-1.4B | 23.0 | 24.6 | 20.1 | 15.5 |
| Nanbeige4.2-3B | 23.6 | 28.9 | 20.8 | 12.1 |
| Dory-4B | 25.1 | 28.9 | 22.2 | 15.0 |
| Inkling 2 Mini | 40.7 | 45.5 | 34.9 | 29.4 |
| H200, Nanbeige4.2-3B | 17.8 | 23.4 | 11.2 | 8.8 |

Round 4's merge added a cuBLASLt candidate on compute capability 10 (16–256 rows, picked through PyTorch's TunableOp), whose picks were timed again at every start until their records kept TunableOp's result rows (B200, later starts, same node, alternating: Nanbeige 20.5 → 14.1 s with graphs up to batch 64 and 14.1 → 8.8 s with graphs up to batch 1, Dory 16.4 → 14.5 s with graphs up to batch 64 and 8.8 s either way up to batch 1; first starts level; decode at batch 16 and 64 level). It also made the first start on a machine 8–9 s slower with the serving defaults (graphs up to batch 256: 200–235 shapes timed in 23–25 s). Round 5 took out what was timed for nothing (B200, Dory, the first start's 24.5 s of GEMM timing: TunableOp 8.3, CuTe DSL kernel builds 9.9, graph timings 4.6): TunableOp's tuning is 20 timed calls per candidate instead of 100 (the same picks, summed over Nanbeige's and Dory's shapes), a TunableOp pick of cuBLAS's own algorithm is not timed again, FlashInfer's low-M kernels are not timed where they never won (wide layers from 24 rows, LM heads from 16), the LM head is warmed on its 1–32 rows only where eager prefills time new shapes, and each timing captures its graph without `torch.cuda.graph`'s emptying of the allocator's caches. Same node, alternating, serving defaults, first / later start in seconds: Nanbeige 36.2, 36.1 / 17.6, 17.4 → 25.2, 26.0 / 18.1, 17.4 (27.7 before round 4); Dory 36.5, 36.2 / 19.1, 18.4 → 25.6, 28.1 / 18.7, 20.8 (28.9–29.8 before round 4); decode at batch 16 / 64 level (Nanbeige 4349–4399 / 11441–11514 against 4354–4385 / 11403–11447 tok/s, Dory 4058–4094 / 9981–9996 against 4084–4092 / 9984–9993).

Two more start-up costs went away with it. The tuner times each candidate for about 3 ms instead of a fixed 20 replays, which the LM head's large GEMMs had turned into 2–7 s of a start-up. And the graph runner no longer runs a full garbage collection before every capture (one, before the first): it took 0.08–0.15 s per capture, 3.5–7 s of a dense model's start-up (46 captures), and the collection's purpose, no collection during a capture, holds with garbage collection disabled meanwhile.

## Triton kernel variants

Triton compiles a kernel once per specialization of its arguments and keeps the binaries in its own file cache
(`TRITON_CACHE_DIR`, by default `~/.triton/cache`). Besides the constexprs and the launch options, every integer
argument is specialized on whether it equals 1 (then it is a constant) and whether it is divisible by 16, and every
pointer on 16-byte alignment. An integer that follows the batch (a token count, the query blocks of the longest
request, the CTAs of the expert GEMMs) gives one kernel several binaries, and the start-up's own runs (the weight
warm-ups, the graph captures) reach only the classes of their shapes. On a machine whose Triton cache is empty (a new
node, a new Triton or kernel version) a binary they missed was compiled while requests waited: 0.3–1.9 s each on B200.

Inkling 2 Mini on B200, round 12 (empty cache; the benchmark cells one after the other: chat over HTTP at 8
and 16 requests/s, chat and online cells in process, long prompts online, bursts, images, offline long prompts, shared
prefixes, fixed batches): 14 variants were compiled after the start-up, 16 s of compilation in all, at the first eager
prefill of a new shape: the staggered prefill attention (`_rel_attn_stag_kernel`, its table rows `TP` or its query
blocks `MBS` in the other class; 1.5–1.9 s each), the attention-residual token tiles (`_attn_res_tile_kernel`, `T`),
the TRT-LLM-gen MoE's glue at its largest token tile (`_bmm_offsets_kernel`, `_swiglu_quant_kernel`,
`_swiglu_nvfp4_rows_kernel`: `ctas`), the far-key merge (`_merge_far_kernel`: `T`, `s_lfh`) and the pointer attention
kernel (`_rel_attn_fwd`), which no start-up run used: eager prefills whose longest request has fewer than 64 queries
(prompts behind prefix-cache hits that no graph replays). Nanbeige4.2-3B: one (`_rope_qk_store_wide_kernel`, `T`).
Steady chat traffic did not meet them (a first run at 8 requests/s without the client's warm-up compiled nothing):
bursts did (bench_http's warm-up of 512 short prompts at once, prefix-cache hits leaving fewer than 64 new tokens), and
long prompts did: the long-prompt online cell (32 prompts of 24–32k tokens at 0.5/s, 4 warm-up prompts) met them
while measuring.

The engine now compiles them at the end of its start-up (`kernels/jit_variants.py`): while `Engine(...)` builds the
model runner and the scheduler, it notes one launch per configuration of each kernel `jit_variants.VARYING` lists (the
kernels above, with their batch-dependent arguments), and then compiles each noted launch again for every class of
those arguments (`JITFunction.warmup`: compiled, not launched; in a thread pool, where Triton's compiles overlap). The
pointer kernel, which the start-up never ran, is run once per layout on dummy inputs
(`rel_bias_attention_triton.warm_up_pointer`, from Inkling's weight warm-up). The kernels, and the binaries a batch
runs, are unchanged: the outputs are bit for bit the same (Inkling end to end on the real checkpoint, every LM-head
row); only the time a binary is compiled moves. The sampler's greedy kernels (`kernels/logits.py: argmax_rows`), which no start-up run reaches (the engine samples only while serving) and whose split follows a batch's row count (Inkling 2 Mini on B200: 7 configurations over 1-256 rows), are compiled for every row count then too (`warm_up_argmax`). `SIMPLELOOP_JIT_VARIANTS=0` leaves them to their first use.
The list comes from the inventory: arguments found instead (any integer the start-up saw in several classes) also took
the decode graphs' token counts, whose captures already reach every class, and tripled the variants to compile (151
instead of 50, 31.1 s instead of 9.7 on an empty B200 cache) for none that serving met.

B200, empty Triton cache, each run on its own (one node, base / ours alternating twice):

| | before | after |
|---|---|---|
| variants compiled after the start-up, every cell above | 14 | 0 |
| long prompts online, TTFT p50 / p99 (ms) | 281.0 / 3684.1, 281.3 / 3709.2 | 277.4 / 371.0, 277.6 / 372.3 |
| long prompts online, ITL p99 (ms), e2e p50 (ms) | 4.7, 1545 | 4.2, 1497 |
| chat over HTTP at 8 / 16 requests/s after the client's warm-up, TTFT p99 (ms) | 30.4 / 26.9, 30.1 / 27.1 | 30.0 / 27.1, 31.0 / 27.5 |
| HTTP server, start-up to ready (s) | 249, 247 | 268, 272 |

The start-up pays 9.3–9.7 s for the 50 variants (8 threads) and 6.0 s for the pointer kernel's 4 on an empty cache;
with a warm cache the 50 load in 0.1 s. (The rest of the to-ready difference above is the weight read's spread.)

The MoE's routing of up to 64 tokens (`_route_place_kernel`: `T`, `ctas`) joined the list later. TML-d24-varloop, empty cache, two
prompts of different depths behind a cached opening, 2 to 64 new tokens in one eager forward: it had compiled 4 variants while serving,
steps of 5.0 and 6.2 s; now none. The list is then 97 variants, 24 s at start-up, once per cache (0.4 s from a warm one). The fp32 GEMMs on bf16 tensor cores (`kernels/split3.py`: `_gemm_split3_kernel`, Inkling's router past 8 tokens and its message gates' up projection) joined it in round 21: an eager forward of mixed depths has few rows at its deep loops, 9-15 in a 16-row tile, a class of `M` no start-up run reaches, so TML compiled two variants while serving (0.4-0.6 s each on an empty cache, 8-18 ms to load from a warm one). Since then the engine also loads the variants it compiled ahead onto the GPU (`jit_variants.load_compiled`): Triton loads a binary at its first launch, and a load waits for the work queued on the device, up to 27 ms each; TML's first batches after the start-up waited for 34 of them, 0.13 s in all.

TML-d24-varloop on B200, round 21, empty Triton cache, sync and carry (offline and online mixes of depths, chat of short prompts at 8 requests/s, small batches of odd shapes, prompts behind prefix-cache hits, 40 random small batches of mixed depths):

| | before | after |
|---|---|---|
| variants compiled after the start-up | 2 (`_gemm_split3_kernel`, 1.3 s) | 0 |
| binaries loaded after the start-up | 34 (0.13 s) | 0 |
| longest step of the odd shapes, empty / warm cache (s) | 1.46 / 0.27 | 0.27 / 0.27 |
| variants compiled at start-up | 109 | 112 |

The start-up time, online TTFT and ITL p99 and offline tokens/s are the same within their spread.

On H200 Inkling's experts run `quantized_moe` (Hopper's 4-bit and byte-code GEMMs) instead of TRT-LLM-gen's, and their
routing and activation kernels add their own variants: `moe_align`'s kernels (`_align_count_kernel`,
`_align_offsets_kernel`, `_align_place_kernel`: the routed rows `tk`, the blocks `nblk`), the activation rows
(`block_quant_moe._gather_rows_kernel`: `cap`, `num_valid`; `_quant_rows_chunked_kernel`: `R`). The base tree's chat
cell over HTTP compiled 15 variants after the start-up on an empty cache (12 during bench_http's
warm-up burst, 3 at 16 requests/s; 10.7 s of compilation): the staggered attention, the residual tiles and the pointer
kernel as on B200, and 9 of the MoE routing. Two of the routing's configurations are constexprs no start-up run
reaches: `_align_offsets_kernel` with 128-row blocks (the sorted prefill GEMMs, past 768 tokens per forward) and
`moe_align`'s chunked path (past 8192 tokens per forward, with `--chunked-prefill-size 16384`). `VARYING` lists the
routing's integers, and the engine has the model run `moe_align` once per path and block size for forwards up to the
chunk size before compiling the variants (`Inkling2.warm_up_prefill_kernels`, which does nothing where the experts
are TRT-LLM-gen's). With the fork, no cell compiled a variant after the start-up on H200 either (the cells above, and
fixed batches and offline long prompts at a 16384-token chunk), and the outputs are the same bit for bit. The start-up
pays, on an empty cache, 5.9 s for 46 variants, 2.7 s for the routing's 6 configurations and 6.2 s for the pointer
kernel's 4; with a warm cache 0.1 s in all.

Dory-4B on B200 (round 14, empty cache; fixed batches 1 / 16 / 64, Dolly chat online at 8 requests/s,
offline prompts of 12-16k tokens): base-r14 compiled one variant after the start-up, the per-head rope kernel's token
count `T` in the other class at the long prompts. The prefill-sized kernels that run from 2048 tokens on (the rope
over every head of a token tile, the nGPT kernels' register-capped launches; `kernels/triton_ops.py`) take no token
count or an unspecialized one, and `DoryForCausalLM.warm_up_prefill_kernels` runs them once at the end of the
start-up: no variant after it, 39 variants compiled in it instead of 34 (12.7 s instead of 10.6 s on an empty cache).

## First uses of cuBLAS kernels

The first large load in a fresh process ran 5% slower than a repeat of the same load in that process (TML-d24-varloop
on B200, carry, 512 requests at depths 1-5 offline: 15.0 s against 14.2 s; the outputs the same). Two causes, both
paid once per process:

- **cuBLAS loads a kernel at its first use, and that load waits for the device's queue.** cuBLAS picks a kernel per
  (M, N, K), and over the row counts of prefill forwards that is dozens per weight (cuBLAS 13.4 on B200, its nvjet
  kernels: 32-89 for each of TML's attention projections over 257-16384 rows, 97 for the message gates' batched
  product, 137 for the bias table; 457 in all), some of them for single row counts. A first use costs about 2 ms at an
  idle device; behind queued work the host first waits for all of it (48 ms behind 50 ms queued), and the GPU then
  idles while the host launches again. An eager forward is queued behind the step before it, so the first load met 71
  new kernels, 0.92 s of host time in all (13 ms each on average, up to 38 ms; about 0.5 s of the load's wall time); a
  repeat met none, and a
  new shape of a loaded kernel costs 0.16 ms (cuBLAS's heuristic). `CUDA_MODULE_LOADING=EAGER` and cuBLAS's own
  switches do not change it: cuBLAS loads its kernels itself (eager module loading cost 2.6 s of start-up and 0.9 GB
  for nothing here).
- **Python's first full garbage collection fell within the load.** Python collects its oldest generation once it has
  grown by a quarter of what survived the last full collection; the start-up's last one runs before the graph
  captures, and the objects made after it tipped the count early in the first load: one 0.24-0.30 s pause over 0.7 M
  objects, none in a repeat.

The engine now ends its start-up with both (`Engine._start_up`). The model lists the products of an eager prefill
visit whose kernel follows the forward's rows (`Inkling2.prefill_products`: the attention inputs' projections, packed
and apart, and the output projection, past the decode-size kernels' 256 rows; the message gates' batched down
projections past their GEMV kernels' 8; the bias table below the staggered kernel's 1024 tokens), and
`gemm.warm_up_rows` runs each at every 64th row count of its range up to the chunk size, in the GEMM context of eager
forwards (`ModelRunner.eager_gemms`), on seeded random inputs (a listed cuBLASLt algorithm is taken only after its
first product equals the default's, which an all-zero product would). Every 64th row count reaches the kernels of 98%
of the row counts, weighted alike (a census of every row count; every 16th 99.8%, for four times the products).
Then a full collection. The kernels, and the bits of every product and output, are unchanged; only the time of the
loads and of the collection moves. `SIMPLELOOP_WARM_ROWS=0` leaves the kernels to their first use; engines over
several devices skip it.

B200, TML-d24-varloop-research, each process: start-up, a 64-prompt warm-up, the load, the same load again (repeat),
then the other depth mix and its repeat; base / ours in separate processes, alternating twice (online once):

| | before | after |
|---|---|---|
| carry, offline depths 1-5, first load / repeat (s) | 15.02, 15.03 / 14.20, 14.20 | 14.37, 14.37 / 14.18, 14.18 |
| carry, offline 1,1,1,1,5 after it, first / repeat (s) | 11.65, 11.69 / 11.50, 11.48 | 11.61, 11.62 / 11.49, 11.49 |
| sync, offline depths 1-5, first load / repeat (s) | 19.12, 19.03 / 18.29, 18.16 | 19.02, 18.91 / 18.19, 18.25 |
| carry online, 1,1,1,1,5 at 22/s, first load: TTFT mean / p99 (ms), e2e p50 (ms) | 33.1 / 129.1, 1461 | 30.4 / 113.1, 1438 |
| the same, repeat | 29.8 / 97.3, 1426 | 30.1 / 112.3, 1433 |
| start-up: the products (1,796 of them) / the collection (s) | | 0.67 / 0.27 |

Every offline load gives the same token hashes on both trees. The sync load's own first-load cost (0.75-0.82 s over a
repeat above) was mostly graphs captured while serving: Inkling's start-up captures depth graphs of depths 3 and 5 only,
and the tail of a load of depths 1-5 captured those of its batches at depths 4 and 2 and the decode graphs of depth 1
there, 40-180 ms each (their `torch.cuda.graph` cache releases were the 14 `cudaMalloc` / `cudaFree` and 5
synchronizations of every stream of the first load, about 6 ms of it). Those batches now replay a deeper graph until
their own is worth capturing ([stand-ins](../user_guide/cuda_graphs.md#depth-graphs): the first sync load 19.03 →
18.47 s). Left, about 0.2 s: the kernels of the other 2% of row counts (the sync load still met 18 new ones, 72 ms of
host time), products of up to 256 rows (the decode-size path, cuBLAS's default in eager forwards), the first large
prefill's own allocations and the bias table's kernels.

## Measured settings

Two defaults were decided by compute capability where a measurement should decide:

- **Side-stream prefill** (`prefill_side_stream`). On B200 a fresh prompt on a CUDA stream of its own, beside the decode steps, gains 3.6–3.9% on the online latency score; on H200 it loses 3.0% (the decoding requests' median gap and end-to-end time): the best value flips between the two GPU types.
- **Tokens per prefill forward** (`chunked_prefill_size`). On B200 a backlog prefilled in 16384-token forwards is 1.5–3% faster than in 8192-token forwards (models without windowed KV); it had not been measured on H200, which kept 8192.

`scripts/measure_settings.py MODEL_DIR` measures both for one model on this machine and keeps the result in the cache. Every later start of that model there, with the same engine build, uses it (the report says `measured` and what was measured); an explicit argument still wins, and `SIMPLELOOP_MEASURED=0` falls back to the rules.

- **The chunk.** One engine prefills 64 prompts of 1024 tokens with 8192- and with 16384-token forwards, alternating six times. 16384 is kept if its median wall is lower by more than 0.5% and it wins most rounds; else 8192. Only for KV layouts without windowed families: with them, larger forwards take full-attention KV away (their pools are sized for two forwards), so 8192 stays by rule.
- **The side stream.** The online load of the benchmarks page (256 prompts of 1024 tokens at 16 requests/s, 256 new tokens) with the side stream on and off, each run an engine process of its own, alternating twice. The score is round 3's latency objective (TTFT and ITL p50 / p99, end-to-end p50). The rule's value stays unless the other one wins by more than 2% and twice the spread between runs of one value. Only for models whose side stream the rule may turn on (not Inkling 2 Mini, whose state slots keep it off unless asked for; the settings search measures it there as a prefill layout, `layout-side`).

On B200 the measurements agree with the rules; on H200 the side stream's does, and the chunk's does not (script runs of about 4 minutes per model):

| GPU, model | side stream: the other value | kept | 16384 against 8192-token forwards | kept |
|---|---|---|---|---|
| B200, Ouro-1.4B | off: +1.7%, inside the runs' spread (3.4% needed) | on | 3.1% faster, 6 of 6 rounds | 16384 |
| B200, Nanbeige4.2-3B | off: -8.7% (ITL p99 14-16 against 11 ms) | on | 1.7% faster, 6 of 6 | 16384 |
| B200, Dory-4B | off: -1.5% | on | (windowed KV: 8192) | |
| H200, Nanbeige4.2-3B | on: -2.1% (ITL p50 9.1 against 8.9 ms) | off | 0.8% faster, 6 of 6 | 16384 (the rule says 8192) |

So the tokens per forward did not flip between the GPU types: 16384 is ahead on H200 too, by less. Where the script has run, H200 takes it. The rule below compute capability 10 stays 8192: +0.8% on one model is inside what other changes move, and backlog and chunk scheduling are being reworked.

**Why not at start-up.** A measurement of seconds at every start would be preferable, but neither proxy we tried predicts the engine:

- The chunk's gain shows only through the scheduler's whole prefill path: the same tokens as eager forwards of the model, without the scheduler, are equal at 8192 and 16384 tokens per forward on B200 (+0.4 ± 2%), while the scheduler's prefill is 1.5–3% faster with 16384 in every round.
- What a prefill on a second stream costs the decode steps beside it, as a share of its own time, is 0.42–0.85 on B200 and 0.52–0.98 on H200 (8 to 72 decoding requests, prompts of 100 to 1024 tokens; long prompts at the top of both ranges): the ranges overlap, and the engine-level result (gain on B200, loss on H200) comes from how prompts and decode steps meet under a load, not from the bare overlap.

Both measurements therefore take minutes, and the script runs them once per machine and model instead of every start.

## The hardware profile

`python -m simpleloop.profile` (`simpleloop/tuning/hardware.py`) measures what the GPU model's name does not say. The rules above were measured on a B200 and an H200; the profile tells how far another machine is from them:

- **Static facts** (CUDA properties, NVML): GPU model, compute capability, SMs, memory, L2, the SM clock now and at most, the power limit and its range, the PCIe link, NVLinks, an MPS share, other processes on the GPU; the host CPU, the cores this process may use, its load.
- **Measured** (device 0): HBM bandwidth (a 4 GiB read, a 2 GiB copy); GEMM throughput at 8192³ in bf16, fp8 (`torch._scaled_mm`, per-tensor scales) and NVFP4 (`torch._scaled_mm` with e4m3 block scales, compute capability 10), each a burst, then bf16 held for three seconds with the SM clock and power sampled (the power cap: B200 1571 TFLOPS in a burst, 1333 held at 1162 MHz and 995 W); the host's cost per eager kernel launched from Python, the device's time per kernel inside a graph, the host's per graph replay, a launch-and-synchronize round trip, a read-back.
- **Several GPUs**: per pair NVLink or PCIe (NVML's P2P status), peer access, copy bandwidth one way and both ways, a small copy's latency; whether a multicast object can be made over all of them (the driver attribute alone is not enough: the object needs the NVSwitch fabric).
- **Comparison**: ratios to the reference profiles (B200, H200) and whether the machine *counts as* one (same compute capability and SM count, burst compute and copy bandwidth within 15%). An MPS share of a B200 reports fewer SMs, so it never counts as a B200.

It takes about 5 seconds on one GPU, plus about a second per GPU pair. It is kept in the cache under the kernel cache's identity of every visible GPU (model, compute capability, SMs, memory, MPS share, driver, CUDA runtime, library versions) and the profiler's source.

## The settings search

`python -m simpleloop.profile MODEL --goal throughput|latency|balanced [--quick|--thorough]` (`simpleloop/tuning/search.py`) is the full version of round 3's calibration, built on what rounds 3 and 4 learned:

- **Through the engine, not proxies.** Every measurement is a workload stepped through the scheduler and the CUDA graphs of a real engine (`tuning/workload.py`, as `scripts/bench_serving.py`): an offline backlog for throughput, queued as one `Engine.generate` call queues its requests (`batch_order`), Poisson arrivals with arrivals handed over while steps run (late commit) for latency. Round 4 found that neither the bare overlap of a prefill beside decode steps nor device-only forwards predicted the engine.
- **One engine per structural choice, scheduler arguments inside it.** A stage is one engine process (`tuning/trial.py`); the scheduler reads its queue arguments at every step, so the variants of a stage are switched between runs of one engine (restoring the engine's own values after each), with the engine's baseline run first, after every two variants and last. The stage boundaries (`stage_boundaries`) and an offline call's order (`batch_order`) switch inside an engine too: the first is the stage steps' cycle, which an idle engine starts afresh (the trial builds it anew when the value changes), the second is read when the backlog is queued. Engine starts are the expensive part (15–36 s on B200, about 6 minutes for TML-d24-varloop-research); runs take 10–20 s. Runs compared with each other get the same lengths and arrival times and different random tokens (no prefix-cache hits across runs), and every run, the warm-up's and the rate probe's included, starts with the prefix cache emptied (`workload.clear_prefix_cache`): prompts left in it slowed later runs of a TML engine (offline baselines 4% slower by the third run, 6–10% faster with the cache emptied, B200), a drift that set the noise a choice had to beat (+27.6% in a throughput search) and kept carry out. After its warm-up a trial's process freezes what is alive (`gc.freeze`, as the server does after start-up): a full garbage collection otherwise walked the engine's 750k objects in the middle of a run, 0.22–0.29 s every few runs of TML; each run records its collection time and longest pause (`gc_s`, `gc_longest_s`).
- **Stages**, each only where it applies: the default engine (queue knobs of its prefill layout, the tokens per prefill forward, a running bound the KV pool fits); a larger running bound with graphs for it, where the KV pool holds that many requests of the workload; a larger memory fraction, where the batch is limited by KV, as large as the default engine's measured free memory at its peak allows with 4 GiB left (a fixed 0.92 ran out of memory in a 16384-token prefill on B200); the other prefill layout (side stream / mixed steps, each with the queue rules it was tuned with); the other attention backend (thorough, machines that do not count as a reference); with `--gpus N`, tensor parallelism against the layer split.
- **The depth schedule** (`schedule-carry`, after the default engine): for a load of several depths (`--depths`) on a model with stage steps whose default engine runs sync steps (one GPU; not where the caller fixed `depth_schedule` or `stage_boundaries`), an engine with `depth_schedule="carry"`, its baseline at two boundaries, runs at `stage_boundaries="auto"` (thorough: also 3) and the default engine's variants. Carry is taken where its baseline or a boundaries run, measured in full (the carry stage complete and not cut short, every workload of the goal with every metric on both sides, as the confirmation asks), beats the default engine's baseline by the across-engine margin (1.5 times the usual, the larger of the two engines' spreads: `Search._need_across`), with the boundaries of the run that did. Then its stage is the base of every later stage (`s0`: the bound, memory, layout, backend and chunk-graph engines run with its arguments and compare with its runs), and the default stage's choices give way to the carry stage's own (taken within its engine as the default stage's are: the queue rules, an offline call's order, and the boundaries against two where carry's two boundaries justified it), since they were measured with sync steps; a later layout change drops the carry stage's queue choices as it drops the default stage's. The confirmation still runs the plain default engine against the chosen one.
- **Loads of several depths.** Requests get the depths in their proportions, in an order of their own seed (`workload.request_depths`: lengths and arrivals as without). The latency score of such a load is per depth (`workload._by_depth`): TTFT p50 / p90, time per output token p50, ITL p99 and end-to-end p50 of each depth, combined over the depths as share-weighted geometric means (`MIX_LAT_METRICS`). Time per output token replaces ITL p50 there because a stage step commits a shallow request's tokens a few at a time: most of its gaps are 0, so ITL p50 would fall to 0 (or vanish from the score, which drops non-positive metrics, and leave the confirmation without the same metrics on both sides) whatever its speed. A depth that lacks a metric (none of its requests got a token) makes the combined metric NaN rather than the mean of the others, and `mix_depths` keeps such a run scored per depth after pooling: a run that starved a depth scores no change in screening and fails a confirmation (`missing_metrics`). Loads of one depth keep the old score. An offline call's order is measured only where the requests' work differs (lengths that vary, a prompts file, several depths).
- **Pruned by the profile.** On a machine that counts as a B200 or an H200, the quick mode leaves out what the rules settled there with a margin: the prefill layout (3–4% either way, round 3; not the side stream of a model with state slots, which the rules' A/B leaves out: `scripts/measure_settings.py` measures it only where the rule may turn it on), B200's 16384-token chunks (1.5–3%), the attention backend (10–13%). The online load runs at 60% of the capacity the default engine measures (so a smaller GPU is not overloaded and a larger one not idle); running bounds come from the KV pool's size and the workload's lengths; tensor parallelism needs peer access.
- **Noise.** A value is taken from a stage if its score beats the margin (1% throughput, 2% latency, 1.5% balanced) and twice the spread between the baseline's own runs; across engines (the layout, memory, backend stages) 1.5 times that, because a process's start sets a level (round 3: 2–5% at batch 1 on some nodes). Then the values taken are confirmed together in fresh engines against the defaults, alternating (quick once, thorough twice): only a confirmed gain is kept, else every setting keeps its rule's value. A value whose stage score was below twice what it needed (`MARGINAL`), or that its stage measured in an engine built for another value (a running bound, measured in the engine of the largest candidate: `shared`), is then confirmed on its own (`Search._leave_one_out`), weakest first: per confirmation round an engine with the confirmed set less that value's group (the bound with its graphs, a layout with its queue rules, carry with the boundaries that justified it, and whatever runs only beside it: `NEEDS`, stage boundaries need carry), against the engine that measured the set; it stays if it adds the full margin (none of its rounds below minus half of it), else it is dropped and the set without it is what the next one is tested against. A round that cannot count (an engine that does not start, ends early twice or lacks a metric) is no evidence against a group, whether it came with the confirmed set or was restored (below): the group stays on the evidence it has, and the record says it was not measured on its own. Until a pass changes nothing: after every change of the set (a drop, or a restore below), every group confirmed beside the old set is tested again against the new one, and after a drop so is every choice whose stage's engine held the dropped group (`on`: the stages after carry ran on carry's engine, the memory stage at the chosen bound), clear or not, so each group kept stands on a measurement beside the set that is kept, whatever the order of the tests. What a dropped group had set aside (`_displaced`: carry the default stage's choices, measured with sync steps; another layout the base engine's queue choices) is then tried again beside the set left, an engine of the set with it, on the same rule with every round counted (`_restorable`; not a setting the set holds, nor one measured beside a group the set lacks, nor one that a group the set holds sets aside as well: `sets_aside`, the one rule the stages set choices aside by, so a side-stream knob of the default layout is not tried beside mixed steps). The record's evidence of each setting follows its tests in order: the choice each tested (`values`), a drop or a restore, the last test beside the set kept, a choice tried again and not restored, each round's score where there are several. The set left must then pass the confirmation's rule against the defaults by its own engines, whose rounds become the confirmation's (`rounds_together`, `gain_together`: those of the set confirmed first). Each set is measured once (an engine per confirmation round, none for the empty set: the default engines); the set changes at most once per group dropped or restored, and each set tests each such group once: one engine per marginal group and round where nothing is dropped, as before, and a few more where something is. Review 24 (fake trials): a memory fraction taken narrowly at a bound of 384 was confirmed beside the bound, then the bound was dropped, and the record kept a memory fraction that added nothing without it (and dropped both in the other order); `batch_order=longest`, measured only inside the carry engine, rode on a bound's gain once carry was dropped although sync engines measured it at -0.3%; and a latency search that dropped a narrow carry returned the defaults, losing the default stage's +10.5% `prefill_side_max_running=64` that carry had set aside. Round 24 (TML, B200, throughput): a running bound of 384 taken at +5.9% against +5.8% needed in the bound stage's engine built for 512 had ridden on carry's +43% confirmation; measured alone with explicit bounds on held-out loads it was -2.5 / +2.9 / +1.9%. And a latency search at one depth had kept `prefill_interleave_waiting=2` at +3.0% against +2.6% needed and +1.5% in the confirmation (half margin 1%), held-out -0.2..+0.6%. Review 25 (fake trials): a restored choice tested again after a second restore, its engine without it not starting, ended the search in an error (a missing gain formatted), and so did every start of it anew (the journal keeps the failed stage); a side-stream knob carry had set aside was tried beside mixed steps once carry was dropped; a value set aside twice was recorded as the first, not the one tried; a value dropped and the same value tried again read as the stage's take.
- **Resumable.** A journal in the work directory keeps every run as it ends; a stage cut short goes on from its first missing run, a search started again with the same arguments from the first stage not finished. A stage is resumed only with the engine (and environment) it ran: where earlier choices changed on the way (a confirmation of other values, a stage built on the carry engine after a run that kept sync steps), its journal entry is measured again rather than continued with another engine's runs. The journal's identity holds what its numbers depend on beyond the arguments: the model's config and tokenizer files by content and its weight files by name and size, the prompts file's content, and the machine (the GPU, driver, libraries and engine source the result is kept under); a journal that differs in any of them is another search's, and the search starts afresh. A stage cut short twice counts as complete for screening, never for the confirmation, which needs every round in full with every metric of the goal's score.
- **Kept and used.** The result goes into the file of measured settings (one per GPU, driver, libraries and engine source), keyed by the model's config and the arguments that shape its computation (an explicit `max_total_tokens` among them), per goal and as the most recent search (`tuning/tuned.py`). It holds only the confirmed changes, with the settings they depend on (`LINKED`: graphs and refill gate with the running bound, page size with the attention backend, stage boundaries with the depth schedule); what the search kept stays with its rule or an earlier `scripts/measure_settings.py` measurement, which the trial engines run with too (`SIMPLELOOP_TUNED=0` in them turns off earlier searches only). Arguments given with `--set` are held fixed by every stage and stored as the record's `fixed` values: it applies only to engines started with the same. A record that chose `depth_schedule` was measured with it: an engine whose caller set `depth_schedule` or an option stage steps depend on (`tuned.SCHEDULE_ARGS`: the stage options, `page_size`, `attention_backend`) takes nothing of it, unless the search held that option fixed at the same value with `--set` (`tuned._fill`), so a record never stops an engine from starting (carry refuses page sizes other than 1) nor runs an unmeasured combination; one started with `"carry"` has another key anyway (`STAGE_ARGS`). `Engine` fills every argument its caller left unset from it, before the runner is built (a dependent only with its driver, a running bound not for a caller's own memory fraction), and reports those settings as `measured` with the numbers; explicit arguments win (the HTTP launcher records which flags were given); a malformed record, another key, `SIMPLELOOP_TUNED=0` or `SIMPLELOOP_MEASURED=0` leaves the rules.

### What it found (round 8)

Each search was followed by a held-out A/B on the same node: engine processes with the search's result and without it (`SIMPLELOOP_MEASURED=0`, the rules), alternating twice, on workloads the search never ran: fixed lengths with other prompts, variable lengths (inputs 256–1024, outputs 64–256), real text (Dolly prompts through the chat template, ending at EOS) and, for latency, 1.25× the search's rate. Scores as the search's (latency with TTFT p99 added); positive: the search's result is better.

| GPU | Model, goal | Search | Chosen | Held-out A/B |
|---|---|---|---|---|
| B200 | Nanbeige4.2-3B, throughput | quick, 4.8 min | `max_running_requests` 384 (confirmed +2.3%) | fixed +2.5%, variable +3.7%, real text +7.6% |
| B200 | Dory-4B, latency | quick, 3.2 min | `prefill_side_max_running` 64 (confirmed +3.4%) | fixed +5.3% (ITL p99 13.9 vs 16.7 ms), 1.25× rate +4.5%, variable +0.8%, real text +0.1% |
| B200 | Nanbeige4.2-3B, latency | thorough, 15.2 min | the defaults, the side stream included (mixed steps −0.2%, slots −0.7%) | −0.1% to +0.9% |
| B200 | Dory-4B, throughput | quick, 4.1 min | the defaults (bound 384 +3.2%, below the noise of runs with retractions) | 0.0% to +0.3% |
| B200 | Inkling 2 Mini, latency | quick, 3.1 min | the defaults (mixed steps by rule: its state slots keep it off the side stream; every queue knob within +1.1%) | −1.3% to 0.0% |
| B200, 25% of the SMs (MPS) | Nanbeige4.2-3B, latency | quick, 5.5 min (layout stage run: not a reference machine) | `prefill_interleave_waiting` 2 (confirmed +2.1%) | 1.25× rate +2.8% (TTFT p90 −7%), fixed +2.4%, real text +1.2%, variable +0.7% |
| B200, 25% of the SMs (MPS) | Nanbeige4.2-3B, throughput | quick, 8.5 min | the defaults: bound 384 −0.2%, 512 +1.2% (the full B200 takes 384); 8192-token chunks +0.9% | 0.0% |
| B200 | Nanbeige4.2-3B, balanced | quick, 6.5 min | the defaults (bound 512 +3.2% offline, inside that stage's noise) | −0.4% to +0.4% |
| 2 × B200 | Nanbeige4.2-3B, latency, `--gpus 2` | quick, 2.7 min | tensor parallelism: +55% against the layer split at 26 requests/s, 60% of the split's capacity (TTFT p50 13.2 vs 20.7 ms, ITL p50 3.8 vs 6.4 ms, end to end 1.26 vs 2.41 s) | TP against the split, both at the search's rate: ahead in every metric of every load (end to end: variable 0.53 vs 0.82 s, real text 1.61 vs 2.23 s, fixed 1.06 vs 1.82 s; 1.25× rate TTFT p90 24 vs 48 ms) |
| H200 | Nanbeige4.2-3B, throughput | quick, 8.3 min | `max_running_requests` 512 (confirmed +1.8%) | fixed +1.8%, variable +5.1%, real text +6.8% |
| H200 | Nanbeige4.2-3B, latency | quick, 2.1 min | the defaults | −0.7% to +1.4% |
| H200 | Dory-4B, throughput | quick, 7.0 min | the defaults: bound 384 −9.8%, 512 −14.4% (Dory's windowed KV pools already retract 158 times at 256) | −0.1% to 0.0% |

- **Where the defaults were wrong for the machine and goal, the search changed them and the held-out loads agree**: a larger running bound for an offline backlog of a small model (B200 384, H200 512: the KV pool holds many more requests than 256), a higher side-stream bound for Dory's online load on B200, a shallower interleave on a B200 with a quarter of its SMs (a prompt takes four times longer there, so draining two waiting requests at once shortens the first-token tail).
- **The choice moves with the machine**: the backlog's bound that a full B200 raises to 384 stays at 256 on a B200 with a quarter of its SMs (its decode steps are bound by compute at 256 already), and H200 takes 512; the interleave that is noise on a full B200 pays on the quarter.
- **Where they were right, it kept them**, including the case the rules were measured for (the side stream on B200, against mixed steps and plain slots, in the thorough search), and the A/B of such a result is an A/A test of the protocol: within ±1.8%.
- **Noise.** Identical online runs of 250 requests differ by up to 8% in TTFT p90; a 3–4% effect therefore passes in one quick search and not in the next (Nanbeige's interleave on a full B200: confirmed +4.4% once, under the bar once, −1.8% in the thorough search's two rounds). The confirmation in fresh engines is what keeps a lucky screening run from changing a setting; the cost of that caution is that small real gains are sometimes left out.

### What it found (round 20)

TML-d24-varloop-research on one B200, quick searches with `--set max_loops=5` and loads of several depths (`--depths`), each followed by a held-out A/B as round 8's: engine processes with the search's result and without it (`SIMPLELOOP_MEASURED=0`), two of each in fresh processes, alternating, on loads the search never ran, scored as the search scores. Searches c and d ran on the tree before the prefix cache's eviction fix ([KV cache](../user_guide/kv_cache.md#prefix-cache)) and before every run started with an empty prefix cache; a3 and b3 on the tree with both.

| Search | Load (goal) | Chosen (screening) | Confirmed | Held-out A/B | Measurement |
|---|---|---|---|---|---|
| a3 | 1,1,1,1,5; 64–1024 in / 32–512 out (throughput) | `depth_schedule` carry (carry with automatic boundaries +28.3% across engines, needed +8.7%), `stage_boundaries` auto, `batch_order` longest (+15.4% inside the carry engine, needed +5.8%) | +43.9% (12878 vs 8303 output tok/s) | mostly shallow 64–512 / 32–256 +44.9%, depths 1–5 64–1024 / 32–512 +24.7%, mostly shallow 64–256 / 128–512 +54.1% | 16.5 min |
| b3 | 1,2,3,4,5 (latency) | carry (+12.2% across engines, needed +3.0%), `prefill_interleave_waiting` 2 (+2.7%); automatic boundaries not taken (−2.9%) | +13.9% | 1.25× rate +13.6%, 128–512 in / out +3.9%, 1,1,1,1,5 +17.5% | 16.1 min |
| c | 1,1,1,1,5 (latency) | carry with automatic boundaries (+34.0% across engines, needed +9.8%), `prefill_mixed_burst` 2 (+3.5%) | +33.0% | 1.25× rate +37.4%, 128–512 in / out +31.7%, depths 1–5 +9.0% | 16.4 min |
| d | depth 3 only (latency) | the defaults: no schedule stage (one depth) | – | – | 9.2 min |

- **Shallow requests gain most**, as the measurements of `stage_boundaries="auto"` and `batch_order` found ([Loop depth](../user_guide/loop_depth.md)). Confirmed b3, end to end p50 by depth and share 2738.0 against 3795.1 ms and time per token p50 10.6 against 14.7 ms; c 1295.5 against 3079.6 ms and 5.0 against 12.0 ms.
- **Carry costs TTFT.** TTFT p50 was 10–20% higher under carry in every latency run (b3's confirmation 31.4 against 28.4 ms); time per token and end-to-end time more than made up for it, least on longer prompts (b3's 128–512 load, +3.9%).
- **Noise was an engine fault.** On the tree before the eviction fix, searches of the a3 and b3 loads kept the defaults: the default engine's offline baselines drifted 7.2% between runs (the carry engine's 9.2%), so carry's +20.2% and automatic boundaries' +21.0% across engines fell short of the +27.6% needed and `batch_order` longest's +13.3% short of +14.3%; on the latency load carry's +7.8% and carry with automatic boundaries' +9.1% fell short of +10.1% (spreads 3.4% and 1.4%). The prefix cache, filled by each run's prompts, made eviction slower run after run. With the fix and every run starting from an empty prefix cache, the spreads were 1.4% / 2.9% (throughput) and 0.9% / 0.9% (latency).
- **The record applies.** In every A/B the engine with the record started with the chosen values and reported them as `measured`, with a `settings_search` entry.
- The bound stage's engine with graphs up to 512 requests did not start on TML in these searches (out of memory at start-up, on both trees), so the search dropped the stage and kept the bound of 256. The cause was the decode graphs' logits outputs, which grew with the square of the bound; they are shared past 256 rows now ([CUDA graphs](../user_guide/cuda_graphs.md)), and an engine with graphs up to 512 starts (on this load it is KV-bound there and slower than at 256: 8,828 against 10,344 tok/s, with 72 retractions).

## A GPU nobody tuned for

On an H20-class GPU (compute capability 9.0: no trtllm-gen, the Hopper expert kernels, the exactness rules of sm_90) the static rules give FlashInfer attention over 1-token pages, the side stream off, 8192-token forwards and no mixed graphs: H200's choices. What follows the machine by itself or by measurement:

- the decode-size GEMM kernels (timed per shape at first use, then cached);
- the side stream and the chunk, once `scripts/measure_settings.py` has run there: with a seventh of H200's compute, a 1024-token prefill takes about 0.15 s, so the overlap of a prefill with the decode steps and the forward size's per-forward costs move, and the measurements follow them;
- the KV pool (from memory).

What cannot be emulated on our GPUs: MPS (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) limits a process to a share of a B200's SMs, which emulates a smaller GPU of the same kind: compute and bandwidth fall together (at 15% of the SMs: 21% of the GEMM throughput, 25% of the copy bandwidth, launch cost unchanged). An H20 keeps its bandwidth and loses compute; changing one without the other needs clock and power limits, which need root. So the H20's values remain predictions until measured on one.

## Tuning profiles (prototype)

Round 3's exploration, still available: `scripts/autotune.py MODEL_DIR --out profile.json` calibrates up to 24 tunables (server arguments, kernel switches) through the repository's own benchmarks, each candidate in a process of its own against the defaults measured throughout, and writes a profile; `SIMPLELOOP_TUNING_PROFILE=profile.json` applies it at every start (its environment switches when the package is imported, its server arguments where the caller left them unset; a profile calibrated for another GPU, driver, engine version or model is refused). It takes 4–13 minutes per model for the kernel settings and 5–10 for the scheduling settings. On B200 it rediscovered the hand-tuned defaults (one of 46 alternatives won: 16384-token prefill chunks for Nanbeige), on H200 none of 13.
