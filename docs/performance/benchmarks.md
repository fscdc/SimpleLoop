# Benchmarks

Throughput against vLLM and SGLang: fixed batches, high concurrency, the newer checkpoints, two GPUs, the HTTP server and LFlash speculative decoding. Single-GPU rows are bf16 on one GPU, measured on 2026-12-03 on the tree of the fourth round of work (H200 launch latency and online defaults, dense decode kernels and refills, the kernel cache and settings registry, the all-reduce kernels of several GPUs); LFlash per prompt set in the paper's setting, 2026-12-01 / 02.

## Setup

- **Workload:**
    - prompts of random tokens, 1024 tokens in and 256 out;
    - greedy decoding with `ignore_eos`;
    - prefix caching off.
- **Procedure** (`scripts/bench_throughput.py`):
    1. one untimed warm-up at each batch size;
    2. two prefill-only runs, of which the faster counts;
    3. one full run.

    Decode time is the difference between the full run and the prefill. Against the slope of runs of two output lengths (`--decode-by-slope`), this reads decode throughput up to 1.3% low, for ours and the baselines alike; ratios move by at most 0.7%, less than they move between jobs (about ±1%).

- **Test environment:**
    - B200: nodes of 8× NVIDIA B200 180 GB, Intel Xeon Platinum 8570 CPUs, driver 595.91;
    - H200: NVIDIA H200 141 GB;
    - the same code and environment on both GPU types: PyTorch 2.15 (CUDA 13.2), Triton 3.9, FlashInfer 0.7.6;
    - the baselines run from environments of their own, in the versions listed under **Baselines** below.
- **Default backends:**
    - attention: FlashInfer over 1-token pages on H200, trtllm-gen over 64-token pages on B200;
    - Inkling 2 Mini runs at checkpoint precision.
- **Same node, back to back.** For each GPU type, ours and every baseline ran in one job on one node, so node-to-node variance does not enter the ratios; ratios from different jobs compare within about 10%. In compute-bound phases both GPU types run at their power cap (B200 about 1000 W with the SM clock down to 1170–1680 MHz, H200 about 595 W at 1320–1500 MHz), ours and the baselines alike.
- **Baselines:**
    - vLLM 0.34.0 (Dory, IQuest);
    - SGLang 0.5.23 (Nanbeige, IQuest);
    - vLLM nightly 0.34.1rc1.dev138 for Inkling, which has a native `Inkling2LoopForConditionalGeneration`.

    The baselines are measured for speed only; their outputs are not checked.

- **Baseline caveats:**
    - SGLang's IQuest skips the checkpoint's gate weights, so its outputs are wrong even though its speed is comparable ([notes](../user_guide/supported_models.md#notes-per-model)).
    - Ouro has no baseline. vLLM supported it natively in v0.11.1–v0.26.0 and then removed it (PR #49786); 0.34 lists `OuroForCausalLM` under `_PREVIOUSLY_SUPPORTED_MODELS` and refuses to load it. SGLang has never had an Ouro model file. The remaining route, HF remote code, is something SimpleLoop does not run.

## Decode

Throughput in tok/s, with per-token latency in parentheses. The ratio divides ours by the faster baseline.

| Model (loops) | Batch | H200 ours | H200 baseline | Ratio | B200 ours | B200 baseline | Ratio |
|---|---|---|---|---|---|---|---|
| Ouro-1.4B (4) | 1 | 192 (5.2 ms) | not supported | — | 253 (4.0 ms) | not supported | — |
| | 16 | 1764 (9.1 ms) | | | 2722 (5.9 ms) | | |
| | 64 | 3079 (20.8 ms) | | | 4934 (13.0 ms) | | |
| Dory-4B (2) | 1 | 198 (5.1 ms) | vLLM 167 (6.0 ms) | **1.18** | 308 (3.3 ms) | vLLM 213 (4.7 ms) | **1.45** |
| | 16 | 2555 (6.3 ms) | 2277 (7.0 ms) | **1.12** | 4260 (3.8 ms) | 3020 (5.3 ms) | **1.41** |
| | 64 | 6946 (9.2 ms) | 6074 (10.5 ms) | **1.14** | 10306 (6.2 ms) | 8684 (7.4 ms) | **1.19** |
| Nanbeige4.2-3B (2) | 1 | 210 (4.8 ms) | SGLang 199 (5.0 ms) | **1.05** | 337 (3.0 ms) | SGLang 285 (3.5 ms) | **1.18** |
| | 16 | 2966 (5.4 ms) | 2616 (6.1 ms) | **1.13** | 4609 (3.5 ms) | 4120 (3.9 ms) | **1.12** |
| | 64 | 7313 (8.8 ms) | 6942 (9.2 ms) | **1.05** | 11807 (5.4 ms) | 11241 (5.7 ms) | **1.05** |
| IQuest-40B (2) | 1 | 22.9 (43.7 ms) | vLLM 21.4 / SGLang 21.7 | **1.06** | 37.5 (26.7 ms) | vLLM 31.2 / SGLang 34.4 | **1.09** (vLLM: 1.20) |
| | 16 | 341 (46.9 ms) | 319 / 313 | **1.07** | 546 (29.3 ms) | 482 / 508 | **1.07** (1.13) |
| | 32 | 621 (51.5 ms) | 593 / 311 | **1.05** | 991 (32.3 ms) | 862 / 884 | **1.12** (1.15) |
| Inkling 2 Mini (3) | 1 | 194 (5.1 ms) | vLLM nightly 160 (6.3 ms) | **1.21** | 349 (2.9 ms) | vLLM nightly 260 (3.8 ms) | **1.34** |
| | 16 | 1968 (8.1 ms) | 1779 (9.0 ms) | **1.11** | 3290 (4.9 ms) | 2842 (5.6 ms) | **1.16** |
| | 32 | 3248 (9.9 ms) | 2798 (11.4 ms) | **1.16** | 5228 (6.1 ms) | 4595 (7.0 ms) | **1.14** |

Notes on the table:

- **IQuest on B200:** the faster baseline is SGLang (its IQuest skips the gate weights). The ratio against vLLM is in parentheses. From the round-13 tree (2026-12-13; both baselines in the same job, each engine twice, alternating); before: 37.5 / 542 / 998 tok/s against vLLM 31.8 / 490 / 874 and SGLang 34.7 / 512 / 899.
- **IQuest on H200, batch 32:** SGLang's 311 tok/s is an anomaly that repeated across runs.
- **Nanbeige and IQuest on H200 at batch 16 / 64 and 16 / 32** are from the round-15 tree (2026-12-13; the baseline in the same job, each engine twice, alternating, decode by the slope of three lengths; SGLang's IQuest from round 4). Round 15 ported round 13's B200 decode work to H200 (the fused add + RMSNorm, the rope + K/V store, Dory's nGPT kernels and the SiLU load their weights before the dependent-launch wait) and runs the listed decode GEMMs as Triton kernels with cuBLAS's bits, launched with PDL (`kernels/decode_gemm.py`; [CUDA graphs](../user_guide/cuda_graphs.md)): decode steps 5.87 → 5.37 ms (Nanbeige, batch 16), 53.1 → 51.2 ms (IQuest, batch 32), outputs bit-identical. Before, in the same job: Nanbeige 2685 / 7227 tok/s (1.03 / 1.04), IQuest 334 / 609 (1.05 / 1.03).
- **Inkling:** vLLM's H200 path skips the checkpoint's activation quantization; ours runs it.
- **Inkling on H200** is from the round-12 tree with H200's 16384-token prefill chunks (2026-12-13; vLLM nightly in the same job: three runs alternating with our two, all three averaged; ours equal in both runs). Before: 194 / 1954 / 3221 tok/s against 157 / 1746 / 2747 (1.23 / 1.12 / 1.17): ours moved 0–1%, this vLLM nightly decodes 2% faster than the one of 2026-12-02.
- **Dory and Nanbeige on B200 at batch 16 / 64** are from the round-13 tree (2026-12-13; the baseline in the same job, each engine twice, alternating, decode by the slope of three lengths). Round 13's decode work on B200 (the fused add + RMSNorm and the rope + K/V store load their weights and tables before the dependent-launch wait, embeddings and decode-graph attention tables by one kernel each, decode logits kept in bf16 for the greedy pick, no copy of unrequested log-probabilities; [Key techniques](../design/techniques.md)) keeps every output bit-identical. Before: Dory 4046 / 10029 tok/s against 3015 / 8755 (1.34 / 1.15), Nanbeige 4356 / 11394 against 4135 / 11269 (1.05 / 1.01); the same job's round-12 tree: Dory 4070 / 10001, Nanbeige 4374 / 11439.
- **Inkling on B200** is from the round-15 tree (2026-12-13; vLLM nightly in the same job, two runs each, alternating). vLLM's first run in a job compiles kernels inside its timed batch-16 window: it is left out. Round 15's decode message gates unroll their down GEMV's K loop (2–3 µs off each of its calls; the same bits): batch 1 321 → 349 tok/s against the round-14 tree in the same job, batch 16 / 32 level. Round-12 tree: 310 / 3269 / 5195 tok/s against 259 / 2845 / 4570 (1.20 / 1.15 / 1.14); before round 12: 311 / 3142 / 5048 against 261 / 2888 / 4591 (1.19 / 1.09 / 1.10).
- **Dates:** every row is from 2026-12-03, on the tree of the fourth round. B200: another benchmark shared the node (CPU load up to 42). H200: CPU load up to 24. Re-measured on H200 with the round-13 tree (2026-12-13; baselines in the same job, two runs each, alternating): Nanbeige 2720 / 7101 tok/s at batch 16 / 64 against SGLang 2661 / 6851 (1.02 / 1.04), IQuest 332 / 595 against vLLM 320 / 589 (1.04 / 1.01), the same ratios as in the table (round 13's decode kernels run on B200 only).

## Prefill

Throughput in tok/s at batch 1 / 16 / the largest batch, with ratios in parentheses. Batch 16 and the largest batch of Dory, Nanbeige and IQuest (vLLM and SGLang on B200, vLLM on H200) are from the round-11 tree (2026-12-11), each against its baseline in the same job, the best prefill wall of two alternating rounds; Inkling on H200 at batch 16 / 32 from another job on another node (the same Inkling code; on the dense models' H200 node, 1.07–1.11 / 1.07–1.08). Batch 1, and SGLang's IQuest on H200, are from round 4. Batch 1 runs in prefill graphs, which this round did not change. Dory's and IQuest's B200 columns are from the round-14 tree (2026-12-13; the baselines in the same job, best of two alternating rounds): from 2048 rows Dory's nGPT kernels load after the dependent-launch wait under a register cap and its rope + q/k norm + KV store runs over every head of a token tile (built at start-up), and its `o_proj` and `down` products take cuBLASLt algorithms measured faster with cuBLAS's bits; IQuest's single-prompt forward takes such algorithms at its 1024-row bucket (`kernels/gemm.BUCKET_ALGOS`; [CUDA graphs](../user_guide/cuda_graphs.md)). Against the round-13 tree in the same jobs: Dory 90.0k / 97.5k / 98.0k, IQuest 7.72k / 8.47k / 8.46k. Nanbeige, which round 14 did not change, measured 84.5k / 95.6k / 94.4k against SGLang's 71.3k / 93.2k / 90.4k in Dory's job (1.18 / 1.03 / 1.04). IQuest's H200 column is from the round-15 tree (2026-12-13; vLLM in the same job, best of two alternating rounds): its 1024-row bucket takes measured cuBLASLt algorithms on H200 too (3.72k tok/s at batch 1 against 3.59–3.64k without them); batch 16 / 32 are bound by the GEMMs at the power cap and did not move. Inkling's B200 column is from the round-16 tree (2026-12-13; vLLM nightly in the same job: three runs alternating with our two, best of each, vLLM's first batch-16 window left out as it compiled kernels): from 2048 query tokens the staggered prefill attention runs two programs per SM (two pipeline stages and at most 128 registers per thread, the same bits; [Inkling 2 Mini kernels](../design/inkling_kernels.md)). The round-15 tree in the same job: 57.0k / 99.7k / 99.4k.

| Model | H200 ours | H200 baseline | B200 ours | B200 baseline |
|---|---|---|---|---|
| Ouro | 49.3k / 50.2k / 48.4k | — | 77.1k / 108.6k / 104.1k | — |
| Dory | 45.8k / 50.1k / 48.9k | vLLM 40.4k / 47.9k / 46.2k (**1.13** / **1.05** / **1.06**) | 90.2k / 102.9k / 100.8k | vLLM 69.1k / 95.7k / 95.9k (**1.31** / **1.08** / **1.05**) |
| Nanbeige | 43.2k / 45.8k / 44.0k | SGLang 39.6k / 42.6k / 41.3k (**1.09** / **1.08** / **1.06**) | 84.8k / 99.3k / 95.8k | SGLang 71.3k / 94.2k / 92.0k (**1.19** / **1.06** / **1.04**) |
| IQuest | 3.73k / 3.79k / 3.79k | vLLM 3.61k / 3.71k / 3.70k, SGLang 3.54k / 3.63k / 3.62k (**1.03** / **1.02** / **1.02**) | 8.02k / 8.49k / 8.46k | vLLM 7.71k / 8.27k / 8.29k, SGLang 7.49k / 8.37k / 8.34k (**1.04** / 1.01 / 1.01) |
| Inkling 2 Mini | 25.9k / 34.5k / 34.4k | vLLM nightly 16.2k / 29.2k / 30.9k (**1.59** / **1.18** / **1.11**) | 57.6k / 99.9k / 99.1k | vLLM nightly 48.5k / 85.5k / 87.4k (**1.19** / **1.17** / **1.13**) |

## H200 → B200

| | Ours | Baselines |
|---|---|---|
| Decode, dense models | 1.32–1.66× | 1.27–1.64× (SGLang's IQuest at batch 32 on H200 left out) |
| Decode, Inkling 2 Mini | 1.61–1.80× | vLLM nightly 1.60–1.64×: FP4 / MXFP8 tensor cores on B200, W4A16 on H200 |
| Prefill at batch ≥ 16, dense models | 2.1–2.3× | 2.0–2.2× |

## Summary

**Dense models.** On the same node the four dense models are ahead of vLLM / SGLang in every cell (none below 1.01× since round 15):

- Batch-1 decode leads for every model on both GPUs (1.05–1.45×), and batch-1 prefill for Dory and Nanbeige (1.09–1.32×).
- Dory leads in every cell on both GPUs (1.05–1.45×), and Nanbeige in every decode cell (1.05–1.18× since round 15; round 13 took its B200 decode at batch 16 / 64 from 1.05 / 1.01× to 1.12 / 1.05× SGLang).
- Closest (1.01–1.02×): IQuest's prefill at batch 16 / 32 on both GPUs (batch 1: 1.04× on B200 since round 14, 1.03× on H200 since round 15). Round 15 (2026-12-13) took the H200 decode of Nanbeige at batch 16 / 64 to 1.13 / 1.05× SGLang (from 1.02 / 1.04× in the round-13 re-measurement, 1.03 / 1.04× for the round-14 tree in the same job) and of IQuest at batch 16 / 32 to 1.07 / 1.05× vLLM (from 1.04 / 1.01×, and 1.05 / 1.03×). Round 12 (2026-12-12) took IQuest-40B's offline long prompts from level to 1.03× vLLM and Nanbeige's long-context cells to 1.01–1.13× SGLang ([Long context](#long-context)). Round 11 (2026-12-11) moved Nanbeige's prefill out of this list: 1.06–1.08× SGLang on H200 and 1.04–1.06× on B200 (final-layer pruning and measured cuBLASLt algorithms, below). Since round 10 (wide RoPE + K/V store for forwards of 512 tokens or more, no zero-fill of FlashInfer's prefill output on H200), Nanbeige's prefill at batch 64 on H200 is 1.02× SGLang (41855 against 40871 tok/s; 1.01× before) and at batch 16 went from 0.985× to 1.00×.

**Inkling 2 Mini decode** (2026-12-02). With the checkpoint's declared numerics, it decodes 1.23× / 1.12× / 1.17× as fast as vLLM nightly at batch 1 / 16 / 32 on H200 and 1.19× / 1.09× / 1.10× on B200 (round 12: 1.21× / 1.11× / 1.16× on H200 against a vLLM nightly 2% faster than before, 1.20× / 1.15× / 1.14× on B200; round 15: 1.34× / 1.16× / 1.14× on B200), and its decode step is ahead at every batch size on both ([per-step table](#high-concurrency)). On B200 the step at batch 1 went from 4.21 to 3.36 ms on 2026-12-01 (vLLM nightly: 3.88), with outputs bit-identical to before:

- the MoE routing (top-k, the row layout and the quantized gate/up operand of up to 64 tokens) runs as one launch instead of three;
- on sm_100 the kernels load or prefetch what the step does not write before their programmatic-dependent-launch wait ([Inkling 2 Mini kernels](../design/inkling_kernels.md));
- 942 kernels per step against vLLM nightly's 948 (1,038 before).

**Inkling 2 Mini prefill** (2026-12-02). At fixed batches it runs at 1.46× / 1.07× / 1.05× of vLLM nightly at batch 1 / 16 / 32 on H200, and 1.15× / 1.21× / 1.03× on B200 (round 11: 1.46× / 1.09× / 1.07× and 1.17× / 1.16× / 1.12×; the earlier 1.21× was a slow vLLM run). Round 12 gave H200 B200's 16384-token chunks (2026-12-13; [KV cache](../user_guide/kv_cache.md#chunked-prefill-and-retraction)): 1.59× / 1.18× / 1.11× on H200 (vLLM nightly in the same job; the prompts of a batch fill 16,384-token forwards instead of 8192, and the round-12 start-up compiles every kernel variant before the timed run). One 8 × 1024 prefill step, critical path:

- **B200, 87.9 ms against 91.5 (1.04×; 101.1 before the third round).** Two changes made the difference ([Inkling 2 Mini kernels](../design/inkling_kernels.md)):
    - the prefill attention reads each key block's bias tile with one TMA load from a staggered bias table, with the same bits: its 48 calls take 16.2 ms instead of 21.5;
    - the SwiGLU between the expert GEMMs takes its tanh, exponential and reciprocal from the GPU's approximate instructions, as vLLM's kernels do (12.1 → 7.3 ms; vLLM 6.8). This is the one approximation, on by default on B200 and H200: [SwiGLU math](../user_guide/expert_precision.md#swiglu-math) has its effect on the outputs and `swiglu_math="exact"`.
- **H200, 243.0 ms against 254.6 (1.05×; vLLM nightly measured on 2026-11-30).** The NVFP4 expert GEMMs, from the checkpoint's 4-bit codes, and the activation quantizer take most of it; vLLM's W4A16 GEMMs skip the activation quantization. The prefill attention is ahead (21.1 ms against 36.5 before the staggered table).

## High concurrency

Measured on 2026-12-03 (H200 on the fifth round's tree, B200 on the fourth's; first on 2026-11-30) with `scripts/bench_serving.py` ([Benchmarking](../developer_guide/benchmarking.md#high-concurrency)): ours and each baseline back to back on one node per GPU type, every engine bounded at 256 running requests. Three workloads:

- **fixed lengths:** random tokens, 1024 in and 256 out, `ignore_eos`;
- **variable lengths** (`--range-ratio 0.25`): random tokens, inputs uniform in [256, 1024] and outputs in [64, 256], `ignore_eos`;
- **real text:** Dolly-15k prompts (instruction and context) through each model's chat template (about 100 tokens on average, 270 at p90, at most 1024), ending at the model's EOS / stop tokens or after 512 tokens (`--prompts-file`, `--stop-at-eos`). Each engine's outputs end where its own sampling ends them, and tok/s counts the tokens it produced.

**Offline: all requests submitted at once (Dory and Nanbeige 1024, IQuest 256, Inkling 512), output tok/s.**

| Model | Workload | H200 ours | H200 baseline | B200 ours | B200 baseline |
|---|---|---|---|---|---|
| Dory-4B | fixed | 5551 | vLLM 4932 (**1.13**) | 10374 | vLLM 9777 (**1.06**) |
| | variable | 5992 | 5367 (**1.12**) | 11063 | 10170 (**1.09**) |
| | real text | 15157 | 13284 (**1.14**) | 25712 | 20350 (**1.26**) |
| Nanbeige4.2-3B | fixed | 5452 | SGLang 5085 (**1.07**) | 10994 | SGLang 10268 (**1.07**) |
| | variable | 5870 | 5281 (**1.11**) | 11682 | 10156 (**1.15**) |
| | real text | 16325 | 15747 (**1.04**) | 31279 | 28329 (**1.10**) |
| IQuest-40B | fixed | 532 | vLLM 500 (**1.06**), SGLang 311 (**1.71**) | 1132 | vLLM 1033 (**1.10**), SGLang 720 (**1.57**) |
| Inkling 2 Mini | fixed | 4003 | vLLM nightly 3616 (**1.11**) | 8998 | vLLM nightly 6756 (**1.33**) |
| | variable | 3935 | 3277 (**1.20**) | 8680 | 6618 (**1.31**) |
| | real text | 7781 | 6608 (**1.18**) | 14657 | 10712 (**1.37**) |

H200, here and in the shared-prefix table: the round-16 tree (2026-12-14; each baseline in the same job, two runs each, alternating, the shared prefixes one each; IQuest from the round-15 tree, whose IQuest path round 16 does not change). Before, from the fifth round's tree: Dory 5638 / 6121 / 15625 against 5083 / 5530 / 13655, Nanbeige 5436 / 5895 / 16760 against 5242 / 5446 / 16229, IQuest 526 against 503 / 312, Inkling 4038 / 3973 / 7802 against 3712 / 3369 / 6757; shared prefixes 12178 / 11969 / 7218 against 8704 / 5574 / 6211. B200, here and in the shared-prefix and online tables below: the round-15 tree (2026-12-13; one job per model, each baseline in the same job, two runs each, alternating; the tables give the mean). Round 16 changed B200's serving path only by measured cuBLASLt algorithms at six prefill-graph buckets (about 1% of those graphs' critical path, the same bits) and by the HTTP detokenizer below. Round 17 lists 16 more (Nanbeige and Dory at their other prefill buckets of 384–896 rows: those graphs' critical path −0.2 to −3.8%, the same bits; [CUDA graphs](../user_guide/cuda_graphs.md)): on one node against the round-16 tree (2026-12-14; one job per model, two runs each, alternating, the baseline in the same job), Nanbeige's variable-length online TTFT p50 went from 12.8–12.9 to 12.3–12.4 ms and its end-to-end p50 from 0.60 to 0.59 s; every other cell, offline and online, was level. Round 19 converts and scales Dory's logits in one kernel on B200 (`triton_ops.scale_columns`, the same fp32 product, the same bits; 124 → 35 µs per decode step at 256 requests): on one node against the round-18 tree (2026-12-14; two jobs, alternating; fixed and variable lengths two runs each, real text one), Dory fixed lengths +0.3%, variable lengths +0.4%, real text +0.75%. Before, from the fourth round's tree (Dory and Nanbeige fixed lengths from the round-13 tree): Dory 10279 / 10750 / 24791 against 9807 / 10182 / 20360, Nanbeige 10801 / 11198 / 29887 against 10138 / 9997 / 28326, IQuest 1115 against 1028, Inkling 8742 / 8413 / 14202 against 6697 / 6486 / 10740. Round 13 also launches a prefill admitted while requests decode behind the decode step in flight, before that step is read back (`REFILL_BEHIND_DECODE`, the same forwards): on one node against the round-12 tree, Nanbeige variable / real text +2.0% / +3.3%, Dory +1.3% / +3.0%, together with the decode kernels above (every request's tokens and log-probabilities identical).

- **Refills in batches.** Fixed lengths hide a stall that the other two workloads expose: with prefill first, the slots that requests free one by one were each refilled by a small prefill step, and every such step stalled the whole decode batch (B200, Dory, variable lengths: 409 prefill steps of 1.6k tokens took half the run, 0.80× of vLLM; real text 0.78×). Freed slots are now refilled once at least `prefill_refill_min` of them can be (default `max_running_requests // 8` from a bound of 128, else 1; or after a bounded time), and a prefill step that used its whole token budget is followed by the next one, so a wave still fills to the bound ([Chunked prefill and retraction](../user_guide/kv_cache.md#chunked-prefill-and-retraction)).
- **Windowed KV pools** ([KV cache and memory](../user_guide/kv_cache.md#kv-families-windowed-slots-get-pools-of-their-own)) are what let the windowed models keep 256 requests running: before them, Inkling held at most 167 at once on B200 and retracted 89 times (0.50× of vLLM), IQuest held 132 (0.90×).
- **IQuest** requests cannot stop early here (`ignore_eos`, no stop tokens), so admission reserves KV for all the tokens they will generate: no retractions (10 on H200 and 3 on B200 before), with at most 115 (H200) and 165 (B200) of the 256 running at once.
- **Inkling 2 Mini** went from 0.93× to 1.04× (H200) and from 1.06× to 1.19× (B200) with the 2026-11-29 kernel work ([Inkling 2 Mini kernels](../design/inkling_kernels.md)): an exact SwiGLU + NVFP4 activation quantizer twice as fast (B200), the decode attention's launch rule (deeper pipelines, split counts that fill whole waves), the fused conv + AttnRes kernel's constants staged in shared memory, and on H200 expert GEMMs that read the checkpoint's 4-bit codes ([Hopper](../design/inkling_kernels.md#hopper)). The decode work of 2026-12-01 (the routing as one launch, loads before the PDL wait on B200) took B200 to 1.21× / 1.07× / 1.22× with fixed lengths, variable lengths and real text, the prefill work of the third round (the attention's bias through TMA, the approximate SwiGLU) to 1.31× / 1.16× / 1.25×, and the fourth round's refill rule to 1.31× / 1.30× / 1.32× (H200: 1.09× / 1.18× / 1.15×). Its decode steps and prefill are in the table below.

**Inkling 2 Mini per step, ours and vLLM nightly (critical path in ms; `scripts/profile_compare/`).**

| | H200 ours | H200 vLLM nightly | B200 ours | B200 vLLM nightly |
|---|---|---|---|---|
| decode, batch 1 | 4.67 | 5.99 (**1.28**) | 3.15 | 3.90 (**1.24**) |
| decode, batch 16 | 8.05 | 8.76 (**1.09**) | 4.86 | 5.66 (**1.16**) |
| decode, batch 64 | 13.36 | 16.34 (**1.22**) | 7.79 | 8.99 (**1.15**) |
| decode, batch 128 | 19.57 | 22.82 (**1.17**) | 12.00 | 15.58 (**1.30**) |
| decode, batch 256 | 31.79 | 36.57 (**1.15**) | 17.58 | 25.56 (**1.45**) |
| prefill, 8 × 1024 tokens | 243.0 | 254.6 (**1.05**) | 82.2 | 90.9 (**1.11**) |

Measured on the third round's tree, except B200 prefill: the round-16 tree (2026-12-13; vLLM nightly in the same job; the round-15 tree: 82.4 ms), and B200 decode at batch 1–128: the round-12 tree (2026-12-12), ours and vLLM nightly in one job, ours the same in two runs (the base tree: 3.20 / 5.08 / 8.47 / 12.28 ms). Round 12's decode work on B200 (prefetches of the decode attention's K / V rows into L2, loads before the dependent-launch wait in four more kernels, a packed top-k, the LM head's softcap and the greedy pick as Triton kernels; [Inkling 2 Mini kernels](../design/inkling_kernels.md)) keeps the outputs bit-identical. Before: B200 ours and vLLM nightly in one job, 2026-12-02, ours the mean of two runs. H200 decode: the round-16 tree (2026-12-14; vLLM nightly in the same job). Round 16 runs five more of Inkling's decode kernels with their loads before the PDL wait on H200, the unrolled message down GEMV and, up to batch 49, the decode attention's K / V prefetch ([Inkling 2 Mini kernels](../design/inkling_kernels.md)), with the same bits: on one node, decode by slope at batch 1 5.10 → 4.68 ms against the round-15 tree, level at batch 16–64. Before: ours, 2026-12-02, 5.10 / 8.19 / 13.45 / 19.09 / 31.40 ms, against vLLM nightly from 2026-11-30 (8.56 / 16.28 / 21.74 / 34.89 at batch 16–256). H200 prefill: ours from the same 2026-12-02 job, vLLM nightly from 2026-11-30.

**Shared prefixes: 64 groups (Inkling 32) of 8 requests with the same 1024-token prompt, temperature 1, prefix caching on, output tok/s.**

| Model | H200 ours | H200 baseline | B200 ours | B200 baseline |
|---|---|---|---|---|
| Dory-4B | 11802 | vLLM 8468 (**1.39**) | 21195 | vLLM 19613 (**1.08**) |
| Nanbeige4.2-3B | 11557 | SGLang 5408 (**2.14**) | 22533 | SGLang 11660 (**1.93**) |
| Inkling 2 Mini | 7183 | vLLM nightly 6054 (**1.19**) | 12890 | vLLM nightly 8937 (**1.44**) |

- Each group's prompt is computed once: the first request is prefilled and its prompt cached right away, and the other seven wait one round and reuse it (H200: 458k of 524k prompt tokens reused; B200, whose 64-token pages leave a hit's last page to compute, 430k, as many as vLLM on both). SGLang reused none here, since all requests arrive together.
- **Sharers sit next to each other in the decode batch** ([Prefix cache](../user_guide/kv_cache.md#prefix-cache)), so the attention reads their shared KV once from HBM and the other times from L2. That was Dory's B200 gap (0.76× of vLLM before): its decode step at this load took 12.8 ms in arrival order and takes 10.0 ms grouped.

**Ouro-1.4B with `kv_policy="last_loop"`** (the paper's lossy decode-time KV sharing, [KV cache and memory](../user_guide/kv_cache.md#ouro-with-last_loop)), 2026-11-28: 1/4 of the KV memory (H200: 158k → 634k tokens), but every loop still reads the whole context, so a decode step reads as many KV bytes as with the default `per_loop`. The throughput gain is the larger batch that fits:

| output tok/s | H200 `per_loop` | H200 `last_loop` | B200 `per_loop` | B200 `last_loop` |
|---|---|---|---|---|
| 1024 requests, bound 256 | 2814 | 3158 (+12%) | 4740 | 5179 (+9%) |
| 1024 requests, bound 512 | 2813 | 3099 (+10%) | 4728 | 5418 (+15%) |
| 512 requests, 1024-token outputs, bound 512 | 2536 | 2929 (+15%) | 4206 | 4755 (+13%) |

**Online: Poisson arrivals, in ms (end-to-end in s).** Dory and Nanbeige: 512 requests at 16 per second (real text: 8); Inkling: 256 at 8 per second (real text: 4).

| | TTFT p50 / p99 | ITL p50 / p99 | end-to-end p50 |
|---|---|---|---|
| **Fixed lengths** | | | |
| Dory, H200: ours / vLLM | 35.0 / 95.8 vs. 59.8 / 147 | 9.1 / 34.5 vs. 12.5 / 49.2 | 3.54 vs. 4.25 |
| Dory, B200 | 15.0 / 35.6 vs. 28.0 / 54.2 | 4.3 / 11.3 vs. 5.9 / 16.0 | 1.27 vs. 1.77 |
| Nanbeige, H200: ours / SGLang | 35.2 / 108 vs. 43.9 / 124 | 8.8 / 36.8 vs. 9.8 / 85.2 | 3.63 vs. 3.96 |
| Nanbeige, B200 | 15.8 / 38.4 vs. 18.8 / 38.5 | 4.1 / 10.6 vs. 4.3 / 21.9 | 1.20 vs. 1.33 |
| Inkling, H200: ours / vLLM nightly | 65.9 / 139 vs. 159 / 288 | 10.3 / 51.5 vs. 13.2 / 83.0 | 3.64 vs. 5.62 |
| Inkling, B200 | 21.6 / 45.4 vs. 35.6 / 357 | 5.0 / 22.1 vs. 5.6 / 26.5 | 1.47 vs. 1.74 |
| **Variable lengths** | | | |
| Dory, H200 | 24.7 / 61.6 vs. 35.8 / 68.6 | 6.1 / 20.8 vs. 7.6 / 23.2 | 1.17 vs. 1.44 |
| Dory, B200 | 12.1 / 25.1 vs. 21.6 / 34.5 | 3.5 / 8.6 vs. 5.2 / 11.6 | 0.61 vs. 0.92 |
| Nanbeige, H200 (round 18, four runs) | 23.6–24.3 / 64.9–67.3 vs. 27.9–29.0 / 67.6–70.1 | 5.8 / 21.9–22.3 vs. 6.2 / 39.3–40.8 | 1.10–1.12 vs. 1.31–1.32 |
| Nanbeige, B200 (round 17) | 12.3–12.4 / 27.1–27.5 vs. 15.4–16.0 / 26.7–31.5 | 3.3 / 8.9 vs. 3.7 / 11.7–12.6 | 0.59 vs. 0.68 |
| Inkling, H200 | 41.8 / 99.0 vs. 104 / 241 | 8.4 / 38.8 vs. 10.4 / 85.3 | 1.85 vs. 2.71 |
| Inkling, B200 | 20.1 / 38.8 vs. 35.0 / 71.5 | 4.2 / 19.2 vs. 5.0 / 27.2 | 0.82 vs. 1.07 |
| **Real text** | | | |
| Dory, H200 | 12.2 / 22.8 vs. 19.8 / 40.2 | 5.5 / 7.6 vs. 6.2 / 11.3 | 1.87 vs. 2.17 |
| Dory, B200 | 5.8 / 13.6 vs. 17.7 / 28.9 | 3.3 / 5.5 vs. 5.0 / 11.2 | 1.10 vs. 1.70 |
| Nanbeige, H200 | 11.6 / 22.9 vs. 16.1 / 26.8 | 5.5 / 8.2 vs. 5.9 / 10.2 | 2.87 vs. 3.16 |
| Nanbeige, B200 | 5.7 / 12.1 vs. 13.0 / 22.3 | 3.2 / 5.5 vs. 3.7 / 9.0 | 1.71 vs. 1.98 |
| Inkling, H200 | 25.1 / 50.9 vs. 39.9 / 156 | 10.7 / 21.6 vs. 11.6 / 24.3 | 4.61 vs. 5.22 |
| Inkling, B200 | 14.0 / 23.4 vs. 34.2 / 885 | 5.0 / 9.2 vs. 6.0 / 25.8 | 2.23 vs. 2.92 |

H200 rows: the round-15 tree (2026-12-13; each baseline in the same job, two runs each, alternating; the means, and both runs where they overlap). Nanbeige's variable-length row is from round 18 (2026-12-14; two jobs on two nodes, two runs of each engine per job, alternating; the range of the four runs): its TTFT p99 was below the adjacent SGLang run in all four rounds (mean 66.0 against 69.05 ms). The round-18 base without the new H200 prefill entries was ahead too (mean 66.75), so the lead is not theirs; round 16 had this cell level on one node (63.5 / 64.5 against 60.3 / 69.6).

- **Interleaved prefill.** A prefill step stalls every decoding request. While requests decode and at most four wait (`prefill_interleave_waiting`; four then, now 2 on H200 and 4 elsewhere), a prefill takes one request and the decode step the others are owed follows it at once: the GPU runs decode, prefill, decode back to back, and an inter-token gap spans one prompt and one decode step instead of a chain of prefills ([Chunked prefill and retraction](../user_guide/kv_cache.md#chunked-prefill-and-retraction)). On one H200 node, fixed lengths, ITL p99 went from 93 / 120 / 173 ms with prefill always first to 37 / 39 / 77 (Dory / Nanbeige / Inkling), for a TTFT p50 1–8 ms higher. Offline batches keep prefill first.
- **A deeper queue, and the side stream** (2026-12-01). When more than `prefill_interleave_waiting` requests wait while others decode, a prefill slot drains several of them with one prefill graph each, launched back to back (`prefill_drain_tokens`), instead of one eager forward of several requests, whose first use of each batch shape set the first-token tail (H200, Nanbeige, fixed lengths: TTFT p99 256 → 156 ms on one node). On B200 a fresh prompt also starts at once on a CUDA stream of its own, beside the decode step in flight (`prefill_side_stream`, on by default from compute capability 10.0; prefill graphs then have a memory pool, a capture stream and attention workspaces of their own): ITL p99 with variable lengths went from 15.3 to 12.1 ms for Nanbeige and from 14.9 to 12.5 for Dory. On H200 it shortened the tails but cost medians (Nanbeige, real text: ITL p50 +5%, end to end +2.7%), so it is off there by default ([KV cache and memory](../user_guide/kv_cache.md)).
- **Late commit and mixed steps** (2026-12-02). With a caller that hands over arrivals while a step runs (the HTTP server, `scripts/bench_serving.py`), the next decode step is launched only when the one in flight is about to end, so a prompt that arrives meanwhile goes right behind it (`decode_late_commit`): TTFT p50 3–28% lower on both GPUs, ITL unchanged. On B200 a decode step runs beside a side-stream prefill until the prefill has about 1.5 decode steps of work left, then waits for it (`prefill_side_gate`), which cut ITL p99 by 18–28% where long prompts arrive. A fresh prompt of up to 1024 tokens can instead ride in the next decode step, one mixed prefill + decode CUDA graph (`prefill_mixed_step`): by default wherever the side stream is not used, which is Inkling 2 Mini on B200 (its state slots keep it off the side stream; ITL p99 10–28% lower, end to end 3–4%) and every model on H200 since the fourth round ([KV cache and memory](../user_guide/kv_cache.md#chunked-prefill-and-retraction)). The earlier `enable_mixed_chunk`, which runs such steps eagerly, stays off.
- **H200's launch latency** (2026-12-03). On H200 one eager kernel launched on a stream other than the default one, after start-up, makes every later kernel launch start about 0.2 µs later for the rest of the process, graphs included (a decode graph of 64 rows: 5.50 → 5.79 ms). The warm-ups of graph captures and of first-use GEMM timing ran on such streams: merely capturing mixed graphs slowed decode 3–4%, and every variable-length and real-text run of ours before this round was measured in that state, after its benchmark warm-up timed a new LM-head shape. They now run on the current stream ([CUDA graphs](../user_guide/cuda_graphs.md#mixed-graphs)). With that, mixed steps became H200's default, and its queue rules are set for it (`prefill_interleave_waiting` 2, `prefill_drain_tokens` 2048 then, 4096 since the fifth round, `prefill_mixed_burst` 2, `prefill_mixed_tokens` 896: [Server arguments](../reference/server_args.md)).
- **Real text's end-to-end times** follow each engine's own output lengths (its sampling ends them), so they vary from run to run by more than the other columns.
- **H200's queue, fifth round** (2026-12-03). A prompt is no longer split into two mixed steps while two or more other prompts wait, a draining slot polls for arrivals until its last prefill is about to end, and H200 drains up to 4096 tokens per slot: Nanbeige's TTFT p99 with variable lengths went from 68.3–68.5 to 66.3–66.6 ms on one node (SGLang there: 64.6), and the 1024-token cells' tails shortened (Nanbeige TTFT p99 121 → 112 ms, ITL p99 55.5 → 37.9), with every ITL p99 unchanged or better. Our engine run with SGLang's own prefill-first policy matches SGLang's p99, so what is left is policy, bursts of 3–4 prompts within ~30 ms.
- **Finer prefill buckets** (round 9, 2026-12-10). Prefill and mixed CUDA graphs come in 64-token buckets up to 1024 tokens (Inkling 2 Mini keeps the coarser ones: each of its graphs costs about 0.25 s of start-up), so a variable-length prompt pads 5.3% of the tokens its graph computes instead of 9.2%. On one H200 node, the tree before the round and this round's alternating twice: Nanbeige TTFT p50 / p99 24.9–25.3 / 68.0–68.6 → 23.8–24.2 / 62.7–62.9 ms (SGLang 0.5.23 there: 27.8 / 66.9), ITL p99 23.1–23.2 → 21.9–22.4 (SGLang 38.3), end to end 1.17 → 1.14 s (SGLang 1.30); Dory TTFT p99 63.4–64.4 → 61.5–62.9 ms (vLLM 0.34: 67.7), end to end 1.21 → 1.20 s (vLLM 1.43). B200 is level. Cost: 3–4 s more start-up on H200 for Nanbeige, under 1 s on B200.
- **H200's MXFP8 experts, round 10** (2026-12-11). Inkling's MXFP8 expert layers run on a CUDA kernel (bf16 wgmma over an exact FP8 decode, bit-identical to the Triton GEMMs it replaces, NaN codes aside; [Inkling 2 Mini kernels](../design/inkling_kernels.md)): the four MXFP8 calls of a 512-token forward take 1.79 instead of 2.34 ms. On one H200 node, the tree before the round and this round's, alternating twice, chat at 16 requests/s: TTFT p99 72.1 / 69.6 → 63.8 / 66.6 ms, ITL p99 28.5 / 29.2 → 28.4 / 28.0; at 32 requests/s end to end p50 −2.5%. Chunking long prompts in mixed steps was measured and not kept: every rule tried bought 2–6 ms of ITL p99 for 6–26 ms of TTFT p99.
- **H200 chat, round 11** (2026-12-11). On one node, servers alternating twice, each serving 8 requests/s first and then 16: at 16 requests/s the round-11 Inkling code has TTFT p50 / p99 31.8–32.1 / 52.1–52.4 ms, ITL p99 19.8–20.0 ms and end to end p50 2.62 s (the tree before it: ITL p99 19.7–20.0), vLLM nightly 49.1 / 973 ms, 25.5 ms and 3.03 s on its second server. Its first server stalled (ITL p99 298.5 ms) while 22 Triton kernel variants compiled into the node's cold cache during the measured run, as on the fresh nodes of round 10, where it stalled on every node; the cause of its TTFT p99 on the warm server is not known. Every online cell on both GPUs is now ahead or level, and every offline cell is ahead.
- **Round 11** (2026-12-11), outputs bit-identical to the tree before it (Inkling, Dory, Nanbeige and IQuest end to end on both GPUs, with the decode GEMMs pinned to cuBLAS in both trees: a changed `kernels/gemm.py` times its per-shape choices again):
    - **Final-layer pruning and measured GEMM algorithms.** In eager prefill forwards of 2048 tokens or more that need only last-token logits, the final loop's last layer runs its output projection, MLP and final norm on the LM head's rows only (Nanbeige, Dory, IQuest; [Final-layer pruning](../user_guide/cuda_graphs.md#final-layer-pruning)), and prefill-sized GEMMs of H200 Nanbeige / IQuest and B200 Nanbeige take cuBLASLt algorithms measured faster than cuBLAS's default, none splitting K, each after its first product equals the default's bit for bit. Prefill on the same node against the tree before it: Nanbeige +3–5%, Dory +1–2%, IQuest +0.5–2%; IQuest's decode at batch 16 on H200 +1.6% (one listed decode shape).
    - **Inkling on B200.** The prompts of one `Engine.generate` call fill a forward up to `chunked_prefill_size` (past `prefill_pack_tokens` a prompt joins only whole, so no prompt is split where the pack rule computes it whole), and the blended gates' norm and blend run as their own kernels: prefill at batch 16 / 32 +10%, 1280×960 images at batch 32 392.5 against 415.6 ms, one 32k request's first token 397–399 against 412–416 ms, the last first token of 8 × 32k 3.18–3.19 against 3.34 s.
    - **Inkling on H200.** The NVFP4 / MXFP8 expert kernel's gated epilogue reads the routing weights from shared memory, loaded with the block's token ids: prefill at batch 16 / 32 +3% (the kernel at 8192 tokens 116.6 → 109.5 ms).

## Newer checkpoints (B200)

Measured on 2026-12-14 on the tree of the round that added them (the round-18 engine plus the new checkpoints; IQuest Thinking with the KV sizing of a long window, [KV cache](../user_guide/kv_cache.md)), one B200 node per model, ours and the baseline in the same job, each engine twice per cell, alternating (the means). No H200 runs yet. The workloads are those of [High concurrency](#high-concurrency), with the same request counts and arrival rates (Inkling 2 Mini Base and TML as Inkling 2 Mini, Nanbeige4.3 as Nanbeige4.2, IQuest Thinking as IQuest); fixed batches read decode tok/s from the slope of three output lengths and prefill tok/s at 1024-token prompts.

Baselines:

- vLLM nightly for Inkling 2 Mini Base and TML-d24-varloop-research. vLLM reads TML's depth from the config when it builds the model, so 1 and 5 passes ran through a copy of the config with the depth set (the weights are the checkpoint's);
- SGLang 0.5.23 for Nanbeige4.3-3B;
- vLLM 0.34.0 and SGLang 0.5.23 for IQuest-Coder-V1-40B-Loop-Thinking, through a copy of the config with `model_type` llama, as for the Instruct model;
- SGLang main (935e115, 2026-12-14), which serves Inkling 2 Mini, as a second baseline for Inkling 2 Mini.

**Fixed batches** (output tok/s, ours against the baseline).

| Model (baseline) | Decode, batch 1 / 16 / 32 | Prefill, batch 1 / 16 / 32 |
|---|---|---|
| Inkling 2 Mini Base (vLLM nightly) | 350 / 3150 / 5132 vs. 261 / 2790 / 4520 (**1.34 / 1.13 / 1.14**) | 57.3k / 100.5k / 99.2k vs. 48.3k / 85.2k / 87.5k (**1.19 / 1.18 / 1.13**) |
| TML, 1 pass (vLLM nightly) | 713 / 6752 / 11162 vs. 575 / 6164 / 10103 (**1.24 / 1.10 / 1.10**) | 119.2k / 227.1k / 227.1k vs. 93.0k / 180.0k / 211.2k (**1.28 / 1.26 / 1.08**) |
| TML, 3 passes (default) | 341 / 3164 / 5045 vs. 259 / 2804 / 4430 (**1.31 / 1.13 / 1.14**) | 57.6k / 101.1k / 99.5k vs. 48.5k / 84.6k / 88.1k (**1.19 / 1.20 / 1.13**) |
| TML, 5 passes | 224 / 2066 / 3280 vs. 164 / 1781 / 2895 (**1.37 / 1.16 / 1.13**) | 38.0k / 64.3k / 63.7k vs. 32.9k / 54.4k / 55.6k (**1.16 / 1.18 / 1.15**) |
| Nanbeige4.3-3B (SGLang 0.5.23), batch 1 / 16 / 64 | **1.21 / 1.12 / 1.05** | **1.21 / 1.02 / 1.04** |
| Inkling 2 Mini (SGLang main) | **1.55 / 1.19 / 1.22** | **2.07 / 2.23 / 2.17** |

**Offline, output tok/s** (every engine bounded at 256 running requests; shared prefixes: groups of 8 with the same 1024-token prompt).

| Model | Workload | Ours | Baseline |
|---|---|---|---|
| Inkling 2 Mini Base | fixed | 8928 | vLLM nightly 6704 (**1.33**) |
| | variable | 8653 | 6596 (**1.31**) |
| TML, 3 passes | fixed | 8819 | vLLM nightly 6670 (**1.32**) |
| Nanbeige4.3-3B | fixed | 10908 | SGLang 10197 (**1.07**) |
| | variable | 11604 | 10041 (**1.16**) |
| | real text | 30118 | 26311 (**1.14**) |
| | shared prefixes | 22418 | 11592 (**1.93**) |
| IQuest Thinking | fixed | 984 | vLLM 900 (**1.09**), SGLang 700 (**1.41**) |
| Inkling 2 Mini | fixed | 9006 | SGLang main 6017 (**1.50**) |
| | variable | 8701 | 5205 (**1.67**) |
| | real text | 14677 | 10260 (**1.43**) |
| | shared prefixes | 12926 | 6351 (**2.04**) |

IQuest Thinking's 984 tok/s comes from the KV sizing of long windows: its 8192-token windows and the full-attention pool now split the KV budget, 144,000 tokens each instead of 115,200 (891 tok/s before).

**Online: Poisson arrivals, in ms (end-to-end in s).**

| | TTFT p50 / p99 | ITL p50 / p99 | end-to-end p50 |
|---|---|---|---|
| Inkling 2 Mini Base, fixed: ours / vLLM nightly | 21.9 / 43.8 vs. 36.0 / 460 | 5.1 / 22.5 vs. 5.8 / 27.1 | 1.50 vs. 1.78 |
| Inkling 2 Mini Base, variable | 20.4 / 38.2 vs. 34.8 / 73.0 | 4.2 / 19.3 vs. 5.1 / 27.1 | 0.83 vs. 1.07 |
| Nanbeige4.3, fixed: ours / SGLang | 16.1 / 37.8 vs. 19.2 / 37.3 | 4.1 / 10.9 vs. 4.3 / 21.9 | 1.20 vs. 1.33 |
| Nanbeige4.3, variable | 12.6 / 27.5 vs. 15.6 / 29.9 | 3.3 / 9.0 vs. 3.7 / 12.9 | 0.60 vs. 0.68 |
| Nanbeige4.3, real text | 5.7 / 12.7 vs. 12.4 / 20.4 | 3.2 / 5.4 vs. 3.6 / 8.6 | 1.66 vs. 1.94 |
| IQuest Thinking, 256 at 2 per second: ours / vLLM / SGLang | 182 / 402 vs. 238 / 505 vs. 202 / 434 | 33.2 / 156 vs. 37.8 / 179 vs. 37.2 / 270 | 11.2 vs. 13.0 vs. 13.0 |
| Inkling 2 Mini, fixed: ours / SGLang main | 21.8 / 44.4 vs. 44.0 / 88.9 | 5.0 / 22.2 vs. 7.1 / 40.5 | 1.47 vs. 2.35 |
| Inkling 2 Mini, variable | 20.3 / 36.6 vs. 37.0 / 69.8 | 4.2 / 19.2 vs. 5.6 / 38.1 | 0.82 vs. 1.28 |
| Inkling 2 Mini, real text | 13.8 / 23.6 vs. 21.4 / 39.6 | 5.0 / 9.2 vs. 6.4 / 18.8 | 2.25 vs. 2.96 |

- vLLM nightly's TTFT p99 on Inkling 2 Mini Base with fixed lengths (460 ms; 215 / 705 in its two runs) had only the benchmark's own warm-up, so that tail is not a fair comparison.
- **Not ahead:** Nanbeige4.3's TTFT p99 with fixed lengths, 37.8 against SGLang's 37.3 ms (0.99×; Nanbeige4.2's in the table above is 38.4 against 38.5).

**Long context.**

- **Nanbeige4.3-3B against SGLang 0.5.23.** First token at 32k / 128k / 256k tokens: 777 / 8335 / 30547 against 793 / 8566 / 31276 ms. Inter-token gap: 3.79 / 6.18 / 9.47 against 4.36 / 6.76 / 9.96 ms; 8 requests of 32k: 9.63 against 9.90 ms. One prompt of 520,000 tokens: first token 115.5 against 118.2 s, gap 15.79 against 16.35 ms.
- **Inkling 2 Mini against SGLang main.** First token at 8k / 32k / 128k: 93 / 392 / 2078 against 209 / 760 / 3656 ms. Inter-token gap: 2.97 / 3.08 / 3.53 against 4.48 / 4.43 / 4.88 ms. 8 requests of 32k: the last first token at 3.16 against 6.13 s, gap 5.26 against 6.26 ms.
- **IQuest Thinking offline**, 32 prompts of 8k–32k tokens, at most 32 running: 148.9 s against vLLM's 147.4 (**0.99×, not ahead**) and SGLang's 188.3. vLLM's one shared block pool holds 223k tokens for both loops; ours has two pools of 144k each, so prompts of this length fill the full-attention pool first.

**SenseNova-Loop-9B** has no baseline: neither vLLM nor SGLang serves it. At its default precision it decodes 151 output tok/s at batch 1 and runs 4,331 with 256 running; the table is in [SenseNova-Loop-9B](../design/sensenova.md#speed).

## Mixed-depth batches

Ouro and Dory are trained for several depths, and every request picks its own (`num_loops`). Since round 8 a decode batch whose requests run different depths replays a CUDA graph ("depth graphs", [CUDA graphs](../user_guide/cuda_graphs.md)); before, such a batch ran eagerly. No other engine serves per-request depth, so the reference is this engine: the same requests in the round-7 tree (eager), and all of them at one depth (graphs). Measured on 2026-12-09 with `scripts/bench_depth_mix.py`: 1024-token prompts (512 at batch 256), depths 1–4 in equal shares, the two trees alternating twice on one node.

Decode step time, ms, at batch 16 / 64 / 256:

| GPU, model | Eager (round 7) | Depth graphs | Speed-up | All at depth 4 |
|---|---|---|---|---|
| B200, Ouro-1.4B (ByteDance Seed) | 120.0 / 76.0 / 40.3 | 5.18 / 10.00 / 17.85 | **23 / 7.6 / 2.3×** | 5.71 / 12.46 / 22.8 |
| B200, Dory-4B (NVIDIA) | 148.8 / 82.5 / 47.6 | 6.38 / 9.78 / 15.32 | **23 / 8.4 / 3.1×** | 6.52 / 10.73 / 17.44 |
| H200, Ouro-1.4B | 38.6 / 34.2 / 36.9 | 7.74 / 14.36 / 23.8 | **5.0 / 2.4 / 1.55×** | 8.72 / 19.1 / 33.9 |
| H200, Dory-4B | 46.6 / 44.1 / 44.2 | 10.15 / 13.94 / 23.6 | **4.6 / 3.2 / 1.9×** | 10.42 / 15.22 / 27.7 |

- A mixed batch now takes 0.7–0.98× the time of the same requests all at depth 4: rows whose request has stopped run on, masked, at one key of attention.
- The eager step was host-bound on B200 (the GPU busy 6% of the time at batch 16), mostly the launches of the low-M decode GEMM kernels.
- **Online** (B200, 512 requests at 16 per second, 1024 / 256 tokens, depths 1–4): Ouro 3,716 output tok/s, ITL p50 8.0 ms, end to end 2.26 s (round 7: 1,791–2,199 tok/s, 43.7 ms, 17.5–31.3 s); Dory 3,719 tok/s, ITL p50 9.2 ms, 2.93 s (round 7: 1,848 tok/s, 50.7 ms, 27.0 s; one of two runs ran out of memory).
- **Cost:** start-up 17.0 → 19.3 s (Ouro, B200) and 16.8 → 20.4 s (Dory with `max_loops=4`); 0.08 / 0.44 GiB of GPU memory; 0.1 / 0.2 GB of pinned host memory on FlashInfer. The KV pool is unchanged.
- **First requests of another depth** (round 9, 2026-12-10). Until round 9 the first request of a depth other than the default captured its prefill graph, and a batch of a new size and depth its decode graph, while serving: 20–23 captures in a run, each stalling every request. Start-up now captures the prefill and depth graphs of every depth a request may run, by default where a checkpoint trains at most 4 depths ([`cuda_graph_other_depths`](../reference/server_args.md); `cuda_graph_all_depths` captures every decode graph too, for the same tails at about twice the start-up cost). 512 requests at 16 per second, inputs 256–1024 and outputs 64–256 tokens, two rounds alternating on one node per GPU type:

    | GPU, workload | TTFT p99 before → now (ms) | ITL p99 | end to end p50 (ms) | start-up (s) |
    |---|---|---|---|---|
    | B200, Dory, depths 1–4 | 787–816 → **34.8–35.0** | 22.7–22.8 → 19.7–20.1 | 1327–1336 → 1236–1237 | 21.4–23.2 → 26.0–26.4 |
    | B200, Dory, all at depth 4 | 1409–1474 → **55.4–55.7** | 29.0–29.5 → 25.3–26.2 | 1593–1604 → 1400–1409 | |
    | B200, Ouro, depths 1–4 | 139–152 → **21.7–21.8** | 10.8–11.1 → 9.7–9.9 | 833 → 796–797 | 20.1 → 25.3 |
    | H200, Dory, depths 1–4 | 514–521 → **89.0–91.8** | 56.8–60.9 → 47.7–47.9 | 2654–2660 → 2502 | 21.8–23.2 → 32.3–32.4 |
    | H200, Ouro, depths 1–4 | 128–153 → **43.7–45.6** | 28.4–28.7 → 27.1–27.2 | 1594–1596 → 1529–1534 | 22.4–23.0 → 33.3–35.2 |

    In these runs no graph is captured while serving. Captures are slower on H200, so its start-up grows by about 10 s with per-request depths (B200: 4–5 s); served without `max_loops`, where its requests may run depths 1–2, Dory pays for the finer buckets and depth 1's prefill graphs (18.2–18.9 → 25.4–28.2 s on H200, 119 → 174 graphs; 18.4–18.7 → 19.8–20.0 s on B200).
- **Outputs:** batches of one depth are bit-identical to round 7. A mixed batch matches the requests run alone as often as the eager path did (Ouro 14 of 16, Dory 10 of 16 bit for bit), within the tests' bf16 rule elsewhere.

## Long context

Measured on 2026-12-09 on the eighth round's tree with `scripts/bench_long_context.py` and `scripts/bench_serving.py` ([Benchmarking](../developer_guide/benchmarking.md#long-context)), B200, bf16. Within each job: ours, the tree before the round (base) and the baselines on one node, ours and base alternating twice (the numbers below are the mean of the two; they differed by less than 1%). Workloads:

- **bursts:** B requests of L random tokens arriving at once, greedy, 128 tokens each (`ignore_eos`): the first token of a single request (B = 1) and of the last one, and the inter-token gap once every request decodes;
- **online:** 32 prompts of 8,192–32,768 random tokens (uniform) at 0.5 requests/s, 128–512 tokens each, arriving while the earlier ones decode;
- **offline:** 64 prompts of 8,192–32,768 tokens (IQuest-40B: 32) submitted at once, 64–256 tokens each, a running bound of 64 (32);
- **shared prefix:** 4 groups of 8 requests over a 32,768-token prefix plus 256 tokens of their own, prefix caching on, 128 tokens each.

**Inkling 2 Mini (Thinking Machines), against vLLM nightly** (256k and 1M: a separate job):

| Cell | Base | Ours | vLLM nightly | Ours / vLLM |
|---|---|---|---|---|
| TTFT, one request of 8k / 32k / 128k tokens (ms) | 100 / 502 / 3635 | 97 / 429 / 2282 | 127 / 529 / 2675 | **1.31 / 1.23 / 1.17** |
| TTFT, one request of 256k / 1M tokens (s) | 11.6 / 150.9 | 6.08 / 59.9 | 6.84 / 63.2 | **1.12 / 1.05** |
| ITL, one request at 32k / 128k (ms) | 3.66 / 5.05 | 3.46 / 4.02 | 3.98 / 4.45 | **1.15 / 1.11** |
| ITL, one request at 256k / 1M (ms) | 6.92 / 17.92 | 4.74 / 9.20 | 5.06 / 8.67 | **1.07** / 0.94 |
| ITL, one request at 256k / 1M (ms), round 9 (vLLM nightly in the same job) | 4.74 / 9.18 | 4.53 / 8.21 | 5.04 / 8.63 | **1.11 / 1.05** |
| ITL, 8 requests at 8k / 32k (ms) | 4.81 / 6.55 | 4.69 / 5.69 | 5.25 / 5.77 | **1.12 / 1.01** |
| round 13 (vLLM nightly in the same job; Base: the round-12 tree): TTFT, one request of 8k / 32k / 128k (ms) | 92 / 393 / 2097 | 93 / 391 / 2094 | 128 / 531 / 2682 | **1.38 / 1.36 / 1.28** |
| round 13: ITL, one request at 32k / 128k (ms) | 3.43 / 3.84 | 3.39 / 3.83 | 4.04 / 4.51 | **1.19 / 1.18** |
| round 13: ITL, 8 requests at 8k / 32k (ms) | 4.57 / 5.55 | 4.53 / 5.48 | 5.31 / 5.83 | **1.17 / 1.06** |
| round 13: last first token, 8 requests of 32k / 128k (s) | 3.18 / 16.85 | 3.17 / 16.82 | 4.49 / 22.43 | **1.42 / 1.33** |
| round 14 (vLLM nightly in the same job; Base: the round-13 tree): TTFT, one request of 256k / 1M tokens (s) | 5.54 / 54.61 | 5.50 / 53.80 | 6.79 / 62.59 | **1.23 / 1.16** |
| round 14: ITL, one request at 256k / 1M (ms) | 4.42 / 7.98 | 4.40 / 7.97 | 5.11 / 8.70 | **1.16 / 1.09** |
| round 15 (vLLM nightly in the same job, three runs; Base: the round-14 tree): ITL, one request at 8k / 32k / 128k (ms) | 3.21 / 3.32 / 3.77 | 2.97 / 3.08 / 3.53 | 3.87 / 3.99 / 4.47 | **1.30 / 1.30 / 1.27** |
| round 15: ITL, 8 requests at 8k / 32k (ms) | 4.50 / 5.45 | 4.31 / 5.26 | 5.29 / 5.76 | **1.23 / 1.10** |
| round 15 (the fork's tree with the same Inkling code, vLLM nightly in the same job): online, TTFT p50 / p99 (ms) | 274 / 367 | 273 / 365 | 385 / 559 | **1.41 / 1.53** |
| round 15: online, ITL p50 / p99 (ms) | 3.3 / 4.0 | 3.0 / 3.75 | 4.0 / 28.3 | **1.33 / 7.5** |
| last first token, 8 requests of 32k / 128k (s) | 4.03 / 29.0 | 3.48 / 18.3 | 4.47 / 22.4 | **1.28 / 1.22** |
| offline, total tok/s (round 8) | 60.4k | 65.9k | 69.3k | 0.95 |
| offline, total tok/s, round 15 (vLLM nightly in the same job; Base: the round-14 tree) | 75.5k | 75.4k | 71.0k | **1.06** |
| offline, 64 prompts of 24–32k tokens + 256 out (s), round 10 (vLLM nightly in the same job) | 19.9 | 18.6 | 18.9 (19.9 in its other run) | **1.02** |
| offline, the same, round 11 (vLLM nightly in the same job, one warm-up run each) | 19.1–19.2 | 18.5 | 19.5 | **1.05** |
| offline, the same, round 14 | 18.2 | 18.2 | 19.4 | **1.07** |
| shared prefix, total tok/s | 87.2k | 262k | 181k (a separate job) | **1.45** |
| shared prefix, total tok/s, round 9 (vLLM nightly in the same job) | 260.8k | 261.1k | 205.5k | **1.27** |

- **Offline long prompts, round 10** (2026-12-11): a prefill forward of more than 8192 tokens writes Inkling's conv-state rows only where a later forward reads them (each request's last 4 positions and 4 of every 32), so a 16,384-token forward holds 2.5% of the KV pool instead of 12.5% and Inkling's default chunk on B200 is 16,384 tokens (`state_checkpoint_stride`, `state_dense_tokens`; [KV cache and memory](../user_guide/kv_cache.md)); decode attention splits long full-attention contexts at large batches too, and a forward admits another prompt only while its whole prompts hold fewer than 8192 tokens (`prefill_pack_tokens`). On one node against the tree before the round (alternating twice): offline 19.9 → 18.6 s (+7.0%), one request's first token at 32k 424 → 403 ms, the last first token of 8 requests of 32k 3.41 → 3.23 s, shared prefixes 263k → 273–286k tok/s, 1M first token 58.9 → 55.1 s (a separate job); chat and 8 × 8k bursts level, outputs bit-identical. With the prefix cache on, a resume inside a 32-token block restarts at the block's start (exact, but another forward composition); `state_checkpoint_stride=0` writes every row and resumes anywhere, as before. Inkling's KV pool at bound 64 holds 3.14M tokens instead of 3.22M (the larger default chunk).
- **Several long requests decoding** (round 13): each decode step fills the full-attention layers' page table from the request table, a row of up to 32k entries per request; one program per 2048 entries instead of one per request below 64k entries took that kernel from 34.6 to 3.3 µs at 8 requests of 32k, and the window layers' small tables go to the device in one pinned block per step instead of one copy each ([Inkling 2 Mini kernels](../design/inkling_kernels.md)). Attention itself takes the same 1.73 ms per step as vLLM nightly's at 8 x 32k (full-attention layers at 6.4–7.0 TB/s); the lead is the rest of the step.
- At 128k, vLLM held 2 of 4 (and of 8) requests at once (its KV pool: 1.07M tokens against our 3.39M), so its inter-token gaps with 4 and 8 requests are not comparable (ours: 6.59 and 9.20 ms with all of them decoding).
- **The first tokens** come from splitting each full-attention layer's prefill at the relative-bias extent: the band of the last 1024 keys with the bias on the staggered kernel, the keys before it on FlashAttention 4, merged by their log-sum-exp ([Inkling 2 Mini kernels](../design/inkling_kernels.md#long-prefixes-the-keys-past-the-extent)): 8192 queries behind 122,880 keys take 11.1 ms instead of 33.7.
- **The gaps** come from a split count the decode kernel chooses on the device for full-attention layers, and a deeper pipeline for those launches ([Long contexts in decode](../design/inkling_kernels.md#long-contexts-in-decode)): one CUDA graph per batch still serves every length, and short contexts give the same values (end-to-end check on the real checkpoint: every LM-head row bit-identical to the base tree).
- **Round 14:** the far-key FlashAttention 4 calls run one query head per tile, and a long prompt's chunk runs FA4's dense kernel ([FA4's tiles in the far calls](../design/inkling_kernels.md)): the first token of one 1M-token request 54.6 → 53.8 s, 256k level; outputs bit-identical to the round-13 tree (end to end, the long-context check and a 1M-token request). Since round 13 one request decodes at 1M tokens in 7.97 ms against vLLM nightly's 8.70.
- **At 1M tokens** decode was 6% behind until round 9 (9.20 against 8.67 ms per token). The attention kernel was not the cause: per call our decode kernel and vLLM nightly's (TMA loads of 64-token pages) both take ~0.69 ms at 1M keys. The decode step's index table was: one program per request filled it, 2048 dependent loop steps for 1M entries, 1.1 ms of every step. Filled by a program per 2048 entries past 64k ([Long contexts in decode](../design/inkling_kernels.md#long-contexts-in-decode)), the step takes 8.18 ms against vLLM's 8.63 (**1.06×**), and 256k 4.50 against 5.05 (**1.12×**); one request at 128k 3.88 against the base tree's 4.01 ms and vLLM's 4.47, 4 and 8 requests 6.40 / 9.00 against 6.54 / 9.14 (same node).
- **The shared prefix** came from the prefix cache keeping the windowed rows at chunk and prompt ends when it frees rows (`SIMPLELOOP_WINDOW_TAILS`; [Prefix cache](../user_guide/kv_cache.md#prefix-cache)): 916k of 917k possible tokens reused, against 640k, which recomputed a third of the prompts. Up to round 9 a larger burst behind one cached prefix ran out of memory: 128 requests behind a 32k-token prefix in one extend batch gathered 4.2M key rows (8 GiB per K / V copy). The prefill attention now runs such a batch per group of requests (each request's output that of the whole call, bit for bit; [Inkling 2 Mini kernels](../design/inkling_kernels.md#long-prefixes-the-keys-past-the-extent)): its 8192-token extend forward over 4.2M keys takes 327 ms, and the 128 requests decode at 43.6 ms per step.
- **Round 15:** the decode message gates' down GEMV unrolls its K loop (`SIMPLELOOP_MSG_DOWN_UNROLL`, B200: every chunk's loads issued at once, the same statements per chunk, so the same bits), 2–3 µs off each call: one request decodes at 32k in 3.08 against 3.32 ms, 8 requests at 32k in 5.26 against 5.45; outputs bit-identical to the round-14 tree (end to end and the long-context check).
- **Offline** was 5% behind in round 8 (above); re-measured on the round-14 tree in round 15 it is at 1.06× (75.5k against vLLM nightly's 71.0k tok/s: 83 prefill forwards of 16k tokens at 186 ms each, then a 255-step decode tail at 9.6 ms), after round 10's 16,384-token chunks and whole-prompt admission. The round-8 analysis: our prefill-first schedule decodes after the backlog's prefill (about 3 s of 20), vLLM's chunks carry the decoding requests. With `chunked_prefill_size=16384` the run gives 68.7k (0.99), at 12% of the full-attention KV pool (2.82M tokens instead of 3.22M), which is why it is not the default for windowed layouts ([Chunked prefill](../user_guide/kv_cache.md#chunked-prefill-and-retraction)); `enable_mixed_chunk` gave 52.3k (no pipelined backlog forwards). Round 9 tried vLLM's way: the decoding requests decode a token in every pipelined backlog forward, a row after the prefill chunks on the decode kernel (alternating twice): 20.7 s against 20.5 for the base tree. The riders cost ~8 ms per forward and shorten the tail by ~1.1 s, about what the same tokens cost in full-batch tail steps; vLLM's lead is its 16384-token batches (its convolution state is per request, ours per token, which is what makes 16k forwards cost KV here). Not kept.
- Up to round 8 Inkling 2 Mini refused prompts beyond 8192 tokens unless `max_context_len` was given (it declares only `text_config.model_max_length`); it now serves its declared 1,048,576 ([Context length](../user_guide/kv_cache.md#context-length)).

**Nanbeige4.2-3B (Nanbeige LLM Lab), against SGLang 0.5.23; Dory-4B (NVIDIA), against vLLM 0.34.**

| Cell | Nanbeige ours | SGLang | Dory ours | vLLM |
|---|---|---|---|---|
| TTFT, one request of 32k tokens (ms) | 763 | 782 (**1.02**) | 424 | 482 (**1.14**) |
| TTFT, one request of 128k / 256k tokens (s) | 8.24 / 30.24 | 8.44 / 30.96 (**1.02 / 1.02**) | 2.77 / 8.36 | 3.03 / 9.01 (**1.09 / 1.08**) |
| ITL, one request at 32k / 128k / 256k (ms) | 3.92 / 6.30 / 9.55 | 4.37 / 6.77 / 9.98 (**1.11 / 1.07 / 1.05**) | 3.62 / 4.36 / 5.38 | 5.18 / 5.96 / 6.95 (**1.43 / 1.37 / 1.29**) |
| ITL, 8 requests at 32k (ms) | 9.74 | 9.88 (1.01) | 5.43 | 6.95 (**1.28**) |
| online, TTFT p50 / p99 (ms) | 480 / 726 | 489 / 742 (**1.02 / 1.02**) | 292 / 412 | 330 / 481 (**1.13 / 1.17**) |
| online, ITL p50 / p99 (ms) | 3.8 / 5.9 | 4.3 / 6.1 (**1.13 / 1.03**) | 3.5 / 4.5 | 4.9 / 28.6 (**1.40 / 6.4**) |
| offline, total tok/s | 40.7k | 39.6k (**1.03**) | 68.1k | 66.5k (**1.02**) |
| shared prefix, total tok/s | 188.9k | 148.5k (**1.27**) | 312.1k | 214.7k (**1.45**) |

Nanbeige is from the round-12 tree (2026-12-12; SGLang in the same job, two rounds alternating), its shared prefix and online cells from jobs of their own (online on a node other than Dory's, as SGLang died at start-up on that one); Dory's online cells are from a job of their own, and ours at 128k and 256k from a job separate from vLLM's.

- **Nanbeige's first tokens** (round 12): the last layer of the last pass, whose output only the LM head reads, attends for the rows it keeps (each request's last 256-query block on trtllm-gen's context kernel, which gives every query row the same bits whatever the call's other queries; [CUDA graphs](../user_guide/cuda_graphs.md)), one of 44 attention calls per forward: TTFT at 32k / 128k / 256k from 773 / 8402 / 30860 to 763 / 8240 / 30237 ms on the same node (round 8: 784 / 8460 / 31030, level with SGLang). The decode cells were already ahead or bound by memory bandwidth (8 requests at 32k: the KV reads run at 7.1 TB/s on the same kernel as SGLang's).
- **Online with long prompts** was the gap of the eighth round's measurement: TTFT p50 / p99 599 / 2166 ms (Nanbeige) and 344 / 1405 ms (Dory) on the base tree. With the side stream (B200's default), a prompt longer than one prefill forward (16,384 or 8192 tokens) took its first chunk and then waited for its next one until another request arrived or every decoding request had ended; it now goes on chunk after chunk ([Chunked prefill](../user_guide/kv_cache.md#chunked-prefill-and-retraction)).
- **256k prompts** on Dory and Nanbeige take `max_context_len=262144` (their default stays 131,072: with 262,144 their short-prompt decode was 0.5% slower, B200, three rounds alternating). Past 131,072 tokens the `trtllm` backend's decode steps replay long-context CUDA graphs captured on first use, with the context length as the kernels' KV bound; the other graphs keep 131,072, from which trtllm-gen picks its kernel configuration (262,144 for every graph cost Dory's short decode 1%).

**IQuest-Coder-V1-40B-Loop (IQuestLab), against vLLM 0.34 and SGLang 0.5.23**: TTFT of one request of 32k / 130k tokens 5.32 / 37.5 s against 5.80 / 42.2 (vLLM, **1.09 / 1.12**) and 5.32 / — (SGLang); inter-token gap 30.0 / 38.9 ms against 35.6 / 44.3 (vLLM, **1.19 / 1.14**) and 32.4 at 32k (SGLang, **1.08**); 8 requests of 8k: 33.7 ms against 37.3 (vLLM; SGLang's KV pool holds 62,848 tokens). Offline: 5250 tok/s against vLLM 5288 (0.99) and SGLang 3925 (**1.34**); the run is bound by its 40B prefill (100 of 136 s), and mixed chunks made it slower (4917: no pipelined forwards). Round 9, same node (two runs each): 135.2 / 135.2 s (5272 tok/s) against vLLM's 134.7 (5291), level; with the decoding requests riding in the backlog forwards (their rows on trtllm's decode kernel) 133.9 / 133.8 s, +1.0%, but the same riders cost Dory 1.7% and Nanbeige 0.4% offline and Dory 1.3% of its batch-64 decode: not kept. Round 12 (vLLM in the same job, two runs each): 130.9 / 130.8 s (5446 tok/s) against vLLM's 135.1 / 135.0 (**1.03**) and the base tree's 134.8 / 135.2: a prompt longer than a forward is now admitted only with room for all of it ([KV cache](../user_guide/kv_cache.md#chunked-prefill-and-retraction)), so the run no longer retracts a request and prefills it again (3.8% of its prompt tokens).

**Ouro-1.4B (ByteDance Seed)** has no baseline: TTFT 100 / 638 / 1910 ms for 8k / 32k / 64k tokens, inter-token gap 4.81 / 7.50 / 10.91 ms (768 KiB of KV per token over its 96 per-loop slots: 203k tokens on one B200).

**KV capacity** (tokens on one B200 at a running bound of 32, the engines' default memory fractions): Inkling 2 Mini 3.39M against vLLM nightly's 1.07M; Dory 2.55M against vLLM's 2.64M; Nanbeige 860k against SGLang's 852k; IQuest-40B 266k against vLLM's 244k and SGLang's 63k.

To rerun (one engine per process), for example:

```bash
python scripts/bench_long_context.py MODELS/Inkling-2-Mini --contexts 8192,32768,131072 --batches 1,4,8 --output-len 128 --max-context 131456
python scripts/bench_long_context.py MODELS/Inkling-2-Mini --engine vllm --vllm-text-only --vllm-load-tokenizer --contexts 8192,32768,131072 --batches 1,4,8 --output-len 128 --max-context 131456
python scripts/bench_serving.py MODELS/Nanbeige4.2-3B --mode online --num-prompts 32 --input-len 32768 --range-ratio 0.25 --output-len 512 --request-rate 0.5 --max-running 32 --warmup-prompts 4
python scripts/bench_serving.py MODELS/Inkling-2-Mini --mode prefix --num-groups 4 --group-size 8 --prefix-len 32768 --suffix-len 256 --output-len 128 --max-running 32 --warmup-prompts 4
```

## Several GPUs

IQuest-40B on B200s of one node, bf16, with tensor parallelism (`tp_size`), against vLLM 0.34 (and SGLang 0.5.23 at TP=2) with the same parallelism on the same node, two runs or more each ([Multiple GPUs](../user_guide/multi_gpu.md)). 1024 tokens in, 256 out. TP=2 (2026-12-03, sixth round, fork tp-r6's tree; SGLang's TP=2 was slower than vLLM in the fourth round's comparison, 0.82–0.88× of it, and was not rerun):

| Against vLLM (the faster baseline) | batch 1 | batch 16 | batch 32 |
|---|---|---|---|
| decode | **1.22×** | **1.13×** | **1.10×** |
| prefill (16–64 prompts) | **1.04–1.09×** | | |

- **The all-reduce** was a fifth of a TP=2 decode step (320 calls of 11–13 µs). A one-shot kernel whose data marks its own arrival (an empty slot holds bf16 −0.0; the sum is the exact rank-order sum, except that a sum of −0.0 comes back as +0.0) takes about 4.5 µs per call; from 1 MiB with 3–8 ranks, a two-shot kernel.
- **Offline**, 256 requests running: 2279–2281 output tok/s, 1.03× vLLM (2219) and 1.28× SGLang (1785).
- **Online** (Poisson arrivals at 2 and 4 requests/s): ahead of both baselines in every cell. Until round 14 SGLang's ITL p99 at 2 requests/s was ahead (79 against 95 ms; 82 with `prefill_mixed_step=True`, off by default on several GPUs: it costs TTFT p50 5–10%): a prompt's whole prefill sat between two decode steps. Loop-split slots (`prefill_split_loops`, round 14, on by default with tensor parallelism; [Multiple GPUs](../user_guide/multi_gpu.md)) run the owed decode step between the two halves of the prompt's depth. In one job with SGLang (two runs each, alternating): ITL p99 58.9–59.3 against SGLang's 78.5–78.7 ms (95.1 without the split), TTFT p50 / p99 105 / 209–210 against 124–126 / 258 ms (86 / 175–182 without the split: the prompt's first token comes a decode step later), end to end p50 5.53–5.54 against 7.32–7.43 s. The final tree, whose forwards hold the same requests with the split off and on when stop tokens and EOS fire, gave ITL p99 58.2 ms and TTFT p50 105 ms. At TP=4 / TP=8 the split takes ITL p99 from 56.2 to 35.2 and from 43.3 to 27.2 ms, TTFT p50 11 ms later, end to end level.
- **Round 15, TP=2** (two jobs on one node, each engine twice, alternating): decode at batch 128 / 256 4358 / 6036 tok/s against vLLM's 3938 / 5663 (**1.11 / 1.07**; the round-14 tree 4220 / 5695). IQuest's rank shapes at 80–256 rows take cuBLASLt configurations built beyond the 8 its heuristic offers, each with cuBLAS's bits (`gemm.DECODE_ALGOS`), and SiLU × mul runs its Triton kernel up to 256 rows on B200.
- **Round 14, TP=2** (vLLM in the same job): decode at batch 32 / 64 / 128 / 256 1602 / 2738 / 4226 / 5717 tok/s against vLLM's 1404 / 2426 / 3950 / 5669 (**1.14 / 1.13 / 1.07** / 1.01; the round-13 tree 1563 / 2677 / 4117 / 5641): the rank shapes take cuBLASLt algorithms with cuBLAS's bits, now in a multi-device process too ([CUDA graphs](../user_guide/cuda_graphs.md)). Offline 2267 output tok/s against vLLM's 2210 (1.03).
- **Four and eight GPUs** (sixth round; fork tp-r6's tree), against vLLM with the same parallelism, decode at batch 1 / 16 / 32 / 64 and prefill of 16 / 32 / 64 prompts:

    | | decode | prefill |
    |---|---|---|
    | TP=4 | **1.35× / 1.18–1.19× / 1.15× / 1.13–1.14×** | **1.03–1.07×** |
    | TP=8 | **1.34–1.37× / 1.14–1.16× / 1.17–1.19× / 1.13–1.15×** | **1.03–1.12×** |

    With one process launching every rank's kernels, eager prefill at 4 and 8 ranks was host-bound (the GPUs idle 85–90% of the time; TP=8 prefill 9.4k tok/s against vLLM's 35k). A prefill forward of several requests now replays one CUDA graph per rank ([chunk graphs](../user_guide/cuda_graphs.md), on by default from three ranks): TP=8 prefill 39k tok/s. At 3–8 ranks the all-reduce + add + norm is fused through a thread-block cluster (at more than four ranks only from 56 rows). The chunk graphs add 6.5 s (TP=4) and 14 s (TP=8) to start-up. In the sixth round, a profile of both engines at TP=8 and batch 64 showed two differences: vLLM's all-reduce is a multicast (NVLS) two-shot kernel, about 8 µs a call against our 16–17, and our step began with 77 small cross-device copies in series (graph inputs and table write-throughs), about 1 ms with every rank idle. A multicast two-shot all-reduce of our own (plain and fused with the add + norm; at decode sizes from two ranks, and at more than four ranks from 24 rows) and one copy kernel for the step's inputs took the step at batch 64 from 14.7 to 12.45 ms (vLLM: 13.68). Sums are the same as the one-shot kernels': the fp32 rank-order sum, rounded once.
- **Ouro-2.6B** (its all-reduce fused with the sandwich norm): TP=2 is 1.12× / 1.30× / 1.57× one GPU at batch 1 / 16 / 64; TP=4 2.04× at 64, and TP=4 prefill 100.5k tok/s against one GPU's 52–53k.
- **The merged trees** against the forks' on one node, alternating: fourth round TP=2 decode 58.5 / 828 / 1502 tok/s against 58.2 / 827 / 1499; fifth round TP=8 and TP=4 within ±0.5% of fork tp-r5's in every cell (TP=8 decode 103.2 / 1361 / 2493 / 4350, prefill 38.6–39.0k). Sixth round: the merged tree is fork tp-r6's tree (nothing else changed), whose suites passed on 2 × B200 (156 two-GPU and 970 one-GPU tests).
- **A layer split** (`device_map`) runs what the one-GPU engine runs ([how exact](../user_guide/multi_gpu.md#layer-split)), with the KV memory of every card: IQuest's pool grows from 222,656 tokens on one B200 to 712,448 on two (tensor parallelism: 711,104).

## Images (Inkling 2 Mini)

One photo per prompt through the chat template, against vLLM nightly on the same node, alternating, two rounds (2026-12-03, fork ink-vision's tree; [Multimodal inputs](../user_guide/multimodal.md)). The vision tower runs natively: a 23-layer ViT whose encoder replays CUDA graphs bucketed by patch count, and image rows overlaid in the prefill and mixed graphs (`where(mask, rows, h)`), so an image prompt rides the same graphs as text.

**B200 online** (COCO photos with a question, Poisson arrivals, 128–256 output tokens), TTFT p50 / p99, ITL p50 / p99 and end-to-end p50 in ms:

| Requests/s | ours | vLLM nightly |
|---|---|---|
| 4 | 23.5 / 35.8, 4.2 / 13.0, 831 | 49.1 / 94.6, 4.8 / 34.2, 1064 |
| 8 | 24.0 / 40.0, 5.1 / 13.6, 1015 | 45.7 / 903, 5.6 / 33.1, 1264 |
| 16 | 26.9 / 43.6, 6.2 / 14.5, 1337 | 54.0 / 103.6, 6.9 / 39.1, 1774 |
| 32 | 35.0 / 94.9, 9.2 / 24.4, 2414 | 106.8 / 621, 11.9 / 54.3, 3584 |

- **Fixed batches, B200:** 1280×960 images (793 tokens per prompt) prefill in 29.3 / 107–108 / 421–422 ms at batch 1 / 8 / 32 against 31.6 / 128–129 / 491 (round 11: 29.4 / 103.6 / 392.5 ms, against 29.5 / 107.2 / 415.6 for the tree before it on the same node); native COCO photos 14.0–14.8 ms against 36–42 at batch 1 and 101.5–111 against 134–137 at 32. 8 COCO prompts in one batch: 39.6–39.7 ms against 51.3–51.6 (seventh round; 77–84 ms before, when an offline batch of several short prompts was one eager forward, launch-bound on Inkling: it now replays a multi-request prefill graph, below).
- **H200:** fixed batches ahead (native COCO 23.6 / 104 / 237.5 ms at batch 1 / 8 / 32 against 100.9 / 142.4 / 269.5); online ahead in every column at 4 and 8 requests/s, and at 16 requests/s on one node (seventh round: end-to-end p50 3.65–3.68 s against 3.79–3.82; the 2.85 s of an earlier comparison was vLLM measured on another node: vLLM's H200 numbers move by node, end to end 2.7–3.0 s and ITL p99 23–79 ms in the same cell).
- **Exactness:** decoded pixels equal vLLM's for 12 of 12 test images and the encoder input equals vLLM's bit for bit; image rows are within 2.1–4.9% of an fp32 oracle (vLLM 1.8–4.8%, HF bf16 1.7–5.3%); text-only outputs are bit-identical to the tree before the vision tower.

**Inkling 2 Mini: multi-request prefill graphs and chat prompts** (seventh round, 2026-12-03). Inkling's eager prefill is launch-bound (about 60 ms of launches up to 4096 tokens on B200, 1024 on H200), so a prefill forward of several requests now replays a CUDA graph on one GPU too ([chunk graphs](../user_guide/cuda_graphs.md); token buckets 256–4096 on B200, 256–1024 on H200; requests 1 / 4 / 16 / 64; +2.1 s of start-up and 2 GB of graph pool). Text prefill on B200 against vLLM nightly: 2 × 256 tokens 37.4–38.0k tok/s against 29.4–29.9k (7.8–8.2k before), 8 × 256 70.0–70.4k against 60.1–60.3k, 16 × 256 83.6–84.3k against 73.3–73.6k, 4 × 1024 80.8–81.5k against 76.4–76.7k. Where a batch fills its buckets exactly the outputs equal the eager forward's bit for bit; padded batches run other kernels (chosen by token count) and their outputs differ within the tests' bf16 rules.

Chat prompts all hit the prefix cache on the template's opening; behind such a hit a text prompt now replays the mixed graph of its tokens and rides in decode steps beside up to 128 decoding requests (these outputs are no longer bit-identical to the old eager path). Dolly prompts through Inkling's chat template over HTTP, prefix cache on, TTFT p50 / p99, ITL p50 / p99, end-to-end p50 in ms, two rounds:

| GPU, requests/s | ours | vLLM nightly |
|---|---|---|
| B200, 16 | 17.9 / 33.7, 6.5 / 14.0, 1269 (18.1 / 39.8, 6.5 / 14.5, 1276) | 43.6 / 397, 7.4 / 29.0, 1837 (42.6 / 362, 7.4 / 28.1, 1777) |
| B200, 32 | 23.8 / 44.7, 9.3 / 19.7, 1869 (24.2 / 45.1, 9.3 / 19.4, 1863) | 67.8 / 101, 10.6 / 33.1, 2927 (67.0 / 101, 10.5 / 31.9, 2900) |
| H200, 8 | 28.2 / 59.8, 10.0 / 22.7, 1982 (27.7 / 59.6, 10.0 / 22.8, 1986) | end to end 2341 (2291) |
| H200, 16 | 39.1 / 86.4, 13.9 / 34.3, 2816 (39.1 / 83.2, 13.9 / 34.5, 2820) | 52.5 / 129, 14.8 / 27.9, 2969 (51.8 / 84.0, 14.8 / 27.5, 2907) |

The H200 rows are this round's measurement, the earlier one. At 16 requests/s the warm-server rerun of round 11 (**H200 chat, round 11** under [High concurrency](#high-concurrency)) superseded it: TTFT p50 / p99 31.8–32.1 / 52.1–52.4 ms, ITL p99 19.8–20.0 ms and end to end p50 2.62 s, against vLLM nightly's 49.1 / 973 ms, 25.5 ms and 3.03 s.

The tree before this round took the eager slot for these prompts and died twice on this workload (first-use GEMM timing during an eager prefill ran out of memory); a launch-bound model's eager prefill now runs without first-use timing.

## HTTP server

`python -m simpleloop.launch_server` against the same engine in process, and against the baselines' own servers, on one B200, two rounds alternating ([HTTP server](../user_guide/http_server.md)):

- **The price of the HTTP layer** (fork measurements, 2026-12-02, output tok/s over HTTP / in process): Dory 0.99 / 0.99 / 0.99–1.01 / 0.98 with fixed lengths / variable lengths / real text / shared prefixes; Nanbeige 0.99 / 1.00 / 1.02 / 0.98; Inkling 1.00 / 0.98 / 1.00 / 1.01. Online, TTFT p50 is 0.1–1.3 ms higher and ITL p50 equal.
- **Against the baselines' servers** over the same client: ahead or level offline, and TTFT p50 lower everywhere online. The two cells that were at 0.99× in earlier rounds are ahead on the round-10 tree: Dory with variable lengths 10872 tok/s against `vllm serve`'s 10066 (**1.08×**), Nanbeige with fixed lengths 10844 against SGLang's server's 10326 (**1.05×**); the tree before round 10 was already at 1.08× / 1.04×.
- **Shared prefixes on the third round's tree** (Dory, 64 groups of 8 sharing 1024-token prompts): 20172 / 20195 tok/s over HTTP, 0.98 of the engine in process (20538 / 20549) and 1.07× vLLM's server (18835 / 18785), whose ITL p99 is 26 ms against our 12.
- **Round 16** (2026-12-13; the round-15 tree, two rounds alternating): Dory 10295 / 10977 / 25281 tok/s with fixed lengths / variable lengths / real text against `vllm serve`'s 9567 / 9862 / 19989 (**1.08 / 1.11 / 1.26×**) and 20728 with shared prefixes against 18794 (**1.10×**); Nanbeige 10909 / 11543 / 31003 against SGLang's server's 10215 / 10109 / 17779 (**1.07 / 1.14 / 1.74×**). Online with fixed lengths, Dory TTFT p50 / p99 15.3 / 37.1 ms against 30.0 / 50.5 and ITL p99 11.6 against 15.9, Nanbeige ITL p99 10.7 against 21.1. Nanbeige's shared-prefix run lost one request in both rounds: tokenizers' streaming decoder (`DecodeStream`) refuses a token it cannot append to its window ("Invalid prefix encountered"), here a byte-fallback token after an incomplete UTF-8 character at temperature 1. The server's detokenizer now starts a new stream at that token, seeded with the last ids that produced text, so a decoder that strips a leading space (sentencepiece) keeps it ([HTTP server](../user_guide/http_server.md)); with it (the round-16 tree): 22205 / 22192 tok/s against SGLang's server's 10910 / 10805 (**2.04×**), and Dory 20810.
- **With tensor parallelism** (`--tp-size 2`, IQuest, B200, 2026-12-03): online over HTTP equals the engine in process (TTFT p50 88.6 against 87.6 ms, ITL p50 18.8 against 19.0); offline 0.98–0.99 of it.
- Every engine chooses the LM head's small-GEMM kernels at start-up, and the [kernel cache](../design/autotuning.md#the-kernel-cache) keeps the choices, so the first requests of each batch size do not wait for a timing.

## Start-up

A serving engine with its default CUDA-graph bound (256), B200, two rounds each (2026-12-03, on one node, with the fifth round's fork latency-r5), wall seconds from the import to a ready engine:

| | Nanbeige4.2-3B | Dory-4B |
|---|---|---|
| tree before the fourth round (no kernel cache) | 27.7 (46.5 with a cold page cache) | 28.9–29.8 |
| fourth round, a machine's first start (empty kernel cache) | 36.7–37.3 | 36.2–37.2 |
| fourth round, later starts (the cache holds every choice) | **17.5–18.7** | **19.3–19.9** |
| fifth round, a machine's first start | **25.2–26.0** | **25.6–28.1** |
| fifth round, later starts | 17.4–18.1 | 18.4–19.1 |

- **Inkling 2 Mini, round 14:** FlashAttention 4's compiled kernels are kept in the kernel cache directory ([the kernel cache](../design/autotuning.md#the-kernel-cache)): later starts 50.1 s against 59.5–59.7 s for the round-13 tree, 62 s with an empty FA4 cache (B200, alternating twice, Triton, GEMM and FlashInfer caches warm in both); Nanbeige4.2-3B, which runs no FA4 kernel by default, level at 15.8 s. Entries written by two cold starts are byte-identical, and outputs with loaded entries are those of fresh compiles, bit for bit.
- The first start times every decode-size GEMM shape it meets (200–235 shapes, 23–25 s), cuBLASLt's other algorithms among the candidates on B200, and keeps the choices in the [kernel cache](../design/autotuning.md#the-kernel-cache), TunableOp's picks included; later starts read them (0 shapes timed) and run the same kernels.
- The rest of the gain: one full garbage collection before the captures instead of one per capture (3.5–7 s), and the LM head's kernels chosen once before the captures.
- **Fifth round:** the first start times 13 s of GEMMs instead of 23–25: FlashInfer's low-M candidates are skipped for shapes where they never won (M ≥ 24 with N ≥ 5120, M ≥ 16 with N ≥ 32768), TunableOp tunes in 20 iterations, timing loops capture without `torch.cuda.graph`'s synchronize-and-empty-cache, and one-device graph engines no longer time the LM head's 32 eager shapes (an eager prefill runs a new shape on cuBLAS instead). On the merged tree: first start 25.1 s (Nanbeige) and 28.3–29.1 s (Dory), later starts 18.6–19.8 s.

- **Round 21:** one eager run before each capture whose shapes no earlier graph ran, not two ([CUDA graphs](../user_guide/cuda_graphs.md#decode-graphs)): the second decided nothing (same kernels in every graph, same outputs bit for bit). B200, warm caches, graphs phase of the start-up: TML-d24-varloop-research 50.5–51.5 → 41.0–45.1 s, with stage steps 60.1 → 47.8 s; Nanbeige4.3-3B 12.4–12.8 → 11.1–11.3 s (total 16.8–17.0 → 15.7–16.3 s). What is left in TML's graphs phase: the 72 mixed graphs 13–14 s (half of it their warm-up runs), 35 decode graphs 10–11 s, 70 depth graphs 8 s (captures without warm-up runs), the start-up timing of 120 graphs 4.5 s (three replays each, bound by the device), prefill and chunk graphs 2–3 s each; nearly all of it the host running the model's forward in Python (about 0.09 s per captured forward, 640 Triton launches). In Nanbeige's, the first warm-up runs build the CuTe DSL kernels of the GEMM choices that the kernel cache holds (9–12 kernels, 0.3–0.6 s each, in every process).

## Speculative decoding: LFlash on Ouro-2.6B

Measured on 2026-12-02 on the tree before the third round (on the third round's tree, same node and alternating, the throughputs at C ≥ 2 are 0.1–3.6% higher on both GPUs, and at C = 1 within the chooser's run-to-run spread) with `scripts/bench_lflash.py` ([Speculative decoding](../user_guide/speculative_decoding.md#lflash-ouro-26b)): Ouro-2.6B in bf16, greedy, at most 2048 new tokens, C requests in flight (C × 8 in all, at least 16; the scheduler's bound is C), a KV pool of 48,000 tokens. The prompts are GSM8K, and the mix of the seven sets of the paper's Table 1 (GSM8K, MATH-500, AIME25, HumanEval, MBPP, BBH, MT-Bench), one user message each through Ouro's chat template; most of the mix's outputs are long reasoning traces. No other engine serves Ouro ([Setup](#setup)), so the reference is our own plain decoding (AR, with decode graphs). Output tok/s, with tokens per round in parentheses; AR and LFlash of a row ran on one node.

| GPU, prompts | C | AR | `lflash` | Speedup |
|---|---|---|---|---|
| B200, GSM8K | 1 | 130 | 1040 (15.6) | **8.0×** |
| | 4 | 463 | 2477 (11.1) | **5.3×** |
| | 16 | 1253 | 6257 (10.8) | **5.0×** |
| B200, mix | 1 | 129 | 493 (6.7) | **3.8×** |
| | 2 | 244 | 869 (6.6) | **3.6×** |
| | 8 | 763 | 2440 (6.9) | **3.2×** |
| | 32 | 1773 | 5004 (7.0) | **2.8×** |
| H200, GSM8K | 1 | 101 | 728 (16.6) | **7.2×** |
| | 4 | 349 | 1897 (11.0) | **5.4×** |
| | 16 | 892 | 3913 (10.8) | **4.4×** |
| H200, mix | 1 | 99 | 355 (6.6) | **3.6×** |
| | 2 | 176 | 681 (6.4) | **3.9×** |
| | 8 | 536 | 1908 (7.3) | **3.6×** |
| | 32 | 1207 | 3068 (7.2) | **2.5×** |

- **Prompts ride in the verification forward** (`speculative_lflash_fold_prefill`, on by default since 2026-12-01). A request admitted while others decode has its prompt prefilled inside the round's verification graph, as 16-token slots, instead of in a prefill forward of its own that stalled every decoding request: GSM8K at C = 16 went from 4903 to 6974 tok/s on B200 and from 3302 to 4092 on H200 (one node each, before against after).
- **Run to run.** At C = 1 the per-round chooser adds ±5–8%: one tree on one B200 node gave 986 and 1029 tok/s on GSM8K in two runs.
- **Which rounds.** `lflash` runs hierarchical rounds (the first loop checks a block and extends the window while it agrees; loops 2–4 finish the window) only while one request decodes, and there it picks per round between them and single-block rounds by measured throughput. Batches run single-block rounds. On one node per GPU, hierarchical rounds every time were 11–21% faster than single-block rounds for one request on GSM8K and 4–11% slower on the mix.
- **Hierarchical rounds in batches** (2026-12-02, B200; a pass grows windows only when 75% of the round's requests would extend theirs). C × 16 requests, output tok/s:

    | GPU, prompts | C | `lflash_single` | `lflash` | `lflash`, `hierarchy_max_batch=2` |
    |---|---|---|---|---|
    | B200, GSM8K | 2 | 1539 | 1540 | 1635 |
    | | 8 | 4199 | 4199 | 4202 |
    | | 16 | 6749 | 6616 | 6775 |
    | | 32 | 9068 | 9127 | 9166 |
    | B200, mix | 2 | 883 | 890 | 834 |

    For two requests, hierarchical rounds gain on short answers and lose on long reasoning traces; from about four requests on, almost no round can grow a window profitably and splitting the verification costs 2–4% by itself. Rounds without a batch-wide barrier (each request's windows grown and verified on two CUDA streams at once) were slower from four requests on: lane steps of a few requests each cost more than one batch does.
- **Per round** (single-block rounds, B200): drafting takes 2.2 ms and verifying and committing 9.5 ms at C = 1, against 7.7 ms for an AR step; verifying and committing takes 16.9 ms at C = 16 (26.2 before prompts were folded into it). Verification is about 80% of a round.

### Per prompt set, in the setting of the paper's Table 1

Measured on 2026-12-02 (B200) and 2026-12-01 (H200): one request at a time, every round hierarchical (`speculative_lflash_adaptive=False`, the paper's decoder), greedy, at most 2048 new tokens; the first 64 items of each set (AIME25: all 30), one user message each through Ouro's chat template. Speedup is LFlash's output tok/s over AR's on the same node, each request's prefill included; τ is tokens per round; Avg. is the mean over the seven sets, as in the paper. AR ran at 127–130 tok/s on B200 and 97–102 on H200.

| | GSM8K | MATH-500 | AIME25 | HumanEval | MBPP | BBH | MT-Bench | Avg. |
|---|---|---|---|---|---|---|---|---|
| Speedup, paper | 10.10× | 8.84× | 9.50× | 14.32× | 7.05× | 10.15× | 5.60× | 9.36× |
| Speedup, B200 | 8.97× | 4.90× | 4.10× | 6.23× | 6.95× | 9.72× | 3.60× | 6.35× |
| Speedup, H200 | 7.17× | 4.50× | 3.76× | 5.80× | 5.87× | 8.57× | 2.88× | 5.51× |
| Speedup, B200, direct answers (2026-12-01) | 7.89× | 7.14× | 6.11× | 8.49× | 5.93× | 9.19× | 4.59× | 7.05× |
| τ, paper | 15.68 | 13.48 | 14.57 | 27.11 | 10.08 | 15.87 | 6.97 | 14.82 |
| τ, B200 | 20.69 | 9.90 | 8.00 | 12.54 | 13.97 | 24.42 | 5.82 | 13.62 |
| τ, H200 | 18.35 | 9.94 | 7.96 | 13.42 | 13.69 | 24.21 | 5.41 | 13.28 |
| τ, B200, direct answers (2026-12-01) | 20.13 | 17.70 | 14.31 | 23.01 | 12.07 | 24.63 | 8.26 | 17.16 |
| τ, reference decoder on B200 | 19.44 | 9.64 | 7.78 | 13.65 | 12.05 | 22.69 | 5.93 | 13.02 |
| τ, reference decoder on H200 | 18.82 | 10.17 | 8.40 | 12.89 | 11.38 | 31.42 | 5.86 | 14.13 |

- **Single-block rounds** (`lflash_single`, in the same jobs): 5.70× (τ 8.64) on B200 and 4.80× (τ 8.64) on H200 on average. Hierarchical rounds gain most on BBH (+32–35%) and GSM8K (+19–22%), 7–17% on HumanEval and MBPP, and −4% to +2% on MATH-500, AIME25 and MT-Bench.
- **The reference decoder gives the same τ.** The authors' reference implementation (Transformers, batch 1, bf16) decoded the same prompts on both GPU types, with equal prompt token ids for all 414 items: τ 13.02 (B200) and 14.13 (H200) against our 13.27 and 13.28 with the tree of 2026-12-01, and 8.61 and 8.71 against 8.74 and 8.64 with single-block rounds (the table's B200 row is from the tree of 2026-12-02, whose outputs part from those runs' at near-ties). It loads the checkpoint's model code, so it ran unmodified outside the engine, in an environment of its own, on model files whose hashes match the drafter's training record.
    - **Round for round.** About half of the outputs are the same tokens in both decoders (193–203 of 414 per GPU type and mode). On those, single-block rounds number 3284 for the reference decoder against our 3276 (B200) and 3419 against 3420 (H200); hierarchical rounds of at most 128 tokens 1871 against 1872 and 1606 against 1625. The other outputs part where the top two bf16 logits tie, as the reference decoder's own LFlash and AR outputs do.
    - **The window cap is the one difference.** The engine ends a window at 16 blocks (`speculative_lflash_max_blocks`); the reference decoder has no cap. On an output that repeats itself up to the 2048-token limit it emits up to 2045 tokens in one round, where the engine emits 256. BBH's τ depends on those outputs (2–4 of 64): 22.69 and 31.42 for the reference decoder with them, 8.98 and 8.67 without; ours 24.63 and 24.21, and 8.85 and 8.64.
- **τ against the paper: `<think>` traces.** Ouro's chat template has no thinking switch. On these prompts the model opens 2 of 64 GSM8K answers, 50 of 64 MATH-500, all 30 AIME25, 6 of 64 HumanEval and 17 of 64 MT-Bench with a `<think>` trace. Those are long (about 1,000–2,048 tokens against 180–540 for direct answers) and hard to draft (τ 4.4–11 with either decoder), so they carry a set's token-weighted τ.
    - Direct answers are at the paper's level where a set has mostly those: HumanEval 25–28 against 27.11, GSM8K 16–17 (below the token limit) against 15.68, MBPP 11–12 against 10.08.
    - **The "direct answers" rows** append the runner-up first token to the prompt wherever the first is `<think>` (B200; no output then contains a `<think>`). τ becomes 20.13 / 17.70 / 14.31 / 23.01 / 12.07 / 24.63 / 8.26 for the seven sets (reference decoder: 21.49 / 17.54 / 13.32 / 24.99 / 12.05 / 22.69 / 8.41): AIME25 goes from 8 to 13–14 (paper: 14.57), HumanEval from 12–14 to 23–25 (27.11). The speedup over AR on the same prompts becomes 7.05× on average.
    - Ratios from different jobs compare within about 10%: MBPP and BBH, whose prompts and τ are the same in both jobs, give 5.93× and 9.19× in the direct-answers job and 6.60× and 10.19× in the jobs of 2026-12-01 (AR 5–6% faster on its node, LFlash 4–5% slower).
    - That is the size and the direction of the gap. Whether the paper's outputs were direct answers cannot be checked here: its prompts are not in our material, and the probe is not its protocol.
- **Speedup** trails the paper's by more than τ does, because of the baseline. The reference implementation's AR is the native Transformers forward, at 7.6–9.3 tok/s on these GPUs, and its LFlash decodes 44–140 tok/s: its own ratio averages 9.41× on B200 (the paper: 9.36×), with a round costing 1.1–2.0 of its AR steps. Our AR decodes with CUDA graphs at 127–130 tok/s on B200 and 97–102 on H200; a round costs 2.1 and 2.4 of those steps, and LFlash runs at 9.4–12.0× (B200) and 6.0–8.1× (H200) the reference implementation's tok/s.

## Reproducing

See [Benchmarking and profiling](../developer_guide/benchmarking.md).
