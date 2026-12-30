<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img alt="SimpleLoop" src="docs/assets/logo-light.svg" width="440">
  </picture>
</h1>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

**SimpleLoop** is a training and inference framework for **looped LLMs** (looped / recurrent-depth models), with an architecture modeled on SGLang. Depth is part of the framework instead of being unrolled into a deeper stack of layers:
- each request chooses its depth;
- the KV cache maps every (layer, loop) visit explicitly;
- every result records the depth that produced it.

**[Documentation](docs/index.md)** · [Quickstart](docs/getting_started/quickstart.md) · [Supported models](docs/user_guide/supported_models.md) · [Benchmarks](docs/performance/benchmarks.md) · [Architecture](docs/design/architecture.md)

https://github.com/user-attachments/assets/1016a830-96d7-440d-862c-a6feed287001

<p align="center"><sub>SimpleLoop in 79 seconds (1080p, no audio) · <a href="https://github.com/user-attachments/assets/d5b360fd-fac9-4639-9600-5099c57b6f39">中文版</a></sub></p>

## Highlights

- **Depth per request.** Each request picks a depth within the range its checkpoint was trained for. Requests of different depths share a batch without gathers or scatters.
- **KV policies as data.** A slot per loop, a slot shared by all loops, or a global first loop with local windows. Per-token state slots keep short-convolution history next to the KV.
- **Windowed KV pools.** Sliding-window KV and short-conv state keep rows only for the positions a later query reads, in pools of their own; the prefix cache tracks them per pool.
- **SGLang's serving core.**
    - continuous batching and overlap scheduling;
    - chunked prefill and paged KV;
    - a radix prefix cache namespaced by depth, with prompts shareable right after their prefill, in-batch prefix sharing and `n` samples per prompt;
    - admission that reserves KV for the tokens still to come, and retraction under memory pressure;
    - online scheduling: the next decode step is launched only when the one in flight is about to end, so a prompt that arrives meanwhile goes right behind it; where no side stream takes it (by default: every model on H200, Inkling 2 Mini on B200), a fresh prompt can ride in the next decode step instead (mixed prefill + decode CUDA graphs);
    - speculative decoding: n-gram drafts, and LFlash for Ouro-2.6B (a learned block drafter with hierarchical verification), both lossless with per-loop KV (n-gram under `last_loop` is not: see [Speculative decoding](docs/user_guide/speculative_decoding.md)).
- **Fast paths on H200 and B200.**
    - FlashInfer and trtllm-gen attention;
    - fused kernels chained with programmatic dependent launch;
    - decode (also for batches whose requests run different depths, and past 131,072 tokens of context), prefill, mixed prefill + decode and (Ouro) speculative-verification CUDA graphs.
- **Hardware profile and automatic settings.** `python -m simpleloop.profile` measures the machine (memory bandwidth, GEMM throughput, launch costs, links between GPUs) in about 5 s per GPU; `python -m simpleloop.profile MODEL --goal throughput|latency|balanced` searches the settings that depend on the machine through the real engine in a few minutes and keeps what it confirmed, which later engines and the HTTP server use; explicit arguments always win ([Profiling and automatic settings](docs/user_guide/profiling.md)).
- **An OpenAI-compatible HTTP server.** Chat and completions APIs with streaming, and SGLang's `/generate`. The engine runs in a process of its own, within about 2% of its throughput in process ([HTTP server](docs/user_guide/http_server.md)).
- **Image inputs** for Inkling 2 Mini: its vision tower runs natively (encoder CUDA graphs; image rows overlaid in the prefill and mixed graphs), through `Engine.generate(image_data=...)` and OpenAI's `image_url` in the HTTP server ([Multimodal inputs](docs/user_guide/multimodal.md)).
- **Several GPUs of one node.** A layer split (`device_map`) gives a model the KV memory of several GPUs, running what one GPU runs (bf16 log-probabilities can differ in their last bits); tensor parallelism (`tp_size`) shares out every layer's heads in one process, with its all-reduce inside the CUDA graphs ([Multiple GPUs](docs/user_guide/multi_gpu.md)).
- **The precision the checkpoint declares.** Inkling 2 Mini's NVFP4 / MXFP8 experts run with quantized activations: on block-scaled tensor cores on B200; on H200 as exact fp16 products, from the checkpoint's 4-bit codes (NVFP4) and a lossless one-byte encoding (MXFP8). One approximation is on by default, as in vLLM's kernels: the SwiGLU's tanh, exponential and reciprocal use the GPU's approximate instructions ([SwiGLU math](docs/user_guide/expert_precision.md#swiglu-math); `swiglu_math="exact"` turns it off).
- **One model definition for training and inference.** The trainer runs the engine's own model files with gradients on: continued training of Ouro, Dory, Nanbeige and IQuest's architecture with FSDP2 (a looped layer gathered and reduced once per step), elastic-depth sampling, and a retrofit that turns a dense Qwen3, Qwen3-MoE, Qwen2 / Qwen2.5, Llama or Mistral checkpoint into a looped one, bit-identical to the dense model at conversion, with the loop mechanics of recent looped models as options (per-token gates, shared or windowed KV for later passes, Inkling-style restart passes with gated messages). A trained checkpoint comes out in its own Hugging Face format and the engine serves it as it is ([Training](docs/user_guide/training.md)).

## Supported models

| Model | Vendor | Checkpoint |
|---|---|---|
| Ouro | ByteDance Seed | `ByteDance/Ouro-1.4B`, `ByteDance/Ouro-2.6B` (depth 1–4 per request; `last_loop` KV on request; LFlash speculative decoding on 2.6B) |
| Dory | NVIDIA | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (`per_loop` / `last_loop` KV, depth 1–4) |
| Inkling 2 Mini | Thinking Machines Lab | `thinkingmachines/Inkling-2-Mini`, `thinkingmachines/Inkling-2-Mini-Base` (text and images; no video in the checkpoint) |
| TML-d24-varloop-research | Thinking Machines Lab | `thinkingmachines/TML-d24-varloop-research` (Inkling 2 Mini's architecture, depth 1–5 per request; 4–5 need `max_loops=5`) |
| IQuest-Coder-Loop | IQuestLab | `IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`, `IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking` (Thinking: 8192-token windows in the second loop) |
| Nanbeige | Nanbeige | `Nanbeige/Nanbeige4.2-3B`, `Nanbeige/Nanbeige4.3-3B` (4.3: up to 524,288 tokens of context with `max_context_len=524288`; 131,072 by default) |
| SenseNova-Loop | SenseTime | `sensenova/SenseNova-Loop-9B` (text; validated on B200; images and the MTP layer not yet) |

All are validated with real weights. Ouro, Dory, Inkling 2 Mini, IQuest-Coder-V1-40B-Loop-Instruct and Nanbeige4.2-3B on a single H200 and a single B200; Inkling 2 Mini Base, TML-d24-varloop-research, IQuest-Coder-V1-40B-Loop-Thinking, Nanbeige4.3-3B and SenseNova-Loop-9B on a single B200. Only looped models released by major labs are in scope for now; academic fine-tunes and retrofits are not.

## Performance

Measured against vLLM / SGLang back to back on the same node (bf16, one GPU unless stated), on 2026-12-03 (long context and mixed depths: 2026-12-09 and 2026-12-10):

- **High concurrency** (every engine bounded at 256 running requests). Offline output tok/s against the baseline, for fixed lengths / variable lengths / real text with EOS:

    | | H200 | B200 |
    |---|---|---|
    | Dory-4B (vLLM) | **1.13× / 1.12× / 1.14×** | **1.06× / 1.09× / 1.26×** |
    | Nanbeige4.2-3B (SGLang) | **1.07× / 1.11× / 1.04×** | **1.07× / 1.15× / 1.10×** |
    | IQuest-40B (vLLM; SGLang), fixed lengths | **1.06×**; **1.71×** | **1.10×**; **1.57×** |
    | Inkling 2 Mini (vLLM nightly) | **1.11× / 1.20× / 1.18×** | **1.33× / 1.31× / 1.37×** |
    | shared prompts, groups of 8: Dory / Nanbeige / Inkling | **1.39× / 2.14× / 1.19×** | **1.08× / 1.93× / 1.44×** |

    Online (Poisson arrivals), every cell (TTFT p50 / p99, ITL p50 / p99, end to end, for three models and three workloads) is ahead or level on both GPUs; the closest are Nanbeige's TTFT p99 cells against SGLang (B200: 38.4 against 38.5 ms with fixed lengths, 27.1–27.5 against 26.7–31.5 with variable lengths; H200 variable lengths, round 18: 64.9–67.3 against 67.6–70.1 over four runs).
- **Fixed batches.** Batch-1 decode leads for every dense model (1.05–1.45×), and every dense cell is ahead (1.01× or more since round 15); round 13 took Nanbeige's B200 decode at batch 16 / 64 to 1.12× / 1.05× SGLang (from 1.05× / 1.01×) and Dory's to 1.41× / 1.19× vLLM, and round 15 took the H200 decode of Nanbeige at batch 16 / 64 to 1.13× / 1.05× SGLang (from 1.02× / 1.04×) and of IQuest-40B at batch 16 / 32 to 1.07× / 1.05× vLLM (from 1.04× / 1.01×), outputs bit-identical. Inkling 2 Mini at checkpoint precision, against vLLM nightly:

    | | H200 | B200 |
    |---|---|---|
    | decode, batch 1 / 16 / 32 | **1.21× / 1.11× / 1.16×** | **1.34× / 1.16× / 1.14×** |
    | decode step, batch 64 / 128 / 256 (critical path) | **1.22× / 1.17× / 1.15×** | **1.15× / 1.30× / 1.45×** |
    | prefill, batch 1 / 16 / 32 | **1.59× / 1.18× / 1.11×** | **1.19× / 1.17× / 1.13×** |

- **Several GPUs** (IQuest-40B on B200, tensor parallelism, against vLLM with the same parallelism; at TP=2 also SGLang): TP=2 decode 1.22× / 1.13× / 1.10× at batch 1 / 16 / 32 and 1.14× / 1.13× / 1.11× / 1.07× at 32 / 64 / 128 / 256 (rounds 14–15), prefill 1.04–1.09×, offline 1.03×, and online at 2 requests/s ahead of both baselines in every cell (round 14's loop-split slots: ITL p99 59 against SGLang's 79 ms, outputs bit for bit); TP=4 decode 1.13–1.35×, prefill 1.03–1.07×; TP=8 decode 1.34–1.37× / 1.14–1.16× / 1.17–1.19× / 1.13–1.15× at batch 1 / 16 / 32 / 64, prefill 1.03–1.12×.
- **Images** (Inkling 2 Mini, B200, against vLLM nightly): online with one photo per request at 4–32 requests/s, ahead in every column (TTFT p99 36–95 ms against 95–903); fixed batches ahead (8 short image prompts' prefill 1.30×, through a multi-request prefill graph). Inkling chat (text prompts through the chat template, prefix cache on): ahead of vLLM nightly in every column on B200 at 16–32 requests/s; on H200 at 16 requests/s, in a later run on one node with both servers warm, ahead in every column measured there (TTFT p50 / p99 32 / 52 against 49 / 973 ms, ITL p99 19.8–20.0 against 25.5 ms, end to end 2.62 against 3.03 s).
- **HTTP server:** within about 2% of the engine in process; on B200 (round 16), offline 1.08× / 1.11× / 1.26× `vllm serve` (Dory, fixed / variable lengths / real text) and 1.07× / 1.14× / 1.74× SGLang's server (Nanbeige), and on shared prompts 1.10× vLLM's server (Dory) and 2.04× SGLang's (Nanbeige).
- **Start-up** (B200, serving defaults): 18–20 s once the [kernel cache](docs/design/autotuning.md#the-kernel-cache) holds the machine's GEMM choices (28–29 s before the fourth round); a machine's first start takes 25–29 s while it times them. With an empty Triton cache, the start-up also compiles the kernel variants that later batches would pick (15–25 s, under 0.5 s once cached), so nothing compiles while requests wait: Inkling's long-prompt online TTFT p99 on a cold cache 3.7 s → 0.37 s (round 12, [Triton kernel variants](docs/design/autotuning.md#triton-kernel-variants)). Inkling 2 Mini starts in 50 s once FlashAttention 4's compiled kernels are cached too (60 s before round 14).
- **Long context** (B200): Inkling 2 Mini serves its declared 1M tokens; its first token comes 1.16–1.38× as fast as vLLM nightly's from 8k to 1M tokens, its inter-token gap is 1.09–1.30× as fast from 8k to 1M (rounds 13–15; 8 requests of 32k: 1.10×), online long prompts (8–32k tokens at 0.5 requests/s) get their first token 1.41× and their tokens 1.33× as fast (round 15), and shared 32k prefixes run 1.27× as fast (vLLM nightly in the same job), with 128 requests behind one cached 32k prefix in a single batch; offline long prompts are at 1.06–1.07× (rounds 14–15; 0.95× in round 8). Dory leads vLLM in every long-context cell (online TTFT p99 1.17×, ITL p99 6.4×), Nanbeige leads SGLang in every long-context cell (first token 1.02× at 32k–256k, 1.01–1.13× elsewhere), IQuest-40B offline is at 1.03× of vLLM (round 12; 0.99× before) ([Long context](docs/performance/benchmarks.md#long-context)).
- **Mixed-depth batches** (Ouro, Dory: no other engine serves per-request depth): a decode batch of depths 1–4 replays a CUDA graph and takes 0.7–0.98× the time of the same requests all at depth 4 (round 7, eager: 2.3–23× slower on B200); online, Ouro serves 3,716 tok/s at an 8 ms ITL; the first requests of another depth no longer wait for graph captures (Dory, depths 1–4: TTFT p99 787 → 35 ms on B200, 514 → 90 ms on H200, for 4–10 s more start-up) ([Mixed-depth batches](docs/performance/benchmarks.md#mixed-depth-batches)).
- **LFlash speculative decoding** on Ouro-2.6B (against our own plain decoding, since no other engine serves Ouro): for one request, 8.0× (B200) and 7.2× (H200) the output throughput on GSM8K, and 3.8× and 3.6× on the paper's seven-set mix (mostly long reasoning traces); with 16 concurrent requests on GSM8K, 5.0× and 4.4×; with 32 on the mix, 2.8× and 2.5×. Lossless: every token is the full-depth model's greedy choice.
- **Newer checkpoints** (B200, 2026-12-14; no H200 runs yet):
    - Inkling 2 Mini Base against vLLM nightly: fixed batches 1.13–1.34×, offline 1.31–1.33×, online ahead in every column;
    - TML-d24-varloop-research against vLLM nightly: fixed batches 1.08–1.37× at 1, 3 and 5 passes, offline 1.32× at 3;
    - Nanbeige4.3-3B against SGLang: ahead in every cell but one (online TTFT p99 with fixed lengths, 37.8 against 37.3 ms), shared prompts 1.93×, first token 1.02× at 520k tokens;
    - IQuest-Coder-V1-40B-Loop-Thinking: offline 1.09× vLLM and 1.41× SGLang, online ahead of both; offline long prompts (8–32k) at 0.99× vLLM;
    - Inkling 2 Mini against SGLang main, which serves it too: ahead in every cell (fixed batches 1.19–2.23×, offline 1.43–1.67×, shared prompts 2.04×);
    - SenseNova-Loop-9B has no baseline (neither vLLM nor SGLang serves it): 151 output tok/s at batch 1, 4,331 with 256 running ([SenseNova-Loop-9B](docs/design/sensenova.md#speed)).

Full tables and setup: [Benchmarks](docs/performance/benchmarks.md) ([Newer checkpoints](docs/performance/benchmarks.md#newer-checkpoints-b200)).

## Getting started

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
# CUDA kernels
.venv/bin/pip install flashinfer-python flashinfer-jit-cache --extra-index-url https://flashinfer.ai/whl/cu130
```

```python
from simpleloop import Engine

engine = Engine(model_path="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", max_loops=4)
out = engine.generate("1+1=", {"max_new_tokens": 16, "temperature": 0.0, "num_loops": 3})
print(out["text"], out["meta_info"]["loop_schedule"])
```

Serve it over HTTP with OpenAI's APIs:

```bash
.venv/bin/pip install -e ".[server]"
.venv/bin/python -m simpleloop.launch_server --model-path nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --max-loops 4 --port 30000
curl http://127.0.0.1:30000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "num_loops": 4}'
```

For optional FlashAttention backends and the requirements, see [Installation](docs/getting_started/installation.md); for per-request depth and batches, see the [Quickstart](docs/getting_started/quickstart.md); for the server's endpoints and fields, see [HTTP server](docs/user_guide/http_server.md); for several GPUs, see [Multiple GPUs](docs/user_guide/multi_gpu.md).

## Documentation

The documentation is Markdown under `docs/`, built with MkDocs (Material theme). To preview the site locally:

```bash
pip install -r docs/requirements.txt
mkdocs serve        # http://127.0.0.1:8000
```

## Development

```bash
.venv/bin/python -m pytest -q tests                                # 12 minutes or more on CPU; CUDA-only tests are skipped
SIMPLELOOP_TEST_DEVICE=cuda .venv/bin/python -m pytest -q tests   # on a GPU
```

The [Developer Guide](docs/developer_guide/adding_a_model.md) covers:
- adding a model;
- the test oracles;
- real-weight checks;
- benchmarking: one framework, `python -m simpleloop.bench`, with text and multimodal tracks, each with speed and accuracy suites (vLLM and SGLang as baselines), one result format and a report command.

## Roadmap

- Not yet:
    - tensor parallelism across processes and nodes (both multi-GPU modes run in one process on one node);
    - speculative decoding with tensor parallelism, and LFlash on several GPUs (a layer split runs n-gram speculation, eagerly);
    - tree speculative decoding / EAGLE;
    - CUDA graphs for speculative verification beyond Ouro (n-gram verification runs eagerly);
    - per-token exit.
- Training: RL post-training with weight sync to the engine ([Training design](docs/design/training.md)).

## License

SimpleLoop is released under the [Apache License 2.0](LICENSE).

## Citation

SimpleLoop is developed by the SimpleLoop Team. If you use SimpleLoop in your research, please cite:

```bibtex
@misc{simpleloop2026,
  title        = {SimpleLoop: A Training and Inference Framework for Looped LLMs},
  author       = {{SimpleLoop Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/fscdc/SimpleLoop}}
}
```

GitHub's "Cite this repository" button reads the same entry from [`CITATION.cff`](CITATION.cff).
