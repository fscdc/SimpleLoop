# Supported models

For single-scene 3D reconstruction, see [LoopMap](#loopmap-3d-reconstruction) below.
The table lists language models supported by `Engine`.

| Model | Vendor | Checkpoint | `architectures` | Depth | Notes |
|---|---|---|---|---|---|
| Ouro-1.4B | ByteDance Seed | `ByteDance/Ouro-1.4B` | `OuroForCausalLM` | default 4, trained range 1–4 | carries an exit gate; per-token exit is not served yet |
| Ouro-2.6B | ByteDance Seed | `ByteDance/Ouro-2.6B` | `OuroForCausalLM` | default 4, trained range 1–4 | as Ouro-1.4B, 48 layers; LFlash speculative decoding ([Speculative decoding](speculative_decoding.md#lflash-ouro-26b)) |
| Dory1.0-4B | NVIDIA | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | `DoryForCausalLM` | default 2, trained range 1–4 | `per_loop` and `last_loop` KV |
| Inkling 2 Mini | Thinking Machines Lab | `thinkingmachines/Inkling-2-Mini` | `Inkling2LoopForConditionalGeneration`, `Inkling2LoopForCausalLM` | 3 passes of the core | text and images ([Image inputs](multimodal.md); no video, the MTP draft head is not used). A 26.4B MoE with 3.4B active parameters whose middle 12 layers run 3 passes, and a 0.3B ViT. NVFP4 / MXFP8 experts at checkpoint precision |
| Inkling 2 Mini Base | Thinking Machines Lab | `thinkingmachines/Inkling-2-Mini-Base` | `Inkling2LoopForConditionalGeneration` | 3 passes of the core | the pretrained base of Inkling 2 Mini, same architecture and sizes: raw completion (no chat template), EOS `<\|endoftext\|>` (199999), 524,288 positions, no MTP head; text and images |
| TML-d24-varloop-research | Thinking Machines Lab | `thinkingmachines/TML-d24-varloop-research` | `Inkling2LoopForConditionalGeneration` | default 3, trained range 1–5 (`loop_config.is_varloop`) | Inkling 2 Mini's architecture and sizes, trained with 1–5 core passes and post-trained at 3; the depth is per request (`num_loops`; start the engine with `max_loops=5` for 4–5 passes). The model card warns that passes other than 3 may behave unpredictably: we check that each depth computes the checkpoint's forward, not its quality |
| IQuest-Coder-V1-40B-Loop | IQuestLab | `IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct` | `IQuestLoopCoderForCausalLM` | 2 (fixed) | a global first loop, then 64-token local windows |
| IQuest-Coder-V1-40B-Loop-Thinking | IQuestLab | `IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking` | `IQuestLoopCoderForCausalLM` | 2 (fixed) | as the Instruct model, with 8192-token local windows in the second loop and a thinking chat template |
| Nanbeige4.2-3B | Nanbeige | `Nanbeige/Nanbeige4.2-3B` | `NanbeigeForCausalLM` | 2 (fixed) | |
| Nanbeige4.3-3B | Nanbeige | `Nanbeige/Nanbeige4.3-3B` | `NanbeigeForCausalLM` | 2 (fixed) | as 4.2, with `rope_theta` 1.2e8 and 524,288 positions (default `max_context_len` 131,072; up to 524,288 on request, one 515,751-token prompt fits on a B200) |
| SenseNova-Loop-9B | SenseTime | `sensenova/SenseNova-Loop-9B` | `SenseNovaLoopForConditionalGeneration` | 2 (fixed) | text only (the ViT and the MTP layer are not loaded). A Qwen3.5-9B backbone (Gated DeltaNet and gated attention, 3:1) whose layers 4–27 run twice with two-stream mHC; the Gated DeltaNet state lives in float32 state rows ([SenseNova-Loop-9B](../design/sensenova.md)). FlashInfer attention on CUDA; one GPU |
| Qwen3 (dense) | Alibaba Qwen | e.g. `Qwen/Qwen3-1.7B-Base` | `Qwen3ForCausalLM` | 1 | served as the base of a retrofit and as its twin ([Training](training.md)) |
| Qwen3 retrofitted into a loop | SimpleLoop's retrofit of an Alibaba Qwen base | written by `python -m simpleloop.train.retrofit` | `Qwen3LoopForCausalLM` | `loop_config`: e.g. default 2, range 1–3 | a gated middle block; passes 2+ gate every residual write ([Training](training.md#retrofit-a-dense-qwen3-into-a-gated-shallow-loop)) |
| Llama (dense) | Meta's architecture; tested on Hugging Face's SmolLM2 | e.g. `HuggingFaceTB/SmolLM2-1.7B` | `LlamaForCausalLM` | 1 | the base of a retrofit; attention / MLP bias and Llama-3 rope scaling read from the config |
| Qwen2 / Qwen2.5 (dense) | Alibaba Qwen | e.g. `Qwen/Qwen2.5-1.5B` | `Qwen2ForCausalLM` | 1 | the base of a retrofit; q / k / v bias |
| Mistral (dense) | Mistral AI's architecture; tested on H2O.ai's danube | e.g. `h2oai/h2o-danube-1.8b-base` | `MistralForCausalLM` | 1 | the base of a retrofit; sliding window on every layer |
| Qwen3-MoE | Alibaba Qwen | e.g. `Qwen/Qwen3-30B-A3B-Base` | `Qwen3MoeForCausalLM` | 1 | the base of a retrofit; bf16 experts (Triton grouped GEMMs), one GPU per replica (no tensor or expert parallelism) |
| Llama, Qwen2, Mistral, Qwen3-MoE retrofitted into a loop | SimpleLoop's retrofit of the bases above | written by `python -m simpleloop.train.retrofit` | `LlamaLoopForCausalLM`, `Qwen2LoopForCausalLM`, `MistralLoopForCausalLM`, `Qwen3MoeLoopForCausalLM` | `loop_config`: e.g. default 2, range 1–3 | as the Qwen3 retrofit ([Training](training.md#source-architectures)); a Qwen3-MoE block's per-pass LoRA is on the attention projections only |

The model class is chosen by the `architectures` field of the checkpoint's `config.json`.

Only looped models released by major labs are in scope; academic fine-tunes and retrofits are not.

## Validation

Every model is checked at two levels:

1. **Tiny random-weight models** (CPU, MPS, CUDA) against an oracle: native HF transformers for Dory and Inkling, independent dense implementations for the others. See [Testing](../developer_guide/testing.md).
2. **Real weights** on one H200 and one B200: the prefill logits of a 1500-token prompt against the oracle.

Real weights, the model's own precision against an fp32 oracle:

| Model | Oracle | H200 | B200 |
|---|---|---|---|
| Ouro-1.4B | dense reference, fp32, depths 1–4 | argmax 100%, mean KL ≈ 1e-10 | argmax 100%, mean KL ≤ 8.9e-12 |
| Dory1.0-4B | native HF, fp32, depths 1–4 | argmax 100%, per-position KL ≤ 1.5e-7, final-hidden cosine ≥ 0.99995 | argmax 100%, mean KL ≤ 2.1e-10 |
| Nanbeige4.2-3B | dense reference, fp32 | argmax 100%, mean KL ≈ 3e-10 | argmax 100%, mean KL 4.6e-11 |
| IQuest-Coder-V1-40B-Loop | fp32 reference (bf16 engine: the 40B fp32 weights do not fit on one GPU) | argmax 99.87%, mean KL 6e-4 | argmax 99.80%, mean KL 5.1e-4 |
| Nanbeige4.3-3B | dense reference, fp32 | — | argmax 100%, mean KL 2.2e-11 |
| IQuest-Coder-V1-40B-Loop-Thinking | fp32 reference (bf16 engine) | — | argmax 99.60%, mean KL 7.7e-3: the bf16 envelope of this checkpoint (below) |

The bf16 engine against the fp32 oracle, as mean KL: first on the reference backend, then on the fast path (fused kernels, CUDA graphs, the default attention backend):

| Model | Reference backend (H200) | Fast path, H200 (FlashInfer) | Fast path, B200 (trtllm-gen, 64-token pages) |
|---|---|---|---|
| Ouro, depth 1 / 2 / 4 | 3.0e-5 (depth 4) | 5.5e-5 / 2.7e-5 / 3.5e-5 | 4.8e-5 / 2.5e-5 / 4.0e-5 |
| Ouro-2.6B, depth 4 | — | — | 4.3e-5 (argmax 99.93%) |
| Dory, depth 1 / 2 | 3.1e-5 (depth 2) | 2.5e-5 / 2.6e-5 | 3.1e-5 / 2.5e-5 |
| Nanbeige | 2.6e-4 | 2.3e-4 | 3.7e-4 |
| Nanbeige4.3 | — | — | 1.6e-4 (argmax 99.67%) |
| IQuest | 6.0e-4 | 7.1e-4 | 6.4e-4 |

Inkling 2 Mini, on the release checkpoint (bf16 engine, 1500-token prompt). With `expert_precision="dequantized"` (HF's numerics), the mean KL against native HF transformers in bf16 is 3.4–4.3e-4 on both GPUs. At checkpoint precision (the default):

| Comparison | H200 | B200 |
|---|---|---|
| vs. HF's dequantized bf16 | argmax 99.73%, mean KL 6.7e-4 | argmax 99.87%, mean KL 7.8e-4 |
| vs. the same numerics on the PyTorch reference ops | argmax 99.87%, mean KL 5.6e-4 | argmax 99.80%, mean KL 1.1e-3 |

SenseNova-Loop-9B, on the release checkpoint, against its own modeling file over HF transformers' `qwen3_5` classes (run offline in a process of its own; HF 5.24 needs one alias for it, and it runs without a cache), B200, teacher-forced logits of 8 prompts of 25–990 tokens:

| bf16 engine against | mean KL, default (TF32×3) | argmax | mean KL, `SIMPLELOOP_GDN_TF32=1` | argmax |
|---|---|---|---|---|
| the reference in fp32 | 2.8e-3 | 98.6% | 3.6e-3 | 98.2% |
| the reference in bf16 | 5.7e-3 | 98.9% | 4.5e-3 | 98.6% |
| (the bf16 reference against the fp32 one) | 4.0e-3 | 98.6% | | |

Greedy continuations of 64 chat prompts (64 tokens) match the bf16 reference's in 44 of 64 with either precision; on average they agree over the first 82% of the tokens. GSM8K (8-shot, the first 250 test questions, depth 2): 88.0% (87.6% with TF32).

HF has no path that quantizes the activations. Generations with each model's chat template are coherent. Why the KL of the quantized path varies is explained in [Checkpoint-precision experts](expert_precision.md#accuracy).

Retrofit sources, dense, on one B200: the bf16 engine (default backend) against native HF transformers in fp32, with
HF's own bf16 forward as the envelope (five short prompts and a 5000-token one, 3000 for the MoE). Each one's retrofit
equals it bit for bit at depths 1–3 (prefill logits and 9 x 64 greedy tokens, `scripts/check_retrofit_identity.py`).

| Model | Backend | Engine bf16: mean KL, argmax | HF bf16: mean KL, argmax |
|---|---|---|---|
| Qwen2.5-1.5B | trtllm-gen | 8.3e-5, 99.94% | 7.3e-5, 99.92% |
| SmolLM2-1.7B | trtllm-gen | 3.8e-4, 99.90% | 4.0e-4, 99.94% |
| h2o-danube-1.8B | FA4 (head size 80) | 2.9e-5, 99.86% | 9.5e-5, 99.94% |
| Qwen3-30B-A3B-Base | trtllm-gen, Triton grouped expert GEMMs | 1.2e-4, 99.84% | 1.8e-4, 99.87% |

The checks of Ouro, Dory, Nanbeige, IQuest and Inkling 2 Mini are reproducible with `scripts/check_real_model.py` (`--arch ouro|dory|nanbeige|iquest|inkling`; [Testing](../developer_guide/testing.md#real-weight-checks)). The SenseNova-Loop-9B comparison and the retrofit sources' comparison against HF are not in the repository; the retrofits' identity check is `scripts/check_retrofit_identity.py`.

## LoopMap 3D reconstruction

`LoopRunner.run_refinement` runs non-autoregressive models on one input at a time.
For [LoopMap](https://github.com/facebookresearch/loopmap), that input is a set of
views of one scene. The runner encodes the views once, updates the scene latent
at each pass and decodes geometry once at the final depth. This Python API runs
on one device and bypasses the text scheduler and KV cache.

Install SimpleLoop first. LoopMap is optional and has its own
[research license](https://github.com/facebookresearch/loopmap/blob/main/LICENSE).
Request access to [facebook/loopmap](https://huggingface.co/facebook/loopmap)
and authenticate with Hugging Face, or use a local checkpoint. The adapter uses
version-specific refinement methods, so install the tested revision.

```bash
python -m pip install "git+https://github.com/facebookresearch/loopmap.git@7f1723b2d8b5a0f3895d989c10513406e456e738"
```

```python
from loopmap import LoopMap, load_images
from simpleloop.loop.runner import LoopRunner
from simpleloop.models.loopmap import LoopMapAdapter

model = LoopMap.from_pretrained("facebook/loopmap", device="cuda").eval()
images = load_images(["view1.jpg", "view2.jpg"])
runner = LoopRunner()
scene = runner.run_refinement(LoopMapAdapter(model), images, num_loops=4)
print(scene.refinement_steps, scene.camera_to_world.shape, scene.depth.shape)

# With a cutoff, num_loops caps the number of passes.
adaptive = LoopMapAdapter(model, cutoff=0.2)
scene = runner.run_refinement(adaptive, images, num_loops=16)
```

The input is float RGB in `[0, 1]` with shape `[views, 3, height, width]` and
patch-aligned dimensions. The result is LoopMap's `Reconstruction`, with OpenCV
`camera_to_world` poses relative to the first view, `intrinsics` at inference
resolution, camera Z `depth`, world `points` and the actual `refinement_steps`.
Scale is arbitrary. With LoopMap installed, `python -m pytest -q tests/test_refinement.py`
compares a small random model against the official mapper offline.

The results equal `LoopMapper.loop`'s bit for bit in each of LoopMap's schedules.
To use the memory-efficient or accelerated schedule, configure the model through
`LoopMapper(model, accelerate=..., memory_efficient=...)` and pass `mapper.model`.
A pass that cannot be the endpoint keeps no dense cached layers. In the standard
schedule the adapter runs the aggregator itself. It computes the patch RoPE once
per call and casts the aggregator's linear weights to the autocast dtype once,
where LoopMap casts them again in every pass. The cast weights stay with the model
(about 1.2 GB in bf16 at LoopMap's default size) until
`simpleloop.models.loopmap.clear_cache(model)` frees them.

`LoopMapAdapter(model, cuda_graph=True)` replays CUDA graphs in the standard
schedule on CUDA: one for the image encoding, one for each pass and one for the
geometry heads. It does the same in the accelerated schedule without memory-efficient
inference when the scene's global attention is dense (at most `dense_token_threshold`
tokens, 53,248 in the balanced preset). `LoopMapper` turns memory-efficient inference
on by default on CUDA, so pass `memory_efficient="off"` to it for the graphs. With
memory-efficient inference the adapter runs LoopMap's eager code, with the same
results but without the graphs' speed-up. LoopMap chooses its attention layout from the
free device memory at every global block, so a pass runs LoopMap's eager code instead
unless the device has memory to spare. A graph is kept only if its first replay
matches an eager run bit for bit. The graphs are captured at the first call with a
given input shape. Each model keeps those of its latest shape and schedule, with the
memory they use, until the shape changes or `clear_cache(model)` frees them. Each pass
graph that keeps the dense layers holds its own copy of them (in FP32 in the
accelerated schedule). The graphs pay off over repeated calls with the same number of
views and resolution.

To adapt another looped 3D model, implement the `RefinementModel` protocol in
`simpleloop/loop/runner.py`. `encode(inputs, num_loops)` creates per-call state
with the requested budget. `loop_step(state, loop_idx)` updates it in place and
returns whether to stop after this zero-based iteration. `decode(state, num_loops)`
receives the actual number of completed passes.

## Notes per model

- **Dory.** At depths 3 and 4 in fp32, the largest absolute logit error is about 0.15. It comes from Dory's per-vocabulary lm_head scaling (median about 114×), which amplifies hidden-state errors of order 1e-3. The distributions agree (KL, top-1 log-probability).
- **Dory in vLLM.** vLLM's Dory does not L2-normalize the block input. That matches HF only when the input already lies on the unit sphere, and the embedding the first layer receives need not. SimpleLoop matches HF and normalizes first.
- **SenseNova-Loop-9B.** The checkpoint's `model.language_model.loop_gate.logits` is not read by its modeling file, and HF's loading leaves it unused; the engine skips it, with the vision tower and `mtp.safetensors` (not served yet). `A_log` and `dt_bias` are stored in fp32; HF and vLLM load them in the model dtype, and so does the engine.
- **IQuest tokenizer.** IQuest's tokenizer class requires executing code shipped with the checkpoint. The framework instead uses an equivalent SentencePiece implementation (`utils/tokenizer.py`) and never runs checkpoint code.
- **IQuest in SGLang.** SGLang's IQuest model silently skips the checkpoint's gate weights, so its outputs are wrong. Strict weight loading, where an extra or missing tensor is an error, rules out this class of bug here.
- **Inkling 2 Mini Base.** On the 1500-token prompt (B200), the mean KL against native HF transformers in bf16 is 3.5e-4 with `expert_precision="dequantized"`, the same as HF's own bf16-vs-fp32 difference on this prompt. At checkpoint precision it is 1.05e-3. Generation stops at `<|endoftext|>`. With an image followed by "A detailed description of this image:" (8 images), our image rows are closer to HF's fp32 tower than HF's bf16 tower is (median relative error 2.3e-2 against 2.5e-2). The logits after the image differ from HF fed our rows by a median KL of 7.1e-3, less than HF moves between its own tower and our rows (9.6e-3). Against vLLM nightly, both at checkpoint precision (32 raw text prompts, 64 greedy tokens), our argmax on vLLM's continuations is vLLM's token at 96.6% of positions. On 8 image prompts, the first token agrees on 5 of 8; the candidates there are near-tied whitespace tokens (top-1 probability 0.18–0.55, and HF itself flips on 2 of 8 between its own tower and our image rows). SGLang main serves Base too; teacher-forced on each other's continuations, the argmax agrees at 96.5–96.7%, and SGLang main against itself at 98.4–99%.
- **TML-d24-varloop-research.** With `expert_precision="dequantized"`, each of passes 1–5 lies within HF transformers' own bf16-vs-fp32 difference (`inkling2_loop` with `loop_num_passes` set to the depth) on short, chat and 1500-token prompts. At checkpoint precision, on the 1500-token prompt at 3 passes, the mean KL is 2.7e-3 against HF's dequantized bf16 and 2.5e-3 against the same numerics on the PyTorch reference ops. Inkling 2 Mini in the same job gives 6.6e-4 and 9.5e-4: this checkpoint's quantized path is more sensitive to last-bit changes, while with dequantized experts it stays within HF's envelope at every depth. A batch that mixes depths 1–5 gives every request the same tokens bit for bit as a batch of its depth alone, and prefix-cache entries are kept per depth. Against vLLM nightly at its default of 3 passes (32 chat prompts, 64 greedy tokens), the first token agrees on 32 of 32, and our argmax on vLLM's continuations is vLLM's token at 95.0% of positions. The config has no `loop_share_cache`.
- **IQuest-Coder-V1-40B-Loop-Thinking.** This checkpoint is far more sensitive to bf16 than the Instruct model (its residual stream reaches about 56,000). An HF-style bf16 forward is as far from the fp32 reference as the engine is: mean KL 4.0e-2 / 7.7e-3 / 5.8e-2 on 44- / 1500- / 9000-token prompts, against the engine's 3.5e-2 / 7.7e-3 / 5.9e-2. The engine against that bf16 forward is 2.4e-3 / 2.4e-4 / 3.9e-3. Against vLLM 0.34 (20 prompts, 64 greedy tokens), the first token agrees on 20 of 20, and on our continuations vLLM's argmax is our token at 98.4% of positions. SGLang 0.5.23 also agrees on the first token on 20 of 20 (see the note above about its gate weights). On 9000-token prompts, the logits follow the bf16 reference with the 8192-token window, not the one without it. On 9k–20k-token prompts, the windowed KV pools generate the same tokens bit for bit as `disable_windowed_kv=True`.
- **Nanbeige4.3-3B.** `rope_theta` (1.2e8) and the 524,288 positions are read from `config.json`; the engine has no hard-coded context length. The default `max_context_len` is 131,072, and `max_context_len=524288` serves longer prompts. Against SGLang 0.5.23 (32 chat prompts, greedy), the first token agrees on 32 of 32. On SGLang's continuations, our argmax is SGLang's token at 99.1% of positions (mean |Δ logprob| 0.016; SGLang's own prefill and decode differ by 0.012). In a passkey test, both engines find the key at 128K and 256K tokens. At 516K tokens (515,751, on one B200), SGLang answers within 574 tokens, while ours names the key but is still reasoning at the 2,048-token limit.
