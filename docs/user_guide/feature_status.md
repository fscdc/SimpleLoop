# Feature status

✅ supported · 🚧 planned or partial

## Serving

| Feature | Status | Notes |
|---|---|---|
| Continuous batching | ✅ | token-level, with SGLang's structure |
| Chunked prefill | ✅ | one request chunking at a time, as in SGLang (`chunked_prefill_size`) |
| Paged KV (page size > 1) | ✅ | page lists are kept on the host, so allocation never synchronizes with the GPU |
| Radix prefix cache | ✅ | LRU eviction with locking; namespaced by depth and KV policy; page-aligned when pages are larger than one token; prompts are cached right after their prefill, and requests that share an uncached prefix with one admitted in the same round wait a round to reuse it |
| Parallel sampling (`n`) | ✅ | the samples share the prompt's KV through the prefix cache |
| Future-KV reservation at admission | ✅ | SGLang's decaying new-token ratio (`schedule_conservativeness`), laid out step by step per KV family (windows, requests that end) |
| Side-stream prefill, interleaved slots, batched refills | ✅ | while requests decode, a fresh prompt is prefilled on a CUDA stream of its own beside the decode step in flight, and its token is returned when its forward ends (`prefill_side_stream`: on by default on B200-class GPUs, opt-in on H200-class ones); other prompts take a slot between two decode steps, launched back to back (`prefill_interleave_waiting`); a deeper queue is drained several requests at a time, one forward each (`prefill_drain_tokens`); with prefill first, slots that requests free one by one are refilled in batches (`prefill_refill_min`) |
| Mixed steps in the decode pipeline | ✅ | a fresh prompt of up to 1024 tokens rides in the next decode step, replayed from a mixed CUDA graph, whole or in chunks chosen from measured step times (`prefill_mixed_step`: by default wherever the side stream is not used, which is every model on H200-class GPUs and models with state slots (Inkling 2 Mini) on B200-class GPUs, while at most `prefill_mixed_max_running` (32) requests decode; with a layer split or tensor parallelism only on request; [how](kv_cache.md#chunked-prefill-and-retraction)) |
| Hardware profile and automatic settings | ✅ | `python -m simpleloop.profile` measures the GPU (memory bandwidth, bf16 / fp8 / fp4 GEMMs, power cap, launch and graph costs), the host and the GPUs' links in seconds; `python -m simpleloop.profile MODEL --goal throughput\|latency\|balanced` measures the model's machine-dependent settings through the engine (queue rules, prefill layout, running bound, memory fraction, tokens per prefill forward, tensor parallelism against the layer split; for a load of several depths, `--depths`, the depth schedule and an offline call's order), confirms them against the defaults in fresh engines, and keeps them for every later engine and HTTP server of that model on that machine ([Profiling and automatic settings](profiling.md)) |
| Late commit of decode steps | ✅ | with a caller that hands over arrivals while a step is waited for, the next decode step is launched only when the one in flight is about to end, so a prompt that arrives meanwhile goes right behind it (`decode_late_commit`) |
| Mixed prefill + decode steps, eager | ✅ opt-in | `enable_mixed_chunk`; the step runs eagerly |
| Retraction under KV pressure | ✅ | the request with the most tokens left goes (the cheapest to prefill again among those); its KV is handed to the radix tree and it returns to the waiting queue, where it can hit its own prefix |
| Overlap scheduling | ✅ | decode step N+1 is launched before step N is read back |
| Pipelined backlog prefill | ✅ | while requests of a backlog wait, prefill forward N+1 is admitted, assembled and launched before forward N is read back; one forward is read back per scheduler step |
| Speculative decoding | ✅ n-gram, LFlash; chain drafts | LFlash (Ouro-2.6B's learned block drafter, single-block or hierarchical verification) replays CUDA graphs for drafting and verification; n-gram verification still runs eagerly ([Speculative decoding](speculative_decoding.md)) |
| Tree speculative decoding, EAGLE-style draft heads | 🚧 | needs a tree mask in `ForwardBatch` and in the attention backends |
| HTTP server | ✅ | OpenAI's chat and completions APIs with streaming, a native `/generate`, cancellation on disconnect, a bounded queue ([HTTP server](http_server.md)); the engine runs in a process of its own (`--no-engine-process`: a thread of the server's) and hands over each step's tokens in one message. Not yet: tool calling, constrained output |
| Image inputs | ✅ Inkling 2 Mini | the vision tower runs natively (fused Triton kernels, FlashAttention, CUDA graphs for photo-sized calls); `Engine.generate(image_data=...)`, OpenAI `image_url` parts and `/generate`'s `image_data`; image prompts replay the prefill and mixed graphs (also behind a prefix-cache hit), are chunked through like text, keyed by content in the prefix cache, and share batches with text requests ([Image inputs](multimodal.md)). No video (the checkpoint has none) |
| Linear attention (Gated DeltaNet), mHC | ✅ SenseNova-Loop-9B | float32 recurrent states and conv windows in state rows kept at each request's last two positions; Triton kernels (the chunked rule for extends, the recurrent rule for decode steps, fused mHC routing) in decode, prefill and mixed CUDA graphs; the prefix cache resumes where an earlier forward ended ([SenseNova-Loop-9B](../design/sensenova.md)) |
| Tensor parallelism across processes or nodes | 🚧 | the layers are TP-aware (fused QKV / gate_up with TP-sharded weight loaders), and the engine sits behind a request-in / tokens-out interface that can cross a process boundary |
| LoRA | 🚧 | |
| Quantization | checkpoint-declared only | the precision a checkpoint declares runs as declared ([Checkpoint-precision experts](expert_precision.md)); there is no lossy quantization of our own |

## Loops

| Feature | Status | Notes |
|---|---|---|
| Depth per request | ✅ | within the checkpoint's trained range ([Loop depth](loop_depth.md)) |
| Mixed-depth batches | ✅ | depth-sorted prefix views; decode steps replay [depth graphs](cuda_graphs.md#depth-graphs) (one per batch size and deepest depth, stopped requests masked) on one GPU; with `depth_schedule="carry"` (Inkling 2 / TML-d24-varloop-research, one GPU) shallow requests of most depth mixes get more tokens than one per step of the deepest depth ([mixed-stage steps](loop_depth.md#mixed-stage-steps-depth_schedule)) |
| KV policies `per_loop`, `last_loop`, `loop0_global+local_window` | ✅ | [KV cache and memory](kv_cache.md); Ouro also takes `last_loop` on request (lossy) |
| Per-token state slots (short convolutions) | ✅ | |
| Loop schedule record in every output | ✅ | `meta_info["loop_schedule"]` |
| Per-token exit (Ouro's exit gate) | 🚧 research | the gate weights are loaded; first, a fill policy is needed for the KV that exited tokens never write |
| Loop-body CUDA graphs | 🚧 | the number of graphs would no longer grow with depth |
| Windowed KV pools (sliding-window KV, short-conv state) | ✅ | rows only for the positions a later query reads ([KV families](kv_cache.md#kv-families-windowed-slots-get-pools-of-their-own)) |
| Shallow requests skip deep slots | 🚧 | the loop-major slot order is in place |

## Kernels and execution

| Feature | Status | Notes |
|---|---|---|
| Attention backends: FlashInfer, trtllm-gen, FlashAttention 3 / 4, reference | ✅ | [Attention backends](attention_backends.md) |
| Decode CUDA graphs | ✅ | one whole-step graph per (batch bucket, depth) |
| Single-request prefill CUDA graphs | ✅ | fresh prompts of up to 4096 tokens |
| Fused kernels | ✅ | FlashInfer: RMSNorm, add + RMSNorm, SiLU × mul. Triton: RoPE + K/V write per visit, Dory's nGPT ops (the next layer's input norm in the residual's kernel), IQuest's gate mix, and Inkling's whole layer visit |
| Programmatic dependent launch (PDL) | ✅ | sm_90 and newer |
| Small-M GEMM dispatch | ✅ | for decode GEMMs with M ≤ 32, the fastest accurate one of cuBLAS and FlashInfer's low-M kernels, chosen per shape |
| Fused MoE | ✅ | Triton grouped GEMMs, capturable in CUDA graphs |
| Strict weight loading | ✅ | extra or missing tensors are an error |
| Layer split over several GPUs | ✅ Ouro, IQuest, Nanbeige, Dory | `device_map`: contiguous groups of layers per device, in one process; more memory, not more speed; mixed steps on request ([Multiple GPUs](multi_gpu.md)) |
| Tensor parallelism over several GPUs | ✅ Ouro, IQuest, Nanbeige | `tp_size` 2 to 8: a rank per GPU in one process with its share of heads and MLP columns; a CUDA graph per rank, the all-reduce as a kernel inside them (one-shot at decode sizes, or where the GPUs share an NVSwitch a multicast two-shot kernel; two-shot for larger partials with more than two ranks); mixed steps on request ([Multiple GPUs](multi_gpu.md#tensor-parallelism)) |
| Continued training | ✅ Ouro, Dory, Nanbeige; IQuest's architecture (tested on small configs: the 40B checkpoint does not fit, [Memory](training.md#memory)) | the engine's model files with grad on; FSDP2 (a looped layer gathered and reduced once per step), bf16 compute with fp32 master weights, full or truncated backprop, recomputation per layer visit, depth policies incl. elastic-depth rank overrides, per-exit and distillation losses, bit-exact resume; the output is the checkpoint's own HF format ([Training](training.md)) |
| Retrofit of dense models | ✅ Qwen3, Llama, Qwen2 / Qwen2.5, Mistral, Qwen3-MoE | a dense model into a gated shallow loop (layers [a, b) run 1-3 times, gates at 0 = the dense model bit for bit), trained against a twin; the dense sources are served too (Qwen3-MoE with bf16 experts on one GPU, a router load-balancing loss in training) ([Training](training.md#retrofit-a-dense-qwen3-into-a-gated-shallow-loop)) |
| RL post-training, weight sync | 🚧 design | [Training design](../design/training.md) |
