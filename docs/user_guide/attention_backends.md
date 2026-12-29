# Attention backends

Set the backend with `attention_backend` (default `"auto"`).

| `attention_backend` | Kernels | GPUs | KV page size | CUDA graphs |
|---|---|---|---|---|
| `flashinfer` | FlashInfer | CUDA, fp16 / bf16 | 1 | decode, prefill |
| `trtllm` | FlashInfer's trtllm-gen decode and context kernels, which vLLM and SGLang also use on Blackwell | sm_100 | 64 (or 16 / 32 / 128) | decode, prefill |
| `fa3` | FlashAttention 3 | sm_90 | 1 | decode |
| `fa4` | FlashAttention 4 | sm_90, sm_100 | 1 | decode |
| `torch_native` | PyTorch reference | any device | 1 | — |
| `rel_bias` | Inkling 2 Mini's attention: Triton on CUDA, a PyTorch reference op elsewhere. The model selects it | any device | 1 | decode, prefill |

## How `auto` resolves

1. A model whose attention is not plain `softmax(qk)v` names its own backend. Inkling 2 Mini uses `rel_bias`.
2. On CUDA with fp16 / bf16 and FlashInfer installed, `auto` picks `trtllm` where FlashInfer's trtllm-gen kernels are available (Blackwell). Otherwise it picks `flashinfer`. A model whose head size FlashInfer has no kernel for (other than 64, 128 or 256, e.g. h2o-danube-1.8B's 80) gets `fa4` on sm100, where FlashAttention 4 with such head sizes was validated, else `torch_native` (on H200 too; `attention_backend="fa4"` asks for it there).
3. Otherwise it picks `torch_native`.

These defaults are the fastest measured per GPU:

- On B200, trtllm-gen is faster than FlashInfer for decode from batch 16 and for prefill.
- On H200, FlashInfer is faster than the xqa kernels behind the same trtllm API.

## Per-batch metadata

Every backend builds its metadata once per batch and shares it across all (layer, loop) visits:

- **FlashInfer** groups visits by (heads, head_dim, window, scale) and plans each group once. Sliding-window slots get their own index tables, trimmed to the window, which a Triton kernel builds from `req_to_token`.
- **FA3 / FA4 and trtllm** use one page table per batch for every visit, and pass sliding windows as kernel arguments. The trtllm backend views the token-major pool as `[pages, 64, Hkv, D]` without a copy.
- **rel_bias** builds one index table per window size.

Decode CUDA graphs keep these tables in static buffers, rewritten before each replay. The rel_bias backend's [stage graphs](cuda_graphs.md#stage-graphs) build them inside the graph instead, from the graph's static inputs (`device_decode_tables`).

## FlashAttention 3 / 4

FA3 and FA4 are available as alternatives. A comparison with FlashInfer on 2026-11-26, before the trtllm backend and overlap scheduling existed, found:

- **H200:** FA3 was 1–6% faster than FlashInfer at batch 1–16 for Dory, Nanbeige and IQuest, but 18% slower for Ouro and 4% slower for Dory and Nanbeige at batch 64. FlashInfer remained the better default.
- **B200:** FA4 beat FlashInfer from batch 16 (decode +1–13%, prefill +4–13%). It was behind at batch 1: prefill was 12–38% slower for Ouro, Dory and Nanbeige, and Ouro's decode was 14% slower. The likely cause is per-call host work in eager prefill, which a looped model pays on each of its 44–160 visits per forward.

## Inkling 2 Mini's attention

Inkling's attention has three features the standard FlashInfer / FlashAttention kernels cannot express:

- a learned relative position bias, an arbitrary function of distance that cannot be folded into q·k;
- a per-query sink;
- an output gate.

The `rel_bias` backend runs it with two Triton kernels: one for prefill, chunked prefill and verification, and one for decode. Elsewhere it uses the PyTorch reference op (`attention/rel_bias_attention.py`), on CPU or with `disable_fused_kernels=True`. See [Inkling 2 Mini kernels](../design/inkling_kernels.md#attention).
