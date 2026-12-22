# Checkpoint-precision experts

Inkling 2 Mini ships its experts block-quantized, and its `hf_quant_config.json` declares how they run. Experts are NVFP4 in layers 0–19 and MXFP8 in layers 20–23. Each group lists a `required_activation_quantization`: the inputs of the expert GEMMs are quantized too. The model's own numerics are therefore W4A4 / W8A8 with fp32 accumulation.

| `expert_precision` | Numerics | Expert memory |
|---|---|---|
| `"checkpoint"` (default) | what the checkpoint declares: packed weights and quantized activations | B200: 24 GiB (4-bit codes), plus about 16 GiB for the copy in the TRT-LLM-gen GEMMs' layout (bf16 engines; `SIMPLELOOP_TRTLLM_MOE=0` drops it and runs the Triton kernels); H200: 14.6 GiB (NVFP4 as the 4-bit stream, MXFP8 one byte per code; 24.1 GiB with `SIMPLELOOP_HOPPER_NIB4=0`) |
| `"dequantized"` | HF transformers' numerics: weights expanded to the model dtype at load, activations not quantized | 55 GiB (bf16) |

At load, every expert stack's tensors are checked against the stack's shape and the format its weight's dtype declares, before anything reads them. NVFP4 needs uint8 codes [E, rows, cols / 2], e4m3 scales [E, rows, cols / 16], an amax per expert and one denominator; MXFP8 needs fp8 codes [E, rows, cols] and uint8 exponents [E, rows, cols / 32]. At checkpoint precision a layer's w13 and w2 must also share one format, since the expert kernels run both in it. A checkpoint that fails a check is refused with the tensor's name. `scripts/plan_capacity.py` counts the stacks as the checkpoint stores them (14.59 GiB for Inkling 2 Mini), not the GPU-specific copies in the table above ([How many GPUs](multi_gpu.md#how-many-gpus-does-a-model-need)).

How other engines run these experts:

| Engine | H200 | B200 |
|---|---|---|
| HF transformers | dequantized weights, bf16 activations | same |
| vLLM | W4A16: activations are not quantized | the declared numerics |
| SGLang | the declared numerics, emulated on 4-bit Marlin | the declared numerics |
| SimpleLoop | the declared numerics: 4-bit codes decoded exactly in registers (decode batches), a lossless one-byte encoding (prefill) | the declared numerics, on block-scaled tensor cores |

## The numerics

`layers/block_quant.py` is the PyTorch oracle, and the kernels follow it operation by operation, with one exception that is the default on B200 and H200: the functions inside the SwiGLU ([SwiGLU math](#swiglu-math)).

- **NVFP4 activations** (`nvfp4_e2m1`: block 16, e4m3 scales, per-token amax, `fouroversix_mae`):
    - The row's amax maps to 6 × 256, so a block scaled to 4 still fits e4m3's maximum of 448.
    - Each block of 16 is quantized twice, with its maximum scaled to 6 and to 4. It keeps the candidate with the smaller absolute error, summed pairwise over the block.
    - The GEMM epilogue multiplies the accumulator by `x_amax × w_amax / (1536 × w_denominator)`.
- **MXFP8 activations:** blocks of 32. The scale is `amax / 448` rounded up to a power of two, and the values are rounded to e4m3.
- **Between the GEMMs**, activations are in the model dtype:
    - GEMM outputs are rounded to it after the outer scales.
    - The softcapped SwiGLU times the routing weight is computed in fp32 and then rounded. On B200 and H200 its tanh, exponential and reciprocal come from the GPU's approximate instructions by default: see [SwiGLU math](#swiglu-math).
    - Each expert's output is rounded before the top-k sum, which runs in fp32.

On equal inputs, the CUDA quantizers produce exactly the oracle's codes, scales and amax, on H200 and B200 and in both formats.

## How it runs on each GPU

- **B200:** block-scaled tensor-core MMAs (`tcgen05.mma … kind::mxf4nvf4 / mxf8f6f4`) read the 4-bit or 8-bit codes directly.
- **H200** has no block-scaled tensor cores. Both of its paths build fp16 operands whose wgmma products equal the block-scaled MMA's:
    - Decode batches read the 4-bit codes, permuted at load into the GEMM's register order. A few integer instructions place each code's bits into an fp16 value, and one exact multiply applies the block scale (`kernels/hopper_moe.py`).
    - Prefill uses a one-byte encoding: every E2M1 value is also an e4m3 value, so each code is re-encoded losslessly as one e4m3 byte, and the hardware e4m3 → fp16 conversion plus one exact multiply by the block scale give the operands.

Kernel details: [Inkling 2 Mini kernels](../design/inkling_kernels.md#checkpoint-precision-experts).

## SwiGLU math

Between the two expert GEMMs, every routed row goes through the softcapped SwiGLU, `((cap_g · tanh(g / cap_g)) · sigmoid(g)) · (cap_u · tanh(u / cap_u)) · routing weight`, in fp32. `swiglu_math` chooses how the GPU kernels evaluate its tanh, exponential and reciprocal.

| `swiglu_math` | tanh, exponential, reciprocal | Default on |
|---|---|---|
| `"exact"` | correctly rounded: the values of the PyTorch reference (`layers/block_quant.py`) | every other GPU |
| `"approx"` | the GPU's approximate instructions (`tanh.approx.f32`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`), with sigmoid(g) = 1 / (1 + 2^(−g · log2 e)): the instruction sequence of vLLM's Inkling kernels | B200, H200 |
| `"auto"` (default) | `"approx"` where it is measured faster, `"exact"` elsewhere | |

Nothing else changes: the order of the operations, the rounding of the result to the model dtype, the quantizers and the GEMMs are the same. Every kernel that computes the SwiGLU (B200's, H200's CUDA kernel and the Triton epilogues) computes the same values, bit for bit. The PyTorch reference ops (`disable_fused_kernels`, CPU) always compute the exact form, so `"approx"` is the one place where the fused kernels do not follow the oracle operation by operation.

What it changes, measured on the release checkpoint on B200 with real text (Dolly prompts), `"approx"` against `"exact"`:

| On identical inputs of the SwiGLU | NVFP4 layers (0–19) | MXFP8 layers (20–23) |
|---|---|---|
| bf16 results that differ | 0.076% (per layer 0.072–0.081%) | 0.078% |
| … by more than one bf16 step | none | none |
| rows with a different amax | 0.069% | – |
| activation codes of the down projection that differ | 0.0065% | 0.0053% |
| block scales that differ | 0.013% | 0.0005% |
| rows with a code or scale that differs | 1.2% | 5.4% |

End to end, the outputs move as far as they do under any last-bit change: [Accuracy](#accuracy) lists `"approx"` next to a changed summation order, another batch composition and the other implementations. The likelihood of the text is unchanged (NLL 4.335 → 4.328 over 33,978 prefill positions, 3.861 → 3.868 over 7,680 decode positions; the scatter between equivalent variants is ±0.03).

On H200, against `"exact"` on H200: prefill mean KL 0.247 (median 0.038), top token changes 16.3%; decode 0.147 and 13.4%; the same as H200 against B200 with `"exact"` on both (0.248, 16.2%; decode 0.147, 13.2%). The text's NLL went from 4.303 to 4.356 (prefill) and from 3.853 to 3.890 (decode). These single comparisons scatter by about ±0.05 between equivalent variants (the H200 `"exact"` reference itself sits 0.047 below B200's 4.350), and on H200 all three parts happened to move up (+0.053, +0.037, +0.042; B200: −0.007, +0.007, +0.078). Positions of one text move together, so the test that settles a direction counts texts, not positions: 1,000 texts of 512–1,024 tokens (Dolly-15k's instruction, context and response joined, 979; OpenAssistant's English threads, 21), the mean NLL of each text, `"approx"` against `"exact"` beside four variants that change only last bits (8 texts per forward against 1, the router and message GEMMs on cuBLAS, those GEMMs summing their chunks in another order, four first-token embedding values moved by one bf16 step):

| Mean shift of a text's NLL, ± standard error over 1,000 texts | B200 | H200 |
|---|---|---|
| `"approx"` against `"exact"` | −0.00012 ± 0.00020 (texts worse / better: 494 / 506) | +0.00002 ± 0.00020 (501 / 499) |
| range of the four equivalent variants | −0.00028 to −0.00010 | −0.00034 to +0.00013 |

`"approx"` lies inside that range on both GPUs, without a direction (the mean NLL is 1.684; a text's shift has a standard deviation of 0.006).

What it buys, per step:

| | `"exact"` | `"approx"` |
|---|---|---|
| B200, 8 × 1024-token prefill (critical path) | 100.3 ms (SwiGLU kernels 12.1) | 95.0 ms (7.3) |
| B200, decode at batch 16 / 64 | 5.30 / 8.74 ms | 5.17 / 8.63 ms |
| H200, 8 × 1024-token prefill | 251.7 / 253.2 ms | 246.5 / 247.6 ms |
| H200, decode at batch 16 / 64 | 8.26 / 13.94 ms | 8.23 / 13.57 ms |

## Accuracy

One build on one GPU type with one batch composition is bit-reproducible: two runs give the same final hidden state at every one of 33,978 positions. Across builds, GPU types or batch compositions the logits move, and how far depends on the text.

- On a prompt the model is sure about (the 1500-token synthetic prompt of `scripts/check_real_model.py`: the top two log-probabilities are 9.9 apart in the median), every comparison in the table below gives a mean KL between 4e-5 and 1e-3, and the top token changes at no position or at 2 of 1499.
- On real text (Dolly prompts of 512–1015 tokens: the top two are 1.2–1.4 apart in the median) the model itself is sensitive to last-bit changes. HF transformers' own implementation, with four values of the first token's embedding moved by one bf16 step, changes its top token at 11% of the positions. Our engine moves no further than that, and sits as close to HF as HF sits to itself.

Real text on B200; 10,334 positions (the 12 longest prompts) or 33,978 (51 prompts):

| Who against whom | What differs | Mean KL | Median KL | Top token changes |
|---|---|---|---|---|
| HF native (bf16) against itself | four embedding values, one bf16 step | 0.170 | 0.012 | 11.4% |
| SimpleLoop `dequantized` against HF native | the implementation | 0.158 | 0.010 | 10.9% |
| SimpleLoop `dequantized` against itself | the same one-step change | 0.123 | 0.008 | 9.8% |
| SimpleLoop `dequantized`, fused kernels against the reference ops | every kernel | 0.139 | 0.009 | 10.5% |
| SimpleLoop `checkpoint` against itself | the same one-step change | 0.253 | 0.038 | 16.4% |
| SimpleLoop `checkpoint`, fused kernels against the reference ops | every kernel | 0.280 | 0.045 | 17.9% |
| SimpleLoop `checkpoint`, router and message GEMMs on cuBLAS | one summation order | 0.230 | 0.034 | 15.5% |
| SimpleLoop `checkpoint`, `swiglu_math` `"approx"` against `"exact"` | the SwiGLU's math | 0.238 | 0.036 | 16.1% |
| vLLM nightly against itself | 8 running sequences against 1 | – | – | 17.3% |

- The positions whose top token changes are the undecided ones: there the top two log-probabilities are 0.33 apart in the median, against 1.36 over all positions.
- Greedy generations therefore part early. Of 128 generations of up to 256 tokens, 126 differ between 32 running requests and one on the same build at checkpoint precision (119 with `dequantized`), and 125 for vLLM between 8 and one; the first difference is at token 25–60 in the median.
- The likelihood of the text does not move. Its NLL scatters by ±0.03 between equivalent variants without a pattern: 4.31–4.35 at checkpoint precision and 4.36–4.37 with `dequantized` on the 51 prompts.
- The 4-bit activations add to the model's own sensitivity: the same one-step change moves checkpoint precision twice as far in the mean KL, and five times in the median, as `dequantized`.

On the synthetic prompt (bf16 engine), the default precision gives:

- against HF's dequantized bf16: argmax agreement 99.7–99.9% and mean KL 6–8e-4;
- against the same numerics on the PyTorch reference ops: 99.8–99.9% and 5.6e-4 to 1.1e-3.

Generation is coherent. Per-GPU numbers are in [Supported models](supported_models.md#validation). These figures vary about 2× between kernel versions for the reason above: with the router GEMM on cuBLAS's fp32 path (`SIMPLELOOP_SPLIT3=0`), the KL against the reference ops is 8.4e-4 on B200 and 7.4e-4 on H200; the default split GEMM gives 1.1e-3 and 5.6e-4.

## Switches for A/B checks

| Environment variable | Effect |
|---|---|
| `SIMPLELOOP_SPLIT3=0` | run Inkling's fp32 router and message-up GEMMs on cuBLAS instead of the bf16 split GEMM |
| `SIMPLELOOP_SPLIT1=0` | keep three bf16 terms in the split GEMM even when the weights hold bf16 values (the released checkpoint's do, and one term gives the same bits) |
| `SIMPLELOOP_SWIGLU_MATH=exact` / `approx` | decide `swiglu_math="auto"` instead of the GPU type |
| `SIMPLELOOP_SOFT_E2M1=1` | use the software E2M1 rounding on sm_100 instead of the hardware conversion; the bits are the same |
