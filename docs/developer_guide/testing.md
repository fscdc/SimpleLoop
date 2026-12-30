# Testing

## Running the tests

```bash
python -m pytest -q tests                                # CPU, float32, 12 minutes or more
SIMPLELOOP_TEST_DEVICE=cuda python -m pytest -q tests   # the same suite on a GPU, plus the CUDA-only tests
```

On CPU, the CUDA-only tests are skipped. Some CUDA tests need a specific architecture: the FA3 tests need sm_90, and the trtllm-gen tests need sm_100.

Every pull request and every push to main runs the CPU suite on GitHub Actions (`.github/workflows/tests.yml`) twice: on Python 3.13 with the torch and transformers versions the GPU suite is run with, and on the oldest versions the package supports (Python 3.11, torch 2.15.0, transformers 5.24.0).

## LoopMap 3D reconstruction

`tests/test_scenes.py` compares fixed and adaptive inference with the official LoopMapper on three Pi3 video sequences. See `tests/data/loopmap/README.md` for input preparation and checkpoint setup. These six optional CUDA tests run offline. The separate HM3D evaluation used 16 locally rendered scenes. `tests/data/loopmap/hm3d_views.csv` records the 128 RGB images in model input order.

## Two kinds of oracle

### Model math

- **Ouro, Nanbeige and IQuest** are checked against independent dense implementations (`tests/reference_models.py`).
- **Dory and Inkling 2 Mini** are checked against the native HF transformers implementations.
- **Inkling 2 Mini's vision tower and image prompts** (`tests/test_inkling_vision.py`): a tiny checkpoint in the release format with a vision tower, against HF's native `Inkling2LoopForConditionalGeneration` in fp32 (image rows, the logits of prompts with images, greedy generation through chunked prefill); the pixel rule against an independent numpy computation of every level; the prefix cache keyed by image content, parallel samples, placeholders, the HTTP front's image inputs. On CUDA: the fused encoder's patches bit for bit and its rows against fp32 as close as the PyTorch path's, the encoder graphs, image prompts in prefill and mixed graphs against eager prefill slots, a text request beside image requests unchanged bit for bit.
- **Inkling's prefill-shaped kernels** (token-tiled AttnRes and conv) are checked against the reference and the per-token kernels (`tests/test_inkling_prefill_kernels.py`).
- **The split fp32 GEMMs** are checked against fp64; they must be no less accurate than cuBLAS's fp32 GEMM (`tests/test_split3.py`).
- **Inkling's checkpoint precision**, which HF does not implement, is checked against its own oracle (`layers/block_quant.py`, `tests/test_block_quant.py`, `tests/test_inkling.py`):
    - the oracle's rules on hand-built cases: round-to-nearest-even E2M1, the 4-vs-6 block-scale choice, power-of-two MXFP8 scales;
    - the CUDA quantizers, bit-exact against the oracle;
    - the fused MoE against the oracle, for both formats and both weight forms;
    - incremental decoding against a full recompute at that precision.

### Serving mechanics

The reference is a cache-free full prefill over prompt + output. Incremental decoding must reproduce its tokens and log-probabilities exactly under each of these:

- paged KV (the CPU tests run every serving-mechanics test at page sizes 1 and 4);
- continuous batching and chunked prefill;
- prefix caching and retraction;
- mixed-depth batches;
- n-gram speculative decoding;
- decode and prefill CUDA graphs (against eager, on CUDA).

## Mutation tests

Random weights are deliberately large, so that attention, every loop and every gate affect the output. Mutation tests confirm it: each of these makes the tests fail:

- removing the sliding window;
- pinning a gate to one side;
- dropping the between-loop norm;
- using the wrong KV policy.

CPU and MPS results agree.

## Real-weight checks

`scripts/check_real_model.py` validates a real checkpoint: a strict load, a greedy generation at each depth, and the prefill logits of a long prompt against the oracle (argmax agreement, mean KL):

```bash
python scripts/check_real_model.py /path/to/Ouro-1.4B --arch ouro --depths 1,2,3,4
python scripts/check_real_model.py /path/to/Dory1.0-4B-BF16 --arch dory --depths 1,2,3,4
python scripts/check_real_model.py /path/to/Inkling-2-Mini --arch inkling --dtype bfloat16 --max-total-tokens 8192 --chat
python scripts/check_real_model.py /path/to/Inkling-2-Mini --arch inkling --dtype bfloat16 --expert-precision dequantized --images /path/to/photos
```

| Option | Meaning |
|---|---|
| `--arch` | `ouro`, `nanbeige`, `iquest`, `dory` or `inkling`: selects the oracle |
| `--dtype` | engine dtype (default `float32`) |
| `--depths` | comma-separated depths to check (default: the checkpoint's default only) |
| `--long-prompt-tokens` | prefill length of the logits check (default 1500) |
| `--ref-from-engine` | feed the dense reference views of the engine's weights instead of a second copy of the checkpoint, so a 40B model fits on one GPU |
| `--chat` | wrap prompts in the chat template |
| `--attention-backend`, `--disable-cuda-graph`, `--disable-fused-kernels`, `--expert-precision` | the engine options of the same names |
| `--images`, `--max-images` | Inkling 2 Mini: the vision path on these images (the first 6 by default): image rows against HF's tower in fp32 and in bf16 (all fed our pixels), the logits after the image against HF fed our rows and HF with its own tower, a greedy generation ([Image inputs](../user_guide/multimodal.md#accuracy)) |

The results on H200 and B200 are in [Supported models](../user_guide/supported_models.md#validation).
