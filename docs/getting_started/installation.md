# Installation

SimpleLoop is installed from source.

## Requirements

| | |
|---|---|
| Python | 3.11 or newer |
| PyTorch | 2.15 or newer. The GPU paths are tested with torch 2.15 (CUDA 13.2 build) and the Triton 3.9 it ships with |
| transformers | 5.24 or newer (tokenizers and chat templates; the tests check Dory and Inkling 2 Mini against its implementations) |
| GPUs | Tested on NVIDIA Hopper (H200, sm_90) and Blackwell (B200, sm_100); the same code and environment run on both |
| CPU, Apple MPS | Run the PyTorch reference path: correct but slow. The tests use it |

## Install

```bash
git clone https://github.com/fscdc/SimpleLoop.git simpleloop && cd simpleloop
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # the package and pytest
```

### CUDA kernels

The fast CUDA paths need FlashInfer. Its prebuilt kernels come from FlashInfer's own package index:

```bash
pip install flashinfer-python flashinfer-jit-cache --extra-index-url https://flashinfer.ai/whl/cu130
```

Without FlashInfer, CUDA falls back to the reference attention backend (`torch_native`).

### HTTP server

```bash
pip install -e ".[server]"     # uvicorn, uvloop, httptools
pip install -e ".[vision]"     # Pillow: image inputs (Inkling 2 Mini)
pip install -e ".[train]"      # pyarrow: training data from .parquet sources
```

The [HTTP server](../user_guide/http_server.md) is an ASGI application served by uvicorn. The engine itself (`Engine.generate`) does not need these packages.

### Optional: FlashAttention backends

```bash
pip install flash-attn-3 --index-url https://download.pytorch.org/whl/cu130   # attention_backend="fa3" (sm_90)
pip install --pre flash-attn-4                                                # attention_backend="fa4" (sm_90, sm_100)
```

See [Attention backends](../user_guide/attention_backends.md) for when they help.

## Check the installation

```bash
python -m pytest -q tests                                # CPU, 12 minutes or more; CUDA-only tests are skipped
SIMPLELOOP_TEST_DEVICE=cuda python -m pytest -q tests   # the same suite on a GPU, plus the CUDA-only tests
```

## Model weights

`model_path` can be a local directory or a Hugging Face Hub repository id. A Hub download fetches only:

- configs, tokenizer files and chat templates (`*.json`, `*.model`, `*.txt`, `*.tiktoken`, `*.jinja`);
- weights (`*.safetensors`).

It never fetches Python files: SimpleLoop does not execute code shipped with a checkpoint. On a machine without internet access, download the checkpoint first and pass the directory.
