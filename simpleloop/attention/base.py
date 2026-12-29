"""Attention backend interface.

A backend computes attention for one *visit* of one layer: the caller passes the
KV slot (from the ``CacheLayout``) and whether this visit writes its K/V. Backends
never see loop indices; everything loop-specific is already resolved into slots.

Backends: ``torch_native`` (reference, any device), ``flashinfer`` (CUDA fp16/bf16,
batched paged kernels, CUDA graphs), ``fa3`` / ``fa4`` (FlashAttention 3 on sm90,
FlashAttention 4 on sm90/sm100, same paged pool) and ``trtllm`` (FlashInfer's trtllm-gen
kernels, sm100; needs the paged allocator, 64-token pages by default). The CUDA graph hooks mirror SGLang's: metadata
lives in static buffers per graph batch size and is rewritten before each replay.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from simpleloop.layers.attention import LoopAttention
    from simpleloop.model_executor.forward_batch import ForwardBatch


# Entries of a decode graph's flat full-attention KV index table (int32): at most 2^25, 128 MiB, the table of 256
# requests at 131,072 positions. The KV pool does not bound it: requests behind a shared cached prefix each have an
# entry per position of it. A decode batch past it runs eagerly (``CudaGraphRunner.eager_over_bound`` counts them).
GRAPH_INDEX_MAX_ENTRIES = 1 << 25


def graph_index_capacity(max_bs: int, max_context_len: int, window: int | None) -> int:
    """The entries of a decode graph's flat KV index table (token-level backends) for one window that a batch's
    requests may take together (``cuda_graph_fits``): ``max_bs`` requests at the context length (at most the
    window); for full attention at most ``GRAPH_INDEX_MAX_ENTRIES``. The tables hold ``max_bs`` entries more, for
    the padding rows of a graph's batch."""
    per = max_context_len if window is None else min(window, max_context_len)
    return max_bs * per if window is not None else min(max_bs * per, max(GRAPH_INDEX_MAX_ENTRIES, per))


class AttentionBackend(ABC):
    supports_cuda_graph = False

    @abstractmethod
    def init_forward_metadata(self, fb: "ForwardBatch") -> None:
        """Precompute per-batch metadata (index tables, masks, plans)."""

    @abstractmethod
    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        v: torch.Tensor | None,
        layer: "LoopAttention",
        fb: "ForwardBatch",
        slot: int,
        save_kv: bool,
    ) -> torch.Tensor:
        """q: [T, H*D]; k/v: [T, Hkv*D] or None (read-only visit). Returns [T, H*Dv]."""

    # ---- the kept rows of a pruned final layer (``model_executor/prune.py``) ----
    # Whether ``forward_kept`` attends for the kept rows' queries alone (else it attends for every row and selects).
    kept_rows_attention = False

    def forward_kept(self, q, k, v, layer: "LoopAttention", fb: "ForwardBatch", slot: int, save_kv: bool) -> torch.Tensor:
        """``forward`` (every row's K/V written when ``save_kv``) returning the output of ``fb.keep_rows`` only:
        [len(keep_rows), H*Dv], those rows' bits in ``forward``'s output. This default attends for every row."""
        return self.forward(q, k, v, layer, fb, slot, save_kv).index_select(0, fb.keep_rows)

    # ---- CUDA graph hooks (backends with supports_cuda_graph) ----
    def init_cuda_graph_state(self, max_bs: int, max_context_len: int) -> None:
        raise NotImplementedError

    def cuda_graph_fits(self, seq_lens: list[int]) -> bool:
        """Whether a decode batch with these KV lengths fits the static graph buffers."""
        raise NotImplementedError

    def init_forward_metadata_capture_cuda_graph(self, fb: "ForwardBatch") -> None:
        """Plan the static wrappers of ``fb.batch_size`` and set ``fb.attn_metadata``."""
        raise NotImplementedError

    def init_forward_metadata_replay_cuda_graph(self, bs: int, req_pool_indices: list[int], seq_lens: list[int]) -> None:
        """Rewrite the static buffers of graph size ``bs`` (inputs already padded to bs)."""
        raise NotImplementedError


    # ---- extend graphs: ``bs`` requests x ``n`` tokens each behind any cached prefix
    # (speculative verification blocks); backends with ``supports_extend_graph`` ----
    supports_extend_graph = False

    def init_forward_metadata_capture_extend_graph(self, fb: "ForwardBatch") -> None:
        """Static metadata for ``fb`` (``bs`` requests, the same token count each)."""
        raise NotImplementedError

    def init_forward_metadata_replay_extend_graph(self, bs: int, n: int, req_pool_indices: list[int],
                                                  seq_lens: list[int]) -> None:
        """Rewrite the static buffers of the (bs, n) extend graph: ``seq_lens`` are the KV
        lengths after the forward (prefix + n)."""
        raise NotImplementedError

    # ---- mixed graphs (backends with ``supports_mixed_graph``): one fresh prompt padded to
    # ``n`` tokens, then ``m`` one-token rows (the decoding requests): a decode step that
    # carries a prompt. Attention runs them "ragged", as one call over 1 + m sequences, or
    # "split", as the prefill kernel on the prompt's rows and the decode kernel on the others
    # (``mixed_attn``: the faster one for the backend's kernels; ``mixed_attn_mode``). ----
    supports_mixed_graph = False
    mixed_attn = "split"

    def init_mixed_graph_state(self, max_tokens: int) -> None:
        """Before the first mixed graph is captured: static buffers for prompts (chunks) of up
        to ``max_tokens`` tokens."""

    def init_forward_metadata_capture_mixed_graph(self, fb: "ForwardBatch") -> None:
        """Set ``fb.attn_metadata`` for ``fb.mixed_split`` over static buffers."""
        raise NotImplementedError

    def init_forward_metadata_replay_mixed_graph(self, n: int, row: int, m: int, req_pool_indices: list[int],
                                                 seq_lens: list[int], prefix: int = 0) -> None:
        """Rewrite the static buffers of the (n, m) mixed graph: the prompt's n tokens in
        request row ``row`` behind ``prefix`` tokens of KV (a later chunk of a prompt, or one
        with a cached prefix), then the ``m`` one-token requests (padded) with their KV lengths."""
        raise NotImplementedError


def mixed_attn_mode(default: str) -> str:
    """How a mixed graph's attention runs: ``SIMPLELOOP_MIXED_ATTN`` ("ragged" or "split"),
    else the backend's ``default`` (what was faster for its kernels)."""
    import os

    mode = os.environ.get("SIMPLELOOP_MIXED_ATTN") or default
    if mode not in ("ragged", "split"):
        raise ValueError(f"SIMPLELOOP_MIXED_ATTN={mode!r}: ragged or split")
    return mode


BACKENDS = ("torch_native", "flashinfer", "fa3", "fa4", "trtllm", "rel_bias")
# backends that read KV through a page table, with their default page size
PAGED_BACKENDS = {"trtllm": 64}


# head sizes FlashInfer's trtllm-gen and FA2 attention kernels exist for (another, e.g. h2o-danube's 80, has none)
FLASHINFER_HEAD_DIMS = (64, 128, 256)


def _fa4_runs(device: torch.device, head_dims) -> bool:
    """FlashAttention 4 is installed and takes these head sizes (multiples of 8 up to 256). sm100 only: head sizes
    FlashInfer has no kernel for (h2o-danube's 80) were validated with FA4 on B200, not on H200."""
    if torch.cuda.get_device_capability(device)[0] != 10 or not all(d % 8 == 0 and d <= 256 for d in head_dims):
        return False
    try:
        from flash_attn.cute import flash_attn_varlen_func  # noqa: F401
    except Exception:
        return False
    return True


def resolve_attention_backend(name: str, device: torch.device, dtype: torch.dtype, model_backend: str | None = None,
                              head_dims=()) -> str:
    """``model_backend``: a model whose attention is not a plain softmax(qk)v names its own. ``head_dims``: the
    model's query / key / value head sizes (a head size FlashInfer has no kernel for takes FlashAttention 4, else the
    PyTorch reference)."""
    if model_backend is not None:
        return model_backend
    if name != "auto":
        return name
    from simpleloop.kernels import has_flashinfer, has_trtllm_gen

    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16) and has_flashinfer():
        if not all(d in FLASHINFER_HEAD_DIMS for d in head_dims):
            return "fa4" if _fa4_runs(device, head_dims) else "torch_native"
        # Blackwell: trtllm-gen over 64-token pages (measured faster for decode at batch >= 16
        # and for prefill); Hopper: FlashInfer over 1-token pages (faster than its xqa path)
        return "trtllm" if has_trtllm_gen() else "flashinfer"
    return "torch_native"


def _backend_class(name: str) -> type[AttentionBackend]:
    if name == "torch_native":
        from simpleloop.attention.torch_native import TorchNativeAttnBackend

        return TorchNativeAttnBackend
    if name == "flashinfer":
        from simpleloop.attention.flashinfer_backend import FlashInferAttnBackend

        return FlashInferAttnBackend
    if name in ("fa3", "fa4"):
        from simpleloop.attention.flash_attn_backend import FlashAttnBackend

        return FlashAttnBackend
    if name == "trtllm":
        from simpleloop.attention.trtllm_backend import TrtllmAttnBackend

        return TrtllmAttnBackend
    if name == "rel_bias":
        from simpleloop.attention.rel_bias_backend import RelBiasAttnBackend

        return RelBiasAttnBackend
    raise ValueError(f"unknown attention backend {name!r} (available: auto, {', '.join(BACKENDS)})")


def backend_supports_cuda_graph(name: str) -> bool:
    """Whether backend ``name`` has the CUDA-graph hooks (``supports_cuda_graph``), before one is built."""
    return _backend_class(name).supports_cuda_graph


def create_attention_backend(name: str, runner) -> AttentionBackend:
    cls = _backend_class(name)
    if name == "torch_native":
        return cls()
    if name in ("fa3", "fa4"):
        return cls(runner, int(name[-1]))
    return cls(runner)
