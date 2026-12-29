"""Batched sampling with per-request parameters.

Logprobs are reported under the *raw* (temperature-1, unfiltered) distribution, as
SGLang does; that is the quantity RL trainers compare against.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from simpleloop.kernels import fused_kernels_enabled, has_triton
from simpleloop.utils.device import h2d


def _argmax(logits: torch.Tensor) -> torch.Tensor:
    """``logits.argmax(-1)``; on CUDA a Triton reduction spread over the SMs (``kernels/logits.py``), the same
    columns. (No gradient flows through an argmax: grad mode does not matter, the scheduler samples with it on.)"""
    if logits.is_cuda and logits.dim() == 2 and logits.stride(-1) == 1 and fused_kernels_enabled() and has_triton():
        from simpleloop.kernels import logits as LG

        if LG.enabled(logits):
            return LG.argmax_rows(logits)
    return logits.argmax(dim=-1)


def _argmax_bf16(logits: torch.Tensor):
    """``logits.float().argmax(-1)`` for bf16 logits without the float32 copy (``kernels/logits.argmax_rows`` compares
    the exact widening of each value), or None where that kernel does not run."""
    if (logits.dtype == torch.bfloat16 and logits.is_cuda and logits.dim() == 2 and logits.stride(-1) == 1
            and fused_kernels_enabled() and has_triton()):
        from simpleloop.kernels import logits as LG

        if LG.enabled(logits):
            return LG.argmax_rows(logits)
    return None


def warm_up_argmax(device: torch.device, vocab_size: int) -> int:
    """Compile ``_argmax``'s Triton kernels for logits of ``vocab_size`` columns and every row count now, where it runs
    them (``kernels/logits.py: warm_up_argmax``): the engine's start-up never samples, and serving compiled them at
    the first batch of each size class. Returns the configurations."""
    if device.type != "cuda" or not (fused_kernels_enabled() and has_triton()):
        return 0
    from simpleloop.kernels import logits as LG

    if not LG.enabled(torch.empty(0, device=device)):
        return 0
    return LG.warm_up_argmax(device, vocab_size)


@dataclass
class SamplingBatchInfo:
    temperatures: torch.Tensor  # [B, 1]
    top_ps: torch.Tensor  # [B]
    top_ks: torch.Tensor  # [B] (vocab size when disabled)
    min_ps: torch.Tensor  # [B]
    is_all_greedy: bool
    # False when no request filters (top_k, top_p < 1 or min_p): sampling then skips the
    # vocabulary sort, which costs more than the rest of the sampler at large batches
    needs_filter: bool = True
    # False when no request returns log-probabilities: the sampler then skips them (a gather and
    # a logsumexp over [B, V]: six passes over the logits per decode step, as many as the
    # greedy choice itself costs four times over at a vocabulary of 166k)
    need_logprobs: bool = True

    @classmethod
    def from_params(cls, params: list, vocab_size: int, device) -> "SamplingBatchInfo":
        temps = [p.temperature for p in params]
        floats = h2d([temps, [p.top_p for p in params], [p.min_p for p in params]], torch.float32, device)
        return cls(
            temperatures=floats[0][:, None],
            top_ps=floats[1],
            top_ks=h2d([min(p.top_k, vocab_size) if p.top_k > 0 else vocab_size for p in params], torch.int64, device),
            min_ps=floats[2],
            **cls._flags(params, vocab_size),
        )

    @staticmethod
    def _flags(params: list, vocab_size: int) -> dict:
        return dict(
            is_all_greedy=all(p.temperature == 0.0 for p in params),
            needs_filter=any((0 < p.top_k < vocab_size) or p.top_p < 1.0 or p.min_p > 0.0 for p in params),
            need_logprobs=any(getattr(p, "return_logprob", True) for p in params),
        )

    def select(self, idx: torch.Tensor, params: list, vocab_size: int) -> "SamplingBatchInfo":
        """Rows ``idx`` (indices on the device) of this batch, whose parameters are ``params``: what
        ``from_params(params)`` gives, without its host-to-device copies (a stage step samples a subset per pass).
        Rows that are all greedy and return no log-probabilities keep this batch's tensors, which ``Sampler.sample``
        does not read for them."""
        flags = self._flags(params, vocab_size)
        if flags["is_all_greedy"] and not flags["need_logprobs"]:
            return SamplingBatchInfo(self.temperatures, self.top_ps, self.top_ks, self.min_ps, **flags)
        return SamplingBatchInfo(self.temperatures[idx], self.top_ps[idx], self.top_ks[idx], self.min_ps[idx], **flags)

    def expand(self, repeats: list[int]) -> "SamplingBatchInfo":
        """Repeat each request's parameters ``repeats[i]`` times (spec verification)."""
        idx = torch.repeat_interleave(
            torch.arange(len(repeats), device=self.top_ps.device),
            h2d(repeats, torch.int64, self.top_ps.device),
        )
        return SamplingBatchInfo(
            self.temperatures[idx], self.top_ps[idx], self.top_ks[idx], self.min_ps[idx], self.is_all_greedy,
            self.needs_filter, self.need_logprobs,
        )


_FUSED: dict = {}


def _fused_sampling(logits: torch.Tensor) -> bool:
    """FlashInfer's sampling kernels on CUDA (``SIMPLELOOP_FUSED_SAMPLING=0``: the torch path)."""
    hit = _FUSED.get(logits.device.type)
    if hit is None:
        import os

        hit = logits.is_cuda and os.environ.get("SIMPLELOOP_FUSED_SAMPLING", "1") != "0"
        if hit:
            try:
                import flashinfer.sampling  # noqa: F401
            except ImportError:
                hit = False
        _FUSED[logits.device.type] = hit
    return hit


class Sampler:
    def __init__(self, seed: int, device):
        self.generator = torch.Generator(device=device if str(device) != "mps" else "cpu")
        self.generator.manual_seed(seed)
        self._zeros: dict = {}  # device -> float32 zeros, the log-probabilities nobody asked for

    def _no_logprobs(self, n: int, device) -> torch.Tensor:
        z = self._zeros.get(device)
        if z is None or z.numel() < n:
            z = self._zeros[device] = torch.zeros(max(n, 1024), dtype=torch.float32, device=device)
        return z[:n]

    def probs(self, logits: torch.Tensor, info: SamplingBatchInfo) -> torch.Tensor:
        """Filtered sampling distribution (temperature, top-k, top-p, min-p)."""
        temps = info.temperatures.clamp_min(1e-6)
        probs = torch.softmax(logits.float() / temps, dim=-1)
        if not info.needs_filter:
            return probs
        sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
        ranks = torch.arange(probs.shape[-1], device=probs.device)[None, :]
        drop = ranks >= info.top_ks[:, None]
        drop |= (sorted_p.cumsum(-1) - sorted_p) > info.top_ps[:, None]
        drop |= sorted_p < sorted_p[:, :1] * info.min_ps[:, None]
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_p)
        return filtered / filtered.sum(-1, keepdim=True)

    def sample_from_probs(self, probs: torch.Tensor) -> torch.Tensor:
        # Compare device *types*: a generator made for "cuda" reports no index while
        # tensors live on "cuda:0". MPS has no generator support -> sample on CPU.
        if self.generator.device.type == probs.device.type:
            return torch.multinomial(probs, 1, generator=self.generator).squeeze(-1)
        return torch.multinomial(probs.cpu(), 1, generator=self.generator).squeeze(-1).to(probs.device)

    def uniform(self, n: int, device) -> torch.Tensor:
        # (its dtype named: the process's default is another while an engine is built on another thread)
        return torch.rand(n, dtype=torch.float32, generator=self.generator, device=self.generator.device).to(device)

    def sample(self, logits: torch.Tensor, info: SamplingBatchInfo) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (next_token_ids [B], their raw logprobs [B]); the logprobs are zeros when no
        request of the batch returns them (``info.need_logprobs``). ``logits``: float32, or the
        LM head's bf16 (a decode step's, ``ModelRunner.forward``'s ``raw_logits``), widened here
        unless the batch only takes the greedy choice."""
        if info.is_all_greedy and not info.need_logprobs:
            ids = _argmax_bf16(logits)
            if ids is not None:
                return ids, self._no_logprobs(ids.shape[0], logits.device)
        logits = logits.float()
        greedy = _argmax(logits)
        if info.is_all_greedy:
            next_ids = greedy
        else:
            temps = info.temperatures[:, 0]
            if not info.needs_filter and _fused_sampling(logits):
                # one pass per row (FlashInfer): exact samples of softmax(logits / T), no
                # [B, V] softmax or multinomial (both cost a large share of a decode step
                # at large batches)
                import flashinfer.sampling as fs

                # (FlashInfer takes ``temperature`` only with batch_invariant=True: scale here)
                sampled = fs.sampling_from_logits(logits / temps.clamp_min(1e-6)[:, None], generator=self.generator)
            else:
                sampled = self.sample_from_probs(self.probs(logits, info))
            next_ids = torch.where(temps == 0.0, greedy, sampled.to(greedy.dtype))
        if not info.need_logprobs:
            return next_ids, self._no_logprobs(next_ids.shape[0], logits.device)
        # raw logprob of the chosen token: one reduction, no [B, V] log-softmax written
        logprobs = logits.gather(-1, next_ids[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)
        return next_ids, logprobs
