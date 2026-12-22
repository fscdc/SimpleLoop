"""Optional fused kernels behind the plain-PyTorch layers.

Every fused op has a PyTorch reference in the layer that calls it. The fused path is
taken only for CUDA tensors outside autograd (FlashInfer additionally needs fp16/bf16),
so CPU/MPS runs, the tests' reference math and the trainer keep the reference path.
``set_fused_kernels(False)`` forces the reference path everywhere (debugging, oracles).

The switch is process-wide: an engine sets it from its ``disable_fused_kernels`` when it is built, and an engine
whose setting a later engine changed refuses to run (``check_fused_kernels``).

Fused ops may write their inputs in place (``fused_add_rmsnorm``, rope); callers pass
freshly computed activations, never tensors they read again.
"""

from __future__ import annotations

import contextlib
import functools

import torch

_enabled = True
# The token of the engine (``ModelRunner``) whose ``disable_fused_kernels`` set the switch last; None after a direct
# ``set_fused_kernels`` call (a test, an oracle), which chooses for every engine
_setter: object | None = None
_HALF = (torch.float16, torch.bfloat16)
_SCRATCH: list[dict] = []  # the kernels' per-device scratch (``scratch_dict``)


def scratch_dict() -> dict:
    """A kernel module's per-device scratch tensors by key: counters and sync words that each call leaves zeroed for the
    next (``zero_scratch``)."""
    _SCRATCH.append({})
    return _SCRATCH[-1]


def zero_scratch(devices) -> None:
    """Zero the scratch tensors of ``devices`` (idle ones) again: a call stopped between the launch that counts and the one
    that leaves the counters zeroed (an exception, an interrupt) would spoil the next call's. Not other devices': an engine
    of its own may run there."""
    idle = {(d.type, d.index or 0) for d in map(torch.device, devices)}
    for tensors in tuple(_SCRATCH):
        for t in tuple(tensors.values()):  # (another GPU's thread may add its own meanwhile)
            if (t.device.type, t.device.index or 0) in idle:
                t.zero_()


def set_fused_kernels(enabled: bool, setter: object | None = None) -> None:
    """``setter``: an engine's token, when the engine sets the switch from its ``disable_fused_kernels``."""
    global _enabled, _setter
    _enabled = bool(enabled)
    _setter = setter


def fused_kernels_enabled() -> bool:
    return _enabled


def check_fused_kernels(enabled: bool, setter: object) -> None:
    """Raise if another engine of this process has set the switch to the other value since the engine ``setter``
    set it to ``enabled``: that engine's eager forwards would run the other engine's kernels (its CUDA graphs keep
    the ones they captured), so an A/B comparison of the two would not compare the two settings. A direct
    ``set_fused_kernels`` call since then is followed without a word (an oracle that wants the reference ops)."""
    if _enabled != enabled and _setter is not None and _setter is not setter:
        raise RuntimeError(
            f"this engine was built with disable_fused_kernels={not enabled}, and an engine built after it in this "
            f"process with disable_fused_kernels={not _enabled}: the switch is process-wide, so this engine would "
            "run the other kernels. Run engines with different settings in separate processes, or use each one "
            "only before the next is built, or choose for all with simpleloop.kernels.set_fused_kernels")


@contextlib.contextmanager
def fused_kernels(enabled: bool):
    """The switch set to ``enabled`` within the block, then restored, with the engine that had set it."""
    global _enabled, _setter
    prev = _enabled, _setter
    _enabled, _setter = bool(enabled), None
    try:
        yield
    finally:
        _enabled, _setter = prev


@functools.cache
def has_flashinfer() -> bool:
    try:
        import flashinfer  # noqa: F401
    except Exception:  # not installed, or no CUDA toolchain for it
        return False
    return True


def has_trtllm_gen() -> bool:
    """FlashInfer's trtllm-gen attention kernels (Blackwell, sm100), on the current device (an engine's: see
    ``ModelRunner.bind_device``)."""
    if not has_flashinfer() or not torch.cuda.is_available():
        return False
    return _has_trtllm_gen(torch.cuda.get_device_capability()[0])


@functools.cache
def _has_trtllm_gen(major: int) -> bool:
    if major != 10:
        return False
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache  # noqa: F401
        from flashinfer.prefill import trtllm_batch_context_with_kv_cache  # noqa: F401
    except Exception:
        return False
    return True


@functools.cache
def has_triton() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def use_flashinfer(x: torch.Tensor) -> bool:
    return _enabled and x.is_cuda and x.dtype in _HALF and not torch.is_grad_enabled() and has_flashinfer()


def use_triton(x: torch.Tensor) -> bool:
    return _enabled and x.is_cuda and not torch.is_grad_enabled() and has_triton()
