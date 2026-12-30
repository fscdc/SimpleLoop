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
import threading

import torch

_enabled = True
# The token of the engine (``ModelRunner``) whose ``disable_fused_kernels`` set the switch last; None after a direct
# ``set_fused_kernels`` call (a test, an oracle), which chooses for every engine
_setter: object | None = None
_HALF = (torch.float16, torch.bfloat16)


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


# Kernels' per-device scratch (counters a call leaves zeroed for the next one: ``lane_scratch``) comes in lanes: kernels
# of different lanes may run at once on two streams (a graph captured in a lane keeps its scratch). Lane 0 is
# everything's but the stage steps' side stream (lane 1, ``model_executor/stage_graph.py``) and the prefill graphs that
# replay on the side stream beside decode steps (lane 2, ``cuda_graph_runner.PREFILL_LANE``). A lane also knows the SMs its kernels run on (a green context's, which a graph captured on it keeps): a
# cooperative launch must fit them (``triton_ops.cooperative_fits``).
class _Lane(threading.local):  # (per thread: another engine captures its graphs on another GPU meanwhile)
    index, sms = 0, None


_LANE = _Lane()
_LANE_SCRATCH: dict = {}  # lane_scratch_key -> tensor


@contextlib.contextmanager
def scratch_lane(lane: int, sms: int | None = None):
    """Within the block, kernels take their per-device scratch from lane ``lane`` and run on ``sms`` SMs (a green
    context's; None: every SM of the device)."""
    prev = _LANE.index, _LANE.sms
    try:
        _LANE.index, _LANE.sms = lane, sms
        yield
    finally:
        _LANE.index, _LANE.sms = prev


def lane_sms() -> int | None:
    """The SMs the current lane's kernels run on (``scratch_lane``); None: every SM of the device."""
    return _LANE.sms


def lane_scratch_key(name: str, device, shape, dtype: torch.dtype) -> tuple:
    """The key of the current lane's scratch tensor ``name`` (``lane_scratch``): one tensor per name, device, shape,
    dtype and scratch lane."""
    return name, torch.device(device), tuple(shape), dtype, _LANE.index


def lane_scratch(name: str, device, shape, dtype: torch.dtype) -> torch.Tensor | None:
    """The current lane's (``scratch_lane``) scratch tensor ``name``: kernels' per-device scratch that each call
    leaves zeroed for the next (counters, sync words), one per lane, so that kernels of two lanes can run at once.
    Allocated, zeroed, at its first use outside CUDA graph capture (the start-up's warm-ups run each kernel in its
    lane before capturing it: ``StageGraphs.capture``); while the current stream captures, one that does not exist yet
    is None (an allocation there would come from the graph's pool, its zeroing a node of the graph): the caller then
    takes a path without it."""
    key = lane_scratch_key(name, device, shape, dtype)
    t = _LANE_SCRATCH.get(key)
    if t is None:
        if key[1].type == "cuda" and torch.cuda.is_current_stream_capturing():
            return None
        t = _LANE_SCRATCH[key] = torch.zeros(key[2], dtype=dtype, device=key[1])
    return t


def zero_lane_scratch(devices) -> None:
    """Zero the scratch tensors of ``devices`` (idle ones) again (``lane_scratch``): a call stopped between the launch that
    counts and the one that leaves the counters zeroed (an exception, an interrupt) would spoil the next call's. Not
    other devices': an engine of its own may run there."""
    idle = {(d.type, d.index or 0) for d in map(torch.device, devices)}
    for t in tuple(_LANE_SCRATCH.values()):  # (another GPU's thread may add its own meanwhile)
        if (t.device.type, t.device.index or 0) in idle:
            t.zero_()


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
