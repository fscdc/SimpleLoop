"""Host -> device transfers that never stall the CPU on queued GPU work.

``torch.tensor(data, device="cuda")`` copies from pageable memory and synchronizes the
stream, so the CPU waits for every kernel already queued. The overlap scheduler builds
step N+1 while step N runs on the GPU; any such copy on that path would serialize the
two again. These helpers stage through pinned memory and copy with ``non_blocking``;
PyTorch's caching host allocator keeps the pinned block alive until the copy is done.
"""

from __future__ import annotations

import functools
import threading

import torch


def _cuda(device) -> bool:
    return torch.device(device).type == "cuda"


@functools.cache
def _cuda_major(index: int) -> int:
    return torch.cuda.get_device_capability(index)[0]


def cuda_major(device) -> int:
    """``torch.cuda.get_device_capability(device)[0]``, kept per device: torch's lookup (device properties behind the
    lazy-init and index checks) took about 10 us a call, and an eager forward's kernels asked it several times at every
    layer visit (Inkling 2 Mini: 6 per visit, B200)."""
    index = device.index if isinstance(device, torch.device) else device
    return _cuda_major(torch.cuda.current_device() if index is None else index)


# How every CUDA graph is captured: what other threads do meanwhile is no error. PyTorch's default ("global") makes their
# CUDA calls that a capture could not hold fail, and the capture with them: an engine that serves on another GPU from its own
# thread. (An engine captures and runs on one thread, and no other engine runs on its GPU then: ``device_turns``.)
CAPTURE_MODE = "thread_local"

_TURNS: dict[int, "threading.RLock"] = {}  # CUDA device index -> the lock of the engine that runs there


def device_turns(devices) -> list:
    """The locks of the CUDA devices among ``devices``, in one order for every caller. One engine of a process runs on a
    device at a time (``Engine._on_devices``, ``hold_devices``): the kernels' scratch (counters, sync words) is per device, not per
    engine, so the launches of two engines, each driven by a thread of its own, would interleave on the device and read
    each other's (two engines generating at once on one GPU ended in illegal memory accesses). Re-entrant: one thread's
    launches do not interleave."""
    index = {d.index for d in map(torch.device, devices) if _cuda(d)}  # (``_pick_device``: every engine's has one)
    return [_TURNS.setdefault(i, threading.RLock()) for i in sorted(index)]


def pinned(data, dtype: torch.dtype) -> torch.Tensor:
    """A host tensor in pinned memory (for APIs that copy host arrays themselves)."""
    t = data if isinstance(data, torch.Tensor) else torch.tensor(data, dtype=dtype)
    if t.dtype != dtype:
        t = t.to(dtype)
    return t.pin_memory() if torch.cuda.is_available() and not t.is_pinned() else t


def _ceil4(n: int) -> int:
    return -(-n // 4) * 4


def pad_rows(rows, multiple: int) -> list[list]:
    """Equal-length rows padded with zeros to a multiple of ``multiple`` entries, so that every
    row of the stacked tensor starts at the same alignment (16 bytes: 4 int32 / 2 int64).
    Triton specializes kernels on 16-byte pointer alignment: row views of a batch-sized
    stack would otherwise compile a variant per batch-size residue, on first use."""
    n = max((len(r) for r in rows), default=0)
    m = -(-n // multiple) * multiple
    return [list(r) + [0] * (m - len(r)) for r in rows]


def h2d(data, dtype: torch.dtype, device) -> torch.Tensor:
    """``torch.tensor(data, dtype, device)`` without a stream synchronization on CUDA."""
    if not _cuda(device):
        t = data if isinstance(data, torch.Tensor) else torch.tensor(data, dtype=dtype)
        return t.to(device=device, dtype=dtype)
    return pinned(data, dtype).to(device, non_blocking=True)


def make_blas_handles(devices) -> None:
    """The calling thread's cuBLAS handle on each CUDA device of ``devices``: before a graph is captured there. A
    handle is per thread and device, made by the thread's first cuBLAS call on it, which fails while a stream captures
    (CUBLAS_STATUS_NOT_INITIALIZED): a graph captured without warm-up runs by a thread that has not run cuBLAS yet (the
    engine built on one thread and served from another, its first graph captured on first use)."""
    for d in devices:
        if _cuda(d):
            with torch.cuda.device(d):
                torch.cuda.current_blas_handle()


def copy_h2d(dst: torch.Tensor, data, dtype: torch.dtype) -> torch.Tensor:
    """``dst.copy_(host data)`` without a stream synchronization on CUDA."""
    if not dst.is_cuda:
        return dst.copy_(data if isinstance(data, torch.Tensor) else torch.tensor(data, dtype=dtype))
    return dst.copy_(pinned(data, dtype), non_blocking=True)
