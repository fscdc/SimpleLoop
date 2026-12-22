"""A static probe of the machine: what can be read without running a kernel."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess

from simpleloop.utils.device import CAPTURE_MODE


def _cpu() -> dict:
    model = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        model = platform.processor() or None
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        cores = os.cpu_count()
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    return {"model": model, "cores_available": cores, "cores_total": os.cpu_count(), "loadavg": load}


def _smi(query: str, index: int, what: str = "gpu") -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{what}={query}", "--format=csv,noheader,nounits", "-i", str(index)],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    return [[c.strip() for c in line.split(",")] for line in out.stdout.strip().splitlines() if line.strip()]


def _version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def probe(device_index: int = 0) -> dict:
    """GPU (model, capability, SMs, memory, L2, driver, clock, other tenants), CPU (model,
    cores this process may use, load) and the kernel libraries that decide which paths exist."""
    import torch

    import simpleloop
    from simpleloop.kernels import has_flashinfer, has_triton, has_trtllm_gen

    env: dict = {"engine": simpleloop.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
                 "cpu": _cpu(), "gpu": None}
    libs = {"flashinfer": _version("flashinfer-python"), "triton": _version("triton"),
            "has_flashinfer": has_flashinfer(), "has_triton": has_triton(), "has_trtllm_gen": has_trtllm_gen()}
    for name, module in (("fa3", "flash_attn_3"), ("fa4", "flash_attn_4")):
        try:
            __import__(module)
            libs[name] = True
        except Exception:
            libs[name] = False
    env["libs"] = libs
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(device_index)
        free, total = torch.cuda.mem_get_info(device_index)
        gpu = {"name": p.name, "capability": [p.major, p.minor], "sms": p.multi_processor_count,
               "memory_gib": round(p.total_memory / 2**30, 1), "free_gib": round(free / 2**30, 1),
               "l2_mib": round(getattr(p, "L2_cache_size", 0) / 2**20, 1) or None, "count": torch.cuda.device_count()}
        row = _smi("driver_version,clocks.sm,clocks.max.sm,power.limit,compute_mode", device_index)
        if row:
            keys = ("driver", "sm_clock_mhz", "sm_clock_max_mhz", "power_limit_w", "compute_mode")
            gpu.update(dict(zip(keys, row[0])))
        apps = _smi("pid,used_memory", device_index, what="compute-apps")
        gpu["other_tenants"] = sum(1 for a in apps if a and a[0].isdigit() and int(a[0]) != os.getpid())
        gpu["mps_thread_percentage"] = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
        env["gpu"] = gpu
    return env


def model_signature(model_path: str) -> dict:
    """What of a checkpoint decides kernel shapes: its config (the weights do not)."""
    path = os.path.join(model_path, "config.json")
    try:
        with open(path) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return {"arch": None, "config_sha": None}
    arch = (cfg.get("architectures") or [None])[0]
    return {"arch": arch, "config_sha": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]}


def family(arch: str | None) -> str | None:
    """The engine's model family of an ``architectures`` name (what the tunables key on)."""
    from simpleloop.models.registry import _MODELS

    module = (_MODELS.get(arch or "") or (None,))[0]
    return {"iquest_loopcoder": "iquest", "inkling2": "inkling"}.get(module, module)


def machine_key(env: dict, model: dict | None = None) -> str:
    """What a profile is valid for: the GPU, its driver, the engine and kernel libraries, and the
    model's shapes. A change of any of them means calibrating again."""
    gpu = env.get("gpu") or {}
    parts = {"gpu": gpu.get("name"), "capability": gpu.get("capability"), "sms": gpu.get("sms"),
             "memory_gib": gpu.get("memory_gib"), "driver": gpu.get("driver"),
             "mps": gpu.get("mps_thread_percentage"), "engine": env.get("engine"), "torch": env.get("torch"),
             "flashinfer": (env.get("libs") or {}).get("flashinfer"), "triton": (env.get("libs") or {}).get("triton"),
             "model": (model or {}).get("config_sha")}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def measure(device_index: int = 0, seconds: float = 3.0) -> dict:
    """What the static probe cannot know, in a few seconds: the compute and the bandwidth this
    process really gets (a GPU under a compute-bound load runs at its power cap with the clock
    down; an MPS limit or another tenant takes a share), what a kernel launch costs, and what the
    host adds per CUDA-graph replay (CPU model, load from other tenants).

    * ``gemm_tflops``: a bf16 8192^3 GEMM held for ``seconds``, with the SM clock and the power
      draw sampled meanwhile (``clock_under_load_mhz``, ``power_under_load_w``);
    * ``copy_gb_s``: a 4 GiB device copy (bytes read + written);
    * ``launch_us``: per kernel of a CUDA graph of 400 tiny kernels (the floor of a decode step);
    * ``readback_us``, ``python_us_per_1k``: a 64-value read-back and a thousand iterations of
      interpreter work (the share of a step that follows the CPU and its load).
    """
    import threading
    import time

    import torch

    if not torch.cuda.is_available():
        return {}
    dev = torch.device("cuda", device_index)
    out: dict = {}

    def timed(fn, iters):
        fn()
        torch.cuda.synchronize(dev)
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize(dev)
        return (time.perf_counter() - t) / iters

    n = 8192
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    one = timed(lambda: a @ b, 3)
    samples: list[list[str]] = []
    stop = threading.Event()

    def sample():
        while not stop.wait(0.5):
            row = _smi("clocks.sm,power.draw", device_index)
            if row:
                samples.append(row[0])

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    iters = max(3, int(seconds / max(one, 1e-4)))
    t = timed(lambda: a @ b, iters)
    stop.set()
    th.join(timeout=2)
    out["gemm_tflops"] = round(2 * n**3 / t / 1e12, 1)
    if samples:
        try:
            out["clock_under_load_mhz"] = min(int(float(s[0])) for s in samples[1:] or samples)
            out["power_under_load_w"] = round(max(float(s[1]) for s in samples), 0)
        except (ValueError, IndexError):
            pass
    del a, b
    src = torch.empty(4 << 30, dtype=torch.uint8, device=dev)
    dst = torch.empty_like(src)
    out["copy_gb_s"] = round(2 * (4 << 30) / timed(lambda: dst.copy_(src), 5) / 1e9, 0)
    del src, dst
    x = torch.randn(1, 2048, device=dev, dtype=torch.bfloat16)
    w = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    y = x
    with torch.cuda.graph(g, capture_error_mode=CAPTURE_MODE):
        for _ in range(200):
            y = torch.nn.functional.linear(y, w) * 1e-3
    out["launch_us"] = round(1e6 * timed(g.replay, 20) / 400, 2)
    # the host's share of a step: a small read-back (what every decode step ends with) and plain
    # interpreter work (what the scheduler does between forwards); both follow the CPU and its load
    ids = torch.arange(64, device=dev)
    out["readback_us"] = round(1e6 * timed(lambda: (ids + 1).tolist(), 200), 1)
    t0 = time.perf_counter()
    acc, table = [], {i: i for i in range(256)}
    for i in range(200_000):
        acc.append(table[i & 255])
    out["python_us_per_1k"] = round(1e6 * (time.perf_counter() - t0) / 200, 1)
    torch.cuda.empty_cache()
    return out
