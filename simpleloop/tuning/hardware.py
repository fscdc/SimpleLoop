"""The hardware profile: what this machine's GPUs and host can do, measured in about 5 seconds per GPU and cached.

``python -m simpleloop.profile`` prints it (``report``); the settings search (``tuning/search.py``)
reads it to prune and order its candidates. What it holds:

* **static facts** (NVML, the CUDA device properties): GPU model, compute capability, SMs, memory
  and its peak bandwidth (clock x bus width), L2, SM clock now and at most, the power limit (and its
  range), PCIe link, an MPS share, MIG; the host CPU, the cores this process may use, the load;
* **measured, per process** (device 0, the engine's home device):
  - HBM bandwidth: a 4 GiB read (a sum) and a 2 GiB copy (read + write);
  - dense GEMM throughput at 8192^3: bf16 in a burst and held for ``sustain`` seconds (with the SM
    clock and the power draw sampled meanwhile: compute-bound phases run at the power cap), fp8
    (compute capability 8.9 or newer) and NVFP4 (10.0 or newer, ``torch._scaled_mm``);
  - launch costs: the host's time to launch one small kernel from Python (what an eager forward pays
    per kernel), the device's time per kernel inside a CUDA graph, the host's time per graph replay,
    a launch + synchronize round trip, a 64-value read-back, interpreter speed;
* **several GPUs**: per pair the link (NVLink or PCIe, NVML), peer access, copy bandwidth one way
  and both ways at once, a small copy's latency; whether the devices can share a multicast object
  (NVLink through NVSwitches: what the tensor-parallel all-reduce's multicast kernel needs).

**Cache.** One record per machine identity, the kernel cache's (``tuning/cache.py``: every GPU's model,
compute capability, SMs, memory, MPS share, the driver and CUDA runtime, the library versions) plus
this file's source: the profile is measured once per machine and read back afterwards (``refresh``
measures again). The measured numbers move a few percent between runs and nodes; nothing reads them
as exact.
"""

from __future__ import annotations

import os
import platform
import threading
import time

from simpleloop.utils.device import CAPTURE_MODE

PROFILE_KIND = "hardware"

# Profiles of the machines the defaults were tuned on (this profiler, 2026-12-09): the rules of
# ``config/settings.py`` were measured there. ``compare`` places a machine against them.
REFERENCES = {
    # B200 (2026-12-09); H200 (power limit 600 W)
    "B200": {"capability": [10, 0], "sms": 148, "bf16_tflops": 1560.0, "bf16_sustained_tflops": 1335.0,
             "copy_gb_s": 6600.0, "read_gb_s": 6200.0, "host_launch_us": 5.2, "graph_kernel_us": 1.4},
    "H200": {"capability": [9, 0], "sms": 132, "bf16_tflops": 736.0, "bf16_sustained_tflops": 617.0,
             "copy_gb_s": 4270.0, "read_gb_s": 4250.0, "host_launch_us": 5.1, "graph_kernel_us": 0.94},
}
# a machine within these ratios of a reference (same compute capability) counts as that machine: the
# rules were validated on it
VALIDATED_WITHIN = 0.15


# ------------------------------------------------------------------ static facts
def _nvml():
    try:
        import pynvml

        pynvml.nvmlInit()
        return pynvml
    except Exception:  # noqa: BLE001 - no NVML: the CUDA properties only
        return None


def _handle(nv, index: int):
    """The NVML handle of CUDA device ``index``. NVML numbers every GPU of the node, CUDA only the visible ones
    (``CUDA_VISIBLE_DEVICES``, a scheduler's share of a node): match them by UUID, else by PCI bus id."""
    import torch

    p = torch.cuda.get_device_properties(index)
    uuid = str(getattr(p, "uuid", "") or "")
    if uuid:
        h = _try(nv.nvmlDeviceGetHandleByUUID, uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}")
        if h is not None:
            return h
    bus = getattr(p, "pci_bus_id", None)
    if bus is not None:
        h = _try(nv.nvmlDeviceGetHandleByPciBusId,
                 f"{getattr(p, 'pci_domain_id', 0):08x}:{bus:02x}:{getattr(p, 'pci_device_id', 0):02x}.0")
        if h is not None:
            return h
    return _try(nv.nvmlDeviceGetHandleByIndex, index) if "CUDA_VISIBLE_DEVICES" not in os.environ else None


def _try(fn, *a):
    try:
        v = fn(*a)
        return v.decode() if isinstance(v, bytes) else v
    except Exception:  # noqa: BLE001 - a field this GPU or driver does not report
        return None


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
        load = [round(x, 1) for x in os.getloadavg()]
    except OSError:
        load = None
    return {"model": model, "cores_available": cores, "cores_total": os.cpu_count(), "loadavg": load}


def static(index: int = 0) -> dict:
    import torch

    p = torch.cuda.get_device_properties(index)
    g = {"name": p.name, "capability": [p.major, p.minor], "sms": p.multi_processor_count,
         "memory_gib": round(p.total_memory / 2**30, 1), "l2_mib": round(getattr(p, "L2_cache_size", 0) / 2**20, 1),
         "mps_thread_percentage": os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")}
    width, clock = getattr(p, "memory_bus_width", 0), getattr(p, "memory_clock_rate", 0)  # bits, kHz
    if width and clock:
        g["peak_hbm_gb_s"] = round(2 * clock * 1e3 * width / 8 / 1e9)
    free, _ = torch.cuda.mem_get_info(index)
    g["free_gib"] = round(free / 2**30, 1)
    nv = _nvml()
    if nv is not None:
        h = _handle(nv, index)
        if h is not None:
            mw = lambda v: None if v is None else round(v / 1000)  # noqa: E731 - mW -> W
            limits = _try(nv.nvmlDeviceGetPowerManagementLimitConstraints, h) or [None, None]
            g.update(
                driver=_try(nv.nvmlSystemGetDriverVersion),
                sm_clock_mhz=_try(nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
                sm_clock_max_mhz=_try(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM),
                mem_clock_max_mhz=_try(nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_MEM),
                power_limit_w=mw(_try(nv.nvmlDeviceGetEnforcedPowerLimit, h)),
                power_default_w=mw(_try(nv.nvmlDeviceGetPowerManagementDefaultLimit, h)),
                power_range_w=[mw(limits[0]), mw(limits[1])],
                pcie=f"gen{_try(nv.nvmlDeviceGetCurrPcieLinkGeneration, h)} x{_try(nv.nvmlDeviceGetCurrPcieLinkWidth, h)}",
                temperature_c=_try(nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
                compute_mode=_try(nv.nvmlDeviceGetComputeMode, h),
                mig=(_try(nv.nvmlDeviceGetMigMode, h) or [None])[0],
                nvlinks=_nvlinks(nv, h),
            )
            apps = _try(nv.nvmlDeviceGetComputeRunningProcesses, h) or []
            g["other_processes"] = sum(1 for a in apps if getattr(a, "pid", None) != os.getpid())
    return g


def _nvlinks(nv, h) -> int:
    n = 0
    for link in range(18):
        state = _try(nv.nvmlDeviceGetNvLinkState, h, link)
        if state is None:
            break
        n += int(state == 1)
    return n


# --------------------------------------------------------------------- measured
def _timed(fn, iters: int, sync) -> float:
    """Seconds per call of ``fn`` (one call first, untimed)."""
    fn()
    sync()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return (time.perf_counter() - t) / iters


def _best(fn, iters: int, sync, reps: int = 3) -> float:
    return min(_timed(fn, iters, sync) for _ in range(reps))


class _Sampler:
    """The SM clock and the power draw of one GPU every 0.25 s while a load runs (NVML)."""

    def __init__(self, index: int):
        self.nv, self.samples, self.stop = _nvml(), [], threading.Event()
        self.h = _handle(self.nv, index) if self.nv else None

    def __enter__(self):
        if self.h is not None:
            self.th = threading.Thread(target=self._run, daemon=True)
            self.th.start()
        return self

    def _run(self):
        nv = self.nv
        while not self.stop.wait(0.25):
            clock = _try(nv.nvmlDeviceGetClockInfo, self.h, nv.NVML_CLOCK_SM)
            power = _try(nv.nvmlDeviceGetPowerUsage, self.h)
            if clock is not None and power is not None:
                self.samples.append((clock, power / 1000))

    def __exit__(self, *exc):
        self.stop.set()
        if self.h is not None:
            self.th.join(timeout=2)

    def summary(self) -> dict:
        s = self.samples[2:] or self.samples  # (the first samples straddle the load's start)
        if not s:
            return {}
        clocks = sorted(c for c, _ in s)
        return {"sm_clock_mhz_under_load": clocks[len(clocks) // 2], "sm_clock_min_mhz": clocks[0],
                "power_w_under_load": round(max(p for _, p in s))}


def _gemms(dev, sustain: float) -> dict:
    import torch

    sync = lambda: torch.cuda.synchronize(dev)  # noqa: E731
    out: dict = {}
    n = 8192
    flops = 2 * n**3
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    mm = lambda: a @ b.t()  # noqa: E731
    # bursts first: after a held load the GPU runs hot at its power cap and a burst reads 10-20% low
    out["bf16_tflops"] = round(flops / _best(mm, 10, sync) / 1e12, 1)
    cap = torch.cuda.get_device_capability(dev)
    if cap >= (8, 9) and hasattr(torch, "float8_e4m3fn"):
        try:
            a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn)
            one32 = torch.ones((), device=dev, dtype=torch.float32)
            out["fp8_tflops"] = round(flops / _best(lambda: torch._scaled_mm(a8, b8.t(), one32, one32,
                                                                               out_dtype=torch.bfloat16), 10, sync) / 1e12, 1)
            del a8, b8
        except Exception as e:  # noqa: BLE001 - not offered by this build
            out["fp8_tflops"] = None
            out["fp8_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    if cap >= (10, 0) and hasattr(torch, "float4_e2m1fn_x2"):
        try:  # NVFP4: e2m1 pairs, an e4m3 scale per 16 values in cuBLASLt's blocked layout (any bytes are valid codes)
            ru = lambda x, m: (x + m - 1) // m * m  # noqa: E731
            a4 = torch.randint(0, 256, (n, n // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            b4 = torch.randint(0, 256, (n, n // 2), device=dev, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
            sc = torch.ones(ru(n, 128) * ru(n // 16, 4), device=dev, dtype=torch.float32).to(torch.float8_e4m3fn)
            out["fp4_tflops"] = round(flops / _best(lambda: torch._scaled_mm(a4, b4.t(), sc, sc, out_dtype=torch.bfloat16),
                                                    10, sync) / 1e12, 1)
            del a4, b4, sc
        except Exception as e:  # noqa: BLE001
            out["fp4_tflops"] = None
            out["fp4_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    if sustain > 0:
        one = _timed(mm, 3, sync)
        with _Sampler(dev.index) as s:
            t = _timed(mm, max(5, int(sustain / max(one, 1e-4))), sync)
        out["bf16_sustained_tflops"] = round(flops / t / 1e12, 1)
        out.update(s.summary())
    del a, b
    return out


def _bandwidth(dev) -> dict:
    import torch

    sync = lambda: torch.cuda.synchronize(dev)  # noqa: E731
    out = {}
    x = torch.ones(2 << 30, device=dev, dtype=torch.bfloat16)  # 4 GiB
    acc = torch.empty((), device=dev, dtype=torch.float32)
    out["read_gb_s"] = round(x.numel() * 2 / _best(lambda: torch.sum(x, dim=0, dtype=torch.float32, out=acc), 5, sync) / 1e9)
    del x
    src = torch.empty(2 << 30, device=dev, dtype=torch.uint8)
    dst = torch.empty_like(src)
    out["copy_gb_s"] = round(2 * src.numel() / _best(lambda: dst.copy_(src), 5, sync) / 1e9)
    del src, dst
    torch.cuda.empty_cache()
    return out


def _launches(dev) -> dict:
    import torch

    sync = lambda: torch.cuda.synchronize(dev)  # noqa: E731
    out = {}
    x = torch.zeros(1, device=dev)
    y = torch.empty_like(x)
    n = 2000
    # the host's cost per eager kernel from Python (the device keeps up: each kernel takes ~2 us)
    out["host_launch_us"] = round(1e6 * _best(lambda: torch.add(x, 1, out=y), n, sync), 2)
    # the device's time per kernel back to back inside a graph, and the host's time per replay
    # (no eager kernel on another stream before this: on H200 one such kernel slows every later launch of the
    # process by ~0.2 us, which is what these numbers measure; the capture below runs nothing)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, capture_error_mode=CAPTURE_MODE):
        for _ in range(400):
            torch.add(y, 1, out=y)
    out["graph_kernel_us"] = round(1e6 * _best(g.replay, 20, sync) / 400, 3)
    g1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g1, capture_error_mode=CAPTURE_MODE):
        torch.add(y, 1, out=y)
    t = time.perf_counter()
    for _ in range(500):
        g1.replay()
    out["graph_launch_us"] = round(1e6 * (time.perf_counter() - t) / 500, 2)
    sync()

    def roundtrip():
        torch.add(x, 1, out=y)
        sync()

    out["sync_roundtrip_us"] = round(1e6 * _best(roundtrip, 200, lambda: None), 1)
    ids = torch.arange(64, device=dev)
    out["readback_us"] = round(1e6 * _best(lambda: (ids + 1).tolist(), 200, lambda: None), 1)
    t0 = time.perf_counter()
    acc, table = [], {i: i for i in range(256)}
    for i in range(200_000):
        acc.append(table[i & 255])
    out["python_us_per_1k"] = round(1e6 * (time.perf_counter() - t0) / 200, 1)
    return out


def _peers(n: int) -> dict:
    """Links, peer access, bandwidth and latency between every pair of the ``n`` visible GPUs, multicast."""
    import torch

    nv = _nvml()
    pairs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = {"from": i, "to": j, "peer_access": torch.cuda.can_device_access_peer(i, j)}
            if nv is not None and i < j:
                hi, hj = _handle(nv, i), _handle(nv, j)
                st = _try(nv.nvmlDeviceGetP2PStatus, hi, hj, nv.NVML_P2P_CAPS_INDEX_NVLINK) if hi and hj else None
                d["nvlink"] = st == 0 if st is not None else None
                d["common_ancestor"] = _try(nv.nvmlDeviceGetTopologyCommonAncestor, hi, hj) if hi and hj else None
            src = torch.empty(256 << 20, dtype=torch.uint8, device=f"cuda:{i}")
            dst = torch.empty(256 << 20, dtype=torch.uint8, device=f"cuda:{j}")

            def sync():
                torch.cuda.synchronize(i)
                torch.cuda.synchronize(j)

            d["copy_gb_s"] = round(src.numel() / _best(lambda: dst.copy_(src, non_blocking=True), 5, sync) / 1e9)
            if i < j:  # both ways at once, on a stream of each device
                back = torch.empty_like(dst)
                into = torch.empty_like(src)
                si, sj = torch.cuda.Stream(i), torch.cuda.Stream(j)

                def both():
                    with torch.cuda.stream(si):
                        dst.copy_(src, non_blocking=True)
                    with torch.cuda.stream(sj):
                        into.copy_(back, non_blocking=True)

                d["bidirectional_gb_s"] = round(2 * src.numel() / _best(both, 5, sync) / 1e9)
                del back, into
            s1 = torch.empty(16, dtype=torch.uint8, device=f"cuda:{i}")
            d1 = torch.empty(16, dtype=torch.uint8, device=f"cuda:{j}")
            d["small_copy_us"] = round(1e6 * _best(lambda: d1.copy_(s1, non_blocking=True), 100, sync), 1)
            del src, dst
            pairs.append(d)
    out = {"count": n, "pairs": pairs}
    try:
        from simpleloop.kernels.tp_allreduce import Multicast

        devs = [torch.device("cuda", i) for i in range(n)]
        out["multicast_attribute"] = Multicast.available(devs)
        if out["multicast_attribute"]:
            try:
                mc = Multicast(devs, 2 << 20)
                out["multicast"] = True
                del mc
            except Exception as e:  # noqa: BLE001 - the attribute is set but no object can be made (no fabric)
                out["multicast"] = False
                out["multicast_error"] = str(e)[:160]
        else:
            out["multicast"] = False
    except Exception as e:  # noqa: BLE001 - no driver bindings
        out["multicast"] = None
        out["multicast_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    torch.cuda.empty_cache()
    return out


def measure(index: int = 0, sustain: float = 3.0, peers: bool = True) -> dict:
    """The whole profile, measured now (about 5 s on one GPU, about a second more per GPU pair; B200 4-5 s, H200 4 s)."""
    import torch

    t0 = time.time()
    dev = torch.device("cuda", index)
    torch.cuda.set_device(dev)
    prof: dict = {"gpu": static(index), "cpu": _cpu(), "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "host": platform.node()}
    m: dict = {}
    m.update(_bandwidth(dev))
    m.update(_gemms(dev, sustain))
    m.update(_launches(dev))
    prof["measured"] = m
    n = torch.cuda.device_count()
    if peers and n > 1:
        prof["peers"] = _peers(n)
    else:
        prof["peers"] = {"count": n, "pairs": []}
    prof["seconds"] = round(time.time() - t0, 1)
    prof["compare"] = compare(prof)
    return prof


# ------------------------------------------------------------------- the cache
def identity() -> dict:
    """The machine as the kernel cache names it (every visible GPU), plus this profiler's source."""
    import torch

    from simpleloop.tuning import cache

    return {"devices": [cache.device_identity(i) for i in range(torch.cuda.device_count())],
            **cache.library_versions(), "profiler": cache.source_digest(os.path.abspath(__file__))}


def _file():
    from simpleloop.tuning import cache

    return cache.RecordFile(PROFILE_KIND, identity())


def get(refresh: bool = False, measure_if_missing: bool = True, **kw) -> tuple[dict | None, str]:
    """(profile, where it came from: "cache" / "measured" / "missing") for this machine."""
    f = _file()
    if not refresh:
        rec = f.get("profile")
        if isinstance(rec, dict) and isinstance(rec.get("measured"), dict) and isinstance(rec.get("gpu"), dict):
            return rec, "cache"
    if not measure_if_missing and not refresh:
        return None, "missing"
    prof = measure(**kw)
    f.put("profile", prof, replace=True)
    prof["cache_file"] = f.path if f.save() else None
    return prof, "measured"


# ----------------------------------------------------------------- comparison
def compare(prof: dict) -> dict:
    """This machine against the reference machines: ratios of compute, bandwidth and launch cost, and
    whether one of them stands for it (same compute capability, SMs, compute and bandwidth within
    ``VALIDATED_WITHIN``): there the rules were validated."""
    g, m = prof.get("gpu") or {}, prof.get("measured") or {}
    out: dict = {"validated_as": None, "ratios": {}}
    for name, ref in REFERENCES.items():
        if g.get("capability") != ref["capability"]:
            continue
        r = {}
        for k in ("bf16_tflops", "bf16_sustained_tflops", "copy_gb_s", "read_gb_s", "host_launch_us", "graph_kernel_us"):
            if m.get(k) and ref.get(k):
                r[k] = round(m[k] / ref[k], 2)
        out["ratios"][name] = r
        core = [r.get(k) for k in ("bf16_tflops", "copy_gb_s")]
        if g.get("sms") == ref["sms"] and all(v is not None and abs(v - 1) <= VALIDATED_WITHIN for v in core):
            out["validated_as"] = name
    if m.get("bf16_tflops") and m.get("read_gb_s"):
        # FLOPs per byte where a GEMM turns from bandwidth- to compute-bound: decode batches below it are
        # bound by weight traffic, prefill above it by compute
        out["ridge_flops_per_byte"] = round(1e12 * m["bf16_tflops"] / (1e9 * m["read_gb_s"]))
    if m.get("host_launch_us") and m.get("graph_kernel_us"):
        # an eager forward is launch-bound where the host's cost per kernel exceeds the device's time per kernel
        out["host_vs_graph_kernel"] = round(m["host_launch_us"] / m["graph_kernel_us"], 1)
    return out


# --------------------------------------------------------------------- report
def report(prof: dict, source: str = "") -> str:
    g, c, m, p = prof["gpu"], prof["cpu"], prof["measured"], prof.get("peers") or {}
    cmp_ = prof.get("compare") or compare(prof)
    L = []
    head = f"Hardware profile ({source}, measured {prof.get('measured_at')} on {prof.get('host')}, {prof.get('seconds')} s)"
    L += [head, "=" * len(head), ""]
    mps = f", MPS share {g['mps_thread_percentage']}%" if g.get("mps_thread_percentage") else ""
    L.append(f"GPU       {g['name']} x{p.get('count', 1)}  (compute capability {g['capability'][0]}.{g['capability'][1]}, "
             f"{g['sms']} SMs{mps})")
    L.append(f"memory    {g['memory_gib']} GiB ({g.get('free_gib')} free), L2 {g.get('l2_mib')} MiB"
             + (f", peak {g['peak_hbm_gb_s'] / 1000:.2f} TB/s" if g.get("peak_hbm_gb_s") else ""))
    if g.get("sm_clock_max_mhz"):
        L.append(f"clocks    SM {g.get('sm_clock_mhz')} MHz now, {g['sm_clock_max_mhz']} max; memory {g.get('mem_clock_max_mhz')} MHz")
    if g.get("power_limit_w"):
        rng = g.get("power_range_w") or [None, None]
        L.append(f"power     limit {g['power_limit_w']} W (default {g.get('power_default_w')}, range {rng[0]}-{rng[1]} W)")
    if g.get("driver"):
        L.append(f"driver    {g['driver']}, PCIe {g.get('pcie')}, NVLinks {g.get('nvlinks')}, "
                 f"other processes on the GPU: {g.get('other_processes', 0)}")
    L.append(f"host      {c.get('model')}, {c.get('cores_available')} of {c.get('cores_total')} cores, load {c.get('loadavg')}")
    L += ["", "Measured (device 0)"]
    L.append(f"  HBM bandwidth     read {m.get('read_gb_s', 0) / 1000:.2f} TB/s, copy (read + write) {m.get('copy_gb_s', 0) / 1000:.2f} TB/s"
             + (f"  ({100 * m['read_gb_s'] / g['peak_hbm_gb_s']:.0f}% of peak)" if g.get("peak_hbm_gb_s") and m.get("read_gb_s") else ""))
    sus = (f", held {m['bf16_sustained_tflops']:.0f} (SM clock {m.get('sm_clock_mhz_under_load')} MHz, "
           f"{m.get('power_w_under_load')} W)") if m.get("bf16_sustained_tflops") else ""
    L.append(f"  GEMM 8192^3       bf16 {m.get('bf16_tflops', 0):.0f} TFLOPS{sus}")
    for k, name in (("fp8_tflops", "fp8 "), ("fp4_tflops", "fp4 ")):
        if k in m:
            L.append(f"                    {name}{m[k]:.0f} TFLOPS" if m[k] else f"                    {name}not available here")
    L.append(f"  launch            {m.get('host_launch_us')} us host per eager kernel, {m.get('graph_kernel_us')} us per kernel "
             f"in a graph, {m.get('graph_launch_us')} us host per graph replay")
    L.append(f"  host              {m.get('sync_roundtrip_us')} us launch + sync, {m.get('readback_us')} us read-back of 64 "
             f"values, {m.get('python_us_per_1k')} us per 1k interpreter steps")
    if p.get("pairs"):
        L += ["", f"Several GPUs ({p['count']})"]
        for d in p["pairs"]:
            if d["from"] < d["to"]:
                rev = next((e for e in p["pairs"] if e["from"] == d["to"] and e["to"] == d["from"]), {})
                link = "NVLink" if d.get("nvlink") else "PCIe" if d.get("nvlink") is False else "?"
                L.append(f"  {d['from']} <-> {d['to']}  {link}, peer access {'yes' if d['peer_access'] else 'no'}, "
                         f"{d['copy_gb_s']} / {rev.get('copy_gb_s')} GB/s one way, {d.get('bidirectional_gb_s')} GB/s both, "
                         f"small copy {d['small_copy_us']} us")
        L.append(f"  multicast objects: {'yes' if p.get('multicast') else 'no'}"
                 + (f" ({p['multicast_error']})" if p.get("multicast_error") else ""))
    L += ["", "Against the machines the defaults were tuned on"]
    if cmp_.get("ratios"):
        for name, r in cmp_["ratios"].items():
            L.append(f"  {name}: " + ", ".join(f"{k} x{v}" for k, v in r.items()))
    else:
        L.append("  no reference machine of this compute capability")
    L.append("  " + (f"counts as a {cmp_['validated_as']}: the rules were measured on this kind of machine"
                     if cmp_.get("validated_as") else
                     "not a reference machine: the settings search also tests what the rules fix on H200 / B200"))
    if cmp_.get("ridge_flops_per_byte"):
        L.append(f"  a GEMM is compute-bound from about {cmp_['ridge_flops_per_byte']} FLOPs per byte (decode batches below "
                 f"that are bound by weight traffic)")
    if prof.get("cache_file"):
        L += ["", f"cache: {prof['cache_file']}"]
    return "\n".join(L)
