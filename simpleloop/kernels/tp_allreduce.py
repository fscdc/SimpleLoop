"""Tensor-parallel all-reduce between the devices of one process (``csrc/tp_allreduce.cu``):
one kernel per rank that CUDA graphs can hold; the ranks' kernels order themselves through
device memory their peers write over the peer mapping. Built on first use by FlashInfer's JIT.

Two protocols, each with its own buffers and call sequence:

* decode-size partials (up to ``lcap`` elements): the Lamport one-shot kernels. A rank stores its
  partial straight into its slot of every peer's buffer, and a slot that is empty holds the bf16
  pattern of -0.0 (a -0.0 in the data is sent as +0.0, so a sum of -0.0 comes back as +0.0: equal values,
  not equal bits), so a rank knows the data has arrived when no element of it is empty: no flag,
  and no wait for the link to acknowledge the data before a flag may follow it. Launched with
  programmatic dependent launch (PDL): the kernel starts while its predecessor drains, and lets a
  dependent GEMM stream its weights while it waits for the peers (``SIMPLELOOP_TP_PDL=0`` turns
  that off; ``SIMPLELOOP_TP_LAMPORT=0`` sends every size to the other protocol).
* more than two ranks, larger partials (``TWO_SHOT_MIN_ELEMENTS`` up to ``tcap``): the two-shot Lamport
  kernel. Chunk q of every rank's partial goes to rank q, which sums it and sends the sum to every peer:
  2 (R - 1) / R times the partial leaves a rank instead of R - 1 times.
* larger partials (prefill graphs, eager prefill chunks): the push kernel with one release store
  of a flag per CTA, and two inboxes per sender.
* decode-size partials with ``MC_MIN_RANKS`` ranks or more, where the devices share a multicast object (NVLink
  through NVSwitches: ``cuMulticastCreate``): the multicast two-shot kernel. What rank q owns of every partial (rows
  q, q + R, ..., or with fewer than ``MC_BY_ROW_MIN_RANKS`` ranks segment q of every row) goes to rank q (a unicast store
  per packet), which sums it and stores the sum once to the multicast address: the switch writes it into every rank's
  gather buffer. (R - 1) / R of a partial leaves a rank in the first hop and 1 / R in the second, where the one-shot
  kernel sends R - 1 copies of all of it. Plain, or fused with the residual add and RMSNorm.
"""

from __future__ import annotations

import functools
import os
import threading

import torch

_SOURCE = os.path.join(os.path.dirname(__file__), "csrc", "tp_allreduce.cu")
MAX_RANKS = 8
MAX_CTAS = 1024
THREADS = 256
FLAGS = 8
# The grid, measured between two B200 (2026-12-02): a CTA's stores to a peer go
# out slowly (one CTA: 135 us for 640 kB), so small partials want many CTAs, down to two 16-byte
# packets per thread (one per thread: faster at some sizes, slower at others); large partials want
# more than two CTAs per SM: 1024 x 5120 takes 34.0 / 32.4 / 40.2 us with 3 / 4 / 6 per SM,
# 8192 x 5120 217 / 203 / 194-201 us.
PACKETS_PER_THREAD = 2
CTAS_PER_SM = 4
# How a CTA publishes its slice (``mode`` of the kernel): 1 = its stores, a barrier, one release
# store of the flag (acquire loads on the other side); + 4 = four 16-byte packets in flight per
# thread (never slower, 1-3.5% faster at prefill sizes). 0, 2, 3: variants kept for measurements;
# 3 (no ordering) gives wrong sums.
MODE = 5
# Lamport: partials of up to this many elements (2048 rows of 8192), and whether its kernels launch
# with PDL. Two B200, plain all-reduce of [rows, 5120], us per call push / Lamport: 8.7 / 4.0
# (32 rows), 15.6 / 8.7 (256), 21.5 / 13.4 (512), 31.1 / 24.7 (1024), 52.5 / 49.9 (2048), 105.4 / 109.4 (4096).
LAMPORT_MAX_ELEMENTS = 2048 * 8192
LAMPORT = os.environ.get("SIMPLELOOP_TP_LAMPORT", "1") == "1"
PDL = os.environ.get("SIMPLELOOP_TP_PDL", "1") == "1"
# Lamport, fused with the norm: CTAs per row, at most (a share of a 10 kB row per CTA: one CTA
# sending a whole row over the link takes about 2 us), within LAMPORT_FUSED_CTAS_PER_SM per SM.
LAMPORT_SPLIT = 8
LAMPORT_FUSED_CTAS_PER_SM = 2
# ... with the CTAs of a row as a thread-block cluster (``lamport_add_norm_cluster_kernel``): each CTA reads its share
# of the row only, the row's sum of squares is put together over distributed shared memory. From this many ranks on
# (0: never), at every size the fused kernel takes. Emulated IQuest TP=8 layer: the CTA-per-share kernel
# cost 9.8 / 11.1 / 19.2 us per call at 1 / 16 / 32 rows, where the plain one-shot kernel takes 5.7 / 6.1 / 9.4 us.
CLUSTER_MIN_RANKS = int(os.environ.get("SIMPLELOOP_TP_CLUSTER_MIN_RANKS", "3"))
# Two-shot (more than two ranks): partials from this many elements on, up to the engine's largest. Four B200,
# plain all-reduce of [rows, 5120], us per call one-shot / two-shot: 5.8 / 9.4 (32 rows), 10.2 / 10.2
# (128), 19.6 / 12.0 (256), 66.0 / 36.4 (1024), 561 / 245 (8192; the push kernel 754).
TWO_SHOT_MIN_ELEMENTS = int(os.environ.get("SIMPLELOOP_TP_TWO_SHOT_MIN", str(512 * 1024)))
# ... with up to this many CTAs per SM (at most 7: 256 threads each, every CTA of a call resident at once; 1024 in all).
# Four B200, [8192, 5120]: 298 / 270 / 263 / 227 us per call with 2 / 4 / 6 / 7 per SM; [2048, 5120]: 74.5 /
# 71.1 / 69.9 / 63.8 us.
TWO_SHOT_CTAS_PER_SM = int(os.environ.get("SIMPLELOOP_TP_TWO_SHOT_CTAS", "7"))
# Multicast two-shot (``mc_two_shot_kernel``): from this many ranks on, partials of MC_MIN_ROWS rows or more (up to the
# Lamport buffers' size) where the devices share a multicast object (``SIMPLELOOP_TP_MULTICAST=0``: never).
MULTICAST = os.environ.get("SIMPLELOOP_TP_MULTICAST", "1") == "1"
# Two ranks, IQuest-40B TP=2 decode at batch 1 / 16 / 32 (one node, twice each): 60.3-60.4 / 844 / 1545-1548
# tok/s with it, 59.7 / 840-841 / 1517-1526 without (the one-shot kernels), base-r6 59.0 / 830-831 / 1501-1505.
MC_MIN_RANKS = int(os.environ.get("SIMPLELOOP_TP_MC_MIN_RANKS", "2"))
MC_MIN_ROWS = int(os.environ.get("SIMPLELOOP_TP_MC_MIN_ROWS", "0"))  # 0: by the rank count (mc_min_rows)
# ... by the rank count, (ranks at least, rows at least). Eight B200, the emulated IQuest layer's all-reduce + norm, us per
# call at 1 / 32 / 64 rows: multicast 6.54 / 7.45 / 7.71, plain one-shot + norm 5.78 / 10.28 / 13.73, the fused
# one-shot 6.90 / 11.05 / 12.50; us per call at 16 rows: multicast fused 9.9, one-shot + norm 9.8. Four ranks: multicast
# 5.72 / 5.22 / 5.44 against the cluster kernel's 6.24 / 6.33 / 6.76.
MC_MIN_ROWS_BY_RANKS = ((5, 24), (1, 1))
# ... rank r owns whole rows (r, r + R, ...) from this many ranks on (FlashInfer MNNVL's layout), segment r of every row
# with fewer. Eight B200, us per call fused / plain: segments 10.2 / 9.0 at 32 rows, 10.8 / 9.6 at 64, 13.9 /
# 13.0 at 128, 19.2 / 18.3 at 256; rows 10.1 / 9.3, 10.7 / 9.9, 12.0 / 11.1, 14.5 / 13.0. Four ranks: segments 8.0 / 7.2 at
# 32 rows, 8.3 / 7.4 at 64, 9.2 / 8.3 at 128 against rows 8.6 / 7.7, 8.8 / 7.9, 9.6 / 8.8.
MC_BY_ROW_MIN_RANKS = int(os.environ.get("SIMPLELOOP_TP_MC_BY_ROW_MIN_RANKS", "5"))

# release(): the zeros its copies fill the Lamport slots from, a buffer in pinned host memory (4 MiB, whatever the slots' size)
RELEASE_ELEMENTS = 2 << 20


def mc_min_rows(ranks: int) -> int:
    """Rows from which the multicast two-shot kernel takes a partial between ``ranks`` ranks."""
    return MC_MIN_ROWS or next(rows for r, rows in MC_MIN_ROWS_BY_RANKS if ranks >= r)


class Multicast:
    """Physical memory of ``nbytes`` on every device of ``devices``, bound to one multicast object (one process: no
    handle leaves it). ``uc[d]``: device d's memory at its unicast address (every device may read and write it, as
    peer memory); ``mc``: the multicast address, whose stores (``multimem.st``) the NVSwitch writes into every device's
    memory at once. Raises where the driver or the devices do not support it (``available``)."""

    def __init__(self, devices: list[torch.device], nbytes: int):
        from cuda.bindings import driver as cu

        def ok(res):
            err, *rest = res if isinstance(res, tuple) else (res,)
            if err != cu.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"multicast: {err}")
            return rest[0] if len(rest) == 1 else rest

        self.devices = devices
        handles = [ok(cu.cuDeviceGet(d.index)) for d in devices]
        for d, h in zip(devices, handles):
            if not ok(cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, h)):
                raise RuntimeError(f"multicast: {d} does not support multicast objects")
        prop = cu.CUmulticastObjectProp()
        prop.numDevices = len(devices)
        prop.handleTypes = 0
        prop.size = nbytes
        gran = ok(cu.cuMulticastGetGranularity(prop, cu.CUmulticastGranularity_flags.CU_MULTICAST_GRANULARITY_RECOMMENDED))
        aprop = cu.CUmemAllocationProp()
        aprop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        aprop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        aprop.location.id = devices[0].index
        aprop.requestedHandleTypes = 0
        agran = ok(cu.cuMemGetAllocationGranularity(aprop, cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED))
        step = max(int(gran), int(agran))
        self.size = size = -(-nbytes // step) * step
        prop.size = size
        self._mc = ok(cu.cuMulticastCreate(prop))
        for h in handles:  # every device first, then the memory
            ok(cu.cuMulticastAddDevice(self._mc, h))
        access = []
        for d in devices:
            a = cu.CUmemAccessDesc()
            a.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            a.location.id = d.index
            a.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            access.append(a)
        self._mem, self.uc = [], []
        for d in devices:
            with torch.cuda.device(d):
                torch.cuda.synchronize()  # (the device's primary context current for the driver calls)
                aprop.location.id = d.index
                mem = ok(cu.cuMemCreate(size, aprop, 0))
                self._mem.append(mem)
                ok(cu.cuMulticastBindMem(self._mc, 0, mem, 0, size, 0))
                va = ok(cu.cuMemAddressReserve(size, step, 0, 0))
                ok(cu.cuMemMap(va, size, 0, mem, 0))
                ok(cu.cuMemSetAccess(va, size, access, len(access)))
                self.uc.append(int(va))
        with torch.cuda.device(devices[0]):
            va = ok(cu.cuMemAddressReserve(size, step, 0, 0))
            ok(cu.cuMemMap(va, size, 0, self._mc, 0))
            ok(cu.cuMemSetAccess(va, size, access, len(access)))
            self.mc = int(va)

    @staticmethod
    def available(devices: list[torch.device]) -> bool:
        try:
            from cuda.bindings import driver as cu
        except ImportError:
            return False
        try:
            for d in devices:
                err, h = cu.cuDeviceGet(d.index)
                err2, v = cu.cuDeviceGetAttribute(cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, h)
                if err != cu.CUresult.CUDA_SUCCESS or err2 != cu.CUresult.CUDA_SUCCESS or not v:
                    return False
        except Exception:  # noqa: BLE001 - no driver API: no multicast
            return False
        return True

    def tensor(self, d: int, numel: int) -> torch.Tensor:
        """Device ``d``'s memory as a bf16 tensor of ``numel`` elements (no copy)."""

        class _Iface:
            __cuda_array_interface__ = {"data": (self.uc[d], False), "shape": (numel,), "typestr": "<i2", "version": 3}

        with torch.cuda.device(self.devices[d]):
            return torch.as_tensor(_Iface(), device=self.devices[d]).view(torch.bfloat16)


@functools.cache
def _module(major: int):
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    spec = gen_jit_spec(
        f"simpleloop_tp_allreduce16_sm{major}0", [_SOURCE],
        extra_cuda_cflags=["-O3"] + current_compilation_context.get_nvcc_flags_list(supported_major_versions=[major]),
        use_fast_math=False,
    )
    return spec.build_and_load()


class AllReduce:
    """The inboxes and states of ``devices`` (rank order) for partials of up to ``max_elements``
    bf16 elements. ``reduce(rank, x, out)`` launches rank ``rank``'s kernel on the current
    stream of its device; every rank must launch the same sequence of calls (same sizes)."""

    def __init__(self, devices: list[torch.device], max_elements: int, mode: int = MODE,
                 packets_per_thread: int = PACKETS_PER_THREAD, ctas_per_sm: int = CTAS_PER_SM,
                 lamport_elements: int | None = None, pdl: bool | None = None, two_shot_elements: int | None = None,
                 mc_elements: int | None = None):
        """``lamport_elements``: the largest partial of the one-shot Lamport protocol (default:
        ``max_elements`` up to ``LAMPORT_MAX_ELEMENTS``; 0: none); ``two_shot_elements``: the largest of the
        two-shot one, with more than two ranks (default: ``max_elements``; 0: none); ``mc_elements``: the largest of the
        multicast two-shot one (default and at most: ``lamport_elements``)."""
        self.mode, self.packets_per_thread = mode, packets_per_thread
        self.pdl = PDL if pdl is None else bool(pdl)
        assert 2 <= len(devices) <= MAX_RANKS and all(d.type == "cuda" for d in devices)
        self.devices = devices
        for a in devices:
            for b in devices:
                if a != b and not torch.cuda.can_device_access_peer(a.index, b.index):
                    raise RuntimeError(f"{a} cannot access {b}'s memory: tensor parallelism needs peer access")
        self.cap = -(-max_elements // 8) * 8
        self.inbox = [torch.zeros(len(devices) * 2 * self.cap, dtype=torch.bfloat16, device=d) for d in devices]
        self.state = [torch.zeros(FLAGS + MAX_RANKS * MAX_CTAS, dtype=torch.int64, device=d) for d in devices]
        # a device's access to a peer's memory is switched on by the first copy to it
        for a in self.state:
            for d in devices:
                a.to(d)
        self.majors = [torch.cuda.get_device_capability(d)[0] for d in devices]
        # All CTAs of a launch must be resident at once, also when several ranks share a device
        # (tests): at most 7 CTAs of 256 threads per SM in all.
        sms = min(torch.cuda.get_device_properties(d).multi_processor_count for d in devices)
        share = max(sum(d == e for e in devices) for d in devices)
        self.max_grid = min(MAX_CTAS, max(1, min(ctas_per_sm, 7 // share) * sms))
        # the fused kernel's CTA per row, for every rank on a device at once (two of its CTAs per SM)
        self.max_fused_rows = max(1, min(MAX_CTAS, 2 * sms // share))
        self._releasing = threading.Lock()
        self._side = [torch.cuda.Stream(device=d) for d in devices]  # for release(): no all-reduce runs on them
        # Lamport: three stages of a slot per sender on every rank, empty (-0.0), and a state per rank
        lcap = min(max_elements if lamport_elements is None else lamport_elements, LAMPORT_MAX_ELEMENTS)
        self.lcap = -(-lcap // 8) * 8 if LAMPORT and lcap > 0 else 0
        n = len(devices)
        self.lbuf = [torch.full((3 * n * self.lcap,), -0.0, dtype=torch.bfloat16, device=d) for d in devices] \
            if self.lcap else []
        self.lstate = [torch.zeros(4, dtype=torch.int64, device=d) for d in devices] if self.lcap else []
        self.lmax_grid = min(MAX_CTAS, max(1, min(ctas_per_sm, 7 // share) * sms))
        self.lfused_ctas = max(1, min(MAX_CTAS, LAMPORT_FUSED_CTAS_PER_SM * sms // share))
        # the cluster variant of the fused kernel (CLUSTER_MIN_RANKS), and per cluster size the clusters every rank's
        # call can have resident at once (ranks that share a device share its room)
        self.cluster = bool(CLUSTER_MIN_RANKS) and len(devices) >= CLUSTER_MIN_RANKS and min(self.majors) >= 9
        self._share = share
        self._cluster_cap: dict[int, int] = {}
        # two-shot: per rank, three stages of a chunk slot per sender and of the whole output, and a state
        tcap = max_elements if two_shot_elements is None else two_shot_elements
        self.tcap = -(-tcap // 8) * 8 if LAMPORT and n > 2 and tcap > 0 else 0
        self.tchunk = (-(-self.tcap // n) + 7) // 8 * 8 if self.tcap else 0
        self.tmax_grid = min(MAX_CTAS, max(1, min(TWO_SHOT_CTAS_PER_SM, 7 // share) * sms))
        self.trs = [torch.full((3 * n * self.tchunk,), -0.0, dtype=torch.bfloat16, device=d) for d in devices] \
            if self.tcap else []
        self.tag = [torch.full((3 * self.tcap,), -0.0, dtype=torch.bfloat16, device=d) for d in devices] if self.tcap else []
        self.tstate = [torch.zeros(4, dtype=torch.int64, device=d) for d in devices] if self.tcap else []
        # multicast two-shot: per rank a slot buffer and a gather buffer (bound to the multicast object), three stages of
        # ``mstage`` packets each (twice a call's packets: room for segments padded to a multiple of the ranks), a state
        self.mcast = None
        self.mcap = min(self.lcap, self.lcap if mc_elements is None else -(-mc_elements // 8) * 8) \
            if MULTICAST and n >= max(2, MC_MIN_RANKS) and share == 1 and min(self.majors) >= 9 else 0
        if self.mcap and Multicast.available(devices):
            self.mstage = 2 * (self.mcap // 8)
            try:
                self.mcast = Multicast(devices, 3 * self.mstage * 16)
            except Exception as e:  # noqa: BLE001 - the one-shot kernels instead
                import logging

                logging.getLogger(__name__).warning("tensor parallelism without multicast all-reduce: %s", e)
        if self.mcast is None:
            self.mcap = 0
        self.mrs, self.mag = [], []
        if self.mcap:
            stage3 = 3 * self.mstage * 8  # elements of a buffer's three stages
            self.mag = [self.mcast.tensor(r, stage3) for r in range(n)]
            self.mrs = [torch.empty(stage3, dtype=torch.bfloat16, device=d) for d in devices]
            for t in (*self.mag, *self.mrs):
                t.fill_(-0.0)
        self.mstate = [torch.zeros(4, dtype=torch.int64, device=d) for d in devices] if self.mcap else []
        self._mc_grid: dict[tuple[int, bool], int] = {}
        # What release() runs, run once now: a kernel's first launch in a process may load its module (CUDA's lazy
        # loading), which may wait for the device to be idle. Its copies' sources are pinned: the copy engine's work.
        flags = torch.full((1 + MAX_RANKS * MAX_CTAS,), 1 << 62, dtype=torch.int64)
        flags[0] = 1
        self._host = flags.pin_memory(), torch.zeros(RELEASE_ELEMENTS, dtype=torch.bfloat16).pin_memory()
        for r, (d, st, side) in enumerate(zip(devices, self.state, self._side)):
            with torch.cuda.device(d), torch.cuda.stream(side):
                self._let_go(r, st)
                st.zero_()
                for b in self._lamport_bufs()[r::n]:
                    b.fill_(-0.0)
        for d in devices:
            torch.cuda.synchronize(d)
        pad = [0] * (MAX_RANKS - n)
        self._ptrs = [t.data_ptr() for t in self.inbox] + pad + [t.data_ptr() for t in self.state] + pad
        self._lptrs = [t.data_ptr() for t in self.lbuf] + pad if self.lcap else []
        self._tptrs = [t.data_ptr() for t in self.trs] + pad + [t.data_ptr() for t in self.tag] + pad if self.tcap else []
        self._mptrs = [t.data_ptr() for t in self.mrs] + pad if self.mcap else []
        try:
            self._preload()
        except BaseException:  # (an interrupt between two ranks' launches: a kernel waits for a peer that never comes)
            self.release()
            raise

    def _lamport_bufs(self) -> list:
        return [*self.lbuf, *self.trs, *self.tag, *self.mrs, *self.mag]

    def _let_go(self, r: int, st: torch.Tensor) -> None:
        """Rank ``r``'s flags raised and its slots full, on the current stream: every call that waits there goes on."""
        flags, zeros = self._host
        st[2:3].copy_(flags[:1], non_blocking=True)
        st[FLAGS:].copy_(flags[1:], non_blocking=True)
        for b in self._lamport_bufs()[r :: len(self.devices)]:
            for part in b.split(zeros.numel()):
                part.copy_(zeros[: part.numel()], non_blocking=True)  # (Lamport: every slot has arrived)

    def _lamport_states(self) -> list:
        return [*self.lstate, *self.tstate, *self.mstate]

    def _preload(self) -> None:
        """Every all-reduce kernel launched once on every rank, the ranks back to back (each call
        meets its peers), then the state reset: no first launch (a module load) may come later beside a
        kernel that waits for a peer. On streams of its own: behind a call that waits on ``_side``, release()'s
        copies would never run."""
        n = len(self.devices)
        streams = [torch.cuda.Stream(device=d) for d in self.devices]
        xs = [torch.zeros(1, 64, dtype=torch.bfloat16, device=d) for d in self.devices]
        ws = [torch.ones(64, dtype=torch.bfloat16, device=d) for d in self.devices]
        for lamport in ((False, True) if self.lcap else (False,)):
            for r in range(n):
                with torch.cuda.stream(streams[r]):
                    self._reduce(r, xs[r], xs[r], "lamport" if lamport else "push")
            for r in range(n):
                with torch.cuda.stream(streams[r]):
                    self._reduce_add_norm(r, xs[r], xs[r], ws[r], 1e-6, lamport, cluster=False)
        if self.lcap and self.cluster:
            for split in range(1, LAMPORT_SPLIT + 1):  # (host queries, before any capture)
                self.cluster_capacity(split)
            for r in range(n):
                with torch.cuda.stream(streams[r]):
                    self._reduce_add_norm(r, xs[r], xs[r], ws[r], 1e-6, True, cluster=True)
        if self.lcap:
            for r in range(n):
                with torch.cuda.stream(streams[r]):
                    self.reduce_add_norm2(r, xs[r], xs[r], ws[r], 1e-6, ws[r], 1e-6)
        if self.tcap:
            for r in range(n):
                with torch.cuda.stream(streams[r]):
                    self._reduce(r, xs[r], xs[r], "two-shot")
        if self.mcap:
            for norm in (False, True):
                for r in range(n):
                    with torch.cuda.stream(streams[r]):
                        self._mc(r, xs[r], xs[r], xs[r], ws[r], 1e-6, norm)
        for d in self.devices:
            torch.cuda.synchronize(d)
        for st in self.state:
            st.zero_()
        for b in self._lamport_bufs():  # (the last call's stage still holds its data)
            b.fill_(-0.0)
        for st in self._lamport_states():
            st.zero_()
        for d in self.devices:
            torch.cuda.synchronize(d)

    def grid(self, n: int) -> int:
        return max(1, min(self.max_grid, n // (8 * THREADS * self.packets_per_thread)))

    def lgrid(self, n: int) -> int:
        """CTAs of a Lamport all-reduce of n elements: one 16-byte packet per thread."""
        return max(1, min(self.lmax_grid, -(-n // (8 * THREADS))))

    def protocol(self, n: int) -> str:
        """Which kernel all-reduces a partial of n elements: "lamport" (one-shot), "two-shot" or "push". By the
        size alone: every rank must take the same protocol for the same call (a rank whose tensor is not
        16-byte aligned works on an aligned copy)."""
        if n % 8 == 0 and self.tcap and TWO_SHOT_MIN_ELEMENTS <= n <= self.tcap:
            return "two-shot"
        if n % 8 == 0 and self.lcap and n <= self.lcap:
            return "lamport"
        return "push"

    def mc_takes(self, rows: int, width: int) -> bool:
        """Whether the multicast two-shot kernel takes a partial of [rows, width] (plain or fused with the norm): by the
        shape alone, as every rank must decide alike."""
        return (bool(self.mcap) and width % 8 == 0 and len(self.devices) <= width // 8 <= 1024
                and mc_min_rows(len(self.devices)) <= rows and rows * width <= self.mcap)

    def mc_ok(self, x: torch.Tensor) -> bool:
        return x.dim() == 2 and self.mc_takes(x.shape[0], x.shape[1])

    def prepare_mc(self, width: int) -> None:
        """The capacity queries of multicast calls on rows of ``width``, made now (not inside a graph capture)."""
        if self.mcap:
            for norm in (False, True):
                self.mc_grid(width, norm)

    def mc_grid(self, width: int, norm: bool) -> int:
        """CTAs (rows at once) of a multicast call on rows of ``width`` that every rank holds at once (they wait for each
        other)."""
        key = (width, norm)
        if key not in self._mc_grid:
            caps = []
            for d, major in zip(self.devices, self.majors):
                with torch.cuda.device(d):
                    caps.append(int(_module(major).tp_mc_capacity(width, int(norm))))
            self._mc_grid[key] = max(1, min(caps) // self._share)
        return self._mc_grid[key]

    def _mc(self, rank: int, x: torch.Tensor, out: torch.Tensor | None, residual: torch.Tensor | None,
            weight: torch.Tensor | None, eps: float, norm: bool):
        """Rank ``rank``'s multicast two-shot call: ``out`` (plain), or (norm_out, residual_out) of the residual add and
        RMSNorm on the sum (``norm``)."""
        dev = self.devices[rank]
        rows, width = x.shape
        norm_out = res_out = None
        if norm:
            norm_out, res_out = torch.empty_like(x), torch.empty_like(residual)
        grid = min(rows, self.mc_grid(width, norm))
        by_row = len(self.devices) >= MC_BY_ROW_MIN_RANKS
        with torch.cuda.device(dev):
            _module(self.majors[rank]).tp_mc_all_reduce(
                x.data_ptr(), out.data_ptr() if out is not None else 0, residual.data_ptr() if norm else 0,
                weight.data_ptr() if norm else 0, norm_out.data_ptr() if norm else 0, res_out.data_ptr() if norm else 0,
                *self._mptrs, self.mag[rank].data_ptr(), self.mcast.mc, self.mstate[rank].data_ptr(), self.mstage,
                rows, width, float(eps), int(norm), rank, len(self.devices), grid, int(by_row), int(self.pdl),
                torch.cuda.current_stream(dev).cuda_stream)
        return (norm_out, res_out) if norm else out

    def reduce(self, rank: int, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        dev = self.devices[rank]
        assert x.device == dev and x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() <= self.cap
        out = x if out is None else out
        if self.mc_ok(x):
            if x.data_ptr() % 16 or out.data_ptr() % 16:  # (an aligned copy: the protocol goes by the shape)
                y = x.clone()
                out.copy_(self._mc(rank, y, y, None, None, 0.0, False))
                return out
            return self._mc(rank, x, out, None, None, 0.0, False)
        protocol = self.protocol(x.numel())
        if protocol != "push" and (x.data_ptr() % 16 or out.data_ptr() % 16):
            out.copy_(self._reduce(rank, x.clone(), None, protocol))
            return out
        return self._reduce(rank, x, out, protocol)

    def tgrid(self, n: int) -> int:
        """CTAs of a two-shot all-reduce of n elements: a CTA per 256 packets of a chunk."""
        return max(1, min(self.tmax_grid, -(-n // (8 * len(self.devices) * THREADS))))

    def _reduce(self, rank: int, x: torch.Tensor, out: torch.Tensor | None, protocol: str) -> torch.Tensor:
        dev = self.devices[rank]
        out = x if out is None else out
        n = x.numel()
        stream = torch.cuda.current_stream(dev).cuda_stream
        with torch.cuda.device(dev):
            if protocol == "lamport":
                _module(self.majors[rank]).tp_lamport_all_reduce(
                    x.data_ptr(), out.data_ptr(), *self._lptrs, self.lstate[rank].data_ptr(), self.lcap, n, rank,
                    len(self.devices), self.lgrid(n), int(self.pdl), stream)
            elif protocol == "two-shot":
                _module(self.majors[rank]).tp_two_shot_all_reduce(
                    x.data_ptr(), out.data_ptr(), *self._tptrs, self.tstate[rank].data_ptr(), self.tcap, self.tchunk, n,
                    rank, len(self.devices), self.tgrid(n), int(self.pdl), stream)
            else:
                _module(self.majors[rank]).tp_all_reduce(
                    x.data_ptr(), out.data_ptr(), *self._ptrs, self.cap, n, rank, len(self.devices), self.grid(n),
                    self.mode, stream)
        return out

    MAX_HIDDEN = 8 * THREADS * 4  # the fused kernel's row: four 16-byte packets per thread

    def reduce_add_norm(self, rank: int, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                        eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(rmsnorm(sum + residual) * weight, sum + residual), sum = every rank's ``x`` summed:
        rank ``rank``'s kernel on the current stream of its device, one CTA per row."""
        dev = self.devices[rank]
        rows, hidden = x.shape
        assert x.device == dev and x.dtype == torch.bfloat16 and x.is_contiguous() and residual.is_contiguous()
        assert hidden % 8 == 0 and hidden <= self.MAX_HIDDEN and x.numel() <= self.cap
        if self.mc_ok(x):
            if any(t.data_ptr() % 16 for t in (x, residual, weight)):  # (aligned copies: the protocol by the shape)
                x, residual, weight = x.clone(), residual.clone(), weight.clone()
            return self._mc(rank, x, None, residual, weight, eps, True)
        if rows > self.max_fused_rows:  # not every rank's CTAs would be resident: they would wait for each other
            raise ValueError(f"reduce_add_norm: {rows} rows, at most {self.max_fused_rows} for these devices")
        lamport = bool(self.lcap) and x.numel() <= self.lcap and self.protocol(x.numel()) != "push"
        if lamport and any(t.data_ptr() % 16 for t in (x, residual, weight)):  # (aligned copies: the protocol by size)
            x, residual, weight = x.clone(), residual.clone(), weight.clone()
        return self._reduce_add_norm(rank, x, residual, weight, eps, lamport)

    def fused_split(self, rows: int) -> int:
        """CTAs per row of the Lamport all-reduce + add + norm."""
        return max(1, min(LAMPORT_SPLIT, self.lfused_ctas // rows))

    def cluster_capacity(self, split: int) -> int:
        """Clusters of ``split`` CTAs of the cluster kernel that every rank's call can have resident at once."""
        cap = self._cluster_cap.get(split)
        if cap is None:
            caps = []
            for d, major in zip(self.devices, self.majors):
                with torch.cuda.device(d):
                    caps.append(int(_module(major).tp_lamport_cluster_capacity(split)))
            cap = self._cluster_cap[split] = min(caps) // self._share
        return cap

    def cluster_split(self, rows: int) -> int:
        """CTAs per row (a cluster) of the cluster kernel for ``rows`` rows, 0 where no cluster size lets every row's
        cluster be resident at once (or the variant is off)."""
        if not self.cluster:
            return 0
        for split in range(self.fused_split(rows), 0, -1):
            if rows <= self.cluster_capacity(split):
                return split
        return 0

    def _reduce_add_norm(self, rank: int, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
                         lamport: bool, cluster: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.devices[rank]
        rows, hidden = x.shape
        norm_out, res_out = torch.empty_like(x), torch.empty_like(residual)
        stream = torch.cuda.current_stream(dev).cuda_stream
        split = self.cluster_split(rows) if lamport and cluster is not False else 0
        with torch.cuda.device(dev):
            if split:
                _module(self.majors[rank]).tp_lamport_add_norm_cluster(
                    x.data_ptr(), residual.data_ptr(), weight.data_ptr(), norm_out.data_ptr(), res_out.data_ptr(),
                    *self._lptrs, self.lstate[rank].data_ptr(), self.lcap, rows, hidden, split, float(eps), rank,
                    len(self.devices), int(self.pdl), stream)
            elif lamport:
                _module(self.majors[rank]).tp_lamport_add_norm(
                    x.data_ptr(), residual.data_ptr(), weight.data_ptr(), norm_out.data_ptr(), res_out.data_ptr(),
                    *self._lptrs, self.lstate[rank].data_ptr(), self.lcap, rows, hidden, self.fused_split(rows),
                    float(eps), rank, len(self.devices), int(self.pdl), stream)
            else:
                _module(self.majors[rank]).tp_all_reduce_add_norm(
                    x.data_ptr(), residual.data_ptr(), weight.data_ptr(), norm_out.data_ptr(), res_out.data_ptr(),
                    *self._ptrs, self.cap, rows, hidden, float(eps), rank, len(self.devices), stream)
        return norm_out, res_out

    def fuses_sandwich(self, x: torch.Tensor) -> bool:
        """Whether ``reduce_add_norm2`` takes this partial in one kernel (the Lamport protocol; by the shape
        alone, as every rank must decide alike)."""
        n = x.numel()
        return (bool(self.lcap) and n <= self.lcap and x.dim() == 2 and x.shape[1] % 8 == 0
                and x.shape[1] <= self.MAX_HIDDEN and x.shape[0] <= self.max_fused_rows and self.protocol(n) != "push")

    def reduce_add_norm2(self, rank: int, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
                         weight2: torch.Tensor, eps2: float) -> tuple[torch.Tensor, torch.Tensor]:
        """A sandwich norm on the sum (``triton_ops.rms_add_rms``'s operations): the sum a of every rank's
        ``x``, y = rmsnorm(a; weight), s = y + residual; returns (rmsnorm(s; weight2), s), one kernel per rank
        (the Lamport protocol; ``fuses_sandwich``)."""
        dev = self.devices[rank]
        rows, hidden = x.shape
        assert x.device == dev and x.dtype == torch.bfloat16 and x.is_contiguous() and residual.is_contiguous()
        assert self.fuses_sandwich(x)
        if any(t.data_ptr() % 16 for t in (x, residual, weight, weight2)):  # (aligned copies)
            x, residual, weight, weight2 = x.clone(), residual.clone(), weight.clone(), weight2.clone()
        norm_out, res_out = torch.empty_like(x), torch.empty_like(residual)
        with torch.cuda.device(dev):
            _module(self.majors[rank]).tp_lamport_add_norm2(
                x.data_ptr(), residual.data_ptr(), weight.data_ptr(), weight2.data_ptr(), norm_out.data_ptr(),
                res_out.data_ptr(), *self._lptrs, self.lstate[rank].data_ptr(), self.lcap, rows, hidden,
                self.fused_split(rows), float(eps), float(eps2), rank, len(self.devices), int(self.pdl),
                torch.cuda.current_stream(dev).cuda_stream)
        return norm_out, res_out

    def add_add_norm(self, own: torch.Tensor, inbox: torch.Tensor, own_first: bool, residual: torch.Tensor,
                     weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Two partials of one all-reduce already on this device (own and the peer's copy), summed in
        rank order and rounded, + residual, RMSNorm: (norm_out, residual_out), on the current stream."""
        rows, hidden = own.shape
        assert own.is_contiguous() and inbox.is_contiguous() and residual.is_contiguous() and hidden % 8 == 0
        norm_out, res_out = torch.empty_like(own), torch.empty_like(residual)
        dev = own.device
        with torch.cuda.device(dev):
            _module(torch.cuda.get_device_capability(dev)[0]).tp_add_add_norm(
                own.data_ptr(), inbox.data_ptr(), residual.data_ptr(), weight.data_ptr(), norm_out.data_ptr(),
                res_out.data_ptr(), rows, hidden, float(eps), int(own_first), torch.cuda.current_stream(dev).cuda_stream,
            )
        return norm_out, res_out

    def multi_copy(self, table: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """Every copy of ``table`` ([count, 3] int64 on rank 0's device: source, destination, bytes; addresses on any
        rank) in one kernel on ``stream`` (rank 0's), ordered on it like any kernel."""
        with torch.cuda.device(stream.device):
            _module(self.majors[0]).tp_multi_copy(table.data_ptr(), table.shape[0], stream.cuda_stream)

    def peer_copy(self, dst: torch.Tensor, src: torch.Tensor, stream: torch.cuda.Stream) -> None:
        """``dst.copy_(src)`` between devices on ``stream`` alone (the copy engine; no ordering
        with any other stream: the caller orders it with events)."""
        assert dst.is_contiguous() and src.is_contiguous() and dst.numel() == src.numel() and dst.dtype == src.dtype
        with torch.cuda.device(stream.device):
            _module(self.majors[0]).tp_peer_copy(dst.data_ptr(), src.data_ptr(), src.numel() * src.element_size(),
                                                 stream.cuda_stream)

    def calls(self) -> list[int]:
        """Calls of every rank, both protocols (a host read when the devices are idle: tests, and after
        an error)."""
        return [int(s[0]) + (int(self.lstate[r][0]) if self.lcap else 0) + (int(self.tstate[r][0]) if self.tcap else 0)
                + (int(self.mstate[r][0]) if self.mcap else 0)
                for r, s in enumerate(self.state)]

    def release(self) -> None:
        """Let the kernels go that wait for a peer (``_release``), on a thread of its own: a Ctrl-C that comes meanwhile is
        raised here, and they are let go all the same."""
        errors = []

        def run() -> None:
            try:
                with self._releasing:
                    self._release()
            except BaseException as e:  # noqa: BLE001 - raised below
                errors.append(e)

        thread = threading.Thread(target=run, name="tp-release", daemon=True)
        thread.start()
        thread.join()
        if errors:
            raise errors[0]

    def _release(self) -> None:
        """A rank failed on the host: kernels of its peers may wait for calls that will never be
        launched. Let them go (their sums are void), wait for the devices and start the ranks'
        call sequences again. The flags are raised from a stream of their own: the streams the
        kernels are on do not move. Again and again until the devices are idle: a graph holds many
        all-reduces, and each empties the Lamport slots of an earlier stage, which a later one waits for.
        By copies from the host, which need no SM: the kernels that wait may hold them all (a fill, a kernel
        too, never started behind an all-reduce of 100 rows or more at IQuest-40B's width)."""

        def wait() -> None:
            for d in self.devices:
                torch.cuda.synchronize(d)

        idle = threading.Thread(target=wait, name="tp-idle", daemon=True)
        while True:
            for r, (d, st, side) in enumerate(zip(self.devices, self.state, self._side)):
                if side.query():  # (the copies before have run: they do not pile up)
                    with torch.cuda.device(d), torch.cuda.stream(side):
                        self._let_go(r, st)
            if idle.ident is None:
                idle.start()
            idle.join(1e-3)
            if not idle.is_alive():
                break
        wait()  # (the last flags)
        for st in self.state:
            st.zero_()
        for b in self._lamport_bufs():
            b.fill_(-0.0)
        for st in self._lamport_states():
            st.zero_()
        for d in self.devices:
            torch.cuda.synchronize(d)
