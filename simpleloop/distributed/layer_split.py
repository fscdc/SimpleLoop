"""Layer split: one model on several devices of one node, in one process.

Contiguous groups of layers live on different devices; a token's hidden state is handed
from device to device as it passes the layers, once per boundary and per loop (a loop model
runs its stack several times, so it crosses every boundary once per loop and returns to the
first device for the next one). This adds memory, not speed: at any moment one device
works. It is what lets a model too big for one GPU run on the fewest cards, and it is
exact: every kernel sees the inputs it would see on one device.

What lives where
* a layer's parameters and the K/V buffers of its KV slots: the layer's device;
* everything else (embeddings, LM head, sampler, the allocators and the scheduler's index
  tables): the first device of the map, the *home* device;
* RMSNorm weights: a copy on every device (a norm is applied wherever the state is: a
  final norm after the last layer, a sandwich norm fused across a boundary);
* ``req_to_token`` tables: a replica per device, written through from the home tables
  (``MirroredTable``), so that each device's attention reads its indices locally;
* an attention backend per device, with its own workspace and graph buffers.

How a forward crosses devices, without the model files knowing
* a forward pre-hook on every layer moves the layer's tensor arguments to the layer's
  device and hands the layer a device-local view of the ``ForwardBatch`` (index tensors,
  tables and backend of that device);
* the model's stage methods are wrapped: before ``loop_step`` / ``coda`` any state tensor
  left on another device joins the flowing state, and ``compute_logits`` brings the hidden
  state home.

The contract for a model file (``SPLIT_MODELS`` lists the ones that keep it): layers are
the elements of one ``nn.ModuleList`` named ``layers``, called in order with the batch and
the state tensors as arguments; between two layers the model touches the state only with
RMSNorm modules or parameter-free functions.

CUDA graphs: a graph belongs to one device, so a step is captured as a chain of segments
(``SegmentedGraph``), cut wherever the state changes device; the hand-over copies between
two segments are replayed with them. Each device has one memory pool for all its segments,
as the single-device runner has one pool for all its graphs.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass

import torch
from torch import nn

from simpleloop.layers.basic import RMSNorm
from simpleloop.model_executor.forward_batch import ForwardBatch
from simpleloop.utils.device import CAPTURE_MODE, make_blas_handles

logger = logging.getLogger(__name__)

# Models that keep the contract above (class names; a model may also set
# ``supports_layer_split = True``).
SPLIT_MODELS = ("OuroForCausalLM", "IQuestLoopCoderForCausalLM", "NanbeigeForCausalLM", "DoryForCausalLM")


# ------------------------------------------------------------------ the map
def parse_device_map(spec: str) -> tuple[list[torch.device], list[tuple[int, int]] | None]:
    """``"auto"`` / ``"auto:N"``: the first N CUDA devices (all of them), layers balanced;
    ``"cuda:0,cuda:1"``: these devices, layers balanced; ``"cuda:0=0-23,cuda:1=24-47"``:
    these layer ranges (inclusive, contiguous, in order). Returns (devices, ranges or None)."""
    spec = spec.strip()
    if spec == "auto" or spec.startswith("auto:"):
        n = int(spec[5:]) if ":" in spec else torch.cuda.device_count()
        if n < 1 or n > torch.cuda.device_count():
            raise ValueError(f"device_map={spec!r}: {torch.cuda.device_count()} CUDA devices are visible")
        return [torch.device(f"cuda:{i}") for i in range(n)], None
    devices, ranges = [], []
    for part in spec.split(","):
        name, _, rng = part.strip().partition("=")
        dev = torch.device(name)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda:0")
        devices.append(dev)
        if rng:
            a, _, b = rng.partition("-")
            ranges.append((int(a), int(b or a)))
    if ranges and len(ranges) != len(devices):
        raise ValueError(f"device_map={spec!r}: give a layer range for every device or for none")
    if len(devices) < 2:
        raise ValueError(f"device_map={spec!r}: a layer split needs at least two devices")
    return devices, ranges or None


def first_fit(cost: list[float], capacity: list[float]) -> list[int] | None:
    """Layers in order onto devices in order, each device filled while it has room and
    every later device still gets a layer. ``cost[i]``: layer i's load; returns the number
    of layers per device, or None if the last device overflows."""
    n, d_count = len(cost), len(capacity)
    counts, i = [], 0
    for d in range(d_count):
        room, taken, last = capacity[d], 0, d == d_count - 1
        while i < n and (last or n - i > d_count - 1 - d):
            if cost[i] > room and (taken or last):
                break
            if cost[i] > room:  # a device must take one layer; it does not fit
                return None
            room -= cost[i]
            i += 1
            taken += 1
        counts.append(taken)
    return counts if i == n and all(counts) else None


def balance_layers(weights: list[int], kv: list[float], fixed: list[int], home: int, budgets: list[float] | None,
                   num_devices: int, frac: float = 1.0, tokens: int | None = None,
                   windowed: list[tuple[int, list[int]]] | None = None) -> tuple[list[int], float]:
    """Split ``len(weights)`` layers over devices so that the KV pool is as large as it can be.

    ``weights[i]``: bytes of layer i's parameters; ``kv[i]``: bytes of its K/V per token;
    ``fixed[i]``: bytes of its rows that do not grow with the pool (windowed families);
    ``home``: bytes the first device holds besides layers; ``budgets[d]``: free bytes of
    device d; ``frac``: the share of what the weights leave that KV may take
    (``mem_fraction_static``). A device with layers of weight W and KV K per token holds n
    tokens if ``W + (fixed + n K) / frac <= budget``. Returns (layers per device, tokens):
    the split whose smallest device capacity is largest (first fit at that pool size).
    Without budgets (CPU): the split with the smallest largest load at ``tokens``.
    ``windowed``: (rows, bytes per row of every layer) of each windowed family, counted at
    ``min(rows, n)`` for a pool of n tokens (the engine never gives a windowed family more rows
    than family 0 has tokens: ``share_kv_budget``)."""
    n_layers = len(weights)
    if n_layers < num_devices:
        raise ValueError(f"{n_layers} layers cannot be split over {num_devices} devices")

    def fixed_at(n: float) -> list[float]:
        return fixed if not windowed else [f + sum(min(r, n) * b[i] for r, b in windowed) for i, f in enumerate(fixed)]

    def split_at(n: float, caps: list[float]) -> list[int] | None:
        cost = [w + (f + n * k) / frac for w, k, f in zip(weights, kv, fixed_at(n))]
        return first_fit(cost, [c - (home if d == 0 else 0) for d, c in enumerate(caps)])

    if budgets is None:
        n = float(tokens or 16384)
        total = home + sum(w + (f + n * k) / frac for w, k, f in zip(weights, kv, fixed_at(n)))
        lo, hi = total / num_devices, float(total)
        for _ in range(60):  # the smallest common capacity that fits
            mid = (lo + hi) / 2
            if split_at(n, [mid] * num_devices) is None:
                lo = mid
            else:
                hi = mid
        return split_at(n, [hi] * num_devices), n
    if split_at(0.0, budgets) is None:
        raise RuntimeError(
            f"the model's weights do not fit {num_devices} devices: "
            f"{(home + sum(weights)) / 2**30:.1f} GiB of weights, {sum(budgets) / 2**30:.1f} GiB free")
    lo, hi = 0.0, 1.0
    while split_at(hi, budgets) is not None and hi < 1e12:
        lo, hi = hi, hi * 2
    for _ in range(60):
        mid = (lo + hi) / 2
        if split_at(mid, budgets) is None:
            hi = mid
        else:
            lo = mid
    if tokens is not None and tokens > lo:
        raise RuntimeError(f"max_total_tokens={tokens} does not fit {num_devices} devices (at most {int(lo)} tokens)")
    return split_at(lo, budgets), lo


@dataclass
class ModelFootprint:
    """What decides where layers go: bytes per layer, from the model object alone."""

    weights: list[int]  # per layer (with the modules indexed like it)
    home: int  # every other parameter
    kv: list[list[int]]  # [family][layer] bytes per row
    state_layers: int

    @property
    def total_weights(self) -> int:
        return self.home + sum(self.weights)


def find_layers(model: nn.Module) -> tuple[nn.ModuleList, list[nn.ModuleList]]:
    """The model's layer list and the module lists indexed like it (same parent, same
    length: per-layer gates and the like, which live with their layer)."""
    hits = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.ModuleList) and name.split(".")[-1] == "layers"]
    if len(hits) != 1:
        raise NotImplementedError(f"{type(model).__name__}: a layer split needs one module list named 'layers', found {len(hits)}")
    name, layers = hits[0]
    parent = model.get_submodule(name.rpartition(".")[0]) if "." in name else model
    siblings = [m for m in parent.children() if isinstance(m, nn.ModuleList) and m is not layers and len(m) == len(layers)]
    return layers, siblings


def footprint(model: nn.Module, families, layout, dtype_size: int, per_layer: bool = True) -> ModelFootprint:
    """``per_layer=False``: the whole model as one block (one device: no layer list needed, e.g. for a model with a
    vision tower, whose own ``layers`` make the text model's ambiguous)."""
    slot_layer = {slot: layer for layer, _loop, slot in layout.visits()}
    state_layer = {slot: layer for (layer, _loop, _kind), slot in layout._state_visits.items()}
    if not per_layer:
        slot_layer, state_layer = dict.fromkeys(slot_layer, 0), dict.fromkeys(state_layer, 0)
        weights, home, n = [sum(p.numel() * p.element_size() for p in model.parameters())], 0, 1
    else:
        layers, siblings = find_layers(model)
        weights, seen, n = [], set(), len(layers)
        for i, layer in enumerate(layers):
            ps = list(layer.parameters()) + [p for s in siblings for p in s[i].parameters()]
            seen.update(id(p) for p in ps)
            weights.append(sum(p.numel() * p.element_size() for p in ps))
        home = sum(p.numel() * p.element_size() for p in model.parameters() if id(p) not in seen)
    kv = []
    for fam in families:
        per = [0] * n
        for s in fam.kv_slots:
            per[slot_layer[s]] += layout.slots[s].bytes_per_token(dtype_size)
        for s in fam.state_slots:
            per[state_layer[s]] += layout.state_slots[s].bytes_per_token(dtype_size)
        kv.append(per)
    return ModelFootprint(weights, home, kv, len(state_layer))


def n_layers(layout) -> int:
    """The layers that hold K/V or state rows in a cache layout."""
    return len({layer for layer, _loop, _slot in layout.visits()} | {layer for layer, _loop, _kind in layout._state_visits})


def supports_layer_split(model) -> bool:
    """Whether the engine splits the layers of this model (a model or its class) over devices: the rule of
    ``LayerSplit.plan`` and of ``plan_capacity``."""
    name = model.__name__ if isinstance(model, type) else type(model).__name__
    return name in SPLIT_MODELS or bool(getattr(model, "supports_layer_split", False))


# ------------------------------------------------------------ small pieces
class MirroredTable(torch.Tensor):
    """A home ``req_to_token`` table whose item assignments are repeated on its replicas
    (one per other device). The scheduler, the prefix cache and the graph runner keep
    writing ``table[rows, positions] = slots``; reads return plain tensors."""

    def __setitem__(self, idx, value):
        plain = self.__dict__.get("_plain")
        if plain is None:  # a tensor derived from a table, not a table
            self.as_subclass(torch.Tensor)[idx] = value
            return
        plain[idx] = value
        for rep in self.__dict__["_replicas"]:
            rep[_to_rows(idx, rep.device)] = _to_rows(value, rep.device)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))


def _move(t: torch.Tensor, device: torch.device, copy: bool = False) -> torch.Tensor:
    """``t`` on ``device``. Between CUDA devices the copy is queued (PyTorch orders it on both
    devices' streams, so nothing waits on the host); other devices copy at once: a queued
    copy from or to them may read its source after later writes."""
    return t.to(device, non_blocking=t.is_cuda and device.type == "cuda", copy=copy)


def _to(x, device):
    if isinstance(x, torch.Tensor):
        if isinstance(x, MirroredTable):
            x = x.as_subclass(torch.Tensor)
        return x if x.device == device else _move(x, device)
    if isinstance(x, tuple):
        return tuple(_to(v, device) for v in x)
    return x


_MOVED: dict = {}  # device -> (a 2-D CUDA tensor, its version, its copy on the device): the last one _to_rows moved


def _to_rows(x, device):
    """``_to``, where rows of one 2-D CUDA tensor (a batch's packed token rows, request rows and KV slots, which a
    table write takes as its index and value) are moved as that tensor, once per device, not one copy per row: a
    decode step's writes to two KV families' tables took six copies per replica (IQuest-40B, eight ranks: 42 a step,
    ~3 us of the home stream each)."""
    if isinstance(x, tuple):
        return tuple(_to_rows(v, device) for v in x)
    base = x._base if isinstance(x, torch.Tensor) and not isinstance(x, MirroredTable) else None
    if (base is None or not x.is_cuda or x.device == device or device.type != "cuda" or base.dim() != 2 or x.dim() != 1
            or base.stride(1) != 1 or x.stride(0) != 1):
        return _to(x, device)
    hit = _MOVED.get(device)
    if hit is None or hit[0] is not base or hit[1] != base._version:
        hit = _MOVED[device] = (base, base._version, _move(base, device))
    row, col = divmod(x.storage_offset() - base.storage_offset(), base.stride(0))
    return hit[2][row, col : col + x.shape[0]]


class _PoolView:
    """A device's ``ReqToTokenPool``: the same rows, its own tables."""

    def __init__(self, pool, tables):
        self._pool = pool
        self.tables = tables
        self.req_to_token = tables[0]

    def __getattr__(self, name):
        return getattr(self._pool, name)


class _RunnerView:
    """The runner as a device's attention backend sees it."""

    def __init__(self, runner, device, pool, **own):
        self._runner = runner
        self.device = device
        self.req_to_token_pool = pool
        self.__dict__.update(own)  # what else is the device's own (a tensor-parallel rank: model, KV pool, layout)

    def __getattr__(self, name):
        return getattr(self._runner, name)

    def table_for_window(self, window):
        return self.req_to_token_pool.tables[self._runner.family_of_window(window)]


class _AnyDeviceRMSNorm(RMSNorm):
    """An RMSNorm whose weight is read on the device the state is on."""

    @property
    def weight(self):
        return self._split_weights[self._split.current]


_MODES = ("init_forward_metadata", "init_forward_metadata_capture_cuda_graph", "init_forward_metadata_capture_prefill_graph",
          "init_forward_metadata_capture_mixed_graph", "init_forward_metadata_capture_chunk_graph")


class SplitBackend:
    """The attention backends of all devices behind the one name the runner and the graph
    runner use: per-batch metadata of the home device is set here, a device's own when a
    layer on it first sees the batch (``LayerSplit._view``); graph buffers are sized and
    rewritten on every device."""

    supports_extend_graph = False  # loop-range graphs (speculative verification) are not split

    def __init__(self, backends, split):
        object.__setattr__(self, "backends", backends)
        object.__setattr__(self, "split", split)

    def __getattr__(self, name):
        return getattr(self.backends[0], name)

    def __setattr__(self, name, value):
        for b in self.backends:
            setattr(b, name, value)

    def cuda_graph_fits(self, seq_lens) -> bool:
        return all(b.cuda_graph_fits(seq_lens) for b in self.backends)

    def mixed_graph_fits(self, n: int, seq_lens, prefix: int = 0) -> bool:
        return all(b.mixed_graph_fits(n, seq_lens, prefix) for b in self.backends)

    def chunk_graph_fits(self, seq_lens, *args) -> bool:  # (args: extend_lens, the bucket's tokens)
        return all(b.chunk_graph_fits(seq_lens, *args) for b in self.backends)


def _everywhere(name):
    def call(self, *args, **kwargs):
        # with its device current: a backend's Triton kernels launch on the current device
        for d, b in enumerate(self.backends):
            with self.split._on(d):
                getattr(b, name)(*args, **kwargs)

    return call


def _home_then_views(name):
    def call(self, fb):
        with self.split._on(0):
            getattr(self.backends[0], name)(fb)
        fb._split_mode = name  # what a device's view of fb is initialized with

    return call


for _n in ("init_cuda_graph_state", "init_prefill_graph_state", "init_forward_metadata_replay_cuda_graph",
           "init_forward_metadata_replay_prefill_graph", "init_mixed_graph_state",
           "init_forward_metadata_replay_mixed_graph", "init_chunk_graph_state",
           "init_forward_metadata_replay_chunk_graph"):
    setattr(SplitBackend, _n, _everywhere(_n))
for _n in _MODES:
    setattr(SplitBackend, _n, _home_then_views(_n))


_TRTLLM_LIBS: dict[int, object] = {}  # CUDA device index -> FlashInfer's TRT-LLM-gen attention library for it


def trtllm_per_device(devices: list[torch.device]) -> None:
    """FlashInfer's TRT-LLM-gen attention library keeps the kernels it has loaded in one
    table for the process, and a loaded kernel belongs to the device it was loaded on: on a
    second device its launches fail (``CUDA_ERROR_INVALID_HANDLE``), or give garbage without an
    error (kernels loaded on cuda:1 first, launched on cuda:0). Every device after
    device 0 therefore gets a copy of the library under a name of its own (built once by
    FlashInfer's JIT from the same sources, with its tables private to the copy), and
    FlashInfer's lookups of the library are routed by the current CUDA device."""
    import dataclasses

    import flashinfer.decode as fd
    import flashinfer.prefill as fp
    from flashinfer.jit.attention.modules import gen_trtllm_gen_fmha_module
    from flashinfer.jit.cubin_loader import setup_cubin_loader

    libs = _TRTLLM_LIBS
    if 0 not in libs:
        libs[0] = fd.get_trtllm_gen_fmha_module()
    for dev in devices:
        if dev.type != "cuda" or dev.index in libs:
            continue
        stock = gen_trtllm_gen_fmha_module()
        # its tables are function-local statics: GNU "unique" symbols, one per process whatever
        # library defines them. Without that binding, and bound to itself, a copy has its own.
        spec = dataclasses.replace(
            stock, name=f"fmha_gen_simpleloop2_dev{dev.index}",
            extra_cuda_cflags=[*(stock.extra_cuda_cflags or []), "-Xcompiler", "-fno-gnu-unique"],
            extra_ldflags=[*(stock.extra_ldflags or []), "-Wl,-Bsymbolic"],
        )
        libs[dev.index] = spec.build_and_load()
        for path in spec.get_library_paths():
            setup_cubin_loader(path)
        logger.info("built FlashInfer's TRT-LLM-gen attention library for %s", dev)
    if not getattr(fd, "_simpleloop_per_device", False):

        def by_device():
            return libs.get(torch.cuda.current_device(), libs[0])

        fd.get_trtllm_gen_fmha_module = by_device
        fp.get_trtllm_gen_fmha_module = by_device
        if hasattr(fp, "get_trtllm_gen_prefill_module"):
            fp.get_trtllm_gen_prefill_module = by_device
        fd._simpleloop_per_device = True


class SegmentedGraph:
    """A captured step as a chain of CUDA graphs, one per stretch of the program on one
    device, with the copies that hand the state over between them. Same interface as
    ``torch.cuda.CUDAGraph`` where the graph runner uses it (``replay``, ``pool``)."""

    def __init__(self, split: "LayerSplit"):
        self.split = split
        self.segments: list[list] = []  # [device index, graph, copies after it [(src, dst)]]
        self.mirrors: list[tuple[torch.Tensor, torch.Tensor]] = []  # static inputs, home -> device
        self._mirrored: set = set()
        self._pools: list = [None] * len(split.devices)
        self._open = None

    @contextlib.contextmanager
    def capturing(self, pool=None, stream=None):
        split = self.split
        assert split.capture is None, "nested graph capture"
        if pool is not None:
            self._pools = list(pool)
        self._streams = [stream or split.streams[0], *split.streams[1:]]
        make_blas_handles(split.devices)
        for dev in split.devices:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
        split.capture = self
        split._enter(0)
        self.begin_segment(0)
        try:
            yield self
        finally:
            if self._open is not None:
                self.end_segment()
            split.capture = None
            split._enter(0)

    def begin_segment(self, d: int) -> None:
        graph = torch.cuda.CUDAGraph()
        ctx = torch.cuda.stream(self._streams[d])
        ctx.__enter__()
        if self._pools[d] is None:
            graph.capture_begin(capture_error_mode=CAPTURE_MODE)
        else:
            graph.capture_begin(pool=self._pools[d], capture_error_mode=CAPTURE_MODE)
        self._open = (d, graph, ctx)

    def end_segment(self) -> None:
        d, graph, ctx = self._open
        graph.capture_end()
        ctx.__exit__(None, None, None)
        self._pools[d] = graph.pool()
        self.segments.append([d, graph, []])
        self._open = None

    def pool(self):
        return tuple(self._pools)

    def replay(self) -> None:
        for src, dst in self.mirrors:  # (CUDA to CUDA: queued on both devices' streams)
            dst.copy_(src, non_blocking=True)
        for _d, graph, copies in self.segments:
            graph.replay()
            for src, dst in copies:
                dst.copy_(src, non_blocking=True)


# ------------------------------------------------------------ several devices
class DeviceSet:
    """Several devices of one process behind one runner: a replica of the request tables, an
    attention backend and a view of every batch per device. The base of a layer split and of
    tensor-parallel ranks (``distributed/tensor_parallel.py``)."""

    def __init__(self, devices: list[torch.device]):
        self.devices = devices
        self.capture = None  # the graph being captured (its ``mirrors``: static inputs, home -> device)
        self._cuda = all(d.type == "cuda" for d in devices)
        self.streams = [torch.cuda.Stream(device=d) if d.type == "cuda" else None for d in devices]
        if self._cuda and not self._logical():
            from simpleloop.kernels import gemm

            gemm.share_choices([d.index for d in devices])  # a layer runs the same kernel wherever it lives
        self._static: dict = {}  # (device index, id(home buffer)) -> its mirror on the device

    def _warm_streams(self) -> None:
        """cuBLAS sets up a workspace per stream at first use: before a capture on it."""
        for d, s in zip(self.devices, self.streams):
            if s is not None:
                with torch.cuda.device(d), torch.cuda.stream(s):
                    for dt in (torch.bfloat16, torch.float32):
                        a = torch.ones(4, 4, dtype=dt, device=d)
                        torch.mm(a, a)

    def _logical(self) -> bool:
        """Devices that are one device (tests: two splits of the CPU, or of one GPU)."""
        return len({str(d) for d in self.devices}) < len(self.devices)

    @contextlib.contextmanager
    def _on(self, d: int):
        if self.devices[d].type == "cuda":
            with torch.cuda.device(self.devices[d]):
                yield
        else:
            yield

    # ------------------------------------------------------------ resources
    def replicate_tables(self, pool) -> None:
        """A replica of every ``req_to_token`` table on every other device, written through."""
        plain = list(pool.tables)
        self.pools = [_PoolView(pool, plain)]
        replicas = [[] for _ in plain]
        for dev in self.devices[1:]:
            tables = [torch.zeros_like(t, device=dev) for t in plain]
            self.pools.append(_PoolView(pool, tables))
            for g, t in enumerate(tables):
                replicas[g].append(t)
        mirrored = []
        for t, reps in zip(plain, replicas):
            m = t.as_subclass(MirroredTable)
            m.__dict__["_plain"] = t
            m.__dict__["_replicas"] = reps
            mirrored.append(m)
        pool.tables = mirrored
        pool.req_to_token = mirrored[0]

    def create_backends(self, runner, name: str, own=None) -> SplitBackend:
        """An attention backend per device; ``own(d)``: what the runner's view for device ``d``
        holds of its own besides the tables."""
        from simpleloop.attention.base import create_attention_backend

        if name == "trtllm" and len({str(d) for d in self.devices}) > 1:
            trtllm_per_device(self.devices)
        backends = []
        for d, dev in enumerate(self.devices):
            with self._on(d):
                backends.append(create_attention_backend(name, _RunnerView(runner, dev, self.pools[d], **(own(d) if own else {}))))
        self.backends = backends
        return SplitBackend(backends, self)

    # ---------------------------------------------------------------- views
    def _local(self, t: torch.Tensor | None, d: int) -> torch.Tensor | None:
        """An index tensor of the batch on device ``d``: a copy, or during a capture the
        device's mirror of the static buffer it is a view of."""
        if t is None:
            return None
        dev = self.devices[d]
        cap = self.capture
        if cap is None:
            return t if t.device == dev and not self._logical() else _move(t, dev, copy=self._logical())
        base = t._base if t._base is not None else t
        assert t.dim() == 1 and t.storage_offset() == base.storage_offset(), "static graph inputs are prefixes of their buffers"
        key = (d, id(base))
        if key not in self._static:
            self._static[key] = (base, torch.zeros_like(base, device=dev))
        mirror = self._static[key][1][: t.shape[0]]
        mirror.copy_(t)
        if (key, t.shape[0]) not in cap._mirrored:
            cap._mirrored.add((key, t.shape[0]))
            cap.mirrors.append((t, mirror))
        return mirror

    def _view_fields(self, fb: ForwardBatch, d: int) -> dict:
        """What device ``d``'s view of a batch holds besides its index tensors, tables and backend."""
        return {}

    def _view(self, fb: ForwardBatch, d: int) -> ForwardBatch:
        """``fb`` as a layer on device ``d`` sees it."""
        fields = dict(
            forward_mode=fb.forward_mode,
            input_ids=fb.input_ids,  # (a layer split reads them at the embeddings only, at home)
            positions=self._local(fb.positions, d),
            out_cache_loc=self._local(fb.out_cache_loc, d),
            req_pool_indices=fb.req_pool_indices,
            seq_lens=fb.seq_lens,
            extend_lens=fb.extend_lens,
            num_loops=fb.num_loops,
            req_to_token_pool=self.pools[d],
            kv_pool=fb.kv_pool,
            attn_backend=self.backends[d],
            cache_layout=fb.cache_layout,
            logits_mode=fb.logits_mode,
            token_rows=self._local(fb.token_rows, d),
            out_cache_locs=None if fb.out_cache_locs is None else [self._local(x, d) for x in fb.out_cache_locs],
            kv_map=fb.kv_map,
            mixed_split=fb.mixed_split,
            sparse_rows=fb.sparse_rows,
        )
        fields.update(self._view_fields(fb, d))
        view = ForwardBatch(**fields)
        with self._on(d):
            getattr(self.backends[d], getattr(fb, "_split_mode", _MODES[0]))(view)
        fb.scratch.setdefault("split_views", {})[d] = view
        return view

    def view(self, fb: ForwardBatch, d: int) -> ForwardBatch:
        """Device ``d``'s view of ``fb``, made once per batch (device 0 sees ``fb`` itself)."""
        if d == 0:
            return fb
        return fb.scratch.get("split_views", {}).get(d) or self._view(fb, d)


# ------------------------------------------------------------------- the split
class LayerSplit(DeviceSet):
    """Devices, the layer -> device map, and everything a forward needs to cross them."""

    def __init__(self, devices: list[torch.device], ranges: list[tuple[int, int]] | None = None):
        super().__init__(devices)
        self.ranges = ranges
        self.layer_device: list[int] = []
        self.current = 0  # index of the device the state is on
        # A device's stream: its segments are captured on it, and on the devices after the first
        # everything else runs on it too (the graph runner warms up and captures the first
        # device's work on its own stream), so that what a stream sets up lazily (cuBLAS's
        # workspace) exists before a capture.
        for d, s in zip(devices[1:], self.streams[1:]):
            if s is not None:
                torch.cuda.set_stream(s)  # (this also makes the stream's device the current one)
        if devices[0].type == "cuda":
            torch.cuda.set_device(devices[0])
        self._warm_streams()
        self.hops = 0  # state hand-overs of eager forwards (tests, statistics)

    @classmethod
    def from_args(cls, args) -> "LayerSplit":
        devices, ranges = parse_device_map(args.device_map)
        if args.speculative_algorithm in ("lflash", "lflash_single"):
            raise NotImplementedError("LFlash with a layer split: the drafter's pass and loop-range graphs are single-device")
        return cls(devices, ranges)

    # --------------------------------------------------------------- placing
    def plan(self, runner, model) -> None:
        """Choose each layer's device: the given ranges, or the balanced split."""
        layers, _ = find_layers(model)
        n = len(layers)
        name = type(model).__name__
        if not supports_layer_split(model):
            raise NotImplementedError(f"{name} does not support a layer split (see distributed/layer_split.py)")
        if self.ranges is not None:
            flat = [i for a, b in self.ranges for i in range(a, b + 1)]
            if flat != list(range(n)):
                raise ValueError(f"device_map ranges {self.ranges} do not cover layers 0..{n - 1} in order")
            counts = [b - a + 1 for a, b in self.ranges]
            self.planned_tokens = None
        else:
            counts, self.planned_tokens = self._balanced(runner, model)
        self.layer_device = [d for d, c in enumerate(counts) for _ in range(c)]
        self.counts = counts

    def _balanced(self, runner, model):
        args = runner.args
        size = torch.empty((), dtype=runner.dtype).element_size()
        from simpleloop.loop.cache_layout import kv_families

        fams = kv_families(model.cache_layout, windowed=not args.disable_windowed_kv)
        fp = footprint(model, fams, model.cache_layout, size)
        # rows of the windowed families at their default size (ModelRunner._kv_capacity's rule)
        page = args.page_size or 1
        spec = args.speculative_num_draft_tokens if args.speculative_algorithm else 0
        chunk = engine_chunk_size(args.chunked_prefill_size, len(fams) > 1, self.devices[0])
        rows = _windowed_rows(fams, args.max_running_requests, page, chunk, spec)
        budgets = None
        if self._cuda:
            budgets = [float(torch.cuda.mem_get_info(d)[0]) for d in self.devices]
        return balance_layers(fp.weights, fp.kv[0], [0] * len(fp.weights), fp.home, budgets, len(self.devices),
                              frac=args.mem_fraction_static, tokens=args.max_total_tokens,
                              windowed=list(zip(rows, fp.kv[1:])))

    def place(self, model: nn.Module) -> None:
        """Give every parameter and buffer its device. Parameters are re-created empty
        (the model was built on the CPU and its weights are loaded next: strict loading
        fills every one); buffers keep their values."""
        layers, siblings = find_layers(model)
        owner: dict[int, int] = {}
        for i, layer in enumerate(layers):
            for m in [layer, *(s[i] for s in siblings)]:
                for sub in m.modules():
                    owner[id(sub)] = self.layer_device[i]
        for m in model.modules():
            dev = self.devices[owner.get(id(m), 0)]
            for p in m._parameters.values():
                if p is not None and p.device != dev:
                    p.data = torch.empty(p.shape, dtype=p.dtype, device=dev)
            for key, b in m._buffers.items():
                if b is not None and b.device != dev:
                    m._buffers[key] = b.to(dev)
        self._owner = owner

    def slot_devices(self, layout) -> tuple[list[torch.device], list[torch.device]]:
        """The device of every KV slot and of every state slot: its layer's."""
        kv = [self.devices[0]] * layout.num_slots
        for layer, _loop, slot in layout.visits():
            kv[slot] = self.devices[self.layer_device[layer]]
        state = [self.devices[0]] * len(layout.state_slots)
        for (layer, _loop, _kind), slot in layout._state_visits.items():
            state[slot] = self.devices[self.layer_device[layer]]
        return kv, state

    # ------------------------------------------------------------- capacity
    def kv_capacity(self, runner) -> list[int]:
        """Rows per KV family (``ModelRunner._kv_capacity`` with a budget per device): a
        family's rows exist on every device that holds one of its slots, so the smallest
        device capacity decides."""
        args, fams, layout = runner.args, runner.families, runner.cache_layout
        size = torch.empty((), dtype=runner.dtype).element_size()
        kv_dev, state_dev = self.slot_devices(layout)
        per = []  # [family][device] bytes per row
        for f in fams:
            row = [0] * len(self.devices)
            for s in f.kv_slots:
                row[self.devices.index(kv_dev[s])] += layout.slots[s].bytes_per_token(size)
            for s in f.state_slots:
                row[self.devices.index(state_dev[s])] += layout.state_slots[s].bytes_per_token(size)
            per.append(row)
        budgets = None
        if args.max_total_tokens is not None:
            n0 = args.max_total_tokens
        elif not self._cuda:
            n0 = 16384
        else:
            from simpleloop.model_executor.model_runner import table_excess_bytes

            # (the request tables are on every device: what a context past their margin adds comes out of each budget)
            extra = table_excess_bytes(args, runner.max_context_len, len(fams))
            budgets = [torch.cuda.mem_get_info(d)[0] * args.mem_fraction_static - extra for d in self.devices]
        chunk = engine_chunk_size(args.chunked_prefill_size, len(fams) > 1, self.devices[0])
        least = [runner.least_window_rows(g, chunk) for g in range(1, len(fams))]
        if len(fams) == 1:
            rows = []
        elif args.windowed_kv_ratio is not None:
            r = args.windowed_kv_ratio
            if budgets is not None:
                n0 = min(int(b // (per[0][d] + r * sum(p[d] for p in per[1:]))) for d, b in enumerate(budgets)
                         if per[0][d] or any(p[d] for p in per[1:]))
            rows = [int(r * n0) for _ in fams[1:]]
        else:
            spec = args.speculative_num_draft_tokens if args.speculative_algorithm else 0
            reqs = args.max_running_requests
            rows = [reqs * (f.window + 2 * p + spec) + 2 * runner.forward_rows(g, chunk, reqs) + p
                    for g, (f, p) in enumerate(zip(fams[1:], runner.family_page_sizes[1:]), start=1)]
            if budgets is not None:
                from simpleloop.model_executor.model_runner import WINDOW_POOL_MAX_FRACTION

                scale = 1.0
                for d, b in enumerate(budgets):
                    win = sum(n * p[d] for n, p in zip(rows, per[1:]))
                    if win > WINDOW_POOL_MAX_FRACTION * b:
                        scale = min(scale, WINDOW_POOL_MAX_FRACTION * b / win)
                rows = [int(n * scale) for n in rows]
        short = any(n < m for n, m in zip(rows, least))
        rows = [max(n, m) for n, m in zip(rows, least)]
        if budgets is not None and (len(fams) == 1 or args.windowed_kv_ratio is None or short):
            from simpleloop.model_executor.model_runner import share_kv_budget

            n0 = share_kv_budget(rows, per, budgets)  # (the one-device rule on every device: the smallest decides)
            if n0 is None:
                n0 = args.max_running_requests * runner.max_context_len
        n0 = max(n0, 1024) if budgets is not None else n0
        self.kv_bytes_per_token = [sum(p[d] for p in per[:1]) for d in range(len(self.devices))]
        return [n0] + [min(n, n0) for n in rows]

    def install(self, model: nn.Module) -> None:
        """Hooks on the layers, wrappers on the stage methods, norm weights on every device."""
        layers, _ = find_layers(model)
        for i, layer in enumerate(layers):
            layer.register_forward_pre_hook(self._layer_hook(self.layer_device[i]), with_kwargs=True)
        self._norms = [m for m in model.modules() if isinstance(m, RMSNorm)]
        for m in self._norms:
            m.__class__ = _AnyDeviceRMSNorm
            m._split = self
        self.refresh_norms()
        for name in ("load_weights", "init_dummy_weights"):
            setattr(model, name, self._then_refresh(getattr(model, name)))
        embed, logits = model.embed, model.compute_logits

        def embed_home(input_ids, fb):
            if self.current != 0:
                self._switch(0, [])
            self._enter(0)
            return embed(input_ids, fb)

        def logits_home(hidden):
            (hidden,), _ = self._switch(0, [hidden])
            return logits(hidden)

        model.embed, model.compute_logits = embed_home, logits_home
        for name in ("prelude", "loop_step", "coda"):
            setattr(model, name, self._together(getattr(model, name)))

    def refresh_norms(self) -> None:
        """Copy every norm's weight to its replicas, in place once they exist: captured graphs
        read the replicas where they are."""
        for m in self._norms:
            w = m._parameters["weight"]
            home = self._owner.get(id(m), 0)
            if getattr(m, "_split_weights", None) is None:
                m._split_weights = [w if i == home else w.detach().to(dev, copy=True) for i, dev in enumerate(self.devices)]
            else:
                for i, rep in enumerate(m._split_weights):
                    if i != home:
                        rep.copy_(w.detach())

    def _then_refresh(self, fn):
        def call(*args, **kwargs):
            out = fn(*args, **kwargs)
            self.refresh_norms()
            return out

        return call

    def _together(self, stage):
        """A stage entered with its state on one device: tensors left elsewhere (carried
        through earlier stages unchanged) join the flowing state."""

        def call(state, *args, **kwargs):
            keys = list(state)
            dev = self.devices[self.current]
            if any(state[k].device != dev for k in keys):
                moved, _ = self._switch(self.current, [state[k] for k in keys])
                state = dict(zip(keys, moved))
            return stage(state, *args, **kwargs)

        return call

    # ---------------------------------------------------------------- crossing
    def _enter(self, d: int) -> None:
        """The state is on device ``d`` from here on, and so is the current CUDA device: Triton
        launches on the current device whatever device its tensors are on."""
        self.current = d
        if self.devices[d].type == "cuda" and torch.cuda.current_device() != self.devices[d].index:
            torch.cuda.set_device(self.devices[d])

    def _layer_hook(self, d: int):
        def hook(_module, args, kwargs):
            fb = next((a for a in (*args, *kwargs.values()) if isinstance(a, ForwardBatch)), None)
            if fb is None:
                raise NotImplementedError("layer split: a layer was called without its batch (drafter passes are single-device)")
            tensors = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor) and a is not fb.positions]
            moved, view = self._switch(d, tensors, fb)
            swap = {id(t): m for t, m in zip(tensors, moved)}
            swap[id(fb)] = view
            swap[id(fb.positions)] = view.positions
            return tuple(swap.get(id(a), a) for a in args), {k: swap.get(id(v), v) for k, v in kwargs.items()}

        return hook

    def _switch(self, d: int, tensors: list[torch.Tensor], fb: ForwardBatch | None = None):
        """Bring ``tensors`` (and the state's place) to device ``d``; with ``fb``, also return
        its view on that device. During a capture the open segment ends before anything is
        copied or planned and the next one begins after."""
        dev = self.devices[d]
        view = None if fb is None else (fb if d == 0 else fb.scratch.get("split_views", {}).get(d))
        if d == self.current and (fb is None or view is not None) and all(t.device == dev for t in tensors):
            return tensors, view
        cap = self.capture
        if cap is not None and cap._open is not None:
            cap.end_segment()
        self._enter(d)
        if fb is not None and view is None:
            view = self._view(fb, d)
        out = [self._copy(t, d) for t in tensors]
        if cap is not None:
            cap.begin_segment(d)
        return out, view

    def _copy(self, t: torch.Tensor, d: int) -> torch.Tensor:
        dev = self.devices[d]
        if t.device == dev:
            return t
        cap = self.capture
        if cap is None:
            self.hops += 1
            return _move(t, dev)
        dst = torch.empty(t.shape, dtype=t.dtype, device=dev)  # lives with the graph, outside its pools
        dst.copy_(t)
        cap.segments[-1][2].append((t, dst))
        return dst

    def home(self, t: torch.Tensor) -> torch.Tensor:
        """``t`` on the home device (during a capture: the hand-over is part of the graph)."""
        (t,), _ = self._switch(0, [t])
        return t

    # ----------------------------------------------------------------- graphs
    def new_graph(self) -> SegmentedGraph:
        return SegmentedGraph(self)

    def describe(self) -> str:
        parts = []
        first = 0
        for d, c in enumerate(self.counts):
            parts.append(f"{self.devices[d]}: layers {first}-{first + c - 1}")
            first += c
        return "; ".join(parts)


# ------------------------------------------------------------ capacity planning
def engine_chunk_size(value: int | None, windowed: bool, device: torch.device | None = None) -> int:
    """The prefill chunk (``chunked_prefill_size``) the engine will use: ``value``, else
    ``ServerArgs``' default, else what the engine resolves for this KV layout and device when
    the default leaves it open (``model_runner.resolve_chunked_prefill_size`` where the tree
    has it). Windowed KV families are sized for two chunks of rows, so it decides how much
    the full-attention pool keeps."""
    if value is not None:
        return int(value)
    from simpleloop.config.server_args import ServerArgs

    default = ServerArgs.__dataclass_fields__["chunked_prefill_size"].default
    if default is not None:
        return int(default)
    try:
        from simpleloop.model_executor.model_runner import resolve_chunked_prefill_size
    except ImportError:
        return 8192
    return resolve_chunked_prefill_size(None, device or torch.device("cpu"), windowed=windowed)


def _windowed_rows(fams, requests: int, page_size: int, chunk: int, spec: int = 0) -> list[int]:
    """Rows per windowed family (``ModelRunner._kv_capacity``'s rule): every running request
    at a full window and its drafts, a prefill chunk in flight and one more for the prefix
    cache's copies."""
    return [requests * (f.window + 2 * page_size + spec) + 2 * chunk + page_size for f in fams[1:]]


def plan_capacity(hf_config, *, requests: int, length: int, device_bytes: float, dtype: torch.dtype = torch.bfloat16,
                  num_loops: int | None = None, kv_policy: str | None = None, mem_fraction: float = 0.85,
                  page_size: int = 1, chunked_prefill_size: int | None = None, max_devices: int = 16,
                  tp_sizes: tuple[int, ...] = (2, 4), model_dir: str | None = None) -> dict:
    """How many devices of ``device_bytes`` free memory a model needs for ``requests``
    concurrent requests of ``length`` tokens (prompt + output) each, from its config alone.

    The model is built on the CPU with empty parameters (no weights are read), which gives
    the bytes of every layer and the K/V bytes per token of its KV layout; weights a model sets
    at load instead of holding them as parameters (Inkling 2's experts) are added from
    ``extra_weight_bytes``, which may read the tensor headers in ``model_dir``. Devices are then
    added until the balanced layer split (``balance_layers``, the engine's rule) holds every
    request's KV rows: ``requests`` x ``length`` rounded up to whole pages of ``page_size`` (a
    request holds whole pages; no prefix is assumed shared), against a pool counted in whole
    pages. A model the engine does not split (``supports_layer_split``) gets the one-device row
    only. Windowed KV families are sized as the engine sizes them for
    ``max_running_requests = requests`` and the prefill chunk the engine will use
    (``engine_chunk_size``). For tensor parallelism, rank 0's replica is built for every size in
    ``tp_sizes`` (its share of heads and columns, its K/V heads) and the one-device rule is
    applied to it. Returns the footprint, one row per device count of the split, and one per
    tensor-parallel size."""
    from simpleloop.distributed import parallel_state
    from simpleloop.loop.cache_layout import kv_families
    from simpleloop.loop.spec import LoopRuntime
    from simpleloop.models.registry import get_model_class

    model_cls = get_model_class(hf_config.get("architectures"))
    spec = model_cls.get_loop_spec(hf_config)
    loops = spec.check_loops(num_loops or spec.default_loops)
    policy = spec.check_kv_policy(kv_policy or spec.default_kv_policy)
    size = torch.empty((), dtype=dtype).element_size()

    def build(rank_of=None):
        prev = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            with torch.device("cpu"), (parallel_state.building_rank(0, rank_of) if rank_of else contextlib.nullcontext()):
                return model_cls(hf_config, LoopRuntime(max_loops=loops, kv_policy=policy))
        finally:
            torch.set_default_dtype(prev)

    model = build()
    split = supports_layer_split(model_cls)
    fams = kv_families(model.cache_layout)
    windowed = len(fams) > 1
    chunk = engine_chunk_size(chunked_prefill_size, windowed)
    fp = footprint(model, fams, model.cache_layout, size, per_layer=split)
    extra = model.extra_weight_bytes(model_dir)
    fp.home += extra  # (with the first device's: the models that have such weights are not split)
    rows = _windowed_rows(fams, requests, page_size, chunk)
    windowed = list(zip(rows, fp.kv[1:]))
    # KV rows the requests hold: whole pages each (the allocator hands out pages, a request's are its own), and a
    # pool of whole pages (``PagedTokenToKVPoolAllocator``: the rows past the last whole page are never used)
    page = max(1, page_size)
    need = requests * -(-length // page) * page
    tried, answer = [], None
    for d in range(1, max_devices + 1):
        if d > len(fp.weights):
            break
        try:
            counts, tokens = balance_layers(fp.weights, fp.kv[0], [0] * len(fp.weights), fp.home, [float(device_bytes)] * d,
                                            d, frac=mem_fraction, windowed=windowed)
        except RuntimeError:  # the weights alone do not fit
            tried.append({"devices": d, "layers": None, "tokens": 0, "fits": False})
            continue
        tokens = int(tokens) // page * page
        tried.append({"devices": d, "layers": counts if split else None, "tokens": tokens, "fits": True})
        if tokens >= need:
            answer = d
            break

    from simpleloop.distributed.tensor_parallel import TP_MODELS

    tp_rows = []
    for d in tp_sizes:
        if model_cls.__name__ not in TP_MODELS and not getattr(model_cls, "supports_tensor_parallel", False):
            tp_rows.append({"tp_size": d, "error": f"{model_cls.__name__} does not support tensor parallelism"})
            continue
        try:
            rank = build(d)
        except ValueError as e:  # heads that cannot be shared out
            tp_rows.append({"tp_size": d, "error": str(e)})
            continue
        rfp = footprint(rank, kv_families(rank.cache_layout), rank.cache_layout, size, per_layer=False)
        weights, kv, pers = rfp.total_weights + rank.extra_weight_bytes(model_dir), sum(rfp.kv[0]), [sum(per) for per in rfp.kv[1:]]
        tokens, win = 0, sum(r * b for r, b in zip(rows, pers))
        if device_bytes > weights:  # the one-device rule (ModelRunner._kv_capacity): the cap, then the shared budget
            from simpleloop.model_executor.model_runner import WINDOW_POOL_MAX_FRACTION, share_kv_budget

            budget = (device_bytes - weights) * mem_fraction
            r = rows if win <= WINDOW_POOL_MAX_FRACTION * budget else [
                int(n * WINDOW_POOL_MAX_FRACTION * budget / win) for n in rows]
            tokens = max(0, share_kv_budget(r, [[kv]] + [[b] for b in pers], [budget])) // page * page
            win = sum(min(n, tokens) * b for n, b in zip(r, pers))
        tp_rows.append({"tp_size": d, "weight_bytes": weights, "kv_bytes_per_token": kv, "windowed_bytes": win,
                        "tokens": tokens, "enough": tokens >= need})
    return {
        "model": model_cls.__name__, "layers": len(fp.weights) if split else n_layers(model.cache_layout),
        "loops": loops, "kv_policy": policy, "layer_split": split,
        "weight_bytes": fp.total_weights, "home_bytes": fp.home, "extra_weight_bytes": extra,
        "kv_bytes_per_token": sum(fp.kv[0]), "kv_slots": model.cache_layout.num_slots,
        "chunked_prefill_size": chunk if windowed else None,
        "windowed": [{"window": f.window, "rows": r, "bytes_per_row": sum(per)} for f, r, per in zip(fams[1:], rows, fp.kv[1:])],
        "tokens_needed": requests * length, "page_size": page, "rows_needed": need,
        "devices": answer, "tried": tried, "tensor_parallel": tp_rows,
    }
