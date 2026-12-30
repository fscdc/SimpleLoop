"""Optional adapter for facebookresearch/loopmap's single-scene PyTorch model.

The adapter's results equal LoopMap's own loop (``LoopMapper.loop``) bit for bit in each of LoopMap's schedules.
It differs from that loop only in what it skips or computes once:

- A pass that cannot be the endpoint keeps none of the dense cached layers that the geometry heads read. In
  LoopMap's memory-efficient and accelerated schedules this is LoopMap's own rule (``retained_outputs``). In the
  standard PyTorch schedule the adapter runs the aggregator itself and skips their concatenation.
- The standard schedule computes the patch RoPE once per call. It also casts the aggregator's linear weights to
  the autocast dtype once and keeps them per model (``clear_cache`` frees them). LoopMap's autocast region has its
  cast cache off, so it casts every weight again in every pass.
- With ``cuda_graph=True``, the standard schedule replays CUDA graphs: one for the image encoding, one for each
  pass and one for the geometry heads. So does the accelerated schedule when its global attention is dense; its
  graphs record LoopMap's own accelerated encoding and passes. A graph that does not reproduce its eager warm-up
  run bit for bit runs eagerly instead.
"""

from __future__ import annotations

import copy
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.utils import device as device_utils

# The PR's original base predates the shared graph capture policy.
CAPTURE_MODE = getattr(device_utils, "CAPTURE_MODE", "thread_local")

if TYPE_CHECKING:
    from loopmap import LoopMap, Reconstruction
    from loopmap.models.adaptive_stopping import AdaptiveStopping
    from loopmap.models.loopmap import LatentReplayInputs

# Tests set this to run the CUDA-graph bookkeeping on CPU, where a replay runs the pass again eagerly.
_EAGER_GRAPHS_FOR_TESTS = False

# The aggregator attributes that the standard schedule uses (those of the tested LoopMap revision)
_AGGREGATOR_ATTRIBUTES = ("_run_frame_block", "_run_inter_frame_attention_block", "patch_rope",
                          "cached_layer_indices", "depth")

# The free device memory, in bytes per element of a scene's image tokens (views x tokens x channels), that a pass of
# the accelerated schedule needs to replay its CUDA graph. At each global block LoopMap reads the free memory again
# and attends densely in one tile only above a threshold (at most 33 bytes per element at the tested revision); the
# rest covers what the pass itself has allocated by then (its kept layers are 32 bytes per element in FP32).
_ACCELERATED_FREE_BYTES_PER_ELEMENT = 192


def _loopmap_module():
    """The module whose ``device_compute_dtype`` LoopMap's own refinement step reads."""
    import loopmap.models.loopmap as module

    return module


class _CastLinear(nn.Module):
    """A linear layer whose weight and (masked) bias are cast once to ``dtype``.

    Under autocast, ``F.linear`` casts its arguments to the autocast dtype on every call (``Tensor.to``, round to
    nearest even). Given arguments that are already in that dtype, it computes the same product.
    """

    def __init__(self, linear: nn.Linear, dtype: torch.dtype) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        bias = linear.bias
        mask = getattr(linear, "bias_mask", None)  # LoopMap's LinearKMaskedBias
        if bias is not None and mask is not None:
            bias = bias * mask.to(bias.dtype)
        self.weight = linear.weight.detach().to(dtype)
        self.bias = None if bias is None else bias.detach().to(dtype)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias)


def _with_cast_linears(module: nn.Module, dtype: torch.dtype) -> nn.Module:
    """A copy of ``module`` that shares its parameters and buffers, except that each ``nn.Linear`` in it is a
    ``_CastLinear``. ``module`` itself is not changed."""
    if isinstance(module, nn.Linear):
        return _CastLinear(module, dtype)
    clone = copy.copy(module)
    clone.__dict__["_modules"] = {
        name: None if child is None else _with_cast_linears(child, dtype)
        for name, child in module._modules.items()
    }
    return clone


def _version(tensor: torch.Tensor) -> int:
    # An inference tensor has no version counter. Asking first is much faster than catching the error that reading
    # it raises: LoopMap's accelerated schedule keeps hundreds of inference tensors (its BF16 weight copies).
    return -1 if tensor.is_inference() else tensor._version


def _signature(model: LoopMap) -> tuple:
    """Every parameter and buffer of the model, by storage and version. The cached aggregator copies some of them
    and the CUDA graphs read them where they are, so an in-place update or a replaced tensor rebuilds both. (Walking
    the modules is faster than ``Module.parameters``.)"""
    return tuple((tensor.data_ptr(), _version(tensor)) for module in model.modules()
                 for tensors in (module._parameters, module._buffers) for tensor in tensors.values()
                 if tensor is not None)


def _standard_schedule(model: LoopMap) -> bool:
    """LoopMap's standard PyTorch schedule (neither memory-efficient nor accelerated), with the aggregator
    attributes that the adapter uses. Otherwise each pass is ``refine_latent_once``."""
    return (model.memory_efficient_inference is None and model.accelerated_inference is None
            and hasattr(model, "_fuse_tokens")
            and all(hasattr(model.aggregator, name) for name in _AGGREGATOR_ATTRIBUTES))


def _accelerated_graph_schedule(model: LoopMap, images: torch.Tensor) -> bool:
    """LoopMap's accelerated schedule in the form the adapter graphs (that of the tested revision): one device, no
    memory-efficient chunking or offload, and dense global attention for these images' tokens. LoopMap's sparse
    attention keeps state across passes and reads tensor values on the host."""
    config = model.accelerated_inference
    if (config is None or model.memory_efficient_inference is not None
            or model.sequence_parallel_inference is not None or not hasattr(model, "_accelerated_session")):
        return False
    try:
        from loopmap.models.accelerated.schedule import _free_vram_bytes  # noqa: F401 (read by _AcceleratedPass)
    except ImportError:
        return False
    patches = (images.shape[-2] // model.patch_size) * (images.shape[-1] // model.patch_size)
    tokens = images.shape[0] * images.shape[1] * (model.patch_token_start + patches)
    return tokens <= getattr(config, "dense_token_threshold", 0)


def _aggregate(aggregator: nn.Module, tokens: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor],
               keep: bool) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """``Aggregator.forward`` with the patch RoPE ``rope`` passed in, building the concatenated cached layers only
    when ``keep``. Also returns the final tokens, the next latent state: the values of the final cached layer's
    second half."""
    batch_size, num_frames, num_tokens, embed_dim = tokens.shape
    tokens = tokens.reshape(batch_size * num_frames, num_tokens, embed_dim)
    outputs: list[torch.Tensor | None] = [None] * aggregator.depth
    for block_idx in range(aggregator.depth):
        tokens, frame_tokens = aggregator._run_frame_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, rope)
        tokens = aggregator._run_inter_frame_attention_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx)
        if keep and block_idx in aggregator.cached_layer_indices:
            outputs[block_idx] = torch.cat([frame_tokens, tokens], dim=-1)
    return outputs, tokens


def _standard_pass(model: LoopMap, aggregator: nn.Module, original_tokens: torch.Tensor,
                   latent: torch.Tensor | None, rope: tuple[torch.Tensor, torch.Tensor], keep: bool,
                   autocast_dtype: torch.dtype | None) -> tuple[list[torch.Tensor | None], torch.Tensor]:
    """``LoopMap.refine_latent_once`` in the standard schedule: the same operations in the same autocast regions.
    ``autocast_dtype``: LoopMap's ``device_compute_dtype`` of the device (None: no autocast)."""
    device = original_tokens.device
    aggregator_input = original_tokens
    if latent is not None:
        with torch.autocast(device_type=device.type, enabled=False):
            aggregator_input = model._fuse_tokens(original_tokens.float(), latent.float())
    with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.bfloat16,
                        enabled=autocast_dtype is not None, cache_enabled=False):
        return _aggregate(aggregator, aggregator_input, rope, keep)


def _tensors(value: torch.Tensor | list | tuple | None) -> list[torch.Tensor]:
    """The tensors that a captured function returned: none, one, or those of a list or tuple."""
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [value]
    return [tensor for tensor in value if tensor is not None]


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors hold the same bits, NaN payloads included."""
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    as_int = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.view(as_int), b.view(as_int))


class _StandardPass:
    """The standard schedule's pass (``_standard_pass``) with the adapter's cast aggregator and the shape's RoPE."""

    def __init__(self, aggregator: nn.Module, rope: tuple[torch.Tensor, torch.Tensor],
                 autocast_dtype: torch.dtype | None) -> None:
        self.aggregator = aggregator
        self.rope = rope
        self.autocast_dtype = autocast_dtype

    def __call__(self, model: LoopMap, images: torch.Tensor, tokens: torch.Tensor, latent: torch.Tensor | None,
                 keep: bool) -> tuple[list[torch.Tensor | None], torch.Tensor]:
        return _standard_pass(model, self.aggregator, tokens, latent, self.rope, keep, self.autocast_dtype)

    def replayable(self, model: LoopMap, tokens: torch.Tensor) -> bool:
        return True

    def begin(self, model: LoopMap) -> None:
        return None

    def end(self, model: LoopMap, first: bool, state: None) -> None:
        pass


class _AcceleratedPass:
    """LoopMap's accelerated pass (``refine_latent_once``) on the graphs' buffers.

    Within a pass, LoopMap reads the free device memory at every global block to choose dense attention in one tile,
    and its session counts the passes for the warm start of its sparse attention. A graph keeps the choices of its
    capture, so it replays only while LoopMap's check passes with room to spare (``replayable``); any other pass runs
    LoopMap's eager code. The session advances as LoopMap advances it, however the pass ran.
    """

    def __init__(self, model: LoopMap) -> None:
        from loopmap.models.loopmap import LatentReplayInputs

        self.config = model.accelerated_inference
        self.inputs = LatentReplayInputs

    def __call__(self, model: LoopMap, images: torch.Tensor, tokens: torch.Tensor, latent: torch.Tensor | None,
                 keep: bool) -> tuple[list[torch.Tensor | None], torch.Tensor]:
        outputs, _, latent = model.refine_latent_once(images, self.inputs(original_tokens=tokens), latent,
                                                      retained_outputs="dense" if keep else "none")
        return outputs, latent

    def replayable(self, model: LoopMap, tokens: torch.Tensor) -> bool:
        from loopmap.models.accelerated.schedule import _free_vram_bytes

        return (model.accelerated_inference == self.config and model.memory_efficient_inference is None
                and model.sequence_parallel_inference is None
                and _free_vram_bytes(tokens.device, self.config)
                >= _ACCELERATED_FREE_BYTES_PER_ELEMENT * tokens[0].numel())

    def begin(self, model: LoopMap) -> int:
        return model._accelerated_session.step

    def end(self, model: LoopMap, first: bool, step: int) -> None:
        session = model._accelerated_session
        if first:
            session.reset()
        session.step = 1 if first else step + 1


class _Replay:
    """A captured function: ``run()`` runs it again, writing ``outputs`` (what it returned) and the buffers it writes.
    ``graphed``: a CUDA graph runs it (on CPU in tests: it passed the graph's check). Otherwise it runs eagerly and
    its results are copied into ``outputs``."""

    __slots__ = ("run", "outputs", "graphed")

    def __init__(self, run: Callable[[], None], outputs: object, graphed: bool) -> None:
        self.run = run
        self.outputs = outputs
        self.graphed = graphed


class _SceneGraphs:
    """CUDA graphs of one schedule for one input shape: the image encoding, the passes and the heads.

    A scene's images are copied into ``images``, and the encoding graph writes the scene's tokens ``x_0`` into
    ``tokens``. Pass k writes its latent state into ``latents[(k - 1) % 2]``, and pass k + 1 reads it there, so the
    state that the stopping rule compares stays valid for one more pass. There is one pass graph per (first pass,
    latent slot read, cached layers kept), and one head graph per pass graph that keeps the cached layers: it reads
    them where that pass graph leaves them. These buffers are allocated outside the memory pool that the graphs
    share. A replay may overwrite what another graph of the pool returned, so each replay's results are read before
    the next replay: a pass reads only the tokens and a latent slot, the heads read the cached layers of the pass
    replayed just before them, and ``decode`` returns copies of the heads' results.

    A graph is kept only if its first replay reproduces an eager warm-up run bit for bit (``_capture``); otherwise
    the function runs eagerly into the same tensors. A pass that the schedule's ``replayable`` declines runs eagerly
    on these buffers, and so do the heads after it.
    """

    def __init__(self, key: tuple, pass_: _StandardPass | _AcceleratedPass, images: torch.Tensor) -> None:
        self.key = key
        self.pass_ = pass_
        self.images = torch.empty_like(images)
        # The tokens have the encoder's shape and dtype: their buffers are allocated at the first encoding
        self.tokens: torch.Tensor | None = None
        self.latents: tuple[torch.Tensor, torch.Tensor] | None = None
        self.pool = torch.cuda.graph_pool_handle() if images.is_cuda else None
        self.encoding: _Replay | None = None
        self.passes: dict[tuple, _Replay] = {}
        self.heads: dict[tuple, _Replay] = {}
        self.owner: object | None = None
        self.latest = 0  # the latent slot that the last pass wrote
        self.last_pass: tuple | None = None  # the key of the current scene's last pass (None: it ran eagerly)
        self.last_outputs: list[torch.Tensor | None] | None = None  # the cached layers of a last pass that ran eagerly
        self.replays = 0  # passes that a graph computed

    def start(self, model: LoopMap, images: torch.Tensor) -> object:
        """Encode a scene's images into ``tokens``. Returns the scene's token, which its passes and decode check."""
        self.owner = None  # the previous scene ends here, even if this encoding fails
        self.images.copy_(images)
        if self.encoding is None:
            self.encoding = self._capture_encoding(model)  # (encodes this scene as well)
        else:
            self.encoding.run()
        self.owner = object()
        self.last_pass = self.last_outputs = None
        return self.owner

    def run(self, model: LoopMap, owner: object, first: bool,
            keep: bool) -> tuple[list[torch.Tensor | None], torch.Tensor]:
        self._check(owner)
        src = None if first else self.latest
        dst = 0 if first else 1 - src
        key = (first, src, keep)
        state = self.pass_.begin(model)
        if self.pass_.replayable(model, self.tokens):
            replay = self.passes.get(key)
            if replay is None:
                replay = self.passes[key] = self._capture_pass(model, first, src, dst, keep)  # (runs this pass)
            else:
                replay.run()
            self.replays += replay.graphed
            outputs, self.last_pass, self.last_outputs = replay.outputs, key, None
        else:
            outputs = self._run_pass(model, first, src, dst, keep)
            self.last_pass, self.last_outputs = None, outputs
        self.pass_.end(model, first, state)
        self.latest = dst
        return outputs, self.latents[dst]

    def decode(self, model: LoopMap, owner: object) -> tuple[torch.Tensor, torch.Tensor]:
        """The pose encodings and depth of the scene's last pass (``LoopMap.decode_refinement``), as copies that
        later replays leave alone."""
        self._check(owner)
        key = self.last_pass
        if key is None:  # the last pass ran eagerly
            assert self.last_outputs is not None and self.last_outputs[-1] is not None  # it kept its cached layers
            return model.decode_refinement(self.images, self.last_outputs, model.patch_token_start)
        assert key[2]  # the endpoint kept its cached layers
        replay = self.heads.get(key)
        if replay is None:
            replay = self.heads[key] = self._capture_heads(model, self.passes[key].outputs)
        else:
            replay.run()
        pose, depth = replay.outputs
        return pose.clone(), depth.clone()

    def _check(self, owner: object) -> None:
        if owner is not self.owner:
            raise RuntimeError("another scene ran on this model's CUDA graphs after this scene was encoded")

    def _run_pass(self, model: LoopMap, first: bool, src: int | None, dst: int,
                  keep: bool) -> list[torch.Tensor | None]:
        """The schedule's eager pass on these buffers: it reads ``latents[src]`` (no latent on the first pass) and
        writes the next latent state into ``latents[dst]``."""
        outputs, latent = self.pass_(model, self.images, self.tokens, None if first else self.latents[src], keep)
        assert latent.dtype == self.latents[dst].dtype  # the residual stream keeps the image tokens' dtype
        self.latents[dst].copy_(latent)
        return outputs

    def _capture_encoding(self, model: LoopMap) -> _Replay:
        model_ref = weakref.ref(model)  # the cache must not keep the model alive

        def encode() -> None:  # LoopMap.initialize_latent_state on the image buffer
            self.tokens.copy_(model_ref().initialize_latent_state(self.images).original_tokens)

        # an eager encoding, outside any capture, gives the buffers their shape and dtype
        self.tokens = model.initialize_latent_state(self.images).original_tokens
        self.latents = (torch.empty_like(self.tokens), torch.empty_like(self.tokens))
        return self._capture(encode, (self.tokens,))

    def _capture_pass(self, model: LoopMap, first: bool, src: int | None, dst: int, keep: bool) -> _Replay:
        model_ref = weakref.ref(model)
        return self._capture(lambda: self._run_pass(model_ref(), first, src, dst, keep), (self.latents[dst],))

    def _capture_heads(self, model: LoopMap, outputs: list[torch.Tensor | None]) -> _Replay:
        model_ref = weakref.ref(model)
        patch_start = model.patch_token_start

        def run_heads() -> tuple[torch.Tensor, torch.Tensor]:  # the heads read the image buffer for its shape
            return model_ref().decode_refinement(self.images, outputs, patch_start)

        return self._capture(run_heads)

    def _capture(self, run: Callable[[], object], written: tuple[torch.Tensor, ...] = ()) -> _Replay:
        """``run`` captured, and run once on the current buffers. Its replay is a CUDA graph of ``run`` if the graph's
        first replay reproduces an eager warm-up run bit for bit: what ``run`` returns and the buffers it writes
        (``written``). Otherwise the warm-up run is this run, and replays run ``run`` eagerly into the same tensors.
        On CPU in tests, replays are eager and the check still applies."""
        if self.pool is None:
            warm = outputs = run()
            expected = [tensor.clone() for tensor in (*_tensors(warm), *written)]
            replay = self._eager_replay(run, outputs)
        else:
            device = self.images.device
            with torch.cuda.device(device):  # captures and replays on the model's device, whichever is current
                stream = torch.cuda.current_stream()
                side = torch.cuda.Stream()
                side.wait_stream(stream)
                with torch.cuda.stream(side):  # warm up outside the capture (library handles, kernel choices)
                    warm = run()
                    expected = [tensor.clone() for tensor in (*_tensors(warm), *written)]
                stream.wait_stream(side)
                for tensor in (*_tensors(warm), *expected):  # read on this stream from now on
                    tensor.record_stream(stream)
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph, pool=self.pool, stream=side, capture_error_mode=CAPTURE_MODE):
                        outputs = run()
                except Exception:  # a call that a capture cannot hold
                    torch.cuda.set_stream(stream)  # (a failed capture can leave its stream current)
                    return self._eager(run, warm, written, expected)

            def replay() -> None:
                with torch.cuda.device(device):
                    graph.replay()

        replay()
        if all(map(_same_bits, (*_tensors(outputs), *written), expected)):
            return _Replay(replay, outputs, True)
        return self._eager(run, warm, written, expected)

    def _eager(self, run: Callable[[], object], warm: object, written: tuple[torch.Tensor, ...],
               expected: list[torch.Tensor]) -> _Replay:
        """The warm-up run as this run (its results and the buffers it wrote), and eager replays."""
        for tensor, value in zip((*_tensors(warm), *written), expected, strict=True):
            tensor.copy_(value)
        return _Replay(self._eager_replay(run, warm), warm, False)

    @staticmethod
    def _eager_replay(run: Callable[[], object], outputs: object) -> Callable[[], None]:
        def replay() -> None:  # run again, into the same tensors
            for kept, fresh in zip(_tensors(outputs), _tensors(run()), strict=True):
                kept.copy_(fresh)

        return replay


class _ModelCache:
    """What the adapter keeps for one LoopMap model: the aggregator with cast linear weights (per autocast dtype)
    and the CUDA graphs of the latest input shape and schedule."""

    def __init__(self, signature: tuple) -> None:
        self.signature = signature
        self.aggregators: dict[torch.dtype, nn.Module] = {}
        self.graphs: _SceneGraphs | None = None

    def aggregator(self, model: LoopMap, dtype: torch.dtype | None) -> nn.Module:
        if dtype is None:  # no autocast (CPU): LoopMap computes in FP32
            return model.aggregator
        if dtype not in self.aggregators:
            self.aggregators[dtype] = _with_cast_linears(model.aggregator, dtype)
        return self.aggregators[dtype]

    def scene_graphs(self, key: tuple, images: torch.Tensor,
                     make_pass: Callable[[], _StandardPass | _AcceleratedPass]) -> _SceneGraphs:
        """The graphs of ``key`` (schedule and settings) for these images' shape, made with ``make_pass()`` unless
        the latest graphs are those."""
        key = (*key, tuple(images.shape), images.dtype, images.device)
        if self.graphs is None or self.graphs.key != key:
            self.graphs = None  # free the previous shape's graphs and memory pool first
            self.graphs = _SceneGraphs(key, make_pass(), images)
        return self.graphs


_CACHES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _model_cache(model: LoopMap) -> _ModelCache:
    signature = _signature(model)
    cache = _CACHES.get(model)
    if cache is None or cache.signature != signature:
        _CACHES.pop(model, None)
        cache = _CACHES[model] = _ModelCache(signature)
    return cache


def clear_cache(model: LoopMap | None = None) -> None:
    """Free what ``LoopMapAdapter`` keeps for ``model`` (for every model when None): the aggregator's cast linear
    weights and the CUDA graphs."""
    if model is None:
        _CACHES.clear()
    else:
        _CACHES.pop(model, None)


@dataclass
class _Scene:
    images: torch.Tensor
    replay: LatentReplayInputs
    stopping: AdaptiveStopping | None
    num_loops: int
    latent: torch.Tensor | None = None
    outputs: list[torch.Tensor | None] | None = None
    patch_start: int = 0
    # The standard schedule's eager passes: the aggregator and RoPE
    aggregator: nn.Module | None = None
    rope: tuple[torch.Tensor, torch.Tensor] | None = None
    autocast_dtype: torch.dtype | None = None
    # With cuda_graph: the graphs of the standard or accelerated schedule and this scene's token
    graphs: _SceneGraphs | None = None
    owner: object | None = None


@dataclass
class LoopMapAdapter:
    """Wrap an eval-mode LoopMap for LoopRunner.run_refinement.

    By default every scene runs exactly num_loops passes. With a cutoff, LoopMap's
    latent-change rule can end the run earlier. State lives only for one call.

    With ``cuda_graph=True``, LoopMap's standard schedule on CUDA replays CUDA graphs:
    the image encoding, each pass and the geometry heads. So does its accelerated schedule
    without memory-efficient inference when the scene's global attention is dense (at most
    ``dense_token_threshold`` tokens); a pass replays only while the device has memory to
    spare. The graphs are captured at the first call with a given input shape, and each
    model keeps those of its latest shape and schedule, with their memory pool. They pay
    off over repeated calls with the same number of views and resolution. One scene at a
    time runs on a model's graphs.
    """

    model: LoopMap
    cutoff: float | None = None
    cuda_graph: bool = False

    def encode(self, inputs: torch.Tensor, num_loops: int) -> _Scene:
        if self.model.training:
            raise ValueError("LoopMap inference requires model.eval()")
        if self.model.sequence_parallel_inference is not None:
            raise ValueError("LoopMapAdapter requires a single device")
        if (inputs.ndim != 4 or inputs.shape[1] != 3 or min(inputs.shape) == 0
                or not inputs.is_floating_point()):
            raise ValueError("expected a nonempty floating-point tensor [views, 3, height, width]")
        if any(size % self.model.patch_size for size in inputs.shape[-2:]):
            raise ValueError(f"height and width must be multiples of patch size {self.model.patch_size}")
        images = inputs.to(device=self.model.camera_token.device, dtype=torch.float32).unsqueeze(0)
        stopping = None
        if self.cutoff is not None:
            from loopmap import AdaptiveStoppingConfig
            from loopmap.models.adaptive_stopping import AdaptiveStopping

            config = AdaptiveStoppingConfig(cutoff=self.cutoff, max_steps=num_loops)
            stopping = AdaptiveStopping(config, 1, images.device)
        graphed = self.cuda_graph and (images.is_cuda or _EAGER_GRAPHS_FOR_TESTS)
        if not _standard_schedule(self.model):
            if graphed and _accelerated_graph_schedule(self.model, images):
                key = ("accelerated", self.model.accelerated_inference)
                return self._graphed_scene(_model_cache(self.model), key, images, stopping, num_loops,
                                           lambda: _AcceleratedPass(self.model))
            return _Scene(images, self.model.initialize_latent_state(images), stopping, num_loops)
        grid = (images.shape[-2] // self.model.patch_size, images.shape[-1] // self.model.patch_size)
        cache = _model_cache(self.model)
        autocast_dtype = _loopmap_module().device_compute_dtype(images.device)
        aggregator = cache.aggregator(self.model, autocast_dtype)
        if graphed:
            return self._graphed_scene(cache, ("standard", grid, autocast_dtype, id(aggregator)), images, stopping,
                                       num_loops, lambda: _StandardPass(
                                           aggregator, aggregator.patch_rope(grid, images.device), autocast_dtype))
        return _Scene(images, self.model.initialize_latent_state(images), stopping, num_loops,
                      aggregator=aggregator, rope=aggregator.patch_rope(grid, images.device),
                      autocast_dtype=autocast_dtype)

    def _graphed_scene(self, cache: _ModelCache, key: tuple, images: torch.Tensor, stopping: AdaptiveStopping | None,
                       num_loops: int, make_pass: Callable[[], _StandardPass | _AcceleratedPass]) -> _Scene:
        from loopmap.models.loopmap import LatentReplayInputs

        graphs = cache.scene_graphs(key, images, make_pass)
        owner = graphs.start(self.model, images)
        return _Scene(images, LatentReplayInputs(graphs.tokens), stopping, num_loops, graphs=graphs, owner=owner)

    def loop_step(self, state: _Scene, loop_idx: int) -> bool:
        # Only the latent is recurrent. Release the previous pass's dense features
        # before allocating the next set, even for a long refinement trajectory.
        state.outputs = None
        step = loop_idx + 1
        # The dense cached layers only for a pass that can be the endpoint (LoopMap.forward's rule)
        if state.stopping is None:
            keep = step == state.num_loops
        else:
            keep = state.stopping.can_be_endpoint(step, state.num_loops)
        if state.graphs is not None:
            state.outputs, state.latent = state.graphs.run(self.model, state.owner, loop_idx == 0, keep)
        elif state.aggregator is not None:
            state.outputs, state.latent = _standard_pass(
                self.model, state.aggregator, state.replay.original_tokens, state.latent, state.rope, keep,
                state.autocast_dtype)
        else:
            state.outputs, _, state.latent = self.model.refine_latent_once(
                state.images, state.replay, state.latent, retained_outputs="dense" if keep else "none")
        state.patch_start = self.model.patch_token_start
        return state.stopping is not None and state.stopping.update(
            state.latent, state.patch_start, step,
            accelerated=self.model.accelerated_inference is not None,
        )

    def decode(self, state: _Scene, num_loops: int) -> Reconstruction:
        from loopmap import Reconstruction
        from loopmap.inference import decode_cameras_and_points

        if state.graphs is not None:
            pose, depth = state.graphs.decode(self.model, state.owner)
        else:
            assert state.outputs is not None and state.outputs[-1] is not None  # the endpoint kept its cached layers
            pose, depth = self.model.decode_refinement(state.images, state.outputs, state.patch_start)
        cameras, intrinsics, points = decode_cameras_and_points(pose, depth)
        return Reconstruction(camera_to_world=cameras[0], intrinsics=intrinsics[0],
                              depth=depth[0].float(), points=points[0], refinement_steps=num_loops)
