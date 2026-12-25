"""Optional adapter for facebookresearch/loopmap's single-scene PyTorch model.

The adapter's results equal LoopMap's own loop (``LoopMapper.loop``) bit for bit in each of LoopMap's schedules.
It differs from that loop only in what it skips or computes once:

- A pass that cannot be the endpoint keeps none of the dense cached layers that the geometry heads read. In
  LoopMap's memory-efficient and accelerated schedules this is LoopMap's own rule (``retained_outputs``). In the
  standard PyTorch schedule the adapter runs the aggregator itself and skips their concatenation.
- The standard schedule computes the patch RoPE once per call. It also casts the aggregator's linear weights to
  the autocast dtype once and keeps them per model (``clear_cache`` frees them). LoopMap's autocast region has its
  cast cache off, so it casts every weight again in every pass.
- With ``cuda_graph=True``, every pass of the standard schedule replays a CUDA graph.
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
    try:
        return tensor._version
    except RuntimeError:  # an inference tensor has no version counter
        return -1


def _signature(model: LoopMap) -> tuple:
    """Every tensor that the cached aggregator and graphs read (aggregator and token fusion), by storage and
    version: an in-place update or a replaced tensor rebuilds them."""
    tensors = (*model.aggregator.parameters(), *model.aggregator.buffers(), *model.token_fusion.parameters())
    return tuple((tensor.device, tensor.data_ptr(), _version(tensor)) for tensor in tensors)


def _standard_schedule(model: LoopMap) -> bool:
    """LoopMap's standard PyTorch schedule (neither memory-efficient nor accelerated), with the aggregator
    attributes that the adapter uses. Otherwise each pass is ``refine_latent_once``."""
    return (model.memory_efficient_inference is None and model.accelerated_inference is None
            and hasattr(model, "_fuse_tokens")
            and all(hasattr(model.aggregator, name) for name in _AGGREGATOR_ATTRIBUTES))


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


class _PassGraphs:
    """CUDA graphs of the standard-schedule pass for one input shape.

    A scene's image tokens are copied into ``tokens``. Pass k writes its latent state into ``latents[(k - 1) % 2]``,
    and pass k + 1 reads it there, so the state that the stopping rule compares stays valid for one more pass. There
    is one graph per (first pass, latent slot read, cached layers kept). The graphs share one memory pool, which is
    safe because the cached layers that a pass keeps are decoded before the next replay.
    """

    def __init__(self, key: tuple, aggregator: nn.Module, rope: tuple[torch.Tensor, torch.Tensor],
                 tokens: torch.Tensor, autocast_dtype: torch.dtype | None) -> None:
        self.key = key
        self.aggregator = aggregator
        self.rope = rope
        self.autocast_dtype = autocast_dtype
        self.tokens = torch.empty_like(tokens)
        self.latents = (torch.empty_like(tokens), torch.empty_like(tokens))
        self.pool = torch.cuda.graph_pool_handle() if tokens.is_cuda else None
        self.graphs: dict[tuple, tuple[Callable[[], None], list[torch.Tensor | None], int]] = {}
        self.owner: object | None = None
        self.latest = 0

    def start(self, tokens: torch.Tensor) -> object:
        """Load a scene's image tokens. Returns the scene's token, which each of its passes checks."""
        self.tokens.copy_(tokens)
        self.owner = object()
        return self.owner

    def run(self, model: LoopMap, owner: object, first: bool,
            keep: bool) -> tuple[list[torch.Tensor | None], torch.Tensor]:
        if owner is not self.owner:
            raise RuntimeError("another scene ran on this model's CUDA graphs after this scene was encoded")
        src = None if first else self.latest
        key = (first, src, keep)
        if key not in self.graphs:
            self.graphs[key] = self._capture(model, first, src, keep)
        replay, outputs, dst = self.graphs[key]
        replay()
        self.latest = dst
        return outputs, self.latents[dst]

    def _capture(self, model: LoopMap, first: bool, src: int | None,
                 keep: bool) -> tuple[Callable[[], None], list[torch.Tensor | None], int]:
        dst = 0 if first else 1 - src
        model_ref = weakref.ref(model)  # the cache must not keep the model alive

        def run_pass() -> list[torch.Tensor | None]:
            latent = None if first else self.latents[src]
            outputs, latent = _standard_pass(model_ref(), self.aggregator, self.tokens, latent, self.rope, keep,
                                             self.autocast_dtype)
            assert latent.dtype == self.latents[dst].dtype  # the residual stream keeps the image tokens' dtype
            self.latents[dst].copy_(latent)
            return outputs

        if self.pool is None:  # eager replays (tests): the same buffers, the pass computed again
            outputs = run_pass()

            def replay() -> None:
                for kept, fresh in zip(outputs, run_pass(), strict=True):
                    if kept is not None:
                        kept.copy_(fresh)

            return replay, outputs, dst
        device = self.tokens.device
        with torch.cuda.device(device):  # captures and replays on the model's device, whichever is current
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):  # warm up outside the capture (library handles, kernel choices)
                run_pass()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=side, capture_error_mode=CAPTURE_MODE):
                outputs = run_pass()

        def replay() -> None:
            with torch.cuda.device(device):
                graph.replay()

        return replay, outputs, dst


class _ModelCache:
    """What the adapter keeps for one LoopMap model: the aggregator with cast linear weights (per autocast dtype)
    and the CUDA graphs of the latest input shape."""

    def __init__(self, signature: tuple) -> None:
        self.signature = signature
        self.aggregators: dict[torch.dtype, nn.Module] = {}
        self.graphs: _PassGraphs | None = None

    def aggregator(self, model: LoopMap, dtype: torch.dtype | None) -> nn.Module:
        if dtype is None:  # no autocast (CPU): LoopMap computes in FP32
            return model.aggregator
        if dtype not in self.aggregators:
            self.aggregators[dtype] = _with_cast_linears(model.aggregator, dtype)
        return self.aggregators[dtype]

    def pass_graphs(self, aggregator: nn.Module, tokens: torch.Tensor, grid: tuple[int, int],
                    autocast_dtype: torch.dtype | None) -> _PassGraphs:
        key = (tuple(tokens.shape), tokens.dtype, tokens.device, grid, autocast_dtype, id(aggregator))
        if self.graphs is None or self.graphs.key != key:
            self.graphs = None  # free the previous shape's graphs and memory pool first
            rope = aggregator.patch_rope(grid, tokens.device)
            self.graphs = _PassGraphs(key, aggregator, rope, tokens, autocast_dtype)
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
    # The standard schedule: the aggregator and RoPE of eager passes, or the CUDA graphs and this scene's token
    aggregator: nn.Module | None = None
    rope: tuple[torch.Tensor, torch.Tensor] | None = None
    autocast_dtype: torch.dtype | None = None
    graphs: _PassGraphs | None = None
    owner: object | None = None


@dataclass
class LoopMapAdapter:
    """Wrap an eval-mode LoopMap for LoopRunner.run_refinement.

    By default every scene runs exactly num_loops passes. With a cutoff, LoopMap's
    latent-change rule can end the run earlier. State lives only for one call.

    With ``cuda_graph=True``, the passes of LoopMap's standard schedule on CUDA replay
    CUDA graphs. They are captured at the first call with a given input shape, and each
    model keeps those of its latest shape. They pay off over repeated calls with the same
    number of views and resolution. One scene at a time runs on a model's graphs.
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
        scene = _Scene(images, self.model.initialize_latent_state(images), stopping, num_loops)
        if _standard_schedule(self.model):
            grid = (images.shape[-2] // self.model.patch_size, images.shape[-1] // self.model.patch_size)
            cache = _model_cache(self.model)
            autocast_dtype = _loopmap_module().device_compute_dtype(images.device)
            aggregator = cache.aggregator(self.model, autocast_dtype)
            tokens = scene.replay.original_tokens
            if self.cuda_graph and (tokens.is_cuda or _EAGER_GRAPHS_FOR_TESTS):
                scene.graphs = cache.pass_graphs(aggregator, tokens, grid, autocast_dtype)
                scene.owner = scene.graphs.start(tokens)
            else:
                scene.aggregator = aggregator
                scene.rope = aggregator.patch_rope(grid, images.device)
                scene.autocast_dtype = autocast_dtype
        return scene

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

        assert state.outputs is not None and state.outputs[-1] is not None  # the endpoint kept its cached layers
        pose, depth = self.model.decode_refinement(state.images, state.outputs, state.patch_start)
        cameras, intrinsics, points = decode_cameras_and_points(pose, depth)
        return Reconstruction(camera_to_world=cameras[0], intrinsics=intrinsics[0],
                              depth=depth[0].float(), points=points[0], refinement_steps=num_loops)
