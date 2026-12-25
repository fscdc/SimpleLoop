"""The refinement runner is tested offline, including with LoopMap when installed."""

from types import SimpleNamespace

import pytest
import torch

import simpleloop.models.loopmap as adapter_module
from simpleloop.loop.runner import LoopRunner
from simpleloop.models.loopmap import LoopMapAdapter


class _Refiner:
    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.calls = []

    def encode(self, inputs, num_loops):
        assert torch.is_inference_mode_enabled()
        self.calls.append("encode")
        return inputs.clone()

    def loop_step(self, state, loop_idx):
        self.calls.append(loop_idx)
        state.mul_(2).add_(1)
        return loop_idx + 1 == self.stop_at

    def decode(self, state, num_loops):
        self.calls.append("decode")
        return state.item(), num_loops


@pytest.mark.parametrize("budget, stop_at, depth", [(1, None, 1), (4, None, 4), (4, 2, 2), (2, 5, 2)])
def test_refinement(budget, stop_at, depth):
    model = _Refiner(stop_at)
    result = LoopRunner().run_refinement(model, torch.tensor(0), num_loops=budget)
    assert result == (2**depth - 1, depth)
    assert model.calls == ["encode", *range(depth), "decode"]


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, "4"])
def test_invalid_budget_before_encoding(budget):
    model = _Refiner()
    with pytest.raises(ValueError, match="num_loops"):
        LoopRunner().run_refinement(model, torch.tensor(0), num_loops=budget)
    assert not model.calls


@pytest.mark.parametrize("images", [
    torch.zeros(3, 32, 32), torch.zeros(0, 3, 32, 32), torch.zeros(2, 3, 31, 32),
    torch.zeros(2, 3, 32, 32, dtype=torch.uint8),
])
def test_loopmap_invalid_images(images):
    model = SimpleNamespace(training=False, sequence_parallel_inference=None, patch_size=16)
    with pytest.raises(ValueError, match="tensor|patch size"):
        LoopRunner().run_refinement(LoopMapAdapter(model), images, num_loops=1)


def test_loopmap_matches_official_mapper():
    loopmap = pytest.importorskip("loopmap")
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = loopmap.LoopMap(embed_dim=64, depth=4, num_heads=4, cached_layer_indices=range(4),
                                register_attention_block_indices=[])
        # The default fusion ignores the latent, which would hide a missing recurrence.
        model.token_fusion.weight[:, 64:].normal_(std=0.04)
        images = torch.rand(2, 3, 32, 48)
    mapper = loopmap.LoopMapper(model, device="cpu", accelerate="off", memory_efficient="off")
    runner = LoopRunner()
    depths = {}
    for budget, cutoff, expected in [(1, None, 1), (3, None, 3), (4, 1e6, 2), (3, 0.0, 3)]:
        stopping = False if cutoff is None else loopmap.AdaptiveStoppingConfig(cutoff=cutoff, max_steps=budget)
        ref = mapper.loop(images, max_steps=budget, adaptive_stopping=stopping).stop_result
        result = runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget)
        assert result.refinement_steps == ref.refinement_steps == expected
        for field in ("camera_to_world", "intrinsics", "depth", "points"):
            torch.testing.assert_close(getattr(result, field), getattr(ref, field))
        depths[expected] = result.depth
    assert not torch.equal(depths[1], depths[3])


FIELDS = ("camera_to_world", "intrinsics", "depth", "points")
# (budget, cutoff, refinement steps): fixed depths, a rule that fires at pass 2 and one that never fires
CASES = [(1, None, 1), (3, None, 3), (4, 1e6, 2), (3, 0.0, 3)]
# Four cached layers (as the dense head reads) among others, and register attention, as in LoopMap's default
# layout at a small size
LAYOUT = {"depth": 6, "cached_layer_indices": (1, 2, 4, 5), "register_attention_block_indices": (3,)}


def _random_loopmap(loopmap, **config):
    """A small random LoopMap in which every block and the latent fusion matter (LoopMap's initialization makes the
    residual branches and the latent's fusion weights almost no-ops)."""
    config = {"embed_dim": 64, "depth": 4, "num_heads": 4, "cached_layer_indices": range(4),
              "register_attention_block_indices": [], **config}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(123)
        model = loopmap.LoopMap(**config)
        model.token_fusion.weight[:, model.embed_dim:].normal_(std=0.04)
        for name, param in model.named_parameters():
            if name.endswith(".gamma"):  # LayerScale
                param.normal_(std=0.1)
    return model.eval()


def _images(views=2, height=32, width=48, seed=0):
    return torch.rand(views, 3, height, width, generator=torch.Generator().manual_seed(seed))


def _official(loopmap, model, images, budget, cutoff, **loop_options):
    mapper = loopmap.LoopMapper(model, device=images.device, accelerate="off", memory_efficient="off")
    stopping = False if cutoff is None else loopmap.AdaptiveStoppingConfig(cutoff=cutoff, max_steps=budget)
    return mapper.loop(images, max_steps=budget, adaptive_stopping=stopping, **loop_options).stop_result


def _assert_bitwise(result, reference):
    assert result.refinement_steps == reference.refinement_steps
    for field in FIELDS:
        actual, expected = getattr(result, field), getattr(reference, field)
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, field
        assert torch.equal(actual, expected), field


@pytest.mark.parametrize("layout", [{}, LAYOUT], ids=["all-cached", "default-layout"])
def test_loopmap_standard_schedule_is_bitwise(layout):
    loopmap = pytest.importorskip("loopmap")
    adapter_module.clear_cache()
    model = _random_loopmap(loopmap, **layout)
    images = _images()
    runner = LoopRunner()
    for budget, cutoff, steps in CASES:
        reference = _official(loopmap, model, images, budget, cutoff)
        for _ in range(2):  # the second call reuses the model's cache
            result = runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget)
            assert result.refinement_steps == steps
            _assert_bitwise(result, reference)


def test_loopmap_cast_weights_are_bitwise_under_autocast(monkeypatch):
    """On CPU LoopMap computes in FP32. With its compute dtype set to bf16 (CPU autocast), the adapter runs the
    aggregator with linear weights cast once, and LoopMap casts them in every pass."""
    loopmap = pytest.importorskip("loopmap")
    import loopmap.models.layers.image_encoder as image_encoder
    import loopmap.models.loopmap as loopmap_model

    adapter_module.clear_cache()
    model = _random_loopmap(loopmap, **LAYOUT)
    images = _images()
    fp32_reference = _official(loopmap, model, images, 3, None)
    for module in (loopmap_model, image_encoder):
        monkeypatch.setattr(module, "device_compute_dtype", lambda device: torch.bfloat16)
    runner = LoopRunner()
    for budget, cutoff, _ in CASES:
        reference = _official(loopmap, model, images, budget, cutoff)
        _assert_bitwise(runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget), reference)
        if budget == 3 and cutoff is None:
            assert not torch.equal(reference.depth, fp32_reference.depth)  # autocast is on
    cast = adapter_module._CACHES[model].aggregators[torch.bfloat16]
    assert sum(isinstance(module, adapter_module._CastLinear) for module in cast.modules()) == 4 * 2 * LAYOUT["depth"]
    # the model keeps its own FP32 linear layers
    assert not any(isinstance(module, adapter_module._CastLinear) for module in model.modules())
    assert model.aggregator.frame_blocks[0].attn.qkv.weight.dtype == torch.float32


def test_loopmap_memory_efficient_schedule_keeps_dense_layers_only_for_endpoints(monkeypatch):
    loopmap = pytest.importorskip("loopmap")
    from loopmap.models.memory_efficient_inference import MemoryEfficientInference

    model = _random_loopmap(loopmap, **LAYOUT)
    images = _images()
    schedule = MemoryEfficientInference(chunk_tokens=8192, host_offload_above_patches=None, quantize_weights=False)
    retained = []
    refine = model.refine_latent_once

    def recording_refine(*args, retained_outputs="dense", **kwargs):
        retained.append(retained_outputs)
        return refine(*args, retained_outputs=retained_outputs, **kwargs)

    monkeypatch.setattr(model, "refine_latent_once", recording_refine)
    runner = LoopRunner()
    for budget, cutoff, steps in CASES:
        retained.clear()
        reference = _official(loopmap, model, images, budget, cutoff, memory_efficient=schedule)
        official_retained = list(retained)
        retained.clear()
        model.memory_efficient_inference = schedule
        try:
            result = runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget)
        finally:
            model.memory_efficient_inference = None
        _assert_bitwise(result, reference)
        assert retained == official_retained
        if cutoff is None:
            assert retained == ["none"] * (budget - 1) + ["dense"]


def test_loopmap_graph_bookkeeping_on_cpu(monkeypatch):
    """The CUDA-graph path's buffers and replays, with eager replays on CPU."""
    loopmap = pytest.importorskip("loopmap")
    monkeypatch.setattr(adapter_module, "_EAGER_GRAPHS_FOR_TESTS", True)
    adapter_module.clear_cache()
    model = _random_loopmap(loopmap, **LAYOUT)
    images = _images()
    runner = LoopRunner()
    cases = [*CASES, (4, None, 4)]
    for budget, cutoff, steps in cases * 2:  # the second round replays the passes captured in the first
        reference = _official(loopmap, model, images, budget, cutoff)
        result = runner.run_refinement(LoopMapAdapter(model, cutoff, cuda_graph=True), images, num_loops=budget)
        assert result.refinement_steps == steps
        _assert_bitwise(result, reference)
    graphs = adapter_module._CACHES[model].graphs
    # every (first pass, latent slot read, cached layers kept)
    assert set(graphs.graphs) == {(True, None, True), (True, None, False), (False, 0, False), (False, 1, False),
                                  (False, 0, True), (False, 1, True)}

    other = _images(views=3, height=48, width=32, seed=1)  # another shape: other graphs
    reference = _official(loopmap, model, other, 3, None)
    _assert_bitwise(runner.run_refinement(LoopMapAdapter(model, cuda_graph=True), other, num_loops=3), reference)
    assert adapter_module._CACHES[model].graphs is not graphs

    with torch.no_grad():  # an in-place update of a weight: the cache is rebuilt
        model.aggregator.frame_blocks[0].attn.qkv.weight.mul_(1.5)
    reference = _official(loopmap, model, other, 3, None)
    _assert_bitwise(runner.run_refinement(LoopMapAdapter(model, cuda_graph=True), other, num_loops=3), reference)


def test_loopmap_graphs_run_one_scene_at_a_time(monkeypatch):
    loopmap = pytest.importorskip("loopmap")
    monkeypatch.setattr(adapter_module, "_EAGER_GRAPHS_FOR_TESTS", True)
    adapter_module.clear_cache()
    model = _random_loopmap(loopmap)
    adapter = LoopMapAdapter(model, cuda_graph=True)
    with torch.inference_mode():
        first = adapter.encode(_images(seed=1), 2)
        adapter.encode(_images(seed=2), 2)
        with pytest.raises(RuntimeError, match="another scene"):
            adapter.loop_step(first, 0)


def test_loopmap_cache_is_per_model_and_freed():
    loopmap = pytest.importorskip("loopmap")
    adapter_module.clear_cache()
    model = _random_loopmap(loopmap)
    LoopRunner().run_refinement(LoopMapAdapter(model), _images(), num_loops=2)
    assert model in adapter_module._CACHES
    adapter_module.clear_cache(model)
    assert model not in adapter_module._CACHES


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need CUDA")
@pytest.mark.parametrize("layout", [{}, LAYOUT], ids=["all-cached", "default-layout"])
def test_loopmap_cuda_graphs_are_bitwise(layout):
    loopmap = pytest.importorskip("loopmap")
    adapter_module.clear_cache()
    model = _random_loopmap(loopmap, **layout).cuda()
    images = _images().cuda()
    runner = LoopRunner()
    for budget, cutoff, steps in CASES * 2:
        reference = _official(loopmap, model, images, budget, cutoff)
        eager = runner.run_refinement(LoopMapAdapter(model, cutoff), images, num_loops=budget)
        graphed = runner.run_refinement(LoopMapAdapter(model, cutoff, cuda_graph=True), images, num_loops=budget)
        assert graphed.refinement_steps == steps
        _assert_bitwise(eager, reference)
        _assert_bitwise(graphed, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="LoopMap's accelerated schedule needs a GPU")
def test_loopmap_accelerated_schedule_is_bitwise():
    loopmap = pytest.importorskip("loopmap")
    model = _random_loopmap(loopmap, **LAYOUT).cuda()
    images = _images().cuda()
    try:
        mapper = loopmap.LoopMapper(model, device="cuda", accelerate="balanced", memory_efficient="off")
    except (RuntimeError, ValueError) as error:
        pytest.skip(f"LoopMap's accelerated schedule is not available: {error}")
    runner = LoopRunner()
    for budget, cutoff, steps in CASES:
        stopping = False if cutoff is None else loopmap.AdaptiveStoppingConfig(cutoff=cutoff, max_steps=budget)
        reference = mapper.loop(images, max_steps=budget, adaptive_stopping=stopping).stop_result
        result = runner.run_refinement(LoopMapAdapter(mapper.model, cutoff), images, num_loops=budget)
        assert result.refinement_steps == steps
        _assert_bitwise(result, reference)
