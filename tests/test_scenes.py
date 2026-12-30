"""Optional CUDA checks against LoopMapper for the House, Valley and Parkour videos.

See tests/data/loopmap/README.md for the multi-view RGB fixtures.
Set LOOPMAP_CHECKPOINT and LOOPMAP_INPUTS to override the local defaults, and
LOOPMAP_RESULTS_DIR to save each comparison there as JSON (nothing is written otherwise).
Run with python -m pytest -q -s tests/test_scenes.py.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from simpleloop.loop.runner import LoopRunner
from simpleloop.models.loopmap import LoopMapAdapter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/loopmap"
MANIFEST = json.loads((DATA / "manifest.json").read_text())
INPUTS = Path(os.getenv("LOOPMAP_INPUTS", DATA))
CHECKPOINT = Path(os.getenv("LOOPMAP_CHECKPOINT", ROOT / "ckpts/model.safetensors"))
RESULTS = os.getenv("LOOPMAP_RESULTS_DIR")
FIELDS = ("camera_to_world", "intrinsics", "depth", "points")


@pytest.fixture(scope="module")
def mapper():
    if not torch.cuda.is_available():
        pytest.skip("LoopMap scene tests require CUDA")
    if not CHECKPOINT.is_file():
        pytest.skip(f"LoopMap checkpoint not found at {CHECKPOINT}")
    if not any((INPUTS / f"{scene}.npz").is_file() for scene in MANIFEST["scenes"]):
        pytest.skip("Prepare the LoopMap inputs as described in tests/data/loopmap/README.md")
    loopmap = pytest.importorskip("loopmap")
    return loopmap.LoopMapper.from_checkpoint(
        str(CHECKPOINT), device="cuda", accelerate="off", memory_efficient="off"
    )


def compare(result, reference):
    assert result.refinement_steps == reference.refinement_steps
    errors = {}
    for field in FIELDS:
        actual, expected = getattr(result, field), getattr(reference, field)
        assert torch.isfinite(actual).all(), field
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6, msg=lambda m: f"{field}: {m}")
        errors[field] = (actual - expected).abs().max().item()
    return errors


@pytest.mark.parametrize("scene", list(MANIFEST["scenes"]))
@pytest.mark.parametrize("mode", ["fixed4", "adaptive"])
def test_reconstruction(mapper, scene, mode):
    import loopmap

    path = INPUTS / f"{scene}.npz"
    if not path.is_file():
        pytest.skip(f"LoopMap input not found at {path}")
    with np.load(path, allow_pickle=False) as sample:
        images = sample["rgb"]
    expected_views = MANIFEST["scenes"][scene]["views"]
    assert images.dtype == np.uint8 and images.shape == (expected_views, *MANIFEST["frame_shape"])
    rgb = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255).cuda()
    views, _, height, width = rgb.shape
    runner = LoopRunner()
    adaptive = mode == "adaptive"
    limit, cutoff = (16, 0.2) if adaptive else (4, None)
    policy = loopmap.AdaptiveStoppingConfig(max_steps=limit, cutoff=cutoff) if adaptive else False
    official = mapper.loop(rgb, max_steps=limit, adaptive_stopping=policy)
    result = runner.run_refinement(LoopMapAdapter(mapper.model, cutoff), rgb, num_loops=limit)
    assert result.depth.shape == (views, height, width)
    assert (result.depth > 0).all()
    errors = compare(result, official.stop_result)
    steps = int(result.refinement_steps)
    assert steps == (5 if adaptive else 4)
    row = dict(scene=scene, mode=mode, views=views, width=width, height=height, limit=limit,
               cutoff=cutoff, official_steps=int(official.stop_step), simpleloop_steps=steps,
               max_abs=errors, signals=official.signals, stopped=bool(official.stopped))
    if adaptive:
        assert official.stopped and steps < limit
        # Independent fixed-depth replay, analogous to test_auto_equals_the_fixed_depth_it_chose.
        replay = runner.run_refinement(LoopMapAdapter(mapper.model), rgb, num_loops=steps)
        row["replay_max_abs"] = compare(replay, result)
    print(f"{scene} {mode}  steps={steps}/{limit}  max_abs={max(errors.values()):.3g}")
    if RESULTS:
        out = Path(RESULTS)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{scene}_{mode}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")

