# LoopMap test data for multi-view 3D reconstruction

The [six CUDA regression tests](../../test_scenes.py) use three Pi3 videos.
The broader checkpoint evaluation also used [16 locally rendered HM3D scenes](#hm3d-evaluation-subset).
Both evaluations pass only RGB images to the model.

## Pi3 regression inputs

| Pi3 demo video | Views | Resolution per view | Local input |
|---|---:|---:|---|
| House | 8 | 672 × 384 | `house.npz` |
| Valley | 11 | 672 × 384 | `valley.npz` |
| Parkour | 6 | 672 × 384 | `parkour.npz` |

### Source and preparation

The videos come from the [Pi3 Gradio examples](https://github.com/yyfz/Pi3/tree/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/examples/gradio_examples)
by Wang et al. [Pi3's license notes](https://github.com/yyfz/Pi3/blob/a65e87ee9fb84ee4fd7a15ff8d8a26d16119da99/README.md#-license)
describe code and weights. They do not specify separate redistribution terms for
these videos. Git tracks the [source and SHA-256 checksums](manifest.json) and
the preparation script. Video files and decoded frames stay local.

Run one of these commands from the repository root with NumPy and OpenCV
(`opencv-python-headless` or `opencv-python`) installed.

```bash
# Download the three MP4s from the pinned Pi3 revision into a temporary directory
python tests/data/loopmap/prepare.py --download

# Or use a local Pi3 checkout offline
python tests/data/loopmap/prepare.py --video-dir /path/to/Pi3/examples/gradio_examples
```

The script verifies each MP4 before decoding all frames in order, without
resizing or sampling. It writes one compressed NPZ per scene in this directory.
The `rgb` array has dtype `uint8` and shape `[views, 384, 672, 3]`.

### Run the six CUDA checks

Install [LoopMap](../../../docs/user_guide/supported_models.md#loopmap-3d-reconstruction)
and place the released weights at `ckpts/model.safetensors`. Use
`LOOPMAP_CHECKPOINT` for a different checkpoint path and `LOOPMAP_INPUTS`
for an existing directory of prepared NPZs. Set `LOOPMAP_RESULTS_DIR` to save
each comparison (steps, stopping signals, largest differences) there as JSON.

```bash
python -m pytest -v -rs tests/test_scenes.py
```

Each scene runs at four fixed passes and with adaptive stopping (cutoff 0.2,
maximum 16 passes). All three sequences should stop at pass five with the
tested weights and optional optimizations disabled. The tests also compare
each adaptive result with a fixed five-pass replay. Pytest runs offline and
skips checks when CUDA, LoopMap, weights or the relevant inputs are missing.

### Compare the three inference paths

On an idle GPU, run the official mapper, the eager adapter and CUDA graph
replay with the same checkpoint and inputs. Use the standard schedule
(default) or select LoopMap's balanced schedule with `--accelerate balanced`.
Both runs set `memory_efficient="off"` so the adapter can replay CUDA graphs.
The script checks exact geometry and step counts before timing.

```bash
python -m scripts.bench_loopmap tests/data/loopmap/*.npz --runs 24 > timing.jsonl
python -m scripts.bench_loopmap tests/data/loopmap/*.npz --accelerate balanced --runs 24 > balanced.jsonl
```

Each scene runs at fixed depth 4 and adaptive depth (cutoff 0.2, cap 16).
The script starts with an empty adapter cache for each setting and reports
the first graph call including capture separately. After warm-up, it cycles
through all six execution orders and reports synchronized mean and median
latency, individual samples and peak allocated bytes. The steady-state
measurements share the resident graph cache. First-call peaks are also
reported for each path in isolation. Loading, RGB preparation, host-to-device
copies and JSON output are outside the timer.

Use `--check-only` in place of `--runs 24` to skip the timing loop. For HM3D,
pass prepared NPZ paths in place of the Pi3 files, with the same `rgb` key
and eight 256 × 256 views per scene.

## HM3D evaluation subset

The [HM3D view manifest](hm3d_views.csv) lists all 128 RGB inputs used for
output comparisons and timing on 16 indoor scenes from the
[Habitat-Matterport 3D Research Dataset (HM3D)](https://aihabitat.org/datasets/hm3d/).
We used a custom set of local renders with eight 256 × 256 views per scene.
The scene IDs identify HM3D scans. The floor labels, camera IDs and JPEG paths
belong to the local renders. Replaying the exact inputs requires those renders.
The repository includes only the manifest for this subset.

Each row records the scene ID, zero-based input position, RGB path relative to
the render root and SHA-256 of the original JPEG. Group rows by `scene_id` and
load them in `view_index` order. For example, the first input for scene
`00000-kfPV7w3FaU5` is `00000-kfPV7w3FaU5_floor1/rgb/00000000_1.jpeg`.
We decoded each JPEG as RGB without resizing or cropping.

We sorted the local `*_floor1` directories lexicographically and used the
first 16. In each scene, the first camera in lexicographic camera-ID order
served as the anchor. We ranked cameras by the sum of their distance from the
anchor in meters and the angle between their viewing directions in radians.
We kept the eight lowest scores, including the anchor, breaking ties by camera
ID. This selection favors nearby views. The results describe this subset only.

For each scene we compared the released checkpoint against the official
`LoopMapper` at 1, 2 and 4 fixed passes and with adaptive stopping
(cutoff 0.2, maximum 16 passes). Timing covered fixed 4 and adaptive only.
These 64 output comparisons are separate from the six Pi3 CUDA checks above.
