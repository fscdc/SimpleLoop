"""Prepare the three Pi3 video inputs for tests/test_scenes.py."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def decode(path, expected_shape):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    rgb = np.asarray(frames)
    if rgb.shape != expected_shape or rgb.dtype != np.uint8:
        raise ValueError(f"{path.name}: expected uint8 {expected_shape}, got {rgb.dtype} {rgb.shape}")
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="Fetch the pinned Pi3 videos")
    source.add_argument("--video-dir", type=Path, help="Read the three MP4 files locally")
    args = parser.parse_args()
    manifest = json.loads((HERE / "manifest.json").read_text())
    with TemporaryDirectory() as tmp:
        for name, scene in manifest["scenes"].items():
            video = (args.video_dir or Path(tmp)) / f"{name}.mp4"
            if args.download:
                with urlopen(f"{manifest['source']}/{video.name}", timeout=30) as response:
                    video.write_bytes(response.read())
            if hashlib.sha256(video.read_bytes()).hexdigest() != scene["mp4_sha256"]:
                raise ValueError(f"{video.name}: SHA-256 mismatch, check the Pi3 revision in manifest.json")
            rgb = decode(video, (scene["views"], *manifest["frame_shape"]))
            output = HERE / f"{name}.npz"
            np.savez_compressed(output, rgb=rgb)
            print(f"{output.name}  {rgb.shape}  {rgb.dtype}")


if __name__ == "__main__":
    main()
