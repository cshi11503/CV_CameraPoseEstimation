"""Frame sampling for the view-sparsity experiments.

All methods must call `sample_frames` with the same config and stride so that
they receive identical image subsets. Frame indices returned here are the
ORIGINAL 7-Scenes frame indices and are the ones written to pose files.

Usage (prints the frames chosen for every stride):
    python -m shared.sampling --config configs/chess_seq01.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Frame:
    index: int          # original dataset frame index
    image_path: Path    # frame-XXXXXX.color.png
    pose_path: Path     # frame-XXXXXX.pose.txt (ground truth, camera-to-world)


def load_config(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def sequence_dir(cfg: dict) -> Path:
    ds = cfg["dataset"]
    return Path(ds["root"]) / ds["scene"] / ds["sequence"]


def sample_indices(stride: int, num_images: int, start: int = 0,
                   num_available: int | None = None) -> list[int]:
    """Return `num_images` frame indices spaced `stride` apart.

    The number of images is held constant across strides so that only the
    frame spacing (view overlap) changes between runs.
    """
    if stride < 1 or num_images < 1:
        raise ValueError("stride and num_images must be >= 1")
    indices = [start + i * stride for i in range(num_images)]
    if num_available is not None and indices[-1] >= num_available:
        raise ValueError(
            f"stride {stride} x {num_images} images from frame {start} needs "
            f"frame {indices[-1]}, but the sequence has {num_available} frames"
        )
    return indices


def frame_from_index(seq_dir: Path, index: int) -> Frame:
    stem = f"frame-{index:06d}"
    return Frame(index=index,
                 image_path=seq_dir / f"{stem}.color.png",
                 pose_path=seq_dir / f"{stem}.pose.txt")


def sample_frames(cfg: dict, stride: int, check_exists: bool = True) -> list[Frame]:
    s = cfg["sampling"]
    indices = sample_indices(stride, s["num_images"], s.get("start_frame", 0),
                             cfg["dataset"].get("num_frames_in_sequence"))
    seq_dir = sequence_dir(cfg)
    frames = [frame_from_index(seq_dir, i) for i in indices]
    if check_exists:
        missing = [str(fr.image_path) for fr in frames if not fr.image_path.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} sampled images not found, first: {missing[0]}")
    return frames


def load_gt_pose(pose_path: str | Path) -> np.ndarray:
    """Load a 7-Scenes ground-truth pose (4x4 camera-to-world matrix)."""
    T = np.loadtxt(pose_path, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"expected 4x4 pose in {pose_path}, got {T.shape}")
    return T


def run_tag(method: str, cfg: dict, stride: int) -> str:
    """Name used for output files, e.g. 'colmap_chess_seq01_s5_n20'."""
    ds, s = cfg["dataset"], cfg["sampling"]
    seq = ds["sequence"].replace("-", "")
    return f"{method}_{ds['scene']}_{seq}_s{stride}_n{s['num_images']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/chess_seq01.yaml")
    ap.add_argument("--no-check", action="store_true",
                    help="do not require the images to exist on disk")
    args = ap.parse_args()

    cfg = load_config(args.config)
    for stride in cfg["sampling"]["strides"]:
        frames = sample_frames(cfg, stride, check_exists=not args.no_check)
        idx = [fr.index for fr in frames]
        print(f"stride {stride:>2}: {len(idx)} frames  {idx[0]}..{idx[-1]}  {idx}")


if __name__ == "__main__":
    main()
