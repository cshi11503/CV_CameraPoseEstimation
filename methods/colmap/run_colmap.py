"""COLMAP (incremental SfM) camera pose estimation through pycolmap.

Pipeline: SIFT features -> exhaustive matching + geometric verification
          -> incremental mapping with fixed 7-Scenes intrinsics
          -> keep the largest model -> write camera-to-world poses.

Usage (run from the repo root):
    python -m methods.colmap.run_colmap --stride 5
    python -m methods.colmap.run_colmap --stride 5 --config configs/chess_seq01.yaml

Writes:
    outputs/colmap/colmap_chess_seq01_s5_n20.txt   pose file (shared format)
    outputs/colmap/work/colmap_chess_seq01_s5_n20/ scratch: images, database, models
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap

from shared.pose_io import write_poses
from shared.sampling import Frame, load_config, run_tag, sample_frames

METHOD = "colmap"
FRAME_RE = re.compile(r"frame-(\d+)")


# ---------------------------------------------------------------- workspace
def prepare_workspace(frames: list[Frame], work_dir: Path) -> Path:
    """Fresh scratch folder holding copies of only the sampled images."""
    if work_dir.exists():
        shutil.rmtree(work_dir)          # never reuse a stale database
    image_dir = work_dir / "images"
    image_dir.mkdir(parents=True)
    for fr in frames:
        shutil.copy2(fr.image_path, image_dir / fr.image_path.name)
    return image_dir


# ---------------------------------------------------------------- COLMAP stages
def extract_features(database_path: Path, image_dir: Path, cam: dict) -> None:
    """Detect SIFT keypoints/descriptors; register one shared PINHOLE camera."""
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = cam["model"]
    reader.camera_params = ",".join(str(cam[k]) for k in ("fx", "fy", "cx", "cy"))
    kwargs = dict(
        camera_mode=pycolmap.CameraMode.SINGLE,   # all frames share one Kinect camera
        reader_options=reader,
        device=pycolmap.Device.auto,              # GPU SIFT if this build has CUDA
    )
    try:
        # pycolmap < 3.13: a separate camera_model argument overrides reader_options,
        # so it must be passed or COLMAP silently uses SIMPLE_RADIAL.
        pycolmap.extract_features(str(database_path), str(image_dir),
                                  camera_model=cam["model"], **kwargs)
    except TypeError:
        # pycolmap >= 3.13: camera_model was removed; reader_options carries it.
        pycolmap.extract_features(str(database_path), str(image_dir), **kwargs)


def match_features(database_path: Path) -> None:
    """Match every pair (20 images -> 190 pairs) and verify with RANSAC."""
    pycolmap.match_exhaustive(str(database_path))


def mapping_options() -> "pycolmap.IncrementalPipelineOptions":
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = True   # if the views split, keep every piece...
    opts.min_model_size = 3       # ...even small ones (default 10 is half our input)
    # Intrinsics are known, so bundle adjustment should not change them.
    for name in ("ba_refine_focal_length", "ba_refine_principal_point",
                 "ba_refine_extra_params"):
        if hasattr(opts, name):
            setattr(opts, name, False)
    return opts


def run_mapping(database_path: Path, image_dir: Path, sparse_dir: Path) -> dict:
    """Incremental SfM. Returns {model_id: pycolmap.Reconstruction}."""
    return pycolmap.incremental_mapping(
        str(database_path), str(image_dir), str(sparse_dir), options=mapping_options())


# ---------------------------------------------------------------- reading results
def registered_images(rec) -> list:
    if hasattr(rec, "reg_image_ids"):
        return [rec.images[i] for i in rec.reg_image_ids()]
    images = list(rec.images.values())
    for attr in ("has_pose", "registered"):       # name differs across versions
        if images and hasattr(images[0], attr):
            flag = lambda im: getattr(im, attr)() if callable(getattr(im, attr)) else getattr(im, attr)
            return [im for im in images if flag(im)]
    return images


def cam_to_world(image) -> np.ndarray:
    """COLMAP stores world->camera; invert it to camera->world (4x4)."""
    cfw = image.cam_from_world
    if callable(cfw):                 # a method in pycolmap >= 3.13, a property before
        cfw = cfw()
    M = np.asarray(cfw.matrix(), dtype=np.float64)   # 3x4 [R | t], world->camera
    R, t = M[:, :3], M[:, 3]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t               # camera centre in world coordinates
    return T


def frame_index(image_name: str) -> int:
    m = FRAME_RE.search(image_name)
    if m is None:
        raise ValueError(f"cannot read a frame index from image name {image_name!r}")
    return int(m.group(1))


def extract_poses(rec) -> dict[int, np.ndarray]:
    return {frame_index(im.name): cam_to_world(im) for im in registered_images(rec)}


# ---------------------------------------------------------------- one run
def run_colmap(cfg: dict, stride: int, seed: int = 0) -> dict:
    frames = sample_frames(cfg, stride)
    tag = run_tag(METHOD, cfg, stride)
    out_dir = Path(cfg["paths"]["outputs"]) / METHOD
    work_dir = out_dir / "work" / tag

    image_dir = prepare_workspace(frames, work_dir)
    database_path = work_dir / "database.db"
    sparse_dir = work_dir / "sparse"
    sparse_dir.mkdir()

    if hasattr(pycolmap, "set_random_seed"):
        pycolmap.set_random_seed(seed)   # RANSAC is random; fix it for repeatability

    timings = {}
    t_start = time.perf_counter()
    t = t_start
    extract_features(database_path, image_dir, cfg["camera"])
    timings["features_s"] = time.perf_counter() - t
    t = time.perf_counter()
    match_features(database_path)
    timings["matching_s"] = time.perf_counter() - t
    t = time.perf_counter()
    models = run_mapping(database_path, image_dir, sparse_dir)
    timings["mapping_s"] = time.perf_counter() - t
    runtime = time.perf_counter() - t_start

    poses: dict[int, np.ndarray] = {}
    if models:
        best = max(models.values(), key=lambda r: len(registered_images(r)))
        poses = extract_poses(best)

    pose_file = write_poses(out_dir / f"{tag}.txt", poses)
    n_in = len(frames)
    return {
        "method": METHOD,
        "stride": stride,
        "tag": tag,
        "num_input": n_in,
        "num_registered": len(poses),
        "recovery_rate": len(poses) / n_in,
        "num_models": len(models),
        "runtime_s": runtime,
        **timings,
        "input_frames": [fr.index for fr in frames],
        "registered_frames": sorted(poses),
        "pose_file": str(pose_file),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run COLMAP on one stride.")
    ap.add_argument("--config", default="configs/chess_seq01.yaml")
    ap.add_argument("--stride", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    r = run_colmap(load_config(args.config), args.stride, args.seed)
    print(f"\n[{r['tag']}] registered {r['num_registered']}/{r['num_input']} "
          f"({100 * r['recovery_rate']:.0f}%) in {r['runtime_s']:.1f}s, "
          f"{r['num_models']} model(s)")
    failed = sorted(set(r["input_frames"]) - set(r["registered_frames"]))
    if failed:
        print(f"not registered: {failed}")
    print(f"poses -> {r['pose_file']}")


if __name__ == "__main__":
    main()
