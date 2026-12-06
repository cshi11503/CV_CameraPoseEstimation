"""Run the notebook's OpenMVG pipeline on the shared experiment frames."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from shared.build_frame_list import build_frame_list, load_config
from shared.evaluate import load_runtimes
from shared.pose_utils import run_filename, write_tum


def camera_poses(data, frames):
    """Convert registered OpenMVG views to camera-to-world poses."""
    frame_ids = {Path(row["image_path"]).name: row["frame_index"] for row in frames}
    extrinsics = {item["key"]: item["value"] for item in data["extrinsics"]}
    poses = {}
    for view in data["views"]:
        info = view["value"]["ptr_wrapper"]["data"]
        if info["id_pose"] not in extrinsics:
            continue
        frame = frame_ids[info["filename"]]
        if frame in poses:
            raise ValueError(f"multiple registered views for frame {frame}")
        extrinsic = extrinsics[info["id_pose"]]
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(extrinsic["rotation"]).T
        pose[:3, 3] = extrinsic["center"]
        poses[frame] = pose
    return poses


def commands(images, matches, reconstruction, camera):
    sfm = matches / "sfm_data.json"
    pairs = matches / "pairs.bin"
    putative = matches / "matches.putative.bin"
    geometric = matches / "matches.e.bin"
    k = f"{camera['fx']:g};0;{camera['cx']:g};0;{camera['fy']:g};{camera['cy']:g};0;0;1"
    return [
        ("SfMInit_ImageListing", "-i", images, "-o", matches, "-k", k, "-c", "1"),
        ("ComputeFeatures", "-i", sfm, "-o", matches, "-m", "SIFT"),
        ("PairGenerator", "-i", sfm, "-o", pairs),
        ("ComputeMatches", "-i", sfm, "-p", pairs, "-o", putative),
        ("GeometricFilter", "-i", sfm, "-m", putative, "-g", "e", "-o", geometric),
        ("SfM", "--sfm_engine", "GLOBAL", "--input_file", sfm, "--match_file", geometric,
         "--output_dir", reconstruction, "--refine_intrinsic_config", "NONE"),
        ("ConvertSfM_DataFormat", "-i", reconstruction / "sfm_data.bin",
         "-o", reconstruction / "sfm_data.json"),
    ]


def run_stride(bin_dir, work, frames, camera, output):
    images, matches, reconstruction = (work / name for name in ("images", "matches", "reconstruction"))
    for folder in (images, matches, reconstruction):
        folder.mkdir()
    for frame in frames:
        shutil.copy2(frame["image_path"], images)

    start = time.perf_counter()
    for name, *arguments in commands(images, matches, reconstruction, camera):
        executable = bin_dir / f"openMVG_main_{name}"
        if os.name == "nt":
            executable = executable.with_suffix(".exe")
        subprocess.run([str(executable), *map(str, arguments)], check=True)

    data = json.loads((reconstruction / "sfm_data.json").read_text(encoding="utf-8"))
    poses = camera_poses(data, frames)
    scratch_pose = work / output.name
    write_tum(scratch_pose, poses)
    elapsed = time.perf_counter() - start

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as dest, scratch_pose.open("rb") as source:
        shutil.copyfileobj(source, dest)
    print(f"{output}: {len(poses)}/{len(frames)} poses, {len(data['structure'])} points, {elapsed:.3f} s")
    print(f"Reconstruction: {reconstruction}")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--bin-dir", default=os.environ.get("OPENMVG_BIN"),
                        help="directory containing the openMVG_main_* executables")
    parser.add_argument("--strides", type=int, nargs="+")
    parser.add_argument("--hardware", default=platform.processor() or platform.machine())
    args = parser.parse_args()
    if not args.bin_dir or not Path(args.bin_dir).is_dir():
        parser.error("provide an existing OpenMVG binary directory with --bin-dir or OPENMVG_BIN")
    bin_dir = Path(args.bin_dir).resolve()

    config = load_config(args.config)
    scene, sequence = config["dataset"]["scene"], config["dataset"]["sequence"]
    n = config["sampling"]["num_images"]
    strides = args.strides or config["sampling"]["strides"]
    if any(s < 1 for s in strides) or len(strides) != len(set(strides)):
        parser.error("strides must be unique positive integers")
    pose_dir = Path(config["output"]["pose_directory"]) / "openmvg"
    runtimes = Path(config["output"]["results_directory"]) / "runtimes.csv"
    previous = load_runtimes(runtimes)
    runs = []
    for stride in strides:
        output = pose_dir / run_filename("openmvg", scene, sequence, stride, n)
        if output.exists() or ("openmvg", scene, stride, n) in previous:
            parser.error(f"existing OpenMVG output for stride {stride}; use fresh output paths in a new config")
        runs.append((stride, output, build_frame_list(config, stride)))

    work_root = Path(".openmvg-runs").resolve()
    work_root.mkdir(exist_ok=True)
    runtimes.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "scene", "stride", "n", "seconds", "hardware"]
    for stride, output, frames in runs:
        work = Path(tempfile.mkdtemp(prefix=f"s{stride}_", dir=work_root))
        elapsed = run_stride(bin_dir, work, frames, config["camera"], output)
        needs_header = not runtimes.exists() or not runtimes.stat().st_size
        with runtimes.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            if needs_header:
                writer.writerow(fields)
            writer.writerow(["openmvg", scene, stride, n, f"{elapsed:.6f}", args.hardware])


if __name__ == "__main__":
    main()
