"""Estimate camera poses with DUSt3R for the strides in configs/experiment.yaml.

Run from the repo root: python -m methods.dust3r.run [--strides 1 2] [--num-images N]
"""

import argparse
import csv
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from shared.build_frame_list import build_frame_list
from shared.pose_utils import run_filename, write_tum

MODEL_NAME = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
IMAGE_SIZE = 512


def import_dust3r(root):
    """Put a DUSt3R clone on the import path and return the parts the runner uses."""
    if not root:
        sys.exit("set DUST3R_ROOT or pass --dust3r-root (see methods/dust3r/README.md)")
    root = Path(root)
    if not (root / "dust3r" / "model.py").is_file():
        sys.exit(f"{root} is not a DUSt3R clone: dust3r/model.py is missing")
    if not (root / "croco" / "models" / "croco.py").is_file():
        sys.exit(f"{root}/croco is empty: run git -C {root} submodule update --init --recursive")
    sys.path.insert(0, str(root))
    from dust3r.cloud_opt import GlobalAlignerMode, global_aligner
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    return SimpleNamespace(model_class=AsymmetricCroCo3DStereo, load_images=load_images,
                           make_pairs=make_pairs, inference=inference,
                           global_aligner=global_aligner, aligner_mode=GlobalAlignerMode)


def scaled_intrinsics(camera, height, width):
    """The config's intrinsics mapped onto DUSt3R's resized, center-cropped input of height x width."""
    if camera["fx"] != camera["fy"]:
        sys.exit("DUSt3R takes one focal length, but the config's fx and fy differ")
    scale = IMAGE_SIZE / max(camera["width"], camera["height"])
    resized_w, resized_h = round(camera["width"] * scale), round(camera["height"] * scale)
    focal = camera["fx"] * scale
    pp = (camera["cx"] * scale - (resized_w - width) / 2, camera["cy"] * scale - (resized_h - height) / 2)
    return focal, pp


def cpu_name():
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware_name(device):
    if device.startswith("cuda"):
        return f"{torch.cuda.get_device_name(torch.device(device))} ({device})"
    return f"{cpu_name()} ({device})"


def record_runtime(path, row):
    path = Path(path)
    new_file = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["method", "scene", "stride", "n", "seconds", "hardware"])
        writer.writerow(row)


def run_stride(d3, model, frames, camera, device):
    """Camera-to-world 4x4 poses keyed by dataset frame index, and the seconds they took.

    The clock covers image loading through pose extraction; model loading is outside it.
    """
    start = time.perf_counter()
    imgs = d3.load_images([fr["image_path"] for fr in frames], size=IMAGE_SIZE, verbose=False)
    height, width = imgs[0]["true_shape"][0]
    pairs = d3.make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    print(f"  {len(imgs)} images at {width}x{height}, {len(pairs)} pairs")
    output = d3.inference(pairs, model, device, batch_size=1, verbose=True)

    # optimize_pp=True only so preset_principal_point may set it; the preset then freezes it.
    scene = d3.global_aligner(output, device=device, mode=d3.aligner_mode.PointCloudOptimizer,
                              optimize_pp=True, verbose=False)
    focal, pp = scaled_intrinsics(camera, height, width)
    scene.preset_focal([focal] * len(imgs))
    scene.preset_principal_point([np.array(pp)] * len(imgs))
    loss = scene.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01)
    cam_to_world = scene.get_im_poses().detach().cpu().numpy()
    seconds = time.perf_counter() - start

    focals = scene.get_focals().detach().cpu().numpy().ravel()
    pps = scene.get_principal_points().detach().cpu().numpy()
    print(f"  global alignment loss {float(loss):.5f}; focal {focals.min():.2f} to {focals.max():.2f} px; "
          f"principal point {pps.min(axis=0).round(2).tolist()} to {pps.max(axis=0).round(2).tolist()}")
    return {fr["frame_index"]: T for fr, T in zip(frames, cam_to_world)}, seconds


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--strides", type=int, nargs="+", help="default: the config's strides")
    parser.add_argument("--num-images", type=int, help="override the config's N, for smoke tests")
    parser.add_argument("--dust3r-root", default=os.environ.get("DUST3R_ROOT"),
                        help="DUSt3R clone with its croco submodule (default: $DUST3R_ROOT)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if args.num_images:
        config["sampling"]["num_images"] = args.num_images
    strides = args.strides or config["sampling"]["strides"]

    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)

    d3 = import_dust3r(args.dust3r_root)
    model = d3.model_class.from_pretrained(MODEL_NAME).to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_NAME}: {n_params / 1e6:.0f}M parameters on {args.device}, "
          f"{torch.get_num_threads()} threads")

    dataset = config["dataset"]
    hardware = hardware_name(args.device)
    for stride in strides:
        frames = build_frame_list(config, stride)
        print(f"stride {stride}: frames {frames[0]['frame_index']} to {frames[-1]['frame_index']}")
        poses, seconds = run_stride(d3, model, frames, config["camera"], args.device)
        path = (Path(config["output"]["pose_directory"]) / "dust3r" /
                run_filename("dust3r", dataset["scene"], dataset["sequence"], stride, len(frames)))
        write_tum(path, poses)
        record_runtime(Path(config["output"]["results_directory"]) / "runtimes_dust3r.csv",
                       ["dust3r", dataset["scene"], stride, len(frames), f"{seconds:.1f}", hardware])
        print(f"  wrote {len(poses)} poses to {path} ({seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
