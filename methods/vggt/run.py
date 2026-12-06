import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

# Shared project utilities
from shared.build_frame_list import build_frame_list
from shared.pose_utils import run_filename, write_tum

# VGGT utilities
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

MODEL_NAME = "facebook/VGGT-1B"

def extrinsic_to_c2w(extrinsic):
    """Convert a 3x4 world-to-camera extrinsic to a 4x4 camera-to-world pose."""

    R = extrinsic[:, :3]
    t = extrinsic[:, 3]

    T = np.eye(4)

    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ t

    return T
def run_stride(model, frames, device):
    """Estimate camera-to-world poses using VGGT."""

    # Synchronize GPU before starting the timer
    torch.cuda.synchronize(device)
    start = time.perf_counter()

    # 1. Extract image paths
    image_paths = [fr["image_path"] for fr in frames]

    print(f"Processing {len(image_paths)} images")

    # 2. Load and preprocess images
    images = load_and_preprocess_images(image_paths)
    images = images.to(device)

    print(f"Image shape: {images.shape}")

    images = images.unsqueeze(0)

    # 3. VGGT inference
    with torch.inference_mode():

        with torch.autocast(
            device_type="cuda",
            #dtype=torch.bfloat16
            dtype=(
                torch.bfloat16
                if torch.cuda.get_device_capability(device)[0] >= 8
                else torch.float16
)
        ):
            aggregated_tokens, ps_idx = model.aggregator(images)

        pose_enc = model.camera_head(aggregated_tokens)[-1]

        # 4. Decode camera parameters
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            pose_enc.float(),
            images.shape[-2:]
        )

    # 5. Convert tensors to NumPy
    extrinsics = extrinsics.squeeze(0).cpu().numpy()

    # 6. Convert world-to-camera to camera-to-world
    poses = {}

    for fr, extrinsic in zip(frames, extrinsics):

        frame_index = fr["frame_index"]

        poses[frame_index] = extrinsic_to_c2w(extrinsic)

    # 7. Measure runtime
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start

    print(f"Estimated {len(poses)} camera poses")
    print(f"Runtime: {seconds:.3f} seconds")

    return poses, seconds

def load_model(device):
    """Load the pretrained VGGT model."""

    print("Loading VGGT model...")

    model = VGGT.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()

    print("VGGT model loaded successfully!")

    return model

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
            writer.writerow([
                "method",
                "scene",
                "stride",
                "n",
                "seconds",
                "hardware"
            ])

        writer.writerow(row)

def parse_args(argv=None):

    parser = argparse.ArgumentParser(
        description="Estimate camera poses using VGGT."
    )

    parser.add_argument(
        "--config",
        default="configs/experiment.yaml"
    )

    parser.add_argument(
        "--strides",
        type=int,
        nargs="+",
        help="Override the config's sampling strides"
    )

    parser.add_argument(
        "--num-images",
        type=int,
        help="Override the number of input images"
    )

    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda"]
    )

    return parser.parse_args(argv)

def main(argv=None):

    # 1. Parse command-line arguments
    args = parse_args(argv)

    # 2. Load experiment configuration
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Override number of images if specified
    if args.num_images is not None:
        config["sampling"]["num_images"] = args.num_images

    # Determine sampling strides
    strides = args.strides or config["sampling"]["strides"]

    # 3. Set random seed
    torch.manual_seed(0)

    # 4. Load VGGT model once
    model = load_model(args.device)

    # 5. Print model information
    n_params = sum(p.numel() for p in model.parameters())

    print(f"Model: {MODEL_NAME}")
    print(f"Parameters: {n_params / 1e6:.0f}M")
    print(f"Device: {args.device}")

    dataset = config["dataset"]
    hardware = hardware_name(args.device)

    # 6. Run experiments
    for stride in strides:

        print(f"\n{'=' * 50}")
        print(f"Running VGGT with stride {stride}")
        print(f"{'=' * 50}")

        # Select input frames
        frames = build_frame_list(config, stride)

        print(
            f"Frames {frames[0]['frame_index']} "
            f"to {frames[-1]['frame_index']}"
        )

        # Reset GPU memory statistics
        torch.cuda.reset_peak_memory_stats()

        # Run VGGT inference
        poses, seconds = run_stride(
            model,
            frames,
            args.device
        )

        # Generate output path
        path = (
            Path(config["output"]["pose_directory"])
            / "vggt"
            / run_filename(
                "vggt",
                dataset["scene"],
                dataset["sequence"],
                stride,
                len(frames)
            )
        )

        # Save camera poses
        write_tum(path, poses)

        # Record runtime
        record_runtime(
            Path(config["output"]["results_directory"])
            / "runtimes.csv",
            [
                "vggt",
                dataset["scene"],
                stride,
                len(frames),
                f"{seconds:.3f}",
                hardware
            ]
        )

        # Print experiment summary
        print(f"Saved {len(poses)} poses to {path}")
        print(f"Runtime: {seconds:.3f} seconds")

        peak_memory = (
            torch.cuda.max_memory_allocated() / 1024**3
        )

        print(f"Peak GPU memory: {peak_memory:.2f} GB")

    return 0


if __name__ == "__main__":
    sys.exit(main())