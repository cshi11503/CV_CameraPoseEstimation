"""Estimate camera poses with DUSt3R for the strides in configs/experiment.yaml.

Run from the repo root: python -m methods.dust3r.run [--strides 1 2] [--num-images N]
"""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from shared.build_frame_list import build_frame_list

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
    from dust3r.image_pairs import make_pairs
    from dust3r.inference import inference
    from dust3r.model import AsymmetricCroCo3DStereo
    from dust3r.utils.image import load_images
    return SimpleNamespace(model_class=AsymmetricCroCo3DStereo, load_images=load_images,
                           make_pairs=make_pairs, inference=inference)


def run_stride(d3, model, frames, device):
    """Pairwise DUSt3R predictions for one run's frames."""
    imgs = d3.load_images([fr["image_path"] for fr in frames], size=IMAGE_SIZE, verbose=False)
    height, width = imgs[0]["true_shape"][0]
    pairs = d3.make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
    print(f"  {len(imgs)} images at {width}x{height}, {len(pairs)} pairs")
    return d3.inference(pairs, model, device, batch_size=1, verbose=True)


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

    for stride in strides:
        frames = build_frame_list(config, stride)
        print(f"stride {stride}: frames {frames[0]['frame_index']} to {frames[-1]['frame_index']}")
        run_stride(d3, model, frames, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
