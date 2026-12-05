"""Estimate camera poses with DUSt3R for the strides in configs/experiment.yaml.

Run from the repo root: python -m methods.dust3r.run [--dust3r-root PATH]
"""

import argparse
import os
import sys
from pathlib import Path

import torch

MODEL_NAME = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"


def import_dust3r(root):
    """Put a DUSt3R clone on the import path and return its model class."""
    if not root:
        sys.exit("set DUST3R_ROOT or pass --dust3r-root (see methods/dust3r/README.md)")
    root = Path(root)
    if not (root / "dust3r" / "model.py").is_file():
        sys.exit(f"{root} is not a DUSt3R clone: dust3r/model.py is missing")
    if not (root / "croco" / "models" / "croco.py").is_file():
        sys.exit(f"{root}/croco is empty: run git -C {root} submodule update --init --recursive")
    sys.path.insert(0, str(root))
    from dust3r.model import AsymmetricCroCo3DStereo
    return AsymmetricCroCo3DStereo


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dust3r-root", default=os.environ.get("DUST3R_ROOT"),
                        help="DUSt3R clone with its croco submodule (default: $DUST3R_ROOT)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(0)
    if args.threads:
        torch.set_num_threads(args.threads)

    model_class = import_dust3r(args.dust3r_root)
    model = model_class.from_pretrained(MODEL_NAME).to(args.device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_NAME}: {n_params / 1e6:.0f}M parameters on {args.device}, "
          f"{torch.get_num_threads()} threads")
    return 0


if __name__ == "__main__":
    sys.exit(main())
