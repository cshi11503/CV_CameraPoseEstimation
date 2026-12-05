# DUSt3R

Runs DUSt3R (S. Wang et al., "DUSt3R: Geometric 3D Vision Made Easy," CVPR 2024, arXiv:2312.14132) on the shared frame lists and writes pose files for `shared/evaluate.py`.

## Setup

1. Clone DUSt3R with its CroCo submodule, outside this repo, and point `DUST3R_ROOT` at it:
   ```bash
   git clone --recursive https://github.com/naver/dust3r.git <path>/dust3r
   export DUST3R_ROOT=<path>/dust3r
   ```
   For a clone made without `--recursive`: `git -C "$DUST3R_ROOT" submodule update --init --recursive`.
2. From the repo root, install both requirements files:
   ```bash
   python -m pip install -r requirements.txt -r methods/dust3r/requirements.txt
   ```
3. The checkpoint, `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` (about 2 GB), downloads into the Hugging Face cache (`~/.cache/huggingface/hub`) on the first run.

On a machine without CUDA, CroCo prints "cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead". The poses are the same; only the runtime grows.
