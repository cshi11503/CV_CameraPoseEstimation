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

## Run

From the repo root, with `DUST3R_ROOT` set:

```bash
python -m methods.dust3r.run                              # every stride in configs/experiment.yaml
python -m methods.dust3r.run --strides 1 --num-images 5   # smoke test
```

Each run writes `outputs/dust3r/dust3r_<scene>_<seq>_s<stride>_n<N>.txt` and appends a row to `results/runtimes_dust3r.csv`. The runtime covers image loading through pose extraction, not model loading.

Settings: 512 px input (640x480 becomes 512x384, no crop); a complete scene graph, symmetrized; global alignment from a minimum spanning tree, 300 cosine-schedule iterations at learning rate 0.01; focal length and principal point fixed to the config's values scaled by 0.8 (420 px, (256, 192)).

On a machine without CUDA, CroCo prints "cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead". The poses are the same; only the runtime grows.

## Run on Colab

[`dust3r_colab.ipynb`](dust3r_colab.ipynb) runs the sweep on a Colab GPU with the same steps that made the results below: it clones this repo and DUSt3R, downloads chess seq-01, runs one process per stride, scores the runs and downloads a zip.

1. Open the notebook in Colab: `https://colab.research.google.com/github/cshi11503/CV_CameraPoseEstimation/blob/feature/colab/methods/dust3r/dust3r_colab.ipynb`.
2. Runtime > Change runtime type: L4 GPU, High-RAM on.
3. In the first cell, set `BRANCH` (the branch to run) and `STRIDES`. Runtime > Run all. The chess download is 3.1 GB, and on an L4 each stride takes about 3.5 minutes.
4. The last cell downloads `dust3r_colab_results.zip`: pose files, `results/runtimes_dust3r.csv`, `results/metrics_dust3r.csv`, a log per stride and `environment.txt`. From the repo root, extract the pose files and results, leaving the logs in the zip:
   ```bash
   unzip -o dust3r_colab_results.zip 'outputs/*' 'results/*'
   ```

The sweep cell removes only the pose files and runtime rows of the strides it reruns, so the zip keeps the other strides' committed rows.

To reuse the notebook for another method, change these cells: section 3 (clone the method's code, if it lives outside this repo), section 4 (its packages), section 6 (`python -m methods.<method>.run` in place of `methods.dust3r.run`, and `outputs/<method>/` and `results/runtimes_<method>.csv` in the cleanup), section 7 (`--methods <method>`) and section 8 (zip `outputs/<method>/*.txt`, `results/runtimes_<method>.csv` and `results/metrics_<method>.csv`). The GPU check, the clone of this repo and the data download stay as they are.

## Results

Chess seq-01, 20 images per run, one process per stride on a Colab NVIDIA L4 (PyTorch 2.14.1, CUDA 13.0), with DUSt3R at commit `4c24a6e` (CroCo `d7de070`). Strides 1 to 20 ran in one session, about 19 minutes in all; strides 30 and 40 ran in a later L4 session with the same software. Scored by `shared.evaluate`; every value is in `results/metrics_dust3r.csv`, and figures are in `results/figures/`.

| Stride | Translation, median (cm) | Rotation, median (°) | Recovery (%) | Within 5 cm and 5° (%) | Runtime (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.53 | 0.31 | 100 | 100 | 209.4 |
| 2 | 1.50 | 0.25 | 100 | 100 | 211.4 |
| 5 | 1.56 | 0.46 | 100 | 100 | 212.4 |
| 10 | 2.56 | 0.79 | 100 | 100 | 212.1 |
| 20 | 3.57 | 1.30 | 100 | 75 | 213.4 |
| 30 | 5.06 | 1.75 | 100 | 45 | 211.6 |
| 40 | 3.85 | 1.47 | 100 | 65 | 211.8 |

- Every run registers all 20 frames. Both errors grow with stride up to stride 30; stride 40 falls between strides 20 and 30. Each stride is one run on one 20-frame sample, so the stride 30 peak is a single measurement.
- The five frames that miss at stride 20 are the trajectory's ends (frames 0 and 320 to 380). All five miss on translation (5.5 to 7.9 cm); their rotation errors stay under 2.2°.
- At stride 30, 11 frames miss, spread along the trajectory; at stride 40, 7 do. Every miss from stride 20 to 40 is on translation (5.0 to 10.7 cm), with rotation error under 4.4°.
- Runtime does not depend on stride: the complete graph is 380 pairs at every stride, so stride changes what the images show, not how much work there is.
- Stride 1 spans under 3 cm, so its translation error says little: the fitted Sim(3) scale can shrink a noisy estimate toward the ground truth centroid, which `traj_dust3r` shows.
- The same stride 1 run on the laptop CPU (Intel i5-1335U) took 6,252.8 s, 30 times the L4, and agreed with the L4 run to 0.06° per camera and 0.4% in scale, with the same 0.53 cm median.
