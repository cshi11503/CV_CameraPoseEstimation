# CV_CameraPoseEstimation
Final Project for Computer Vision

# Camera Pose Estimation under View Sparsity

EN.601.661 Computer Vision: Course Project

## Objective

Compare four camera pose estimation methods under
increasing image sparsity:

- COLMAP
- OpenMVG
- VGGT
- DUSt3R

## Dataset

Microsoft 7-Scenes

Initial experiment:
- Scene: chess
- Sequence: seq-01
- Images per run: 20
- Strides: 1, 2, 5, 10, 20

## Project Organization

- `configs/`: Shared experiment parameters
- `data/`: Local datasets (not committed); download steps in [data/README.md](data/README.md)
- `methods/`: Independent method implementations
- `shared/`: Sampling, scoring and plotting scripts
- `tests/`: Tests for `shared/`
- `outputs/`: Camera poses, one folder per method (only `*.txt` is committed)
- `results/`: Runtimes, metrics, figures and Table 1

## Required Pose Output

Filename:
`<method>_chess_seq01_s<stride>_n20.txt`

Each row:
`frame_index tx ty tz qx qy qz qw`

Requirements:
- Original dataset frame indices
- Camera-to-world transformations
- Quaternion order: x, y, z, w
- One row per successfully registered frame
- No fabricated poses for failed registrations

## Evaluation

- Sim(3) alignment: rotation from the camera orientations, scale and translation from the camera centers (see `workflow.txt`)
- Translation error (cm)
- Rotation error (degrees)
- Pose recovery rate
- Pose success rate (5 cm and 5 degrees)
- Runtime (seconds)

## Setup

```bash
python -m pip install -r requirements.txt
```

Then download the data as in [data/README.md](data/README.md).

## Scoring

Run from the repo root.

1. Put each run's pose file in `outputs/<method>/`.
2. Append one row per run to `results/runtimes_<method>.csv`: `method,scene,stride,n,seconds,hardware`.
3. Score every pose file and write one `results/metrics_<method>.csv` per method:
   ```bash
   python -m shared.evaluate
   ```
   `--methods dust3r vggt` scores only those methods.
4. Write Figures 1 to 4, one trajectory plot per method and Table 1 (`results/table1.csv`, `results/table1.tex`) from every `results/metrics_<method>.csv`:
   ```bash
   python -m shared.plot_results
   ```

Tests: `python -m pytest`.

## Collaboration

Each method has its own feature branch.
Submit changes to main using pull requests.
Each method commits only its own results files; Figures 1 to 4 and Table 1 are regenerated on `main` after a merge.
Before opening a PR into `main`, follow your method's guide in [merge_guides/](merge_guides/README.md).

## Status

Sampling, scoring and plotting are in `shared/`.
Each method's runner arrives from its own branch.
