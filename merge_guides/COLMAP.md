# COLMAP: before merging into `main`

`feature/colmap` has no results files yet, so it merges into `main` without conflicts. When you add the runner and its results, use these names so it stays that way (the [index](README.md) has the full table):

1. Pose files: `outputs/colmap/colmap_chess_seq01_s<stride>_n20.txt`, in the TUM format from the root [README](../README.md#required-pose-output).
2. Runtimes: the runner appends one row per run to `results/runtimes_colmap.csv`, with the header `method,scene,stride,n,seconds,hardware`.
3. Metrics: `python -m shared.evaluate --methods colmap` writes `results/metrics_colmap.csv`.
4. Trajectory figure: `python -m shared.plot_results` writes `results/figures/traj_colmap.png` and `.pdf`. It also rewrites Figures 1 to 4 and Table 1; leave those out:
   ```bash
   git restore results/figures/fig1_* results/figures/fig2_* results/figures/fig3_* results/figures/fig4_* results/table1.csv results/table1.tex
   ```
5. Commit only COLMAP's files:
   ```bash
   git add methods/colmap outputs/colmap results/runtimes_colmap.csv results/metrics_colmap.csv results/figures/traj_colmap.png results/figures/traj_colmap.pdf
   ```
6. Before opening the PR into `main`, merge `main` and run the tests:
   ```bash
   git fetch origin
   git merge origin/main
   python -m pytest
   ```

After it merges, regenerate Figures 1 to 4 and Table 1 on `main` ([how](README.md#regenerating-figures-1-to-4-and-table-1)).
