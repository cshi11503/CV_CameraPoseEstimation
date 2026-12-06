# VGGT: before merging into `main`

`feature/vggt` commits `results/runtimes.csv`, `results/metrics.csv`, Figures 1 to 4 and Table 1. On `main` these are now `results/runtimes_<method>.csv` and `results/metrics_<method>.csv`, and Figures 1 to 4 and Table 1 come only from a regeneration on `main` (see the [index](README.md)). These steps rename your files; after them, `feature/vggt` merges into `main` with no conflicts.

Run every command from the repo root.

1. Update the branch:
   ```bash
   git checkout feature/vggt
   git pull
   ```
2. In `methods/vggt/run.py`, line 260, change `"runtimes.csv"` to `"runtimes_vggt.csv"`:
   ```python
   record_runtime(
       Path(config["output"]["results_directory"])
       / "runtimes_vggt.csv",
   ```
3. Rename the two CSVs and remove Figures 1 to 4 and Table 1. Keep `results/figures/traj_vggt.png` and `.pdf`.
   ```bash
   git mv results/runtimes.csv results/runtimes_vggt.csv
   git mv results/metrics.csv results/metrics_vggt.csv
   git rm results/figures/fig1_* results/figures/fig2_* results/figures/fig3_* results/figures/fig4_* results/table1.csv results/table1.tex
   ```
4. Add the stride 30 and 40 pose files. `results/metrics.csv` has VGGT rows for strides 30 and 40, but `outputs/vggt/` stops at stride 20, so rerunning `shared.evaluate` would drop those two rows. Copy both files from the run that made them into `outputs/vggt/`, then:
   ```bash
   git add outputs/vggt/vggt_chess_seq01_s30_n20.txt outputs/vggt/vggt_chess_seq01_s40_n20.txt
   ```
5. Commit:
   ```bash
   git add methods/vggt/run.py
   git commit -m "chore(vggt): keep results in runtimes_vggt.csv and metrics_vggt.csv"
   ```
6. Merge `main` (no conflicts) and run the tests:
   ```bash
   git fetch origin
   git merge origin/main
   python -m pytest
   ```
7. Push, then open a PR from `feature/vggt` into `main`:
   ```bash
   git push
   ```

After it merges, regenerate Figures 1 to 4 and Table 1 on `main` ([how](README.md#regenerating-figures-1-to-4-and-table-1)).
