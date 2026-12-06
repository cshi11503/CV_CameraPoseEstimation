# OpenMVG: before merging into `main`

`feature/OpenMVG` commits `results/runtimes.csv`, `results/metrics.csv`, Figures 1 to 4 and Table 1. On `main` these are now `results/runtimes_<method>.csv` and `results/metrics_<method>.csv`, and Figures 1 to 4 and Table 1 come only from a regeneration on `main` (see the [index](README.md)). These steps rename your files; after them, `feature/OpenMVG` merges into `main` with no conflicts. Your `.gitignore` changes merge as they are.

Run every command from the repo root.

1. Update the branch:
   ```bash
   git checkout feature/OpenMVG
   git pull
   git fetch origin
   ```
2. Take `main`'s shared scoring code. `feature/OpenMVG` holds unchanged copies of `shared/` and `tests/` from before `main` moved to per-method files, and two different copies of one file conflict:
   ```bash
   git checkout origin/main -- shared tests
   ```
3. In `methods/openmvg/run.py`, line 107, change `"runtimes.csv"` to `"runtimes_openmvg.csv"`:
   ```python
   runtimes = Path(config["output"]["results_directory"]) / "runtimes_openmvg.csv"
   ```
4. In `methods/openmvg/README.md`, lines 43 and 44, point the links at the new names: `../../results/metrics.csv` becomes `../../results/metrics_openmvg.csv`, `../../results/runtimes.csv` becomes `../../results/runtimes_openmvg.csv`, and "Use `results/metrics.csv`" becomes "Use `results/metrics_openmvg.csv`".
5. Rename the two CSVs and remove Figures 1 to 4 and Table 1. Keep `results/figures/traj_openmvg.png` and `.pdf`, `results/openmvg_run_provenance.json` and `results/colab_original/`.
   ```bash
   git mv results/runtimes.csv results/runtimes_openmvg.csv
   git mv results/metrics.csv results/metrics_openmvg.csv
   git rm results/figures/fig1_* results/figures/fig2_* results/figures/fig3_* results/figures/fig4_* results/table1.csv results/table1.tex
   ```
6. Commit:
   ```bash
   git add methods/openmvg/run.py methods/openmvg/README.md
   git commit -m "chore(openmvg): keep results in runtimes_openmvg.csv and metrics_openmvg.csv"
   ```
7. Merge `main` (no conflicts) and run the tests:
   ```bash
   git merge origin/main
   python -m pytest
   ```
8. Push, then open a PR from `feature/OpenMVG` into `main`:
   ```bash
   git push
   ```

After it merges, regenerate Figures 1 to 4 and Table 1 on `main` ([how](README.md#regenerating-figures-1-to-4-and-table-1)).
