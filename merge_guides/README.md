# Merge guides

`main` keeps each method's results in files named after the method, so method branches merge into `main` without conflicts. Before you open a PR into `main`, follow your method's guide:

- [VGGT](VGGT.md): `feature/vggt`
- [OpenMVG](OpenMVG.md): `feature/OpenMVG`
- [COLMAP](COLMAP.md): `feature/colmap`

## Which files a method branch commits

| File | Committed by |
|---|---|
| `outputs/<method>/*.txt` | the method's branch |
| `results/runtimes_<method>.csv` | the method's branch; the runner appends one row per run |
| `results/metrics_<method>.csv` | the method's branch; `python -m shared.evaluate --methods <method>` writes it |
| `results/figures/traj_<method>.png` and `.pdf` | the method's branch |
| `results/figures/fig1` to `fig4` (`.png` and `.pdf`), `results/table1.csv`, `results/table1.tex` | only a regeneration on `main` |

Figures 1 to 4 and Table 1 hold every method, so two branches that both commit them conflict. `shared.plot_results` rewrites them on every run; leave them out of your commits:

```bash
git restore results/figures/fig1_* results/figures/fig2_* results/figures/fig3_* results/figures/fig4_* results/table1.csv results/table1.tex
```

## Regenerating Figures 1 to 4 and Table 1

After a method's PR merges, one person regenerates them from `main` in a small PR. It needs the chess data in `data/7scenes/` (see [data/README.md](../data/README.md)), since the trajectory plots read ground truth.

```bash
git checkout main
git pull
git checkout -b chore/regenerate-results
python -m shared.plot_results
git restore results/figures/traj_*
git add results/figures/fig1_* results/figures/fig2_* results/figures/fig3_* results/figures/fig4_* results/table1.csv results/table1.tex
git commit -m "chore(results): regenerate the figures and Table 1"
git push -u origin chore/regenerate-results
```

Then open a PR from `chore/regenerate-results` into `main` and merge it.
