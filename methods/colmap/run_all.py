"""Run COLMAP on every stride in the config and save a summary table.

Usage (run from the repo root):
    python -m methods.colmap.run_all
    python -m methods.colmap.run_all --strides 1 5      # only some strides

Writes:
    outputs/colmap/colmap_chess_seq01_s<stride>_n20.txt  one pose file per stride
    results/colmap_chess_seq01_n20_runs.csv              one row per stride
    results/colmap_chess_seq01_n20_runs.json             same, plus frame lists
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path

from methods.colmap.run_colmap import METHOD, run_colmap
from shared.sampling import load_config

CSV_COLUMNS = [
    "method", "scene", "sequence", "stride", "status",
    "num_input", "num_registered", "recovery_rate", "num_models",
    "runtime_s", "features_s", "matching_s", "mapping_s",
    "pose_file", "error",
]


def results_stem(cfg: dict) -> str:
    ds, s = cfg["dataset"], cfg["sampling"]
    return f"{METHOD}_{ds['scene']}_{ds['sequence'].replace('-', '')}_n{s['num_images']}"


def run_one(cfg: dict, stride: int, seed: int) -> dict:
    """Run one stride. A crash is recorded as a row instead of stopping the batch."""
    base = {"method": METHOD, "scene": cfg["dataset"]["scene"],
            "sequence": cfg["dataset"]["sequence"], "stride": stride}
    try:
        r = run_colmap(cfg, stride, seed)
        return {**base, **r, "status": "ok", "error": ""}
    except Exception as e:                        # keep going with the next stride
        traceback.print_exc()
        return {**base, "status": "error", "error": f"{type(e).__name__}: {e}",
                "num_input": cfg["sampling"]["num_images"], "num_registered": 0,
                "recovery_rate": 0.0}


def save(rows: list[dict], results_dir: Path, stem: str) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{stem}_runs.csv"
    json_path = results_dir / f"{stem}_runs.json"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _fmt(row.get(k, "")) for k in CSV_COLUMNS})
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    return csv_path, json_path


def _fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else v


def main() -> None:
    ap = argparse.ArgumentParser(description="Run COLMAP on all strides.")
    ap.add_argument("--config", default="configs/chess_seq01.yaml")
    ap.add_argument("--strides", type=int, nargs="+",
                    help="override the strides listed in the config")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    strides = args.strides or cfg["sampling"]["strides"]
    stem = results_stem(cfg)
    results_dir = Path(cfg["paths"]["results"])

    rows = []
    for stride in strides:
        print(f"\n===== COLMAP stride {stride} =====", flush=True)
        rows.append(run_one(cfg, stride, args.seed))
        csv_path, json_path = save(rows, results_dir, stem)   # save after every stride

    print("\nstride  status  registered  recovery  models  runtime")
    for r in rows:
        runtime = f"{r['runtime_s']:.1f}s" if "runtime_s" in r else "-"
        print(f"{r['stride']:>6}  {r['status']:<6}  "
              f"{r['num_registered']:>4}/{r['num_input']:<5}  "
              f"{100 * r['recovery_rate']:>6.0f}%  {r.get('num_models', '-'):>6}  {runtime:>7}")
    print(f"\nsaved {csv_path}\n      {json_path}")


if __name__ == "__main__":
    main()
