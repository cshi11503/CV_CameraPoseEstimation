"""Score every pose file under outputs/ against 7-Scenes ground truth.

Run from the repo root: python -m shared.evaluate [--config ...] [--methods ...]
Reads results/runtimes_<method>.csv and writes results/metrics_<method>.csv for each method
scored, holding exactly that method's runs from this call.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np
import yaml

from shared.pose_utils import align_sim3, load_gt, read_tum, rotation_error_deg

RUN_NAME = re.compile(
    r"^(?P<method>[A-Za-z0-9]+)_(?P<scene>[A-Za-z0-9]+)_seq(?P<seq>\d+)"
    r"_s(?P<stride>\d+)_n(?P<n>\d+)\.txt$"
)

METRIC_FIELDS = [
    "method", "scene", "sequence", "stride", "n", "registered",
    "trans_mean_cm", "trans_median_cm", "rot_mean_deg", "rot_median_deg",
    "recovery_pct", "success_pct", "seconds", "hardware",
]


def expected_frames(start, stride, n):
    return [start + i * stride for i in range(n)]


def align(est, gt):
    """Fit Sim(3) from estimated to ground truth poses over the registered frames.

    Returns (frames, s, R, t). Raises ValueError below 3 frames.
    """
    frames = sorted(est)
    s, R, t = align_sim3([est[f] for f in frames], [gt[f] for f in frames])
    return frames, s, R, t


def score_run(est, gt, expected, trans_thresh_cm, rot_thresh_deg):
    unexpected = sorted(set(est) - set(expected))
    if unexpected:
        raise ValueError(f"frames outside the run's frame list: {unexpected}")

    n = len(expected)
    registered = len(est)
    metrics = {
        "n": n,
        "registered": registered,
        "recovery_pct": 100.0 * registered / n,
        "trans_mean_cm": np.nan, "trans_median_cm": np.nan,
        "rot_mean_deg": np.nan, "rot_median_deg": np.nan,
        "success_pct": 0.0,
    }
    if registered < 3:
        return metrics

    frames, s, R, t = align(est, gt)
    trans_cm = np.array([
        100.0 * np.linalg.norm(s * R @ est[f][:3, 3] + t - gt[f][:3, 3]) for f in frames
    ])
    rot_deg = np.array([rotation_error_deg(gt[f][:3, :3], R @ est[f][:3, :3]) for f in frames])
    success = np.count_nonzero((trans_cm <= trans_thresh_cm) & (rot_deg <= rot_thresh_deg))
    metrics.update(
        trans_mean_cm=trans_cm.mean(), trans_median_cm=np.median(trans_cm),
        rot_mean_deg=rot_deg.mean(), rot_median_deg=np.median(rot_deg),
        success_pct=100.0 * success / n,
    )
    return metrics


def load_runtimes(path):
    """Map (method, scene, stride, n) to (seconds, hardware); a later row wins."""
    runtimes = {}
    if not Path(path).is_file():
        return runtimes
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["method"], row["scene"], int(row["stride"]), int(row["n"]))
            runtimes[key] = (row["seconds"], row["hardware"])
    return runtimes


def find_runs(pose_dir, methods=None):
    runs = []
    for path in sorted(Path(pose_dir).glob("*/*.txt")):
        match = RUN_NAME.match(path.name)
        if not match:
            print(f"skipping {path}: name does not match <method>_<scene>_seqNN_s<stride>_n<N>.txt")
            continue
        if path.parent.name != match["method"]:
            print(f"skipping {path}: file is not under outputs/{match['method']}/")
            continue
        if methods and match["method"] not in methods:
            continue
        runs.append((path, match))
    return runs


def format_value(value):
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def print_table(rows):
    columns = ["method", "scene", "sequence", "stride", "n", "registered",
               "trans_median_cm", "rot_median_deg", "recovery_pct", "success_pct", "seconds"]
    cells = [[format_value(r[c]) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    print("  ".join(c.rjust(w) for c, w in zip(columns, widths)))
    for row in cells:
        print("  ".join(v.rjust(w) for v, w in zip(row, widths)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--methods", nargs="*", help="score only these methods")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    root = Path(config["dataset"]["root"])
    start = config["sampling"]["start_frame"]
    trans_thresh = config["evaluation"]["translation_threshold_cm"]
    rot_thresh = config["evaluation"]["rotation_threshold_deg"]
    pose_dir = Path(config["output"]["pose_directory"])
    results_dir = Path(config["output"]["results_directory"])

    runs = find_runs(pose_dir, args.methods)
    if not runs:
        print(f"no pose files under {pose_dir}/")
        return 0

    methods = sorted({match["method"] for _, match in runs})
    runtimes = {m: load_runtimes(results_dir / f"runtimes_{m}.csv") for m in methods}
    rows = []
    for path, match in runs:
        stride, n = int(match["stride"]), int(match["n"])
        sequence = f"seq-{match['seq']}"
        expected = expected_frames(start, stride, n)
        gt = load_gt(root / match["scene"] / sequence, expected)
        metrics = score_run(read_tum(path), gt, expected, trans_thresh, rot_thresh)
        method = match["method"]
        seconds, hardware = runtimes[method].get((method, match["scene"], stride, n), ("", ""))
        rows.append({
            "method": match["method"], "scene": match["scene"], "sequence": sequence,
            "stride": stride, **metrics, "seconds": seconds, "hardware": hardware,
        })

    rows.sort(key=lambda r: (r["method"], r["scene"], r["sequence"], r["n"], r["stride"]))
    results_dir.mkdir(parents=True, exist_ok=True)
    print_table(rows)
    for method in methods:
        path = results_dir / f"metrics_{method}.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows({k: format_value(r[k]) for k in METRIC_FIELDS}
                             for r in rows if r["method"] == method)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
