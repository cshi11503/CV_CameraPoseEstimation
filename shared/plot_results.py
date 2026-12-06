"""Figures 1 to 4, trajectory plots and Table 1 from every results/metrics_<method>.csv.

Run from the repo root after shared.evaluate: python -m shared.plot_results [--config ...]
Uses the rows for the config's scene, sequence and image count. Writes to results/.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from shared.evaluate import align, expected_frames  # noqa: E402
from shared.pose_utils import load_gt, read_tum, run_filename  # noqa: E402

# Okabe-Ito hues in the check-in's color order; matplotlib's default cycle puts
# green and orange at colorblind Delta E 0.7. Distinct markers back up the color.
METHOD_STYLE = {
    "colmap": ("COLMAP", "#0072B2", "o"),
    "openmvg": ("OpenMVG", "#E69F00", "s"),
    "vggt": ("VGGT", "#009E73", "^"),
    "dust3r": ("DUSt3R", "#D55E00", "D"),
}
GT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"


def style(method):
    return METHOD_STYLE.get(method, (method, "#777777", "v"))


def method_order(methods):
    known = [m for m in METHOD_STYLE if m in methods]
    return known + sorted(set(methods) - set(known))


def read_metrics(path, scene, sequence, n):
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["scene"], row["sequence"], int(row["n"])) != (scene, sequence, n):
                continue
            for key in ("trans_mean_cm", "trans_median_cm", "rot_mean_deg", "rot_median_deg",
                        "recovery_pct", "success_pct"):
                row[key] = float(row[key])
            row["stride"] = int(row["stride"])
            row["seconds"] = float(row["seconds"]) if row["seconds"] else math.nan
            rows.append(row)
    return rows


def save(fig, out_dir, name):
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight", dpi=200)
    plt.close(fig)
    return paths


def style_axes(ax):
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_metric(rows, key, ylabel, strides, out_dir, name):
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for method in method_order({r["method"] for r in rows}):
        label, color, marker = style(method)
        points = sorted((r["stride"], r[key]) for r in rows if r["method"] == method)
        ax.plot(*zip(*points), color=color, marker=marker, linewidth=1.5, markersize=6, label=label)
    # Log stride spacing keeps 1, 2 and 5 apart; a linear axis stacks them at the left edge.
    ax.set_xscale("log")
    ax.set_xticks(strides)
    ax.set_xticklabels([str(s) for s in strides])
    ax.minorticks_off()
    ax.set_xlabel("Frame stride")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 105 if key.endswith("_pct") else None)
    style_axes(ax)
    ax.legend(frameon=False)
    return save(fig, out_dir, name)


def plot_trajectories(method, config, strides, pose_dir, out_dir):
    """One panel per stride: ground truth and aligned camera centers on the ground truth's two principal axes."""
    dataset, n = config["dataset"], config["sampling"]["num_images"]
    start = config["sampling"]["start_frame"]
    sequence_dir = Path(dataset["root"]) / dataset["scene"] / dataset["sequence"]
    label, color, marker = style(method)

    fig, axes = plt.subplots(1, len(strides), figsize=(2.6 * len(strides), 2.9), squeeze=False)
    for ax, stride in zip(axes[0], strides):
        ax.set_title(f"stride {stride}", fontsize=10)
        style_axes(ax)
        path = pose_dir / method / run_filename(method, dataset["scene"], dataset["sequence"], stride, n)
        frames = expected_frames(start, stride, n)
        gt = load_gt(sequence_dir, frames)
        c_gt = np.stack([gt[f][:3, 3] for f in frames])
        mean = c_gt.mean(axis=0)
        axes_2d = np.linalg.svd(c_gt - mean)[2][:2].T
        p_gt = (c_gt - mean) @ axes_2d
        ax.plot(p_gt[:, 0], p_gt[:, 1], color=GT_COLOR, linewidth=1.2, marker="o", markersize=2.5,
                label="Ground truth")
        est = read_tum(path) if path.is_file() else {}
        if len(est) < 3:
            ax.text(0.5, 0.5, "fewer than 3 poses", transform=ax.transAxes, ha="center", va="center")
        else:
            est_frames, s, R, t = align(est, gt)
            c_est = np.stack([s * R @ est[f][:3, 3] + t for f in est_frames])
            p_est = (c_est - mean) @ axes_2d
            ax.plot(p_est[:, 0], p_est[:, 1], color=color, linewidth=1.0, marker=marker, markersize=4,
                    label=f"{label} (aligned)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=8)
    axes[0][0].set_ylabel("principal axis 2 (m)", fontsize=9)
    for ax in axes[0]:
        ax.set_xlabel("principal axis 1 (m)", fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes[0][1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return save(fig, out_dir, f"traj_{method}")


def fmt(value, digits):
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def write_table(rows, results_dir):
    ordered = sorted(rows, key=lambda r: (method_order({x["method"] for x in rows}).index(r["method"]),
                                          r["stride"]))
    csv_path = results_dir / "table1.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "stride", "trans_mean_cm", "trans_median_cm", "rot_mean_deg",
                         "rot_median_deg", "recovery_pct", "success_pct", "seconds"])
        for r in ordered:
            writer.writerow([style(r["method"])[0], r["stride"],
                             fmt(r["trans_mean_cm"], 2), fmt(r["trans_median_cm"], 2),
                             fmt(r["rot_mean_deg"], 2), fmt(r["rot_median_deg"], 2),
                             fmt(r["recovery_pct"], 0), fmt(r["success_pct"], 0), fmt(r["seconds"], 1)])

    lines = [
        "% Generated by shared/plot_results.py. Needs \\usepackage{booktabs}.",
        "\\begin{tabular}{lrcccrr}",
        "\\toprule",
        "Method & Stride & Translation (cm) & Rotation ($^\\circ$) & Recovery (\\%) & "
        "Success (\\%) & Runtime (s) \\\\",
        " & & mean / median & mean / median & & & \\\\",
    ]
    previous = None
    for r in ordered:
        if r["method"] != previous:
            lines.append("\\midrule")
        name = style(r["method"])[0] if r["method"] != previous else ""
        previous = r["method"]
        lines.append(
            f"{name} & {r['stride']} & {fmt(r['trans_mean_cm'], 2)} / {fmt(r['trans_median_cm'], 2)} & "
            f"{fmt(r['rot_mean_deg'], 2)} / {fmt(r['rot_median_deg'], 2)} & "
            f"{fmt(r['recovery_pct'], 0)} & {fmt(r['success_pct'], 0)} & {fmt(r['seconds'], 1)} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    tex_path = results_dir / "table1.tex"
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    return [csv_path, tex_path]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    dataset, sampling, evaluation = config["dataset"], config["sampling"], config["evaluation"]
    results_dir = Path(config["output"]["results_directory"])
    pose_dir = Path(config["output"]["pose_directory"])
    metrics_paths = sorted(results_dir.glob("metrics_*.csv"))
    if not metrics_paths:
        print(f"no metrics_<method>.csv in {results_dir}; run python -m shared.evaluate first")
        return 1

    rows = [row for path in metrics_paths
            for row in read_metrics(path, dataset["scene"], dataset["sequence"], sampling["num_images"])]
    if not rows:
        print(f"no rows for {dataset['scene']} {dataset['sequence']} n={sampling['num_images']} "
              f"in {results_dir}/metrics_*.csv")
        return 1

    strides = sampling["strides"]
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    success_label = (f"Within {evaluation['translation_threshold_cm']:g} cm and "
                     f"{evaluation['rotation_threshold_deg']:g}° (%)")
    figures = [
        ("fig1_translation_error", "trans_median_cm", "Median translation error (cm)"),
        ("fig2_rotation_error", "rot_median_deg", "Median rotation error (°)"),
        ("fig3_recovery_rate", "recovery_pct", "Pose recovery rate (%)"),
        ("fig4_success_rate", "success_pct", success_label),
    ]
    written = []
    for name, key, ylabel in figures:
        written += plot_metric(rows, key, ylabel, strides, out_dir, name)
    for method in method_order({r["method"] for r in rows}):
        written += plot_trajectories(method, config, strides, pose_dir, out_dir)
    written += write_table(rows, results_dir)

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
