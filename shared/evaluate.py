"""Evaluate estimated pose files against 7-Scenes ground truth.

Works for any method that writes the shared pose format to
    outputs/<method>/<method>_chess_seq01_s<stride>_n20.txt

Metrics per (method, stride):
    recovery rate       registered frames / input frames
    translation error   cm, after Sim(3) alignment (median and mean)
    rotation error      degrees, after Sim(3) alignment (median and mean)
    success rate        frames under 5 cm AND 5 deg / input frames
                        (unregistered frames count as failures)
    runtime             seconds, read from results/<method>_..._runs.csv if present

Usage (run from the repo root):
    python -m shared.evaluate --methods colmap
    python -m shared.evaluate --methods colmap openmvg vggt dust3r
    python -m shared.evaluate --methods colmap --align orientation
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from shared.pose_io import read_poses
from shared.sampling import load_config, load_gt_pose, run_tag, sample_frames

M_TO_CM = 100.0              # 7-Scenes ground truth is in metres
MIN_FRAMES_TO_ALIGN = 3      # Sim(3) needs at least 3 non-collinear points
NEAR_LINEAR_RATIO = 0.1      # warn when the trajectory is almost a straight line


# ---------------------------------------------------------------- alignment
def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """Find s, R, t minimising sum ||dst_i - (s R src_i + t)||^2 (Umeyama 1991).

    src, dst: (N, 3) camera centres (estimated, ground truth).
    """
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    if var_s < 1e-12:
        raise ValueError("estimated camera centres are all at the same point")
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:   # avoid returning a reflection
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return s, R, t


def orientation_sim3(R_src, c_src, R_dst, c_dst):
    """Rotation from the camera orientations, then scale/translation from centres.

    More stable than Umeyama when the cameras lie almost on a line (tiny strides),
    because the rotation no longer depends on the spread of the centres.
    """
    M = np.einsum("nij,nkj->ik", R_dst, R_src)      # sum of R_dst_i @ R_src_i^T
    U, _, Vt = np.linalg.svd(M)
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    mu_s, mu_d = c_src.mean(0), c_dst.mean(0)
    x = (c_src - mu_s) @ R.T
    y = c_dst - mu_d
    denom = (x ** 2).sum()
    if denom < 1e-12:
        raise ValueError("estimated camera centres are all at the same point")
    s = (x * y).sum() / denom
    t = mu_d - s * R @ mu_s
    return s, R, t


def rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Angle of rotation matrices (N, 3, 3), in degrees."""
    cos = (np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ---------------------------------------------------------------- one run
def evaluate_run(est: dict[int, np.ndarray], gt: dict[int, np.ndarray],
                 align: str = "umeyama", trans_thresh_cm: float = 5.0,
                 rot_thresh_deg: float = 5.0):
    """Compare {frame: 4x4 c2w} estimates with ground truth for the same input frames.

    Returns (summary dict, list of per-frame dicts).
    """
    extra = sorted(set(est) - set(gt))
    if extra:
        raise ValueError(f"pose file has frames that were not in the input: {extra[:5]}")
    num_input = len(gt)
    frames = sorted(est)
    summary = {"num_input": num_input, "num_registered": len(frames),
               "recovery_rate": len(frames) / num_input, "align": align}

    if len(frames) < MIN_FRAMES_TO_ALIGN:
        nan = float("nan")
        summary.update(status="too_few_to_align", scale=nan,
                       trans_median_cm=nan, trans_mean_cm=nan,
                       rot_median_deg=nan, rot_mean_deg=nan,
                       num_success=0, success_rate=0.0)
        return summary, []

    T_e = np.stack([est[i] for i in frames])
    T_g = np.stack([gt[i] for i in frames])
    R_e, c_e = T_e[:, :3, :3], T_e[:, :3, 3]
    R_g, c_g = T_g[:, :3, :3], T_g[:, :3, 3]

    sv = np.linalg.svd(c_g - c_g.mean(0), compute_uv=False)
    near_linear = bool(sv[1] < NEAR_LINEAR_RATIO * sv[0])

    if align == "umeyama":
        s, R, t = umeyama_sim3(c_e, c_g)
    elif align == "orientation":
        s, R, t = orientation_sim3(R_e, c_e, R_g, c_g)
    else:
        raise ValueError(f"unknown alignment {align!r}")

    c_al = s * c_e @ R.T + t                          # aligned camera centres
    R_al = np.einsum("ij,njk->nik", R, R_e)           # aligned orientations
    trans_err = np.linalg.norm(c_al - c_g, axis=1) * M_TO_CM
    rot_err = rotation_angle_deg(np.einsum("nji,njk->nik", R_g, R_al))  # R_g^T R_al
    success = (trans_err < trans_thresh_cm) & (rot_err < rot_thresh_deg)

    summary.update(status="ok", scale=float(s), near_linear=near_linear,
                   trans_median_cm=float(np.median(trans_err)),
                   trans_mean_cm=float(trans_err.mean()),
                   rot_median_deg=float(np.median(rot_err)),
                   rot_mean_deg=float(rot_err.mean()),
                   num_success=int(success.sum()),
                   success_rate=float(success.sum()) / num_input)
    per_frame = [{"frame_index": f, "trans_err_cm": float(te), "rot_err_deg": float(re),
                  "success": bool(ok)}
                 for f, te, re, ok in zip(frames, trans_err, rot_err, success)]
    return summary, per_frame


# ---------------------------------------------------------------- batch over files
def load_runtimes(cfg: dict, method: str) -> dict[int, float]:
    """Read runtime_s per stride from results/<method>_<scene>_<seq>_n<N>_runs.csv."""
    ds, s = cfg["dataset"], cfg["sampling"]
    stem = f"{method}_{ds['scene']}_{ds['sequence'].replace('-', '')}_n{s['num_images']}"
    path = Path(cfg["paths"]["results"]) / f"{stem}_runs.csv"
    runtimes: dict[int, float] = {}
    if path.exists():
        with open(path) as f:
            for row in csv.DictReader(f):
                if row.get("runtime_s"):
                    runtimes[int(row["stride"])] = float(row["runtime_s"])
    return runtimes


SUMMARY_COLUMNS = [
    "method", "stride", "status", "num_input", "num_registered", "recovery_rate",
    "trans_median_cm", "trans_mean_cm", "rot_median_deg", "rot_mean_deg",
    "num_success", "success_rate", "runtime_s", "scale", "align", "near_linear",
]


def _fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.3f}"
    return v


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in columns})


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate pose files against ground truth.")
    ap.add_argument("--config", default="configs/chess_seq01.yaml")
    ap.add_argument("--methods", nargs="+", default=["colmap"])
    ap.add_argument("--strides", type=int, nargs="+")
    ap.add_argument("--align", choices=["umeyama", "orientation"], default="umeyama")
    args = ap.parse_args()

    cfg = load_config(args.config)
    strides = args.strides or cfg["sampling"]["strides"]
    outputs = Path(cfg["paths"]["outputs"])
    summary_rows, frame_rows = [], []

    for method in args.methods:
        runtimes = load_runtimes(cfg, method)
        for stride in strides:
            frames = sample_frames(cfg, stride, check_exists=False)
            gt = {fr.index: load_gt_pose(fr.pose_path) for fr in frames}
            pose_file = outputs / method / f"{run_tag(method, cfg, stride)}.txt"
            base = {"method": method, "stride": stride,
                    "runtime_s": runtimes.get(stride, float("nan"))}
            if not pose_file.exists():
                summary_rows.append({**base, "status": "missing", "num_input": len(gt)})
                continue
            summary, per_frame = evaluate_run(read_poses(pose_file), gt, args.align)
            summary_rows.append({**base, **summary})
            frame_rows += [{**base, **pf} for pf in per_frame]
            if summary.get("near_linear") and args.align == "umeyama":
                print(f"warning: {method} stride {stride}: ground-truth cameras lie "
                      f"almost on a line, so the Umeyama rotation is poorly constrained. "
                      f"Compare with --align orientation.")

    ds, s = cfg["dataset"], cfg["sampling"]
    stem = f"eval_{ds['scene']}_{ds['sequence'].replace('-', '')}_n{s['num_images']}"
    if args.align != "umeyama":
        stem += f"_{args.align}"
    results = Path(cfg["paths"]["results"])
    write_csv(results / f"{stem}.csv", summary_rows, SUMMARY_COLUMNS)
    write_csv(results / f"{stem}_per_frame.csv", frame_rows,
              ["method", "stride", "frame_index", "trans_err_cm", "rot_err_deg", "success"])

    print(f"\n{'method':<8}{'stride':>7}{'recov':>8}{'t_med cm':>10}{'r_med deg':>11}"
          f"{'success':>9}{'runtime':>9}")
    for r in summary_rows:
        def g(k, fmt):
            v = r.get(k, float("nan"))
            return "-" if isinstance(v, float) and math.isnan(v) else fmt.format(v)
        if r["status"] == "missing":
            print(f"{r['method']:<8}{r['stride']:>7}   (no pose file)")
            continue
        print(f"{r['method']:<8}{r['stride']:>7}{g('recovery_rate', '{:.0%}'):>8}"
              f"{g('trans_median_cm', '{:.2f}'):>10}{g('rot_median_deg', '{:.2f}'):>11}"
              f"{g('success_rate', '{:.0%}'):>9}{g('runtime_s', '{:.1f}s'):>9}")
    print(f"\nsaved {results / (stem + '.csv')}\n      {results / (stem + '_per_frame.csv')}")


if __name__ == "__main__":
    main()
