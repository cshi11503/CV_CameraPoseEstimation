"""Pose file I/O, ground truth loading and Sim(3) alignment shared by all methods."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def run_filename(method, scene, sequence, stride, n):
    return f"{method}_{scene}_{sequence.replace('-', '')}_s{stride}_n{n}.txt"


def write_tum(path, poses):
    """Write {frame_index: 4x4 camera-to-world} as `frame tx ty tz qx qy qz qw` rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for frame in sorted(poses):
            T = np.asarray(poses[frame], dtype=float)
            t = T[:3, 3]
            q = Rotation.from_matrix(T[:3, :3]).as_quat()
            f.write(f"{frame} " + " ".join(f"{v:.9f}" for v in (*t, *q)) + "\n")


def read_tum(path):
    """Read a pose file into {frame_index: 4x4 camera-to-world}."""
    poses = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue
            if len(fields) != 8:
                raise ValueError(f"{path}:{line_no}: expected 8 fields, got {len(fields)}")
            frame = int(fields[0])
            if frame in poses:
                raise ValueError(f"{path}:{line_no}: frame {frame} appears twice")
            values = [float(v) for v in fields[1:]]
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
            T[:3, 3] = values[:3]
            poses[frame] = T
    return poses


def load_gt(sequence_dir, frames):
    """Load 7-Scenes ground truth `frame-XXXXXX.pose.txt` files as {frame: 4x4}."""
    sequence_dir = Path(sequence_dir)
    return {f: np.loadtxt(sequence_dir / f"frame-{f:06d}.pose.txt").reshape(4, 4) for f in frames}


def align_sim3(est, gt):
    """Return (s, R, t) mapping estimated camera-to-world poses onto ground truth.

    R is the rotation closest to every R_gt_i R_est_i^T (chordal mean); s and t then
    minimize the sum of |s R c_est_i + t - c_gt_i|^2 over the camera centers c.
    Both arguments are lists of 4x4 poses for the same frames.
    """
    if len(est) != len(gt):
        raise ValueError(f"got {len(est)} estimated and {len(gt)} ground truth poses")
    if len(est) < 3:
        raise ValueError(f"Sim(3) needs at least 3 poses, got {len(est)}")

    # Orientations fix R even when the centers span a few cm or a line, where a
    # centers-only (Umeyama) fit leaves R nearly free.
    M = sum(G[:3, :3] @ E[:3, :3].T for E, G in zip(est, gt))
    U, _, Vt = np.linalg.svd(M)
    S = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt

    c_est = np.stack([E[:3, 3] for E in est])
    c_gt = np.stack([G[:3, 3] for G in gt])
    mu_est, mu_gt = c_est.mean(axis=0), c_gt.mean(axis=0)
    x = (c_est - mu_est) @ R.T
    y = c_gt - mu_gt
    if not (x ** 2).sum():
        raise ValueError("estimated camera centers are all identical")
    # A negative fit means the centers run against the orientations; s = 0 scores
    # every center at the ground truth centroid instead of mirroring the trajectory.
    s = max((x * y).sum() / (x ** 2).sum(), 0.0)
    t = mu_gt - s * R @ mu_est
    return s, R, t


def rotation_error_deg(R_a, R_b):
    # magnitude() goes through a quaternion, which stays accurate near 0 where arccos of the trace does not.
    return np.degrees(Rotation.from_matrix(R_a.T @ R_b).magnitude())
