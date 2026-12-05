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


def umeyama_sim3(src, dst):
    """Return (s, R, t) minimizing the sum of |s R src_i + t - dst_i|^2 (Umeyama 1991)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"expected two (N, 3) arrays, got {src.shape} and {dst.shape}")
    if len(src) < 3:
        raise ValueError(f"Sim(3) needs at least 3 points, got {len(src)}")

    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    x, y = src - mu_src, dst - mu_dst
    var_src = (x ** 2).sum() / len(src)
    if var_src == 0:
        raise ValueError("source points are all identical")

    U, D, Vt = np.linalg.svd(y.T @ x / len(src))
    # The sign flip keeps R a rotation when the best orthogonal fit is a reflection.
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / var_src
    t = mu_dst - s * R @ mu_src
    return s, R, t


def rotation_error_deg(R_a, R_b):
    # magnitude() goes through a quaternion, which stays accurate near 0 where arccos of the trace does not.
    return np.degrees(Rotation.from_matrix(R_a.T @ R_b).magnitude())
