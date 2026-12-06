"""Read and write pose files in the project's shared format.

File name:  <method>_chess_seq01_s<stride>_n20.txt   (see shared.sampling.run_tag)
Each row:   frame_index tx ty tz qx qy qz qw

Conventions:
  * frame_index is the ORIGINAL 7-Scenes frame index.
  * Poses are camera-to-world (same convention as 7-Scenes ground truth).
  * Quaternion order is x, y, z, w, normalized, with qw >= 0.
  * Only successfully registered frames are written. A frame that failed
    has no row. An empty file (header only) means nothing registered.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HEADER = "# frame_index tx ty tz qx qy qz qw"


def matrix_to_row(T: np.ndarray) -> np.ndarray:
    """4x4 camera-to-world matrix -> [tx ty tz qx qy qz qw]."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"expected a 4x4 matrix, got {T.shape}")
    R, t = T[:3, :3], T[:3, 3]
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
        raise ValueError("upper-left 3x3 block is not a valid rotation")
    q = Rotation.from_matrix(R).as_quat()      # scipy order: x, y, z, w
    if q[3] < 0:                               # q and -q are the same rotation;
        q = -q                                 # pick qw >= 0 for consistency
    return np.concatenate([t, q])


def row_to_matrix(row: np.ndarray) -> np.ndarray:
    """[tx ty tz qx qy qz qw] -> 4x4 camera-to-world matrix."""
    row = np.asarray(row, dtype=np.float64)
    t, q = row[:3], row[3:7]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
    T[:3, 3] = t
    return T


def write_poses(path: str | Path, poses: dict[int, np.ndarray]) -> Path:
    """Write {frame_index: 4x4 camera-to-world} to `path`, sorted by index."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(HEADER + "\n")
        for idx in sorted(poses):
            vals = " ".join(f"{v:.8f}" for v in matrix_to_row(poses[idx]))
            f.write(f"{int(idx)} {vals}\n")
    return path


def read_poses(path: str | Path) -> dict[int, np.ndarray]:
    """Read a pose file into {frame_index: 4x4 camera-to-world}."""
    poses: dict[int, np.ndarray] = {}
    with open(path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 8:
                raise ValueError(f"{path}:{line_no}: expected 8 values, got {len(parts)}")
            idx = int(parts[0])
            if idx in poses:
                raise ValueError(f"{path}:{line_no}: duplicate frame index {idx}")
            poses[idx] = row_to_matrix(np.array(parts[1:], dtype=np.float64))
    return poses
