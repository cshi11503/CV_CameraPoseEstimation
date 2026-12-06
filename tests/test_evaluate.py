import csv
import math

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from shared.evaluate import expected_frames, main, score_run
from shared.pose_utils import run_filename, write_tum

FRAMES = expected_frames(0, 1, 20)


def make_gt(seed=0):
    """A smooth handheld-like trajectory in meters, camera-to-world."""
    rng = np.random.default_rng(seed)
    gt = {}
    for i, f in enumerate(FRAMES):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", [0.1 * i, 0.05 * i, 0.02 * i]).as_matrix()
        T[:3, 3] = [0.05 * i, 0.01 * i ** 1.5, 0.5 + 0.03 * i] + rng.normal(scale=0.005, size=3)
        gt[f] = T
    return gt


def to_method_frame(gt, s=0.3, seed=1):
    """Re-express ground truth in an arbitrary frame and scale, as a method without metric scale would."""
    R0 = Rotation.random(random_state=seed).as_matrix()
    t0 = np.array([2.0, -1.0, 0.5])
    est = {}
    for f, T in gt.items():
        E = np.eye(4)
        E[:3, :3] = R0.T @ T[:3, :3]
        E[:3, 3] = R0.T @ (T[:3, 3] - t0) / s
        est[f] = E
    return est


def test_ground_truth_against_itself_scores_zero_error():
    gt = make_gt()
    est = to_method_frame(gt)
    del est[7], est[12]

    m = score_run(est, gt, FRAMES, 5.0, 5.0)
    assert m["registered"] == 18
    assert m["trans_mean_cm"] < 1e-6 and m["rot_mean_deg"] < 1e-6
    assert m["recovery_pct"] == pytest.approx(90.0)
    assert m["success_pct"] == pytest.approx(90.0)


def test_outliers_fail_the_thresholds():
    gt = make_gt()
    est = to_method_frame(gt, s=1.0)
    est[3][:3, 3] += [0.10, 0.0, 0.0]
    est[9][:3, :3] = Rotation.from_euler("z", 10, degrees=True).as_matrix() @ est[9][:3, :3]

    m = score_run(est, gt, FRAMES, 5.0, 5.0)
    assert m["recovery_pct"] == pytest.approx(100.0)
    assert m["success_pct"] == pytest.approx(90.0)


def test_rotation_error_on_a_short_trajectory_measures_the_method():
    # Stride 1 on chess seq-01 spans under 3 cm; 2 degrees of per-frame noise must read as about 2.
    rng = np.random.default_rng(4)
    gt = {}
    for i, f in enumerate(FRAMES):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("y", 0.3 * i, degrees=True).as_matrix()
        T[:3, 3] = [0.0015 * i, 0.0003 * i, 0.5]
        gt[f] = T
    est = to_method_frame(gt)
    for E in est.values():
        axis = rng.normal(size=3)
        E[:3, :3] = Rotation.from_rotvec(np.radians(2.0) * axis / np.linalg.norm(axis)).as_matrix() @ E[:3, :3]
        E[:3, 3] += rng.normal(scale=0.003 / 0.3, size=3)

    m = score_run(est, gt, FRAMES, 5.0, 5.0)
    assert 1.0 < m["rot_median_deg"] < 3.0


def test_fewer_than_three_frames_reports_recovery_only():
    gt = make_gt()
    est = {f: T for f, T in to_method_frame(gt).items() if f in (0, 1)}

    m = score_run(est, gt, FRAMES, 5.0, 5.0)
    assert m["registered"] == 2
    assert m["recovery_pct"] == pytest.approx(10.0)
    assert m["success_pct"] == 0.0
    assert math.isnan(m["trans_median_cm"]) and math.isnan(m["rot_median_deg"])


def test_a_frame_outside_the_run_is_an_error():
    gt = make_gt()
    est = to_method_frame(gt)
    est[21] = est[0]
    with pytest.raises(ValueError, match="outside"):
        score_run(est, gt, FRAMES, 5.0, 5.0)


def write_config(tmp_path):
    config = {
        "dataset": {"root": str(tmp_path / "7scenes")},
        "sampling": {"start_frame": 0},
        "evaluation": {"translation_threshold_cm": 5.0, "rotation_threshold_deg": 5.0},
        "output": {"pose_directory": str(tmp_path / "outputs"),
                   "results_directory": str(tmp_path / "results")},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_main_scores_a_pose_file_end_to_end(tmp_path, capsys):
    gt = make_gt()
    seq_dir = tmp_path / "7scenes" / "chess" / "seq-01"
    seq_dir.mkdir(parents=True)
    for f, T in gt.items():
        np.savetxt(seq_dir / f"frame-{f:06d}.pose.txt", T)
    write_tum(tmp_path / "outputs" / "fake" / run_filename("fake", "chess", "seq-01", 1, 20),
              to_method_frame(gt))
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "runtimes_fake.csv").write_text(
        "method,scene,stride,n,seconds,hardware\nfake,chess,1,20,12.5,test CPU\n"
    )

    assert main(["--config", str(write_config(tmp_path))]) == 0
    with open(tmp_path / "results" / "metrics_fake.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert (row["method"], row["sequence"], row["stride"], row["n"]) == ("fake", "seq-01", "1", "20")
    assert float(row["trans_median_cm"]) < 1e-3
    assert row["success_pct"] == "100.000"
    assert (row["seconds"], row["hardware"]) == ("12.5", "test CPU")
    assert "fake" in capsys.readouterr().out


def test_main_with_no_pose_files_exits_cleanly(tmp_path, capsys):
    assert main(["--config", str(write_config(tmp_path))]) == 0
    assert "no pose files" in capsys.readouterr().out
    assert not list((tmp_path / "results").glob("metrics_*.csv"))
