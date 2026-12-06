import csv

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from shared import evaluate, plot_results
from shared.evaluate import expected_frames
from shared.pose_utils import run_filename, write_tum

STRIDES = [1, 2, 5]
N = 20


def gt_pose(f):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [0.01 * f, 0.02 * f, 0.0]).as_matrix()
    T[:3, 3] = [0.02 * f, 0.3 * np.sin(0.05 * f), 0.5 + 0.01 * f]
    return T


def test_writes_every_figure_and_table(tmp_path):
    seq_dir = tmp_path / "7scenes" / "chess" / "seq-01"
    seq_dir.mkdir(parents=True)
    frames = sorted({f for s in STRIDES for f in expected_frames(0, s, N)})
    for f in frames:
        np.savetxt(seq_dir / f"frame-{f:06d}.pose.txt", gt_pose(f))

    rng = np.random.default_rng(0)
    pose_dir = tmp_path / "outputs"
    for s in STRIDES:
        est = {f: gt_pose(f) for f in expected_frames(0, s, N)}
        for T in est.values():
            T[:3, 3] = 0.4 * T[:3, 3] + rng.normal(scale=0.004, size=3)
        write_tum(pose_dir / "dust3r" / run_filename("dust3r", "chess", "seq-01", s, N), est)
    write_tum(pose_dir / "colmap" / run_filename("colmap", "chess", "seq-01", 5, N),
              {0: gt_pose(0), 5: gt_pose(5)})

    config = {
        "dataset": {"root": str(tmp_path / "7scenes"), "scene": "chess", "sequence": "seq-01"},
        "sampling": {"strides": STRIDES, "num_images": N, "start_frame": 0},
        "evaluation": {"translation_threshold_cm": 5.0, "rotation_threshold_deg": 5.0},
        "output": {"pose_directory": str(pose_dir), "results_directory": str(tmp_path / "results")},
    }
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(config))

    assert evaluate.main(["--config", str(config_path)]) == 0
    assert sorted(p.name for p in (tmp_path / "results").glob("metrics_*.csv")) == [
        "metrics_colmap.csv", "metrics_dust3r.csv"]
    assert plot_results.main(["--config", str(config_path)]) == 0

    figures = tmp_path / "results" / "figures"
    for name in ("fig1_translation_error", "fig2_rotation_error", "fig3_recovery_rate",
                 "fig4_success_rate", "traj_dust3r", "traj_colmap"):
        for ext in ("pdf", "png"):
            assert (figures / f"{name}.{ext}").stat().st_size > 0

    with open(tmp_path / "results" / "table1.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["method"], r["stride"]) for r in rows] == [
        ("COLMAP", "5"), ("DUSt3R", "1"), ("DUSt3R", "2"), ("DUSt3R", "5")]
    assert rows[0]["trans_median_cm"] == "n/a" and rows[0]["recovery_pct"] == "10"

    tex = (tmp_path / "results" / "table1.tex").read_text()
    assert tex.count("\\midrule") == 2 and "\\bottomrule" in tex


def test_missing_metrics_reports_and_fails(tmp_path, capsys):
    config = {
        "dataset": {"root": "x", "scene": "chess", "sequence": "seq-01"},
        "sampling": {"strides": STRIDES, "num_images": N, "start_frame": 0},
        "evaluation": {"translation_threshold_cm": 5.0, "rotation_threshold_deg": 5.0},
        "output": {"pose_directory": str(tmp_path / "outputs"),
                   "results_directory": str(tmp_path / "results")},
    }
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(yaml.safe_dump(config))
    assert plot_results.main(["--config", str(config_path)]) == 1
    assert "run python -m shared.evaluate first" in capsys.readouterr().out
