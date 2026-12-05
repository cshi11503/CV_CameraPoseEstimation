import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shared.pose_utils import (
    load_gt,
    read_tum,
    rotation_error_deg,
    run_filename,
    umeyama_sim3,
    write_tum,
)


def random_pose(rng):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=rng).as_matrix()
    T[:3, 3] = rng.normal(size=3)
    return T


def test_run_filename_drops_the_sequence_dash():
    assert run_filename("dust3r", "chess", "seq-01", 5, 20) == "dust3r_chess_seq01_s5_n20.txt"


def test_tum_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    poses = {f: random_pose(rng) for f in (0, 5, 10, 95)}
    path = tmp_path / "out" / "poses.txt"
    write_tum(path, poses)

    assert path.read_text().splitlines()[0].split()[0] == "0"
    read = read_tum(path)
    assert sorted(read) == sorted(poses)
    for f in poses:
        np.testing.assert_allclose(read[f], poses[f], atol=1e-8)


def test_read_tum_rejects_a_repeated_frame(tmp_path):
    path = tmp_path / "poses.txt"
    path.write_text("3 0 0 0 0 0 0 1\n3 0 0 0 0 0 0 1\n")
    with pytest.raises(ValueError, match="twice"):
        read_tum(path)


def test_load_gt_reads_the_7scenes_format(tmp_path):
    # Copied from chess/seq-01/frame-000000.pose.txt: tab separated with trailing tabs.
    (tmp_path / "frame-000000.pose.txt").write_text(
        "  9.9935108e-001\t -1.5576084e-002\t  3.1508941e-002\t -1.2323361e-001\t\n"
        "  9.2375092e-003\t  9.8130137e-001\t  1.9211653e-001\t -1.1206967e+000\t\n"
        " -3.3912845e-002\t -1.9170459e-001\t  9.8083067e-001\t -9.8870575e-001\t\n"
        "  0.0000000e+000\t  0.0000000e+000\t  0.0000000e+000\t  1.0000000e+000\t\n"
    )
    T = load_gt(tmp_path, [0])[0]
    assert T.shape == (4, 4)
    np.testing.assert_allclose(T[:3, 3], [-0.12323361, -1.1206967, -0.98870575])


def test_umeyama_recovers_a_known_sim3():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(20, 3))
    R = Rotation.random(random_state=rng).as_matrix()
    s, t = 2.5, np.array([1.0, -2.0, 0.5])
    dst = s * src @ R.T + t

    s_hat, R_hat, t_hat = umeyama_sim3(src, dst)
    assert s_hat == pytest.approx(s)
    np.testing.assert_allclose(R_hat, R, atol=1e-10)
    np.testing.assert_allclose(t_hat, t, atol=1e-10)


def test_umeyama_rejects_fewer_than_three_points():
    with pytest.raises(ValueError, match="at least 3"):
        umeyama_sim3(np.zeros((2, 3)), np.zeros((2, 3)))


def test_rotation_error_deg():
    I = np.eye(3)
    Rz90 = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    assert rotation_error_deg(I, I) == pytest.approx(0.0, abs=1e-12)
    assert rotation_error_deg(I, Rz90) == pytest.approx(90.0)
    assert rotation_error_deg(Rz90, I) == pytest.approx(90.0)
