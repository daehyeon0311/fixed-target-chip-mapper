import numpy as np
import pytest

from chipmap.frame import (AffineFrame, RigidFrame, Tolerances, apply_stage_calibration, diagnose,
                           leveling_correction, remove_stage_calibration, rot_x, rot_y,
                           rotation_from_ypr, stage_calibration_matrix, synthetic_fiducials,
                           tilt_deg, ypr_from_rotation)
from chipmap.geometry import PRESETS, get_preset

ANGLES = [(0.2, -0.05, 0.08), (-3.0, 1.5, -2.0), (12.0, -7.5, 4.25), (0.0, 0.0, 0.0)]
OFFSET = (12.345, -6.789, 1.5)


@pytest.mark.parametrize("name", sorted(PRESETS))
@pytest.mark.parametrize("ypr", ANGLES)
def test_recover_angles_and_offset(name, ypr):
    geom = get_preset(name)
    fid = synthetic_fiducials(geom, *ypr, offset=OFFSET)
    for frame in (RigidFrame(*fid), AffineFrame(*fid, geom=geom)):
        assert np.allclose(frame.ypr, ypr, atol=1e-9)
        assert np.allclose(frame.origin, OFFSET, atol=1e-12)
        assert np.allclose(frame.R, rotation_from_ypr(*ypr), atol=1e-12)


def test_ypr_convention_is_zyx():
    # yaw only: chip x rotates toward +Y
    assert np.allclose(rotation_from_ypr(90, 0, 0) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    # pitch only: chip x tips toward -Z (right-handed about +Y)
    assert np.allclose(rotation_from_ypr(0, 90, 0) @ [1, 0, 0], [0, 0, -1], atol=1e-12)
    # roll only: chip y tips toward +Z (right-handed about +X)
    assert np.allclose(rotation_from_ypr(0, 0, 90) @ [0, 1, 0], [0, 0, 1], atol=1e-12)
    # composition order: Rz @ Ry @ Rx
    R = rotation_from_ypr(10, 20, 30)
    assert np.allclose(ypr_from_rotation(R), (10, 20, 30), atol=1e-12)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_fiducials_map_back(name):
    geom = get_preset(name)
    fid = synthetic_fiducials(geom, 0.3, -0.2, 0.1, offset=OFFSET)
    q = geom.fiducials_chip()
    for frame in (RigidFrame(*fid), AffineFrame(*fid, geom=geom)):
        assert np.allclose(frame.chip_to_stage(q), fid, atol=1e-9)
        assert np.allclose(frame.stage_to_chip(fid), q, atol=1e-9)


def test_origin_is_measured_f1_not_zero():
    geom = get_preset("user-8x8-demo")
    fid = synthetic_fiducials(geom, offset=(100.0, 50.0, 3.0))
    p = RigidFrame(*fid).chip_to_stage(geom.cell_center_chip(0, 0))
    assert np.allclose(p, [102.06, 52.06, 3.0])


def test_affine_reproduces_distorted_fiducials():
    geom = get_preset("dls-style-8x8-blocks-20x20")
    D = np.array([[1.003, 0.001, 0], [0, 0.998, 0], [0, 0, 1]])
    fid = synthetic_fiducials(geom, 1.0, 0.2, -0.3, offset=OFFSET, distortion=D)
    aff = AffineFrame(*fid, geom=geom)
    assert np.allclose(aff.chip_to_stage(geom.fiducials_chip()), fid, atol=1e-9)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_rigid_affine_agree_on_perfect_data(name):
    geom = get_preset(name)
    fid = synthetic_fiducials(geom, 0.2, -0.05, 0.08, offset=OFFSET)
    d = diagnose(fid, geom)
    assert d.model_diff_max_mm < 1e-9
    assert d.ok, d.warnings


def test_scale_error_flagged_and_models_differ():
    geom = get_preset("user-333x333")
    D = np.diag([1.005, 1.0, 1.0])              # 0.5 % stretch along chip x
    fid = synthetic_fiducials(geom, 0.2, 0, 0, offset=OFFSET, distortion=D)
    d = diagnose(fid, geom)
    assert d.scale_x_err_pct == pytest.approx(0.5, abs=1e-6)
    assert abs(d.scale_y_err_pct) < 0.01        # F3 is diagonal: only x moved
    assert any("x scale" in w for w in d.warnings)
    # grid corner farthest in x: 0.5 % of ~41.9 mm ~ 0.21 mm
    assert d.model_diff_max_mm == pytest.approx(0.005 * (2.06 + 332 * 0.12), rel=1e-6)


def test_skew_flagged():
    geom = get_preset("dls-style-8x8-blocks-20x20")
    s = np.radians(0.1)
    D = np.array([[1, np.sin(s), 0], [0, np.cos(s), 0], [0, 0, 1]])   # chip y leans 0.1 deg
    fid = synthetic_fiducials(geom, -0.4, 0.1, 0.05, offset=OFFSET, distortion=D)
    d = diagnose(fid, geom)
    assert d.skew_deg == pytest.approx(-0.1, abs=1e-9)
    assert d.angle_123_deg == pytest.approx(89.9, abs=1e-9)
    assert any("skew" in w for w in d.warnings)
    assert d.model_diff_max_mm > 0.01


def test_tolerance_is_configurable():
    geom = get_preset("user-333x333")
    fid = synthetic_fiducials(geom, distortion=np.diag([1.005, 1, 1]))
    assert diagnose(fid, geom, Tolerances(scale_pct=1.0, model_diff_mm=1.0)).ok


def test_tilt_reported():
    geom = get_preset("user-8x8-demo")
    fid = synthetic_fiducials(geom, 0, 2.0, 0)
    d = diagnose(fid, geom)
    assert d.tilt_deg == pytest.approx(2.0, abs=1e-9)
    assert any("tilt" in w for w in d.warnings)


@pytest.mark.parametrize("ypr", ANGLES[:3] + [(5, 3, -4)])
def test_leveling_makes_normal_parallel_to_z(ypr):
    n = rotation_from_ypr(*ypr)[:, 2]
    roll, pitch = leveling_correction(n)
    n2 = rot_y(pitch) @ rot_x(roll) @ n
    assert np.allclose(n2, [0, 0, 1], atol=1e-12)
    assert tilt_deg(n2) < 1e-6


def test_stage_calibration_is_a_shear_with_scales():
    K = stage_calibration_matrix(sx=1.001, sy=0.999, sz=1.0, delta_deg=0.05)
    assert np.linalg.det(K) == pytest.approx(1.001 * 0.999)
    # pure X motion never changes Y
    c = apply_stage_calibration([[0, 0, 0], [10, 0, 0]], 1.001, 0.999, 1.0, 0.05)
    assert c[1, 1] == c[0, 1] == 0
    assert c[1, 0] == pytest.approx(10.01)
    # pure Y motion adds tan(delta) * sy * y to X
    c = apply_stage_calibration([0, 10, 0], 1.0, 1.0, 1.0, 0.05)
    assert c[0] == pytest.approx(10 * np.tan(np.radians(0.05)))
    assert c[1] == pytest.approx(10)
    p = np.array([3.0, -4.0, 0.5])
    assert np.allclose(remove_stage_calibration(apply_stage_calibration(p, 1.01, 0.98, 1.02, 0.3),
                                                1.01, 0.98, 1.02, 0.3), p)
    assert np.allclose(stage_calibration_matrix(), np.eye(3))
