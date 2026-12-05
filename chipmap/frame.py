"""Fiducial frames: chip-local coordinates -> stage coordinates.

Two models are provided; both map a chip point q = (x, y, z) [mm] to a stage
point p [mm] as

    p = t + M q,        t = measured F1

* :class:`RigidFrame` (default): M = R is a proper rotation built by
  Gram-Schmidt from the measured fiducials:

      u = unit(F2 - F1)                      chip +x
      v = unit(component of (F3 - F1) perpendicular to u)   chip +y
      w = u x v                              chip normal
      R = [u v w]

  Only *directions* are used, so nominal distances are trusted and a
  mis-measured fiducial is not detected by the fit itself -- use
  :func:`diagnose`.

* :class:`AffineFrame`: the in-plane columns of M are solved so that all three
  measured fiducials are reproduced exactly from their nominal chip positions
  (absorbs chip/stage scale error and skew); the third column is the unit
  normal.

Orientation angles are reported in the ZYX (yaw-pitch-roll) convention, in
degrees, for the rotation R:

      R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

with right-handed rotations about the *stage* axes (extrinsic X, then Y, then Z;
equivalently intrinsic z-y'-x'').
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .geometry import ChipGeometry

ArrayLike = Sequence[float]


# ---------------------------------------------------------------- rotations
def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def rotation_from_ypr(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), angles in degrees."""
    return rot_z(yaw_deg) @ rot_y(pitch_deg) @ rot_x(roll_deg)


def ypr_from_rotation(R: np.ndarray) -> Tuple[float, float, float]:
    """Inverse of :func:`rotation_from_ypr` (pitch in [-90, 90] deg)."""
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    pitch = np.degrees(np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2])))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    return float(yaw), float(pitch), float(roll)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("degenerate fiducials (zero-length vector)")
    return v / n


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ---------------------------------------------------------------- frames
class _FrameBase:
    origin: np.ndarray
    M: np.ndarray
    R: np.ndarray        # orthonormal part, for angles/normal

    def chip_to_stage(self, q: ArrayLike) -> np.ndarray:
        """Chip point(s) (..., 3) [mm] -> stage point(s) (..., 3) [mm]."""
        q = np.asarray(q, float)
        return self.origin + q @ self.M.T

    def stage_to_chip(self, p: ArrayLike) -> np.ndarray:
        p = np.asarray(p, float)
        return (p - self.origin) @ np.linalg.inv(self.M).T

    @property
    def normal(self) -> np.ndarray:
        return self.R[:, 2]

    @property
    def ypr(self) -> Tuple[float, float, float]:
        return ypr_from_rotation(self.R)

    @property
    def yaw(self) -> float:
        return self.ypr[0]

    @property
    def pitch(self) -> float:
        return self.ypr[1]

    @property
    def roll(self) -> float:
        return self.ypr[2]


class RigidFrame(_FrameBase):
    """Orthonormal frame from three measured fiducials (positions in mm)."""

    model = "rigid"

    def __init__(self, f1: ArrayLike, f2: ArrayLike, f3: ArrayLike):
        f1, f2, f3 = (np.asarray(f, float) for f in (f1, f2, f3))
        u = _unit(f2 - f1)
        v_raw = f3 - f1
        v = _unit(v_raw - np.dot(v_raw, u) * u)
        w = np.cross(u, v)
        self.fiducials = np.vstack([f1, f2, f3])
        self.origin = f1          # FIX: origin is the measured F1, not (0,0,0)
        self.R = np.column_stack([u, v, w])
        self.M = self.R

    @classmethod
    def from_geometry(cls, fid: np.ndarray, geom: Optional[ChipGeometry] = None) -> "RigidFrame":
        return cls(*fid)


class AffineFrame(_FrameBase):
    """Affine frame reproducing all three fiducials from their nominal chip positions."""

    model = "affine"

    def __init__(self, f1: ArrayLike, f2: ArrayLike, f3: ArrayLike, geom: ChipGeometry):
        f1, f2, f3 = (np.asarray(f, float) for f in (f1, f2, f3))
        q = geom.fiducials_chip()
        Q = np.column_stack([q[1, :2] - q[0, :2], q[2, :2] - q[0, :2]])   # 2x2 chip
        P = np.column_stack([f2 - f1, f3 - f1])                            # 3x2 stage
        A = P @ np.linalg.inv(Q)                                           # 3x2: a_x, a_y
        a_x, a_y = A[:, 0], A[:, 1]
        w = _unit(np.cross(a_x, a_y))
        self.fiducials = np.vstack([f1, f2, f3])
        self.origin = f1
        self.M = np.column_stack([a_x, a_y, w])
        # orthonormal part (Gram-Schmidt on a_x, a_y) for angles and leveling
        u = _unit(a_x)
        v = _unit(a_y - np.dot(a_y, u) * u)
        self.R = np.column_stack([u, v, np.cross(u, v)])

    @classmethod
    def from_geometry(cls, fid: np.ndarray, geom: ChipGeometry) -> "AffineFrame":
        return cls(*fid, geom=geom)

    @property
    def scale_x(self) -> float:
        return float(np.linalg.norm(self.M[:, 0]))

    @property
    def scale_y(self) -> float:
        return float(np.linalg.norm(self.M[:, 1]))

    @property
    def axes_angle_deg(self) -> float:
        """Angle between the fitted chip x and y axes (90 for an unskewed chip)."""
        return _angle_deg(self.M[:, 0], self.M[:, 1])


def make_frame(model: str, fid: np.ndarray, geom: ChipGeometry):
    if model == "rigid":
        return RigidFrame(*fid)
    if model == "affine":
        return AffineFrame(*fid, geom=geom)
    raise ValueError(f"unknown model {model!r} (use 'rigid' or 'affine')")


# ---------------------------------------------------------------- leveling
def leveling_correction(normal: ArrayLike) -> Tuple[float, float]:
    """Stage rotations (roll about X, then pitch about Y; degrees) that bring
    ``normal`` parallel to +Z:  Ry(pitch) @ Rx(roll) @ n  ||  +Z.

    Yaw does not affect leveling. Sign convention: right-handed rotations
    about the stage axes; check against your goniometer's sign convention.
    (The original CLI used atan2(-n_x, n_z) for pitch, which agrees with this
    exact form to second order in the tilt.)
    """
    n = _unit(np.asarray(normal, float))
    if n[2] < 0:
        n = -n
    roll = np.degrees(np.arctan2(n[1], n[2]))
    pitch = np.degrees(np.arctan2(-n[0], np.hypot(n[1], n[2])))
    return float(roll), float(pitch)


def tilt_deg(normal: ArrayLike) -> float:
    """Angle between the chip normal and stage +Z (out-of-plane tilt)."""
    n = _unit(np.asarray(normal, float))
    return float(np.degrees(np.arccos(np.clip(abs(n[2]), -1.0, 1.0))))


# ---------------------------------------------------------------- stage calibration
def stage_calibration_matrix(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0,
                             delta_deg: float = 0.0) -> np.ndarray:
    """Matrix K mapping ideal Cartesian positions to stage commands, c = K p.

    K = S @ D, with D = diag(sx, sy, sz) (scale factors, applied first) and the
    pure XY shear

        S = [[1, tan(delta), 0],
             [0, 1,          0],
             [0, 0,          1]]

    i.e. ``x_cmd = sx*x + tan(delta)*sy*y``, ``y_cmd = sy*y``, ``z_cmd = sz*z``.
    Convention: X is the reference axis; ``delta`` is the non-orthogonality of
    the Y axis (Y motion is compensated by a proportional X command). X motion
    never leaks into Y, and det(K) = sx*sy*sz (the shear preserves area). This
    replaces the original symmetric "rotation-like" X/Y mixing, which was not a
    shear and also changed Y for pure X moves.
    """
    t = np.tan(np.radians(delta_deg))
    S = np.array([[1.0, t, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    D = np.diag([sx, sy, sz]).astype(float)
    return S @ D


def apply_stage_calibration(p: ArrayLike, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0,
                            delta_deg: float = 0.0) -> np.ndarray:
    p = np.asarray(p, float)
    return p @ stage_calibration_matrix(sx, sy, sz, delta_deg).T


def remove_stage_calibration(c: ArrayLike, sx: float = 1.0, sy: float = 1.0, sz: float = 1.0,
                             delta_deg: float = 0.0) -> np.ndarray:
    c = np.asarray(c, float)
    return c @ np.linalg.inv(stage_calibration_matrix(sx, sy, sz, delta_deg)).T


# ---------------------------------------------------------------- diagnostics
@dataclass
class Tolerances:
    scale_pct: float = 0.1        # fiducial distance / axis scale error, percent
    skew_deg: float = 0.05        # in-plane angle error between chip axes
    tilt_deg: float = 1.0         # out-of-plane tilt of the chip normal
    model_diff_mm: float = 0.010  # rigid vs affine difference at grid corners


@dataclass
class Diagnostics:
    d12_mm: float
    d13_mm: float
    d12_nominal_mm: float
    d13_nominal_mm: float
    d12_err_pct: float
    d13_err_pct: float
    scale_x_err_pct: float        # affine column norms - 1
    scale_y_err_pct: float
    angle_123_deg: float          # measured angle F2-F1-F3
    angle_123_nominal_deg: float
    skew_deg: float               # (fitted chip axis angle) - 90
    tilt_deg: float
    leveling_roll_deg: float
    leveling_pitch_deg: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    model_diff_max_mm: float
    model_diff_corners_mm: np.ndarray
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    def summary(self) -> str:
        lines = [
            f"yaw/pitch/roll (ZYX, deg): {self.yaw_deg:+.4f} / {self.pitch_deg:+.4f} / {self.roll_deg:+.4f}",
            f"|F1F2| = {self.d12_mm:.4f} mm (nominal {self.d12_nominal_mm:.4f}, {self.d12_err_pct:+.4f} %)",
            f"|F1F3| = {self.d13_mm:.4f} mm (nominal {self.d13_nominal_mm:.4f}, {self.d13_err_pct:+.4f} %)",
            f"axis scale error x / y: {self.scale_x_err_pct:+.4f} % / {self.scale_y_err_pct:+.4f} %"
            f"  ({self.scale_x_err_pct * 1e4:+.0f} / {self.scale_y_err_pct * 1e4:+.0f} ppm)",
            f"angle F2-F1-F3: {self.angle_123_deg:.4f} deg (nominal {self.angle_123_nominal_deg:.4f});"
            f" axis skew {self.skew_deg:+.4f} deg",
            f"out-of-plane tilt: {self.tilt_deg:.4f} deg; leveling roll {self.leveling_roll_deg:+.4f},"
            f" pitch {self.leveling_pitch_deg:+.4f} deg",
            f"rigid vs affine at grid corners: max {self.model_diff_max_mm * 1000:.1f} um",
        ]
        lines += [f"WARNING: {w}" for w in self.warnings] or ["OK: all checks within tolerance"]
        return "\n".join(lines)


def diagnose(fid: np.ndarray, geom: ChipGeometry, tol: Optional[Tolerances] = None) -> Diagnostics:
    """Compare measured fiducials (3x3, mm) with the nominal chip geometry."""
    tol = tol or Tolerances()
    fid = np.asarray(fid, float)
    q = geom.fiducials_chip()
    f1, f2, f3 = fid

    d12, d13 = float(np.linalg.norm(f2 - f1)), float(np.linalg.norm(f3 - f1))
    n12, n13 = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[2] - q[0]))
    rigid = RigidFrame(*fid)
    affine = AffineFrame(*fid, geom=geom)

    corners = geom.grid_corners_chip()
    diff = np.linalg.norm(rigid.chip_to_stage(corners) - affine.chip_to_stage(corners), axis=1)

    roll_c, pitch_c = leveling_correction(rigid.normal)
    yaw, pitch, roll = rigid.ypr
    d = Diagnostics(
        d12_mm=d12, d13_mm=d13, d12_nominal_mm=n12, d13_nominal_mm=n13,
        d12_err_pct=100 * (d12 / n12 - 1), d13_err_pct=100 * (d13 / n13 - 1),
        scale_x_err_pct=100 * (affine.scale_x - 1), scale_y_err_pct=100 * (affine.scale_y - 1),
        angle_123_deg=_angle_deg(f2 - f1, f3 - f1),
        angle_123_nominal_deg=_angle_deg(q[1] - q[0], q[2] - q[0]),
        skew_deg=affine.axes_angle_deg - 90.0,
        tilt_deg=tilt_deg(rigid.normal),
        leveling_roll_deg=roll_c, leveling_pitch_deg=pitch_c,
        yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll,
        model_diff_max_mm=float(diff.max()), model_diff_corners_mm=diff,
    )
    for lab, val in (("x", d.scale_x_err_pct), ("y", d.scale_y_err_pct)):
        if abs(val) > tol.scale_pct:
            d.warnings.append(f"chip {lab} scale error {val:+.3f} % exceeds {tol.scale_pct} % "
                              f"(mis-measured fiducial or wrong nominal spacing?)")
    if abs(d.skew_deg) > tol.skew_deg:
        d.warnings.append(f"in-plane skew {d.skew_deg:+.3f} deg exceeds {tol.skew_deg} deg")
    if d.tilt_deg > tol.tilt_deg:
        d.warnings.append(f"out-of-plane tilt {d.tilt_deg:.3f} deg exceeds {tol.tilt_deg} deg")
    if d.model_diff_max_mm > tol.model_diff_mm:
        d.warnings.append(f"rigid and affine models differ by {d.model_diff_max_mm * 1000:.1f} um "
                          f"at the grid corners (> {tol.model_diff_mm * 1000:.1f} um)")
    return d


def synthetic_fiducials(geom: ChipGeometry, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
                        offset: ArrayLike = (0.0, 0.0, 0.0),
                        distortion: Optional[np.ndarray] = None) -> np.ndarray:
    """Fiducials of a chip placed with p = t + R (D q). Useful for tests/demos.

    ``distortion`` is an optional 3x3 chip-plane matrix D (scale/skew errors).
    """
    q = geom.fiducials_chip()
    if distortion is not None:
        q = q @ np.asarray(distortion, float).T
    R = rotation_from_ypr(yaw, pitch, roll)
    return np.asarray(offset, float) + q @ R.T
