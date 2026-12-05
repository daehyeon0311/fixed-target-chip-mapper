"""3D trackball view of the chip axes with rigid angle exaggeration."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen
from PyQt5.QtWidgets import QWidget


def _unit(v):
    n = float(np.linalg.norm(v))
    return v if n < 1e-12 else v / n


def rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix (angle in radians)."""
    x, y, z = _unit(np.asarray(axis, float))
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def axis_angle_from_rotation(R: np.ndarray):
    angle = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(angle))
    return _unit(axis), angle


class ChipOrientationWidget(QWidget):
    """Draws stage axes (dashed) and the chip plate with its u/v/n axes.

    Exaggeration scales the rotation *angle* (axis-angle form), so the plate
    stays a rigid square while sub-degree tilts become visible.
    Mouse: drag = trackball rotate, wheel = zoom, double-click = reset view.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.R = None
        self.exaggeration = 1.0
        self.zoom = 1.0
        self.view_R = np.eye(3)
        self._last = None
        self.setMinimumHeight(220)
        self.reset_view()

    def reset_view(self):
        self.view_R = rot_axis_angle([1, 0, 0], np.radians(-55)) @ rot_axis_angle([0, 0, 1], np.radians(-30))
        self.zoom = 1.0
        self.update()

    def set_rotation(self, R: np.ndarray):
        self.R = np.asarray(R, float)
        self.update()

    def set_exaggeration(self, factor: float):
        self.exaggeration = max(1.0, float(factor))
        self.update()

    # ------------------------------------------------------------ trackball
    def _ball(self, pos) -> np.ndarray:
        w, h = max(self.width(), 3), max(self.height(), 3)
        x = (2.0 * pos.x() - w) / min(w, h) / 0.8
        y = (h - 2.0 * pos.y()) / min(w, h) / 0.8
        r2 = x * x + y * y
        if r2 <= 1.0:
            v = np.array([x, y, np.sqrt(1 - r2)])
        else:
            v = np.array([x, y, 0.0]) / np.sqrt(r2)
        return _unit(v)

    def mouseDoubleClickEvent(self, e):
        self.reset_view()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._last = self._ball(e.pos())

    def mouseMoveEvent(self, e):
        if self._last is None:
            return
        cur = self._ball(e.pos())
        axis = np.cross(self._last, cur)
        if np.linalg.norm(axis) > 1e-9:
            ang = float(np.arccos(np.clip(np.dot(self._last, cur), -1, 1)))
            self.view_R = rot_axis_angle(axis, ang) @ self.view_R
            self._last = cur
            self.update()

    def mouseReleaseEvent(self, e):
        self._last = None

    def wheelEvent(self, e):
        self.zoom = float(np.clip(self.zoom * (1 + 0.08 * e.angleDelta().y() / 120), 0.35, 3.0))
        self.update()

    # ------------------------------------------------------------ drawing
    def _p(self, v) -> QPointF:
        v = self.view_R @ np.asarray(v, float)
        s = 0.36 * min(self.width(), self.height()) * self.zoom
        return QPointF(self.width() / 2 + v[0] * s, self.height() / 2 - v[1] * s)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#1b1e23"))
        if self.R is None:
            p.setPen(QColor("#aaaaaa"))
            p.drawText(10, 20, "Waiting for fiducials...")
            return
        axis, ang = axis_angle_from_rotation(self.R)
        Re = rot_axis_angle(axis, ang * self.exaggeration)
        u, v, n = Re[:, 0], Re[:, 1], Re[:, 2]
        o = self._p([0, 0, 0])

        p.setPen(QPen(QColor("#2c3036"), 1))
        for k in np.linspace(-1.2, 1.2, 13):
            p.drawLine(self._p([-1.2, k, -0.05]), self._p([1.2, k, -0.05]))
            p.drawLine(self._p([k, -1.2, -0.05]), self._p([k, 1.2, -0.05]))

        for vec, col, lab in (([1, 0, 0], "#ff6b6b", "X"), ([0, 1, 0], "#6bff8f", "Y"),
                              ([0, 0, 1], "#6b8cff", "Z")):
            end = self._p(1.15 * np.array(vec, float))
            p.setPen(QPen(QColor(col), 1.5, Qt.DashLine))
            p.drawLine(o, end)
            p.drawText(end + QPointF(5, -5), f"stage {lab}")

        s, ht = 0.85, 0.06
        base = [-s * u - s * v, s * u - s * v, s * u + s * v, -s * u + s * v]
        top = [self._p(c + ht * n) for c in base]
        bot = [self._p(c - ht * n) for c in base]
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(52, 152, 219, 45)))
        for i in range(4):
            j = (i + 1) % 4
            p.drawPolygon(top[i], top[j], bot[j], bot[i])
        p.setBrush(QBrush(QColor(52, 152, 219, 90)))
        p.setPen(QPen(QColor("#5dade2"), 2))
        p.drawPolygon(*top)

        for vec, col, lab in ((u, "#e74c3c", "u"), (v, "#2ecc71", "v"),
                              (n, "#f1c40f", "n")):
            end = self._p(1.05 * vec)
            p.setPen(QPen(QColor(col), 3))
            p.drawLine(o, end)
            p.setPen(QColor(col))
            p.drawText(end + QPointF(6, 6), lab)

        p.setBrush(QColor("white"))
        p.setPen(Qt.NoPen)
        p.drawEllipse(o, 3, 3)
        p.setPen(QColor("#9aa0a6"))
        p.drawText(8, self.height() - 8,
                   f"drag: rotate | wheel: zoom | double-click: reset | angles x{self.exaggeration:.0f}")
