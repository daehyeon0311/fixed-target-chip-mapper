"""Render docs/screenshot.png (offscreen GUI, simulated scan) and docs/frame_diagram.png.

    python scripts/make_figures.py
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":   # the offscreen platform does not find system fonts by itself
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))

import numpy as np  # noqa: E402

DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)


def screenshot():
    from PyQt5.QtWidgets import QApplication

    from chipmap.gui.app import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow()
    w.resize(1640, 1040)
    w.preset.setCurrentText("dls-style-8x8-blocks-20x20")   # loads example tilted fiducials
    # a fiducial measured 30 um off along y -> diagnostics should flag it
    w.fspins[2][1].setValue(w.fspins[2][1].value() + 0.030)
    w.show()
    w.map.selected_cell = (45, 61)
    w._show_cell(45, 61, preview=False)
    for b in [(0, 0), (0, 1), (1, 1), (2, 3), (3, 3), (5, 6)]:
        w.map.toggle_block(*b)
    w.scan_mode.setCurrentIndex(1)
    w.demo_trig.setChecked(True)
    w.log_path.setText("")
    w.vel.setValue(40.0)
    w._toggle_connect()                      # simulated stage
    w.stage.settle_s = 0.002
    w.stage.home()
    w._generate_plan()
    w._start_scan(0)
    t0 = time.monotonic()
    while w.runner.next_index < 0.45 * len(w.plan) and time.monotonic() - t0 < 60:
        app.processEvents()
        time.sleep(0.002)
    for _ in range(20):
        app.processEvents()
    w.canvas.draw()
    w.grab().save(str(DOCS / "screenshot.png"))      # captured while the simulated scan runs
    w.runner.abort()
    w.runner.join(5)
    w.close()
    print("wrote", DOCS / "screenshot.png")


def frame_diagram():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from chipmap.frame import RigidFrame, synthetic_fiducials
    from chipmap.geometry import get_preset

    g = get_preset("dls-style-8x8-blocks-20x20")
    yaw, pitch, roll = 6.0, 0.0, 0.0                    # exaggerated for clarity
    off = np.array([8.0, 5.0, 0.0])
    fid = synthetic_fiducials(g, yaw, pitch, roll, offset=off)
    f = RigidFrame(*fid)

    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=130)
    corners = np.array([[-1, -1, 0], [26.4, -1, 0], [26.4, 26.4, 0], [-1, 26.4, 0], [-1, -1, 0]], float)
    c = f.chip_to_stage(corners)
    ax.fill(c[:, 0], c[:, 1], color="#d6e9f8", ec="#2f6f9f", lw=1.5, label="chip (rotated)")
    nominal = corners + off
    ax.plot(nominal[:, 0], nominal[:, 1], "--", color="#999", lw=1, label="chip if aligned with stage")
    for br in range(1, 8):
        k = br * 20 * g.pitch_x_mm - g.pitch_x_mm / 2
        for a, b in (([k, -1, 0], [k, 26.4, 0]), ([-1, k, 0], [26.4, k, 0])):
            seg = f.chip_to_stage(np.array([a, b], float))
            ax.plot(seg[:, 0], seg[:, 1], color="#9cc3e0", lw=0.6)
    for i, (p, lab) in enumerate(zip(fid, ["F1 (origin t)", "F2", "F3"])):
        ax.plot(*p[:2], "o", color="#d35400", ms=8)
        ax.annotate(lab, p[:2], xytext=(8, -14 if i == 0 else 6), textcoords="offset points",
                    color="#d35400", fontweight="bold")
    o = fid[0][:2]
    for vec, col, lab in ((f.R[:, 0], "#c0392b", "u = unit(F2-F1)"),
                          (f.R[:, 1], "#27ae60", "v = unit(perp. part of F3-F1)")):
        ax.annotate("", o + 9 * vec[:2], o, arrowprops=dict(arrowstyle="-|>", color=col, lw=2))
        ax.text(*(o + 9.8 * vec[:2]), lab, color=col, fontsize=9)
    s0 = np.array([1.0, 1.0])
    ax.annotate("", s0 + (4, 0), s0, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.annotate("", s0 + (0, 4), s0, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.text(*(s0 + (4.3, -0.3)), "stage X", fontsize=9)
    ax.text(*(s0 + (0.3, 4.3)), "stage Y", fontsize=9)
    ax.set_xlim(0, 37)
    ax.set_ylim(0, 37)
    cell = (159, 159)
    q = g.cell_center_chip(*cell)
    p_true, p_naive = f.chip_to_stage(q), off + q
    ax.plot(*p_true[:2], "*", color="#8e44ad", ms=12)
    ax.plot(*p_naive[:2], "x", color="#555", ms=9)
    ax.annotate(f"error if axes assumed aligned:\n{np.linalg.norm(p_true - p_naive):.2f} mm at "
                f"{g.rc_to_label(*cell)}", p_naive[:2], xytext=(-150, 24), textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="->", color="#555"))
    ax.set_title(f"p = t + R q  (yaw {yaw} deg, exaggerated for illustration)")
    ax.set_xlabel("stage X (mm)")
    ax.set_ylabel("stage Y (mm)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(DOCS / "frame_diagram.png")
    print("wrote", DOCS / "frame_diagram.png")


if __name__ == "__main__":
    frame_diagram()
    screenshot()
