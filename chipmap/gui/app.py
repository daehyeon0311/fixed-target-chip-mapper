"""PyQt5 mapping + scanning GUI.

Run with ``python -m chipmap.gui``. Layout:

* left   : preset, fiducial inputs (F1/F2/F3, mm), model, diagnostics, 3D view
* centre : chip map (hover = preview, click = select), cell readout, copy/CSV
* right  : Stage tab (backend, connect, home, jog, go-to) and Scan tab
           (plan, calibration, run/pause/abort, progress, optional demo trigger)
"""

from __future__ import annotations

import math
import sys
import threading
from typing import Optional

import numpy as np
from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                             QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                             QMessageBox, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget)

from ..frame import Tolerances, diagnose, make_frame, stage_calibration_matrix, synthetic_fiducials
from ..geometry import DEFAULT_PRESET, PRESETS, get_preset
from ..plan import build_plan, write_csv
from ..scan import ScanRunner, SimulatedHitTrigger, no_trigger
from ..stage import AXES, SimulatedStage, Stage, create_stage
from .chip_map_widget import ChipMapWidget
from .orientation_widget import ChipOrientationWidget

STYLE = """
QWidget { background-color:#22262c; color:#e3e6ea; font-size:10pt; }
QGroupBox { border:1px solid #3d434c; border-radius:6px; margin-top:12px; padding-top:6px; }
QGroupBox::title { subcontrol-origin: margin; left:10px; padding:0 4px; color:#c7ccd3; }
QPushButton { background-color:#34465c; border:1px solid #455a73; border-radius:5px; padding:5px 8px; }
QPushButton:hover { background-color:#43607f; }
QPushButton:disabled { color:#777; background-color:#2b3036; border-color:#353a41; }
QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox { background:#2b3037; border:1px solid #444b55;
    border-radius:4px; padding:2px 4px; }
QTabWidget::pane { border:1px solid #3d434c; }
QTabBar::tab { background:#2b3037; padding:6px 14px; }
QTabBar::tab:selected { background:#34465c; }
QProgressBar { border:1px solid #3d434c; border-radius:5px; text-align:center; background:#1b1e23; }
QProgressBar::chunk { background-color:#3ddc97; border-radius:5px; }
"""

ABOUT = (
    "chipmap - fiducial-based coordinate mapping for fixed-target chips.\n\n"
    "Stage backends: a simulated stage (default) and Thorlabs Kinesis motor controllers "
    "via pylablib (e.g. KDC101, TDC001, KST101, KBD101), so the same scan code can drive "
    "different Thorlabs stages. Controller-by-controller hardware validation is in progress; "
    "CI runs against a mock of the pylablib API.\n\n"
    "Safety: home first, set soft limits and velocity in the config, keep the beam shutter "
    "closed during moves. Abort stops the motors in software; the hardware E-stop remains "
    "the primary safety device."
)


class Bridge(QObject):
    """Thread -> GUI signals (Qt queues them onto the GUI thread)."""

    progress = pyqtSignal(object)        # LogRow
    state = pyqtSignal(str, str)
    moved = pyqtSignal(str)              # message after a jog/go-to/home in a worker thread


def dspin(val, lo=-1e6, hi=1e6, dec=4, step=0.01):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    return s


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("chipmap - fixed-target chip mapping")
        self.setStyleSheet(STYLE)
        self.geom = get_preset(DEFAULT_PRESET)
        self.frame = None
        self.fid = None
        self.diag = None
        self.stage: Optional[Stage] = None
        self.runner: Optional[ScanRunner] = None
        self.plan = []
        self.hits = 0
        self.hit_hist = []
        self.current = None              # (label, chip, stage) of the selected cell
        self.bridge = Bridge()
        self.bridge.progress.connect(self._on_progress)
        self.bridge.state.connect(self._on_state)
        self.bridge.moved.connect(self._on_moved)
        self._busy = False
        self._build()
        self._load_preset(DEFAULT_PRESET, example=True)
        self.poll = QTimer(self)
        self.poll.timeout.connect(self._poll_position)
        self.poll.start(250)

    # ================================================================ UI
    def _build(self):
        root = QVBoxLayout(self)
        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignCenter)
        root.addWidget(self.banner)
        body = QHBoxLayout()
        root.addLayout(body, 1)
        body.addWidget(self._build_left(), 0)
        body.addLayout(self._build_centre(), 1)
        right = QVBoxLayout()
        g_stage = QGroupBox("Stage")
        QVBoxLayout(g_stage).addWidget(self._build_stage_tab())
        g_scan = QGroupBox("Scan")
        QVBoxLayout(g_scan).addWidget(self._build_scan_tab())
        right.addWidget(g_stage)
        right.addWidget(g_scan, 1)
        holder = QWidget()
        holder.setLayout(right)
        holder.setFixedWidth(420)
        body.addWidget(holder, 0)
        self._update_banner()
        self._update_stage_buttons()

    def _build_left(self):
        box = QGroupBox("Chip and fiducials (stage coordinates, mm)")
        v = QVBoxLayout(box)
        form = QFormLayout()
        self.preset = QComboBox()
        self.preset.addItems(sorted(PRESETS))
        self.preset.setCurrentText(DEFAULT_PRESET)
        self.preset.currentTextChanged.connect(lambda n: self._load_preset(n, example=True))
        form.addRow("Preset", self.preset)
        self.model = QComboBox()
        self.model.addItems(["rigid", "affine"])
        self.model.currentTextChanged.connect(self._update_transform)
        form.addRow("Model", self.model)
        v.addLayout(form)

        grid = QGridLayout()
        self.fspins = []
        for j, ax in enumerate("XYZ"):
            grid.addWidget(QLabel(ax), 0, j + 1, alignment=Qt.AlignCenter)
        for i in range(3):
            grid.addWidget(QLabel(f"F{i + 1}"), i + 1, 0)
            row = []
            for j in range(3):
                s = dspin(0.0)
                s.valueChanged.connect(self._update_transform)
                grid.addWidget(s, i + 1, j + 1)
                row.append(s)
            self.fspins.append(row)
        v.addLayout(grid)

        h = QHBoxLayout()
        self.rel = QCheckBox("Report relative to F1 (zero at F1)")
        self.rel.toggled.connect(self._refresh_cell)
        h.addWidget(self.rel)
        b = QPushButton("Example tilt")
        b.setToolTip("Fill in a synthetic, slightly misaligned chip for demonstration")
        b.clicked.connect(lambda: self._load_preset(self.preset.currentText(), example=True))
        h.addWidget(b)
        v.addLayout(h)

        tol = QFormLayout()
        self.tol_scale = dspin(Tolerances.scale_pct, 0, 100, 3, 0.01)
        self.tol_skew = dspin(Tolerances.skew_deg, 0, 10, 3, 0.01)
        self.tol_model = dspin(Tolerances.model_diff_mm * 1000, 0, 1e4, 1, 1)
        for w in (self.tol_scale, self.tol_skew, self.tol_model):
            w.valueChanged.connect(self._update_transform)
        th = QHBoxLayout()
        for lab, w in (("scale %", self.tol_scale), ("skew deg", self.tol_skew),
                       ("model um", self.tol_model)):
            th.addWidget(QLabel(lab))
            th.addWidget(w)
        tol.addRow("Warn above", th)
        v.addLayout(tol)

        self.diag_label = QLabel()
        self.diag_label.setWordWrap(True)
        self.diag_label.setTextFormat(Qt.RichText)
        self.diag_label.setStyleSheet("font-family:Consolas,monospace; font-size:9pt;")
        v.addWidget(self.diag_label)

        eh = QHBoxLayout()
        eh.addWidget(QLabel("Angle exaggeration"))
        self.exag = QSlider(Qt.Horizontal)
        self.exag.setRange(1, 50)
        self.exag.setValue(20)
        self.exag_lab = QLabel("20x")
        self.exag.valueChanged.connect(self._set_exag)
        eh.addWidget(self.exag)
        eh.addWidget(self.exag_lab)
        v.addLayout(eh)
        self.orient = ChipOrientationWidget()
        self.orient.set_exaggeration(20)
        v.addWidget(self.orient, 1)
        box.setMaximumWidth(470)
        return box

    def _build_centre(self):
        v = QVBoxLayout()
        self.map = ChipMapWidget(self.geom)
        self.map.cellHovered.connect(lambda r, c: self._show_cell(r, c, preview=True))
        self.map.cellClicked.connect(lambda r, c: self._show_cell(r, c, preview=False))
        self.map.left.connect(self._refresh_cell)
        self.map.blockToggled.connect(lambda *_: self._plan_info())
        v.addWidget(self.map, 1)

        q = QHBoxLayout()
        q.addWidget(QLabel("Go to cell (index or label):"))
        self.query = QLineEdit()
        self.query.setPlaceholderText("e.g. 1, A1, H8")
        self.query.returnPressed.connect(self._query_cell)
        q.addWidget(self.query)
        v.addLayout(q)

        self.cell_info = QLabel("Click a cell")
        self.cell_info.setMinimumHeight(70)
        self.cell_info.setStyleSheet("color:#f1c40f; font-family:Consolas,monospace;")
        v.addWidget(self.cell_info)
        h = QHBoxLayout()
        self.copy_btn = QPushButton("Copy selected cell")
        self.copy_btn.clicked.connect(self._copy)
        exp = QPushButton("Export all cells (CSV)")
        exp.clicked.connect(self._export_all)
        h.addWidget(self.copy_btn)
        h.addWidget(exp)
        v.addLayout(h)
        return v

    def _build_stage_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.backend = QComboBox()
        self.backend.addItems(["Simulated stage", "Thorlabs Kinesis (JSON config)"])
        f.addRow("Backend", self.backend)
        ch = QHBoxLayout()
        self.cfg_path = QLineEdit("configs/thorlabs_example.json")
        bb = QPushButton("...")
        bb.setFixedWidth(30)
        bb.clicked.connect(self._browse_cfg)
        ch.addWidget(self.cfg_path)
        ch.addWidget(bb)
        f.addRow("Config", ch)
        self.vel = dspin(10.0, 0.01, 500, 2, 0.5)
        self.vel.valueChanged.connect(self._set_velocity)
        f.addRow("Max velocity (mm/s)", self.vel)
        v.addLayout(f)

        h = QHBoxLayout()
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.clicked.connect(self._toggle_connect)
        self.btn_home = QPushButton("Home all")
        self.btn_home.clicked.connect(lambda: self._in_thread(self._do_home))
        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setStyleSheet("QPushButton{background:#a93226;font-weight:bold;}")
        self.btn_stop.clicked.connect(self._stop_all)
        for b in (self.btn_connect, self.btn_home, self.btn_stop):
            h.addWidget(b)
        v.addLayout(h)

        self.pos_label = QLabel("Position: - (not connected)")
        self.pos_label.setStyleSheet("font-family:Consolas,monospace; font-size:11pt; color:#7bed9f;")
        v.addWidget(self.pos_label)

        jog = QGroupBox("Jog")
        jg = QGridLayout(jog)
        self.jog_step = dspin(0.12, 0.0001, 50, 4, 0.01)
        jg.addWidget(QLabel("Step (mm)"), 0, 0)
        jg.addWidget(self.jog_step, 0, 1, 1, 2)
        self.jog_btns = []
        for i, ax in enumerate(AXES):
            for j, sign in enumerate((-1, 1)):
                b = QPushButton(f"{ax.upper()}{'+' if sign > 0 else '-'}")
                b.clicked.connect(lambda _, a=i, s=sign: self._jog(a, s))
                jg.addWidget(b, i + 1, j + 1)
                self.jog_btns.append(b)
            jg.addWidget(QLabel(ax.upper()), i + 1, 0)
        v.addWidget(jog)
        self.btn_goto = QPushButton("Move to selected cell")
        self.btn_goto.clicked.connect(self._goto_selected)
        v.addWidget(self.btn_goto)
        self.stage_msg = QLabel("")
        self.stage_msg.setWordWrap(True)
        v.addWidget(self.stage_msg)
        about = QPushButton("About / validation status")
        about.clicked.connect(lambda: QMessageBox.information(self, "About chipmap", ABOUT))
        v.addStretch(1)
        v.addWidget(about)
        return w

    def _build_scan_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        f = QFormLayout()
        self.scan_mode = QComboBox()
        self.scan_mode.addItems(["All blocks", "Selected blocks (right-click map)"])
        self.scan_mode.currentIndexChanged.connect(self._plan_info)
        f.addRow("Targets", self.scan_mode)
        self.block_order = QComboBox()
        self.block_order.addItems(["row-major", "serpentine"])
        f.addRow("Block order", self.block_order)
        self.dwell = dspin(0.0, 0, 60, 3, 0.01)
        f.addRow("Dwell (s)", self.dwell)
        self.tol_pos = dspin(2.0, 0.01, 1000, 2, 0.5)
        f.addRow("In-position tol. (um)", self.tol_pos)
        v.addLayout(f)

        cal = QGroupBox("Stage calibration (scale + XY shear)")
        cal.setCheckable(True)
        cal.setChecked(False)
        self.cal_box = cal
        cf = QFormLayout(cal)
        self.sx, self.sy, self.sz = (dspin(1.0, 0.5, 2, 6, 0.0001) for _ in range(3))
        self.delta = dspin(0.0, -5, 5, 5, 0.001)
        cf.addRow("scale x/y/z", self._row(self.sx, self.sy, self.sz))
        cf.addRow("delta (deg)", self.delta)
        v.addWidget(cal)

        th = QHBoxLayout()
        self.demo_trig = QCheckBox("Demo hit/miss trigger (SIMULATED)")
        self.hit_p = dspin(0.3, 0, 1, 2, 0.05)
        th.addWidget(self.demo_trig)
        th.addWidget(self.hit_p)
        v.addLayout(th)

        h = QHBoxLayout()
        b_gen = QPushButton("Generate plan")
        b_gen.clicked.connect(self._generate_plan)
        b_exp = QPushButton("Export plan CSV")
        b_exp.clicked.connect(self._export_plan)
        h.addWidget(b_gen)
        h.addWidget(b_exp)
        v.addLayout(h)
        lh = QHBoxLayout()
        lh.addWidget(QLabel("Log CSV"))
        self.log_path = QLineEdit("scan_log.csv")
        lh.addWidget(self.log_path)
        v.addLayout(lh)

        h2 = QHBoxLayout()
        self.btn_start = QPushButton("Start")
        self.btn_start.clicked.connect(lambda: self._start_scan(0))
        self.btn_pause = QPushButton("Pause")
        self.btn_pause.clicked.connect(self._pause_resume)
        self.btn_abort = QPushButton("Abort")
        self.btn_abort.setStyleSheet("QPushButton{background:#a93226;font-weight:bold;}")
        self.btn_abort.clicked.connect(self._stop_all)
        for b in (self.btn_start, self.btn_pause, self.btn_abort):
            h2.addWidget(b)
        v.addLayout(h2)
        self.pbar = QProgressBar()
        v.addWidget(self.pbar)
        self.scan_info = QLabel("No plan")
        self.scan_info.setWordWrap(True)
        self.scan_info.setStyleSheet("font-family:Consolas,monospace; font-size:9pt;")
        v.addWidget(self.scan_info)
        try:
            from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            fig = Figure(figsize=(4, 2.0), dpi=90, facecolor="#22262c")
            self.ax = fig.add_subplot(111)
            self.canvas = FigureCanvasQTAgg(fig)
            self.canvas.setMinimumHeight(150)
            self._style_axes()
            v.addWidget(self.canvas)
        except Exception:      # matplotlib optional
            self.canvas = None
        v.addStretch(1)
        return w

    @staticmethod
    def _row(*ws):
        c = QWidget()
        h = QHBoxLayout(c)
        h.setContentsMargins(0, 0, 0, 0)
        for x in ws:
            h.addWidget(x)
        return c

    def _style_axes(self):
        ax = self.ax
        ax.clear()
        ax.set_facecolor("#1b1e23")
        for s in ax.spines.values():
            s.set_color("#555")
        ax.tick_params(colors="#aaa", labelsize=7)
        ax.set_xlabel("target #", color="#aaa", fontsize=8)
        ax.set_ylabel("pos. error (um)", color="#aaa", fontsize=8)
        ax.grid(alpha=0.2)
        ax.figure.tight_layout()

    # ================================================================ mapping
    def _load_preset(self, name, example=False):
        self.geom = get_preset(name)
        self.map.set_geometry(self.geom)
        self.plan = []
        fid = synthetic_fiducials(self.geom, yaw=0.2, pitch=-0.05, roll=0.08,
                                  offset=(12.0, 8.0, 1.5)) if example else self.geom.fiducials_chip()
        for i in range(3):
            for j in range(3):
                s = self.fspins[i][j]
                s.blockSignals(True)
                s.setValue(float(fid[i, j]))
                s.blockSignals(False)
        self._update_transform()
        self._plan_info()

    def _fiducials(self):
        return np.array([[s.value() for s in row] for row in self.fspins])

    def _set_exag(self, v):
        self.exag_lab.setText(f"{v}x")
        self.orient.set_exaggeration(v)

    def _update_transform(self, *_):
        try:
            self.fid = self._fiducials()
            self.frame = make_frame(self.model.currentText(), self.fid, self.geom)
            tol = Tolerances(scale_pct=self.tol_scale.value(), skew_deg=self.tol_skew.value(),
                             model_diff_mm=self.tol_model.value() / 1000)
            self.diag = d = diagnose(self.fid, self.geom, tol)
        except Exception as e:
            self.frame = None
            self.diag_label.setText(f"<span style='color:#ff6b6b'>ERROR: {e}</span>")
            return

        def col(val, lim):
            return "#7bed9f" if abs(val) <= lim else "#ff6b6b"

        L = self.tol_scale.value()
        html = [
            f"yaw {d.yaw_deg:+.4f}&deg; &nbsp;pitch {d.pitch_deg:+.4f}&deg; &nbsp;roll {d.roll_deg:+.4f}&deg; (ZYX)",
            f"<span style='color:{col(d.scale_x_err_pct, L)}'>scale x {d.scale_x_err_pct:+.4f} %</span>"
            f" &nbsp;<span style='color:{col(d.scale_y_err_pct, L)}'>y {d.scale_y_err_pct:+.4f} %</span>",
            f"<span style='color:{col(d.skew_deg, self.tol_skew.value())}'>skew {d.skew_deg:+.4f}&deg;</span>"
            f" &nbsp;tilt {d.tilt_deg:.4f}&deg;",
            f"leveling: roll {d.leveling_roll_deg:+.4f}&deg;, pitch {d.leveling_pitch_deg:+.4f}&deg;",
            f"<span style='color:{col(d.model_diff_max_mm, self.tol_model.value() / 1000)}'>"
            f"rigid vs affine @ corners: {d.model_diff_max_mm * 1000:.1f} um</span>",
            f"<span style='color:#9aa0a6'>nominal F1-F2 {self.geom.fid_dx_mm} mm "
            f"(verify against chip drawing)</span>",
        ]
        html += [f"<span style='color:#ff6b6b'>&#9888; {w}</span>" for w in d.warnings] or \
                ["<span style='color:#7bed9f'>all checks within tolerance</span>"]
        self.diag_label.setText("<br>".join(html))
        self.orient.set_rotation(self.frame.R)
        self._refresh_cell()

    def _stage_point(self, r, c):
        q = self.geom.cell_center_chip(r, c)
        p = self.frame.chip_to_stage(q)
        if self.rel.isChecked():
            p = p - self.fid[0]
        return q, p

    def _show_cell(self, r, c, preview):
        if self.frame is None:
            return
        q, p = self._stage_point(r, c)
        lab = self.geom.rc_to_label(r, c)
        txt = (f"{'[preview] ' if preview else ''}{lab}  (index {self.geom.rc_to_index(r, c)})\n"
               f"chip  x={q[0]:.4f}  y={q[1]:.4f} mm\n"
               f"stage X={p[0]:.4f}  Y={p[1]:.4f}  Z={p[2]:.4f} mm"
               f"{'  (relative to F1)' if self.rel.isChecked() else ''}")
        self.cell_info.setText(txt)
        self.cell_info.setStyleSheet("color:%s; font-family:Consolas,monospace;"
                                     % ("#95a5a6" if preview else "#f1c40f"))
        if not preview:
            self.current = (lab, q, p)

    def _refresh_cell(self, *_):
        sel = self.map.selected_cell
        if sel is not None and self.frame is not None:
            self._show_cell(*sel, preview=False)

    def _query_cell(self):
        s = self.query.text().strip()
        try:
            rc = self.geom.index_to_rc(int(s)) if s.isdigit() else self.geom.label_to_rc(s)
        except (ValueError, IndexError) as e:
            self.cell_info.setText(f"invalid cell: {e}")
            return
        self.map.selected_cell = rc
        self.map.update()
        self._show_cell(*rc, preview=False)

    def _copy(self):
        if self.current:
            lab, q, p = self.current
            QApplication.clipboard().setText(
                f"Cell: {lab}\nChip: X={q[0]:.4f} mm, Y={q[1]:.4f} mm\n"
                f"Stage: X={p[0]:.4f} mm, Y={p[1]:.4f} mm, Z={p[2]:.4f} mm")

    def _export_all(self):
        if self.frame is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export all cells", "cells.csv", "CSV (*.csv)")
        if path:
            plan = build_plan(self.geom, self.frame, within_block="raster",
                              relative_to=self.fid[0] if self.rel.isChecked() else None)
            write_csv(plan, path)
            QMessageBox.information(self, "Exported", f"{len(plan)} cells written.")

    # ================================================================ stage
    def _update_banner(self):
        if self.stage is None:
            txt, bg = "NO STAGE CONNECTED - mapping only", "#4a4f57"
        elif self.stage.simulated:
            txt, bg = "SIMULATED STAGE - nothing physical moves", "#b9770e"
        else:
            txt, bg = f"HARDWARE STAGE CONNECTED ({self.stage.name}) - keep the shutter closed during moves", "#a93226"
        self.banner.setText(txt)
        self.banner.setStyleSheet(f"background:{bg}; color:white; font-weight:bold; padding:5px;"
                                  "border-radius:4px;")

    def _update_stage_buttons(self):
        con = self.stage is not None
        running = self.runner is not None and self.runner.state in (ScanRunner.RUNNING, ScanRunner.PAUSED)
        self.btn_connect.setText("Disconnect" if con else "Connect")
        self.btn_connect.setEnabled(not running)
        self.backend.setEnabled(not con)
        for b in self.jog_btns + [self.btn_home, self.btn_goto]:
            b.setEnabled(con and not running and not self._busy)
        self.btn_start.setEnabled(con and not running and bool(self.plan) and not self._busy)
        self.btn_pause.setEnabled(running)
        self.btn_pause.setText("Resume" if running and self.runner.state == ScanRunner.PAUSED else "Pause")

    def _browse_cfg(self):
        path, _ = QFileDialog.getOpenFileName(self, "Stage config", "", "JSON (*.json)")
        if path:
            self.cfg_path.setText(path)

    def _toggle_connect(self):
        if self.stage is not None:
            self.stage.close()
            self.stage = None
        else:
            try:
                if self.backend.currentIndex() == 0:
                    st = SimulatedStage(max_velocity_mm_s=self.vel.value())
                else:
                    st = create_stage(self.cfg_path.text())
                st.connect()
                self.stage = st
                self.stage_msg.setText("Connected. Home all axes before scanning.")
            except Exception as e:
                QMessageBox.critical(self, "Connect failed", str(e))
        self._update_banner()
        self._update_stage_buttons()

    def _set_velocity(self, v):
        if self.stage is not None:
            self.stage.set_max_velocity(v)

    def _in_thread(self, fn, *args):
        """Run a blocking stage call off the GUI thread."""
        if self.stage is None or self._busy:
            return
        self._busy = True
        self._update_stage_buttons()

        def work():
            try:
                self.stage.clear_stop()
                msg = fn(*args)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
            self.bridge.moved.emit(msg or "")
        threading.Thread(target=work, daemon=True).start()

    def _do_home(self):
        self.stage.home()
        return "Homed all axes."

    def _jog(self, axis, sign):
        def go():
            p = self.stage.position()
            p[axis] += sign * self.jog_step.value()
            self.stage.move_to(*p)
            return f"Jogged {AXES[axis].upper()} {sign * self.jog_step.value():+.4f} mm"
        self._in_thread(go)

    def _goto_selected(self):
        if not self.current:
            self.stage_msg.setText("Select a cell first.")
            return
        lab, q, _ = self.current
        p = self._calibrate(self.frame.chip_to_stage(q))   # always absolute for motion

        def go():
            self.stage.move_to(*p)
            return f"At {lab}: X={p[0]:.4f} Y={p[1]:.4f} Z={p[2]:.4f} mm"
        self._in_thread(go)

    def _on_moved(self, msg):
        self._busy = False
        self.stage_msg.setText(msg)
        self._update_stage_buttons()

    def _poll_position(self):
        if self.stage is None:
            self.pos_label.setText("Position: - (not connected)")
            return
        if self.runner is not None and self.runner.state == ScanRunner.RUNNING:
            return                       # readback comes from the scan thread
        try:
            p = self.stage.position()
            homed = "homed" if self.stage.is_homed else "NOT homed"
            self.pos_label.setText(f"X {p[0]:.4f}  Y {p[1]:.4f}  Z {p[2]:.4f} mm\n[{homed}]")
        except Exception as e:
            self.pos_label.setText(f"Position error: {e}")

    def _stop_all(self):
        if self.runner is not None:
            self.runner.abort()
        if self.stage is not None:
            self.stage.stop()
        self.stage_msg.setText("STOP sent (stop is latched until the next command).")

    # ================================================================ scan
    def _calibrate(self, p):
        if not self.cal_box.isChecked():
            return np.asarray(p)
        K = stage_calibration_matrix(self.sx.value(), self.sy.value(), self.sz.value(),
                                     self.delta.value())
        return K @ np.asarray(p)

    def _selected_blocks(self):
        if self.scan_mode.currentIndex() == 0:
            return None
        return sorted(self.map.selected_blocks)

    def _plan_info(self, *_):
        blocks = self._selected_blocks()
        nb = self.geom.n_block_rows * self.geom.n_block_cols if blocks is None else len(blocks)
        per = self.geom.n_cells // (self.geom.n_block_rows * self.geom.n_block_cols)
        txt = f"{nb} block(s) x {per} apertures = {nb * per} targets"
        if self.plan:
            txt += f"\nplan loaded: {len(self.plan)} targets"
        self.scan_info.setText(txt)

    def _generate_plan(self):
        if self.frame is None:
            return
        blocks = self._selected_blocks()
        if blocks == []:
            QMessageBox.information(self, "No blocks", "Right-click blocks on the map to select them.")
            return
        K = None
        if self.cal_box.isChecked():
            K = stage_calibration_matrix(self.sx.value(), self.sy.value(), self.sz.value(),
                                         self.delta.value())
        self.plan = build_plan(self.geom, self.frame, blocks=blocks,
                               block_order=self.block_order.currentText(), calibration=K)
        # scan plans are always absolute stage coordinates ("zero at F1" is display-only)
        self.map.set_plan([(t.row, t.col) for t in self.plan])
        self.pbar.setValue(0)
        self._plan_info()
        self._update_stage_buttons()

    def _export_plan(self):
        if not self.plan:
            self._generate_plan()
        if not self.plan:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save plan", "scan_plan.csv", "CSV (*.csv)")
        if path:
            write_csv(self.plan, path)

    def _start_scan(self, start_index: int = 0):
        if self.stage is None or not self.plan:
            return
        if not self.stage.is_homed:
            QMessageBox.warning(self, "Not homed", "Home all axes before scanning.")
            return
        trig = SimulatedHitTrigger(self.hit_p.value()) if self.demo_trig.isChecked() else no_trigger
        self.hits, self.hit_hist = 0, []
        if self.canvas:
            self._style_axes()
            self.err_line, = self.ax.plot([], [], color="#3ddc97", lw=1)
            self.canvas.draw_idle()
        self.err_x, self.err_y = [], []
        self.runner = ScanRunner(
            self.stage, self.plan, dwell_s=self.dwell.value(), tolerance_mm=self.tol_pos.value() / 1000,
            trigger=trig, log_path=self.log_path.text() or None,
            on_progress=lambda r, row: self.bridge.progress.emit(row),
            on_state=lambda r, st, msg: self.bridge.state.emit(st, msg))
        self.runner.start(start_index)
        self._update_stage_buttons()

    def _pause_resume(self):
        if self.runner is None:
            return
        if self.runner.state == ScanRunner.PAUSED:
            self.runner.resume()
        else:
            self.runner.pause()

    def _on_progress(self, row):
        r = self.runner
        n = len(self.plan)
        self.pbar.setValue(int(100 * r.next_index / n))
        t = self.plan[row.idx]
        self.map.set_progress(r.next_index, (t.row, t.col))
        if row.trigger == "hit":
            self.hits += 1
        eta = r.eta_s
        eta_s = "-" if math.isnan(eta) else f"{eta:.0f} s"
        lines = [f"{r.next_index}/{n}  {row.label}  err {row.error_um:.2f} um  ETA {eta_s}",
                 f"readback X {row.readback[0]:.4f} Y {row.readback[1]:.4f} Z {row.readback[2]:.4f}"]
        if row.trigger is not None:
            lines.append(f"[SIMULATED trigger] hits {self.hits}/{r.next_index} "
                         f"({100 * self.hits / max(1, r.next_index):.0f} %)")
        self.scan_info.setText("\n".join(lines))
        self.pos_label.setText(f"X {row.readback[0]:.4f}  Y {row.readback[1]:.4f}  "
                               f"Z {row.readback[2]:.4f} mm\n[scanning - readback]")
        if self.canvas:
            self.err_x.append(row.idx)
            self.err_y.append(row.error_um)
            if row.idx % 5 == 0:
                self.err_line.set_data(self.err_x, self.err_y)
                self.ax.relim()
                self.ax.autoscale_view()
                self.canvas.draw_idle()

    def _on_state(self, state, msg):
        if state in (ScanRunner.FINISHED, ScanRunner.ABORTED, ScanRunner.ERROR):
            s = self.runner.summary()
            self.scan_info.setText(
                f"{state.upper()}: {msg}\n{s.n_done}/{s.n_targets} targets, "
                f"max err {s.max_error_um:.2f} um, rms {s.rms_error_um:.2f} um, "
                f"{s.n_out_of_tolerance} out-of-tolerance, {s.elapsed_s:.1f} s")
        elif state == ScanRunner.PAUSED:
            self.scan_info.setText(f"PAUSED: {msg}")
        self._update_stage_buttons()

    def closeEvent(self, e):
        self._stop_all()
        if self.stage is not None:
            self.stage.close()
        super().closeEvent(e)


def main(argv=None) -> int:
    app = QApplication(sys.argv if argv is None else argv)
    w = MainWindow()
    w.resize(1500, 900)
    w.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
