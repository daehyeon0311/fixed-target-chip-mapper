"""Painted chip map: cells (or blocks), hover/click, block selection, scan progress."""

from __future__ import annotations

from typing import Optional, Set, Tuple

from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import QWidget

from ..geometry import ChipGeometry


class ChipMapWidget(QWidget):
    """Top view of the chip in chip coordinates (row A at the top).

    * small grids (<= 16 per side) draw every cell with its label;
    * larger grids draw the block grid (or an outline) plus visited cells.

    Signals: cellHovered(row, col), cellClicked(row, col), blockToggled(br, bc).
    Left click selects a cell; right click (or ctrl+click) toggles a block.
    """

    cellHovered = pyqtSignal(int, int)
    cellClicked = pyqtSignal(int, int)
    blockToggled = pyqtSignal(int, int)
    left = pyqtSignal()

    def __init__(self, geom: ChipGeometry, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 360)
        self.selected_blocks: Set[Tuple[int, int]] = set()
        self.selected_cell: Optional[Tuple[int, int]] = None
        self.hover_cell: Optional[Tuple[int, int]] = None
        self.current_cell: Optional[Tuple[int, int]] = None
        self.visited = 0          # number of plan entries done
        self.plan_rc = []         # [(row, col)] in plan order
        self.set_geometry(geom)

    def set_geometry(self, geom: ChipGeometry):
        self.geom = geom
        self.selected_blocks.clear()
        self.selected_cell = self.hover_cell = self.current_cell = None
        self.plan_rc, self.visited = [], 0
        self.update()

    def set_plan(self, plan_rc):
        self.plan_rc, self.visited = list(plan_rc), 0
        self.update()

    def set_progress(self, visited: int, current: Optional[Tuple[int, int]]):
        self.visited, self.current_cell = visited, current
        self.update()

    # ------------------------------------------------------------ mapping
    def _frame(self) -> QRectF:
        m = 26
        s = min(self.width(), self.height()) - 2 * m
        return QRectF(m, m, s, s)

    def _cell_rect(self, r: int, c: int) -> QRectF:
        f = self._frame()
        w, h = f.width() / self.geom.n_cols, f.height() / self.geom.n_rows
        return QRectF(f.left() + c * w, f.top() + r * h, w, h)

    def _rc_at(self, pos) -> Optional[Tuple[int, int]]:
        f = self._frame()
        if not f.contains(QPointF(pos)):
            return None
        c = int((pos.x() - f.left()) / f.width() * self.geom.n_cols)
        r = int((pos.y() - f.top()) / f.height() * self.geom.n_rows)
        return min(r, self.geom.n_rows - 1), min(c, self.geom.n_cols - 1)

    # ------------------------------------------------------------ events
    def mouseMoveEvent(self, e):
        rc = self._rc_at(e.pos())
        if rc != self.hover_cell:
            self.hover_cell = rc
            self.update()
            if rc is None:
                self.left.emit()
            else:
                self.cellHovered.emit(*rc)

    def leaveEvent(self, e):
        self.hover_cell = None
        self.update()
        self.left.emit()

    def mousePressEvent(self, e):
        rc = self._rc_at(e.pos())
        if rc is None:
            return
        if e.button() == Qt.RightButton or e.modifiers() & Qt.ControlModifier:
            br, bc, _, _ = self.geom.rc_to_block(*rc)
            self.toggle_block(br, bc)
        else:
            self.selected_cell = rc
            self.update()
            self.cellClicked.emit(*rc)

    def toggle_block(self, br: int, bc: int):
        self.selected_blocks ^= {(br, bc)}
        self.update()
        self.blockToggled.emit(br, bc)

    # ------------------------------------------------------------ paint
    def paintEvent(self, event):
        g = self.geom
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#1b1e23"))
        f = self._frame()
        p.fillRect(f, QColor("#262a31"))
        small = max(g.n_rows, g.n_cols) <= 16

        # blocks
        nbr, nbc = g.n_block_rows, g.n_block_cols
        bh, bw = f.height() / nbr, f.width() / nbc
        for br in range(nbr):
            for bc in range(nbc):
                rect = QRectF(f.left() + bc * bw, f.top() + br * bh, bw, bh)
                if (br, bc) in self.selected_blocks:
                    p.fillRect(rect, QColor(230, 126, 34, 70))
                if g.has_blocks:
                    p.setPen(QPen(QColor("#4a505a"), 1))
                    p.drawRect(rect)
                    if not small and bw > 28:
                        p.setPen(QColor("#7d8590"))
                        p.drawText(rect.adjusted(3, 2, 0, 0), Qt.AlignLeft | Qt.AlignTop,
                                   g.block_label(br, bc))

        # visited plan entries
        if self.plan_rc and self.visited:
            col = QColor(61, 220, 151, 150)
            for r, c in self.plan_rc[:self.visited]:
                p.fillRect(self._cell_rect(r, c), col)

        if small:
            font = QFont(self.font())
            font.setPointSizeF(max(7.0, min(14.0, f.width() / g.n_cols / 4)))
            p.setFont(font)
            for r in range(g.n_rows):
                for c in range(g.n_cols):
                    rect = self._cell_rect(r, c).adjusted(3, 3, -3, -3)
                    p.setPen(QPen(QColor("#6c7076"), 1))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect, 3, 3)
                    p.setPen(QColor("#e6e6e6"))
                    p.drawText(rect, Qt.AlignCenter, g.rc_to_label(r, c))

        for rc, col, width in ((self.hover_cell, "#4a90e2", 2), (self.selected_cell, "#ffd166", 3),
                               (self.current_cell, "#ff5c5c", 3)):
            if rc is not None:
                rect = self._cell_rect(*rc)
                if rect.width() < 6:
                    rect = QRectF(rect.center().x() - 4, rect.center().y() - 4, 8, 8)
                p.setPen(QPen(QColor(col), width))
                p.setBrush(Qt.NoBrush)
                p.drawRect(rect)

        p.setPen(QColor("#9aa0a6"))
        p.drawText(QRectF(f.left(), 4, f.width(), 20), Qt.AlignLeft,
                   f"{g.name}: {g.n_rows}x{g.n_cols} apertures (row A at top, chip +x to the right)")
        p.drawText(QRectF(f.left(), f.bottom() + 4, f.width(), 20), Qt.AlignLeft,
                   "left click: select cell | right click: toggle block for planning")
