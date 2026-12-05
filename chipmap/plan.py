"""Scan planning: block selection, serpentine ordering and CSV export."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import ChipGeometry

CSV_COLUMNS = [
    "idx", "cell_index", "label", "block_row", "block_col", "row", "col",
    "chip_x_mm", "chip_y_mm", "stage_x_mm", "stage_y_mm", "stage_z_mm",
]


@dataclass
class Target:
    idx: int            # 0-based position in the plan
    cell_index: int     # 1-based row-major cell index on the chip
    label: str
    block_row: int
    block_col: int
    row: int
    col: int
    chip_x_mm: float
    chip_y_mm: float
    stage_x_mm: float
    stage_y_mm: float
    stage_z_mm: float

    @property
    def stage(self) -> Tuple[float, float, float]:
        return self.stage_x_mm, self.stage_y_mm, self.stage_z_mm


def serpentine(n_rows: int, n_cols: int) -> List[Tuple[int, int]]:
    """Boustrophedon order: even rows left->right, odd rows right->left."""
    out = []
    for i in range(n_rows):
        cols = range(n_cols) if i % 2 == 0 else range(n_cols - 1, -1, -1)
        out.extend((i, j) for j in cols)
    return out


def block_sequence(geom: ChipGeometry, blocks: Optional[Iterable[Tuple[int, int]]] = None,
                   block_order: str = "row-major") -> List[Tuple[int, int]]:
    """Ordered list of (block_row, block_col). ``blocks=None`` selects all."""
    if block_order == "row-major":
        allb = [(r, c) for r in range(geom.n_block_rows) for c in range(geom.n_block_cols)]
    elif block_order == "serpentine":
        allb = serpentine(geom.n_block_rows, geom.n_block_cols)
    else:
        raise ValueError("block_order must be 'row-major' or 'serpentine'")
    if blocks is None:
        return allb
    sel = set(blocks)
    for br, bc in sel:
        if not (0 <= br < geom.n_block_rows and 0 <= bc < geom.n_block_cols):
            raise IndexError(f"block ({br}, {bc}) out of range")
    return [b for b in allb if b in sel]


def build_plan(geom: ChipGeometry, frame, blocks: Optional[Iterable[Tuple[int, int]]] = None,
               block_order: str = "row-major", within_block: str = "serpentine",
               calibration: Optional[np.ndarray] = None, relative_to: Optional[Sequence[float]] = None
               ) -> List[Target]:
    """Generate stage targets.

    frame        : RigidFrame / AffineFrame (chip mm -> stage mm)
    calibration  : optional 3x3 matrix K (see frame.stage_calibration_matrix), c = K p
    relative_to  : optional point subtracted from stage outputs (e.g. F1 for "zero at F1")
    """
    nr = geom.block_rows if geom.has_blocks else geom.n_rows
    nc = geom.block_cols if geom.has_blocks else geom.n_cols
    if within_block == "serpentine":
        local = serpentine(nr, nc)
    elif within_block == "raster":
        local = [(i, j) for i in range(nr) for j in range(nc)]
    else:
        raise ValueError("within_block must be 'serpentine' or 'raster'")

    rcs = []
    for br, bc in block_sequence(geom, blocks, block_order):
        for i, j in local:
            rcs.append((br, bc) + geom.block_to_rc(br, bc, i, j))
    if not rcs:
        return []
    arr = np.array(rcs)
    q = np.column_stack([geom.a1_x_mm + arr[:, 3] * geom.pitch_x_mm,
                         geom.a1_y_mm + arr[:, 2] * geom.pitch_y_mm,
                         np.zeros(len(arr))])
    p = frame.chip_to_stage(q)
    if relative_to is not None:
        p = p - np.asarray(relative_to, float)
    if calibration is not None:
        p = p @ np.asarray(calibration, float).T
    return [
        Target(idx=k, cell_index=geom.rc_to_index(r, c), label=geom.rc_to_label(r, c),
               block_row=br, block_col=bc, row=r, col=c,
               chip_x_mm=float(q[k, 0]), chip_y_mm=float(q[k, 1]),
               stage_x_mm=float(p[k, 0]), stage_y_mm=float(p[k, 1]), stage_z_mm=float(p[k, 2]))
        for k, (br, bc, r, c) in enumerate(rcs)
    ]


def write_csv(targets: Sequence[Target], path_or_file, decimals: int = 6) -> None:
    """Write a plan to CSV with :data:`CSV_COLUMNS` (lengths in mm)."""
    own = isinstance(path_or_file, (str, bytes)) or hasattr(path_or_file, "__fspath__")
    f = open(path_or_file, "w", newline="", encoding="utf-8") if own else path_or_file
    try:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for t in targets:
            d = asdict(t)
            w.writerow([f"{d[k]:.{decimals}f}" if isinstance(d[k], float) else d[k] for k in CSV_COLUMNS])
    finally:
        if own:
            f.close()
