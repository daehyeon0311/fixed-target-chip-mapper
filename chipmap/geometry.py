"""Chip geometry: presets, aperture/cell indexing and labels.

All lengths are in millimetres. Chip-local coordinates are defined with
fiducial F1 at the origin, F2 on the chip +x axis and F3 at positive chip y:

    F1_chip = (0, 0)
    F2_chip = (fid_dx_mm, 0)
    F3_chip = fid3_mm            (e.g. (dx, dy) "diagonal" or (0, dy) "corner")

Aperture centres form a regular grid:

    x(row, col) = a1_x_mm + col * pitch_x_mm
    y(row, col) = a1_y_mm + row * pitch_y_mm

Rows and columns are 0-based internally. The *cell index* is 1-based and
row-major (index 1 = A1, index n_cols = last column of row A, ...). Labels use
spreadsheet-style row letters (A..Z, AA, AB, ...) followed by a 1-based column
number, e.g. ``A1``, ``H8``, ``LU333``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class ChipGeometry:
    """Nominal (design) geometry of a fixed-target chip."""

    name: str
    fid_dx_mm: float                       # nominal |F1 -> F2| along chip +x
    fid3_mm: Tuple[float, float]           # nominal F3 position in chip coords
    n_rows: int
    n_cols: int
    pitch_x_mm: float
    pitch_y_mm: float
    a1_x_mm: float                          # centre of A1 relative to F1
    a1_y_mm: float
    block_rows: Optional[int] = None        # apertures per block (rows); None = no blocks
    block_cols: Optional[int] = None
    description: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.fid_dx_mm <= 0:
            raise ValueError("fid_dx_mm must be > 0")
        if self.fid3_mm[1] <= 0:
            raise ValueError("F3 must lie at positive chip y")
        if self.n_rows < 1 or self.n_cols < 1:
            raise ValueError("grid must have at least one row and column")
        if self.pitch_x_mm <= 0 or self.pitch_y_mm <= 0:
            raise ValueError("pitch must be > 0")
        if (self.block_rows is None) != (self.block_cols is None):
            raise ValueError("block_rows and block_cols must both be set or both None")
        if self.block_rows is not None:
            if self.n_rows % self.block_rows or self.n_cols % self.block_cols:
                raise ValueError("grid size must be a multiple of the block size")

    # ------------------------------------------------------------------ fiducials
    def fiducials_chip(self) -> np.ndarray:
        """Nominal fiducial positions in chip coordinates, shape (3, 3) [F1, F2, F3]."""
        return np.array([
            [0.0, 0.0, 0.0],
            [self.fid_dx_mm, 0.0, 0.0],
            [self.fid3_mm[0], self.fid3_mm[1], 0.0],
        ])

    # ------------------------------------------------------------------ grid
    @property
    def n_cells(self) -> int:
        return self.n_rows * self.n_cols

    @property
    def has_blocks(self) -> bool:
        return self.block_rows is not None

    @property
    def n_block_rows(self) -> int:
        return self.n_rows // self.block_rows if self.has_blocks else 1

    @property
    def n_block_cols(self) -> int:
        return self.n_cols // self.block_cols if self.has_blocks else 1

    def check_rc(self, row: int, col: int) -> None:
        if not (0 <= row < self.n_rows and 0 <= col < self.n_cols):
            raise IndexError(f"(row, col)=({row}, {col}) outside {self.n_rows}x{self.n_cols} grid")

    def cell_center_chip(self, row: int, col: int) -> np.ndarray:
        """Chip-local centre (x, y, 0) of a cell, mm."""
        self.check_rc(row, col)
        return np.array([self.a1_x_mm + col * self.pitch_x_mm,
                         self.a1_y_mm + row * self.pitch_y_mm, 0.0])

    def all_cell_centers_chip(self) -> np.ndarray:
        """All cell centres in row-major order, shape (n_cells, 3)."""
        rr, cc = np.divmod(np.arange(self.n_cells), self.n_cols)
        return np.column_stack([self.a1_x_mm + cc * self.pitch_x_mm,
                                self.a1_y_mm + rr * self.pitch_y_mm,
                                np.zeros(self.n_cells)])

    def grid_corners_chip(self) -> np.ndarray:
        """Centres of the four corner cells, shape (4, 3)."""
        r1, c1 = self.n_rows - 1, self.n_cols - 1
        return np.array([self.cell_center_chip(r, c) for r, c in ((0, 0), (0, c1), (r1, c1), (r1, 0))])

    def extent_chip(self) -> Tuple[float, float, float, float]:
        """Bounding box (xmin, xmax, ymin, ymax) of fiducials and cell centres."""
        pts = np.vstack([self.fiducials_chip(), self.grid_corners_chip()])
        return (float(pts[:, 0].min()), float(pts[:, 0].max()),
                float(pts[:, 1].min()), float(pts[:, 1].max()))

    # ------------------------------------------------------------------ indexing
    def index_to_rc(self, index: int) -> Tuple[int, int]:
        """1-based row-major index -> 0-based (row, col)."""
        if not 1 <= index <= self.n_cells:
            raise IndexError(f"index must be 1..{self.n_cells}")
        return divmod(index - 1, self.n_cols)

    def rc_to_index(self, row: int, col: int) -> int:
        self.check_rc(row, col)
        return row * self.n_cols + col + 1

    def rc_to_label(self, row: int, col: int) -> str:
        self.check_rc(row, col)
        return f"{row_letters(row)}{col + 1}"

    def label_to_rc(self, label: str) -> Tuple[int, int]:
        row, col = parse_label(label)
        self.check_rc(row, col)
        return row, col

    def index_to_label(self, index: int) -> str:
        return self.rc_to_label(*self.index_to_rc(index))

    def label_to_index(self, label: str) -> int:
        return self.rc_to_index(*self.label_to_rc(label))

    # ------------------------------------------------------------------ blocks
    def rc_to_block(self, row: int, col: int) -> Tuple[int, int, int, int]:
        """(row, col) -> (block_row, block_col, row_in_block, col_in_block)."""
        self.check_rc(row, col)
        if not self.has_blocks:
            return 0, 0, row, col
        br, i = divmod(row, self.block_rows)
        bc, j = divmod(col, self.block_cols)
        return br, bc, i, j

    def block_to_rc(self, block_row: int, block_col: int, i: int, j: int) -> Tuple[int, int]:
        if not self.has_blocks:
            return i, j
        return block_row * self.block_rows + i, block_col * self.block_cols + j

    def block_label(self, block_row: int, block_col: int) -> str:
        return f"{row_letters(block_row)}{block_col + 1}"

    def cells_in_block(self, block_row: int, block_col: int) -> Iterator[Tuple[int, int]]:
        nr = self.block_rows if self.has_blocks else self.n_rows
        nc = self.block_cols if self.has_blocks else self.n_cols
        for i in range(nr):
            for j in range(nc):
                yield self.block_to_rc(block_row, block_col, i, j)

    def with_(self, **kwargs) -> "ChipGeometry":
        return replace(self, **kwargs)


# ---------------------------------------------------------------------- labels
def row_letters(row: int) -> str:
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA' (spreadsheet style)."""
    if row < 0:
        raise ValueError("row must be >= 0")
    s = ""
    n = row + 1
    while n:
        n, rem = divmod(n - 1, 26)
        s = chr(ord("A") + rem) + s
    return s


def letters_to_row(letters: str) -> int:
    n = 0
    for ch in letters.upper():
        if not "A" <= ch <= "Z":
            raise ValueError(f"invalid row letters: {letters!r}")
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def parse_label(label: str) -> Tuple[int, int]:
    """'A1' -> (0, 0); 'AB12' -> (27, 11)."""
    s = label.strip().upper()
    k = 0
    while k < len(s) and s[k].isalpha():
        k += 1
    if k == 0 or k == len(s) or not s[k:].isdigit():
        raise ValueError(f"invalid cell label: {label!r}")
    return letters_to_row(s[:k]), int(s[k:]) - 1


# ---------------------------------------------------------------------- presets
# Values are copied exactly from the author's original scripts. The fiducial
# spacing differs between them (441.60 mm vs 25.4 mm) and has NOT been verified
# against a chip drawing -- see README "Open questions".
PRESETS: Dict[str, ChipGeometry] = {
    "user-8x8-demo": ChipGeometry(
        name="user-8x8-demo",
        fid_dx_mm=441.60, fid3_mm=(441.60, 441.60),
        n_rows=8, n_cols=8, pitch_x_mm=0.12, pitch_y_mm=0.12,
        a1_x_mm=2.060, a1_y_mm=2.060,
        description="8x8 demo grid, 120 um pitch, A1 at (2.06, 2.06) mm from F1",
        source="original mapping GUI (fiducial spacing 441.60 as found; unverified)",
    ),
    "user-333x333": ChipGeometry(
        name="user-333x333",
        fid_dx_mm=441.60, fid3_mm=(441.60, 441.60),
        n_rows=333, n_cols=333, pitch_x_mm=0.12, pitch_y_mm=0.12,
        a1_x_mm=2.060, a1_y_mm=2.060,
        description="333x333 apertures: 100 um window + 20 um gap = 120 um pitch",
        source="original single-file CLI (fiducial spacing 441.60 as found; unverified)",
    ),
    "dls-style-8x8-blocks-20x20": ChipGeometry(
        name="dls-style-8x8-blocks-20x20",
        fid_dx_mm=25.4, fid3_mm=(0.0, 25.4),
        n_rows=160, n_cols=160,
        pitch_x_mm=25.4 / 159, pitch_y_mm=25.4 / 159,
        a1_x_mm=0.0, a1_y_mm=0.0,
        block_rows=20, block_cols=20,
        description="8x8 city blocks x 20x20 apertures spread evenly from F1 to F2/F3",
        source="original 'Mapping Lite' planner (25.4 mm spacing, linspace grid)",
    ),
}

DEFAULT_PRESET = "user-8x8-demo"


def get_preset(name: str) -> ChipGeometry:
    try:
        return PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
