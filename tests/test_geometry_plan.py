import csv
import io

import numpy as np
import pytest

from chipmap.frame import RigidFrame, stage_calibration_matrix, synthetic_fiducials
from chipmap.geometry import get_preset, letters_to_row, parse_label, row_letters
from chipmap.plan import CSV_COLUMNS, build_plan, serpentine, write_csv


@pytest.mark.parametrize("name,n", [("user-8x8-demo", 8), ("user-333x333", 333),
                                    ("dls-style-8x8-blocks-20x20", 160)])
def test_index_label_rc_roundtrip(name, n):
    g = get_preset(name)
    assert g.n_cells == n * n
    for idx in range(1, g.n_cells + 1):
        r, c = g.index_to_rc(idx)
        lab = g.rc_to_label(r, c)
        assert g.label_to_rc(lab) == (r, c)
        assert g.label_to_index(lab) == idx
        assert g.rc_to_index(r, c) == idx


def test_known_labels():
    g8 = get_preset("user-8x8-demo")
    assert g8.index_to_label(1) == "A1"
    assert g8.index_to_label(8) == "A8"
    assert g8.index_to_label(9) == "B1"
    assert g8.index_to_label(64) == "H8"
    g333 = get_preset("user-333x333")
    assert g333.index_to_rc(1) == (0, 0)
    assert g333.index_to_rc(333) == (0, 332)
    assert g333.index_to_rc(334) == (1, 0)
    assert g333.index_to_label(333 * 333) == "LU333"
    assert row_letters(25) == "Z" and row_letters(26) == "AA" and letters_to_row("AA") == 26
    assert parse_label(" b12 ") == (1, 11)
    with pytest.raises(IndexError):
        g8.label_to_rc("I1")
    with pytest.raises(IndexError):
        g333.index_to_rc(333 * 333 + 1)
    with pytest.raises(ValueError):
        parse_label("12A")


def test_cell_centres_match_original_specs():
    g = get_preset("user-333x333")
    assert np.allclose(g.cell_center_chip(0, 0), [2.06, 2.06, 0])
    assert np.allclose(g.cell_center_chip(332, 332), [2.06 + 332 * 0.12] * 2 + [0])
    d = get_preset("dls-style-8x8-blocks-20x20")
    assert np.allclose(d.cell_center_chip(159, 159), [25.4, 25.4, 0])   # linspace(0, Fx, 160)
    assert d.rc_to_block(45, 61) == (2, 3, 5, 1)
    assert d.block_to_rc(2, 3, 5, 1) == (45, 61)


def test_serpentine():
    assert serpentine(3, 3) == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2)]


def _frame(g):
    return RigidFrame(*synthetic_fiducials(g, 0.2, 0, 0, offset=(10, 5, 0)))


def test_plan_blocks_serpentine_and_moves_are_one_pitch():
    g = get_preset("dls-style-8x8-blocks-20x20")
    plan = build_plan(g, _frame(g), blocks=[(1, 2), (0, 0)])
    assert len(plan) == 2 * 400
    assert (plan[0].block_row, plan[0].block_col) == (0, 0)       # row-major block order
    assert (plan[400].block_row, plan[400].block_col) == (1, 2)
    rc = [(t.row, t.col) for t in plan[:40]]
    assert rc[:20] == [(0, j) for j in range(20)]
    assert rc[20:40] == [(1, j) for j in range(19, -1, -1)]
    steps = np.diff([t.stage for t in plan[:400]], axis=0)
    assert np.allclose(np.linalg.norm(steps, axis=1), g.pitch_x_mm)   # never jumps within a block
    assert [t.idx for t in plan] == list(range(len(plan)))


def test_plan_serpentine_block_order_and_options():
    g = get_preset("dls-style-8x8-blocks-20x20")
    plan = build_plan(g, _frame(g), block_order="serpentine")
    starts = [(plan[k].block_row, plan[k].block_col) for k in range(0, len(plan), 400)]
    assert starts[:9] == [(0, c) for c in range(8)] + [(1, 7)]
    g8 = get_preset("user-8x8-demo")
    f = _frame(g8)
    plain = build_plan(g8, f, within_block="raster")
    assert [(t.row, t.col) for t in plain[:9]] == [(0, c) for c in range(8)] + [(1, 0)]
    rel = build_plan(g8, f, relative_to=f.origin)
    assert np.allclose(rel[0].stage, np.array(plain[0].stage) - f.origin)
    K = stage_calibration_matrix(1.01, 1, 1, 0)
    cal = build_plan(g8, f, within_block="raster", calibration=K)
    assert cal[0].stage_x_mm == pytest.approx(1.01 * plain[0].stage_x_mm)


def test_csv_columns():
    g = get_preset("user-8x8-demo")
    plan = build_plan(g, _frame(g))
    buf = io.StringIO()
    write_csv(plan, buf)
    rows = list(csv.reader(io.StringIO(buf.getvalue())))
    assert rows[0] == CSV_COLUMNS
    assert len(rows) == 65
    rec = dict(zip(rows[0], rows[1]))
    assert rec["label"] == "A1" and rec["cell_index"] == "1"
    assert float(rec["stage_x_mm"]) == pytest.approx(plan[0].stage_x_mm, abs=1e-6)
