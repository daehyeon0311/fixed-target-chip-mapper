import csv
import threading
import time

import numpy as np
import pytest

from chipmap.frame import RigidFrame, synthetic_fiducials
from chipmap.geometry import get_preset
from chipmap.plan import build_plan
from chipmap.scan import LOG_COLUMNS, ScanRunner, SimulatedHitTrigger, resume_index_from_log
from chipmap.stage import (Limits, LimitError, SimulatedStage, StageError, StageStopped,
                           StageTimeout, create_stage)


def fast_stage(**kw):
    kw.setdefault("max_velocity_mm_s", 1e6)
    kw.setdefault("settle_s", 0.0)
    kw.setdefault("noise_mm", 0.0001)
    kw.setdefault("seed", 0)
    s = SimulatedStage(**kw)
    s.connect()
    s.home()
    return s


def small_plan(n_blocks=1):
    g = get_preset("dls-style-8x8-blocks-20x20")
    f = RigidFrame(*synthetic_fiducials(g, 0.2, 0.0, 0.05, offset=(5.0, 5.0, 0.0)))
    return build_plan(g, f, blocks=[(0, c) for c in range(n_blocks)])


# ------------------------------------------------------------------ stage
def test_limits_reject_before_moving():
    s = fast_stage(limits=Limits(x=(0, 10), y=(0, 10), z=(-1, 1)))
    s.move_to(1, 2, 0)
    n = len(s.move_log)
    for bad in [(11, 0, 0), (0, -0.1, 0), (0, 0, 2), (float("nan"), 0, 0)]:
        with pytest.raises(LimitError):
            s.move_to(*bad)
    assert len(s.move_log) == n                      # nothing commanded
    assert np.allclose(s.position(), [1, 2, 0], atol=1e-3)


def test_stop_latches_until_cleared():
    s = fast_stage()
    s.stop()
    with pytest.raises(StageStopped):
        s.move_to(1, 1, 0)
    s.clear_stop()
    s.move_to(1, 1, 0)


def test_stop_interrupts_move_from_other_thread():
    s = fast_stage(max_velocity_mm_s=10.0)
    threading.Timer(0.05, s.stop).start()
    t0 = time.monotonic()
    with pytest.raises(StageStopped):
        s.move_to(10, 0, 0)                          # would take 1 s
    assert time.monotonic() - t0 < 0.5
    assert 0 < s.position()[0] < 10


def test_timeout_and_not_connected():
    s = fast_stage(max_velocity_mm_s=1.0)
    with pytest.raises(StageTimeout):
        s.move_to(100, 0, 0, timeout=1.0)
    with pytest.raises(StageError):
        SimulatedStage().move_to(0, 0, 0)


def test_create_stage_default_is_simulated(tmp_path):
    assert create_stage().simulated
    s = create_stage({"backend": "simulated", "limits_mm": {"x": [0, 1]}})
    assert s.limits.x == (0.0, 1.0)


# ------------------------------------------------------------------ scan
def test_scan_visits_in_serpentine_order_and_logs(tmp_path):
    plan = small_plan()
    s = fast_stage()
    log = tmp_path / "log.csv"
    r = ScanRunner(s, plan, log_path=str(log), tolerance_mm=0.002,
                   trigger=SimulatedHitTrigger(0.5, seed=1))
    summ = r.run()
    assert summ.state == "finished" and summ.n_done == 400
    assert np.allclose(s.move_log, [t.stage for t in plan])
    assert [(t.row, t.col) for t in plan[18:23]] == [(0, 18), (0, 19), (1, 19), (1, 18), (1, 17)]
    rows = list(csv.DictReader(open(log, newline="")))
    assert list(rows[0].keys()) == LOG_COLUMNS
    assert len(rows) == 400
    errs = np.array([float(x["error_um"]) for x in rows])
    assert errs.max() > 0                                     # readback noise recorded
    assert summ.max_error_um == pytest.approx(errs.max(), abs=1e-3)
    assert {x["trigger"] for x in rows} <= {"hit", "miss"}
    assert resume_index_from_log(str(log)) == 400


def test_pause_resume_continues_at_right_index(tmp_path):
    plan = small_plan()
    s = fast_stage()
    paused_at = []

    def progress(r, row):
        if row.idx == 99:
            r.pause()

    def state(r, st, msg):
        if st == r.PAUSED:
            paused_at.append(r.next_index)

    r = ScanRunner(s, plan, on_progress=progress, on_state=state)
    r.start()
    for _ in range(200):
        if r.state == r.PAUSED:
            break
        time.sleep(0.01)
    assert r.state == r.PAUSED and r.next_index == 100
    time.sleep(0.05)
    assert len(s.move_log) == 100                             # nothing moved while paused
    r.resume()
    r.join(10)
    assert r.state == r.FINISHED and paused_at == [100]
    assert np.allclose(s.move_log, [t.stage for t in plan])   # no target skipped or repeated


def test_resume_from_index_with_new_runner(tmp_path):
    plan = small_plan()
    log = tmp_path / "log.csv"
    s = fast_stage()

    def progress(r, row):
        if row.idx == 49:
            r.abort()
    r1 = ScanRunner(s, plan, log_path=str(log), on_progress=progress)
    assert r1.run().state == "aborted"
    start = resume_index_from_log(str(log))
    assert start == 50
    s.move_log.clear()
    r2 = ScanRunner(s, plan, log_path=str(log))
    assert r2.run(start_index=start).state == "finished"
    assert np.allclose(s.move_log[0], plan[50].stage)
    rows = list(csv.DictReader(open(log, newline="")))
    assert [int(x["idx"]) for x in rows] == list(range(400))


def test_abort_stops_scan_during_motion():
    plan = small_plan()
    s = fast_stage(max_velocity_mm_s=1.0)                    # slow: 0.16 mm moves ~0.16 s
    r = ScanRunner(s, plan)
    r.start()
    time.sleep(0.25)
    r.abort()
    r.join(5)
    assert r.state == r.ABORTED
    assert r.next_index < 10
    assert s.stopped


def test_retry_once_then_succeed():
    plan = small_plan()[:5]
    s = fast_stage(noise_mm=0.0)
    s.inject_errors = [(0, 0, 0), (0.01, 0, 0)]               # 2nd target misses once
    r = ScanRunner(s, plan, tolerance_mm=0.002, retries=1)
    assert r.run().state == "finished"
    assert [row.attempts for row in r.rows] == [1, 2, 1, 1, 1]
    assert len(s.move_log) == 6


def test_retry_exhausted_pauses_and_reports():
    plan = small_plan()[:5]
    s = fast_stage(noise_mm=0.0)
    s.inject_errors = [(0, 0, 0), (0.01, 0, 0), (0.01, 0, 0)]
    states = []
    r = ScanRunner(s, plan, tolerance_mm=0.002, retries=1,
                   on_state=lambda r, st, msg: states.append((st, msg)))
    r.start()
    for _ in range(200):
        if r.state == r.PAUSED:
            break
        time.sleep(0.01)
    assert r.state == r.PAUSED and r.next_index == 1
    assert "out of tolerance" in r.message
    assert r.rows[-1].status == "out_of_tolerance" and r.rows[-1].error_um == pytest.approx(10)
    r.resume()                                               # retries the same target
    r.join(5)
    assert r.state == r.FINISHED
    assert [row.idx for row in r.rows if row.status == "ok"] == [0, 1, 2, 3, 4]
    assert r.summary().n_out_of_tolerance == 1


def test_scan_refuses_unhomed_or_out_of_limit_plan():
    plan = small_plan()[:5]
    s = SimulatedStage(max_velocity_mm_s=1e6, settle_s=0)
    s.connect()
    assert ScanRunner(s, plan).run().state == "error"         # not homed
    s.home()
    s.limits = Limits(x=(0, 5.5))
    r = ScanRunner(s, plan)
    assert r.run().state == "error" and "soft limits" in r.message
    assert s.move_log == []                                   # validated before any motion
