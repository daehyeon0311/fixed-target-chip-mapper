"""Scan runner: drive a :class:`~chipmap.stage.Stage` through a plan.

For each target::

    stage.move_to -> verify readback within tolerance (retry, then pause)
    -> dwell -> trigger hook -> log row

The runner works in a background thread (``start``) so a GUI stays
responsive, or synchronously (``run``) from scripts/tests. Pause, resume and
abort are thread-safe. Abort also calls ``stage.stop()`` (latched stop).

Trigger hook: ``trigger(target, readback_mm) -> value`` is called only after
the stage is in position and the dwell has elapsed -- the place to open an
X-ray shutter / fire a detector and close it again before returning, so the
beam is never on during motion. The default hook does nothing.
"""

from __future__ import annotations

import csv
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, List, Optional, Sequence

import numpy as np

from .plan import Target
from .stage import Stage, StageError, StageStopped

LOG_COLUMNS = [
    "idx", "label", "cell_index",
    "target_x_mm", "target_y_mm", "target_z_mm",
    "readback_x_mm", "readback_y_mm", "readback_z_mm",
    "error_um", "attempts", "status", "trigger", "timestamp",
]

TriggerHook = Callable[[Target, np.ndarray], object]


def no_trigger(target: Target, readback: np.ndarray) -> None:
    """Default trigger: does nothing (log only)."""
    return None


class SimulatedHitTrigger:
    """DEMO ONLY: random 'hit'/'miss' with probability p (no detector involved)."""

    def __init__(self, p: float = 0.3, seed: Optional[int] = None):
        self.p = p
        self.rng = np.random.default_rng(seed)

    def __call__(self, target: Target, readback: np.ndarray) -> str:
        return "hit" if self.rng.random() < self.p else "miss"


@dataclass
class LogRow:
    idx: int
    label: str
    cell_index: int
    target: np.ndarray
    readback: np.ndarray
    error_um: float
    attempts: int
    status: str            # "ok" | "out_of_tolerance"
    trigger: object
    timestamp: str

    def as_list(self) -> list:
        return [self.idx, self.label, self.cell_index,
                *[f"{v:.6f}" for v in self.target], *[f"{v:.6f}" for v in self.readback],
                f"{self.error_um:.3f}", self.attempts, self.status,
                "" if self.trigger is None else self.trigger, self.timestamp]


@dataclass
class ScanSummary:
    n_targets: int
    n_done: int
    state: str
    n_out_of_tolerance: int     # failed visits (after retries) that caused a pause
    max_error_um: float         # over successfully visited targets
    rms_error_um: float
    elapsed_s: float
    message: str = ""


class ScanRunner:
    IDLE, RUNNING, PAUSED, ABORTED, FINISHED, ERROR = "idle", "running", "paused", "aborted", "finished", "error"

    def __init__(self, stage: Stage, targets: Sequence[Target], dwell_s: float = 0.0,
                 tolerance_mm: float = 0.002, retries: int = 1,
                 trigger: TriggerHook = no_trigger, log_path: Optional[str] = None,
                 move_timeout_s: Optional[float] = None, require_homed: bool = True,
                 on_progress: Optional[Callable[["ScanRunner", LogRow], None]] = None,
                 on_state: Optional[Callable[["ScanRunner", str, str], None]] = None):
        self.stage = stage
        self.targets = list(targets)
        self.dwell_s = dwell_s
        self.tolerance_mm = tolerance_mm
        self.retries = retries
        self.trigger = trigger
        self.log_path = log_path
        self.move_timeout_s = move_timeout_s
        self.require_homed = require_homed
        self.on_progress = on_progress
        self.on_state = on_state

        self.next_index = 0
        self.rows: List[LogRow] = []
        self.state = self.IDLE
        self.message = ""
        self._pause = threading.Event()
        self._resume = threading.Event()
        self._abort = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._t_start = 0.0
        self._t_active = 0.0
        self._n_run = 0

    # ------------------------------------------------------------ control
    def start(self, start_index: Optional[int] = None) -> threading.Thread:
        if self._thread and self._thread.is_alive():
            raise RuntimeError("scan already running")
        self._thread = threading.Thread(target=self.run, args=(start_index,), daemon=True)
        self._thread.start()
        return self._thread

    def pause(self) -> None:
        """Finish the current target, then wait."""
        self._resume.clear()
        self._pause.set()

    def resume(self) -> None:
        self._pause.clear()
        self._resume.set()

    def abort(self) -> None:
        self._abort.set()
        self._resume.set()
        self.stage.stop()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    # ------------------------------------------------------------ status
    @property
    def progress(self) -> float:
        return self.next_index / len(self.targets) if self.targets else 1.0

    @property
    def eta_s(self) -> float:
        if self._n_run == 0:
            return math.nan
        per = self._t_active / self._n_run
        return per * (len(self.targets) - self.next_index)

    def summary(self) -> ScanSummary:
        err = np.array([r.error_um for r in self.rows if r.status == "ok"])
        return ScanSummary(
            n_targets=len(self.targets), n_done=self.next_index, state=self.state,
            n_out_of_tolerance=sum(r.status != "ok" for r in self.rows),
            max_error_um=float(err.max()) if err.size else 0.0,
            rms_error_um=float(np.sqrt(np.mean(err ** 2))) if err.size else 0.0,
            elapsed_s=time.monotonic() - self._t_start if self._t_start else 0.0,
            message=self.message)

    def _set_state(self, state: str, message: str = "") -> None:
        self.state, self.message = state, message
        if self.on_state:
            self.on_state(self, state, message)

    # ------------------------------------------------------------ main loop
    def run(self, start_index: Optional[int] = None) -> ScanSummary:
        if start_index is not None:
            self.next_index = int(start_index)
        self._abort.clear()
        self._pause.clear()
        self._t_start = time.monotonic()
        if self.require_homed and not self.stage.is_homed:
            self._set_state(self.ERROR, "stage is not homed; home all axes first")
            return self.summary()
        # validate every target against the soft limits before moving at all
        for t in self.targets[self.next_index:]:
            try:
                self.stage.limits.check(*t.stage)
            except StageError as e:
                self._set_state(self.ERROR, f"target {t.idx} ({t.label}): {e}")
                return self.summary()
        self.stage.clear_stop()

        log_f = None
        if self.log_path:
            new = self.next_index == 0
            log_f = open(self.log_path, "w" if new else "a", newline="", encoding="utf-8")
            writer = csv.writer(log_f)
            if new:
                writer.writerow(LOG_COLUMNS)
        self._set_state(self.RUNNING)
        try:
            while self.next_index < len(self.targets):
                if self._abort.is_set():
                    self._set_state(self.ABORTED, f"aborted before target {self.next_index}")
                    break
                if self._pause.is_set():
                    self._set_state(self.PAUSED, self.message or f"paused at target {self.next_index}")
                    self._resume.wait()
                    if self._abort.is_set():
                        continue
                    self.stage.clear_stop()
                    self._set_state(self.RUNNING)
                t0 = time.monotonic()
                t = self.targets[self.next_index]
                row = self._visit(t)
                self.rows.append(row)
                if log_f:
                    writer.writerow(row.as_list())
                    log_f.flush()
                if row.status != "ok":          # out of tolerance after retries -> pause
                    self.message = (f"target {t.idx} ({t.label}) out of tolerance "
                                    f"({row.error_um:.1f} um) after {row.attempts} attempts; paused")
                    self.pause()
                    continue
                self.next_index += 1
                self._t_active += time.monotonic() - t0
                self._n_run += 1
                if self.on_progress:
                    self.on_progress(self, row)
            else:
                self._set_state(self.FINISHED, "scan complete")
        except StageStopped:
            self._set_state(self.ABORTED, f"stage stopped at target {self.next_index}")
        except Exception as e:     # report, never leave the stage moving
            self.stage.stop()
            self._set_state(self.ERROR, f"{type(e).__name__}: {e}")
        finally:
            if log_f:
                log_f.close()
        return self.summary()

    def _visit(self, t: Target) -> LogRow:
        target = np.array(t.stage)
        attempts = self.retries + 1
        for attempt in range(1, attempts + 1):
            if self._abort.is_set():
                raise StageStopped("aborted")
            self.stage.move_to(*target, timeout=self.move_timeout_s)
            rb = self.stage.position()
            err = float(np.linalg.norm(rb - target))
            if err <= self.tolerance_mm:
                if self.dwell_s > 0:
                    self._abort.wait(self.dwell_s)
                if self._abort.is_set():
                    raise StageStopped("aborted")
                trig = self.trigger(t, rb)       # beam/detector only when in position
                return LogRow(t.idx, t.label, t.cell_index, target, rb, err * 1000.0, attempt, "ok",
                              trig, _now())
        return LogRow(t.idx, t.label, t.cell_index, target, rb, err * 1000.0, attempts,
                      "out_of_tolerance", None, _now())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def resume_index_from_log(path: str) -> int:
    """Index of the first target not yet completed according to a scan log."""
    last = -1
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status") == "ok":
                last = max(last, int(r["idx"]))
    return last + 1
