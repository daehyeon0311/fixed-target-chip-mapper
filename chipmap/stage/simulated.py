"""Simulated XYZ stage: finite velocity, settle time, noisy readback."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np

from .base import AXES, Limits, Stage, StageStopped, StageTimeout


class SimulatedStage(Stage):
    """Software stage for tests and GUI demos. Nothing physical moves.

    velocity_mm_s : vector speed (straight-line interpolation)
    settle_s      : extra wait after arrival
    noise_mm      : std. dev. of Gaussian readback noise per axis
    inject_errors : list of (dx, dy, dz) offsets; each move pops one and lands
                    off-target by that amount (for testing retry logic)
    """

    name = "simulated"
    simulated = True

    def __init__(self, limits: Optional[Limits] = None, max_velocity_mm_s: float = 10.0,
                 settle_s: float = 0.02, noise_mm: float = 0.0002, seed: Optional[int] = None,
                 move_timeout_s: float = 30.0, poll_s: float = 0.005):
        super().__init__(limits, max_velocity_mm_s, move_timeout_s)
        self.settle_s = settle_s
        self.noise_mm = noise_mm
        self.poll_s = poll_s
        self.rng = np.random.default_rng(seed)
        self.inject_errors: List[Tuple[float, float, float]] = []
        self.move_log: List[np.ndarray] = []     # commanded targets, in order
        self._pos = np.zeros(3)
        self._homed = {a: False for a in AXES}

    def _connect_impl(self) -> None:
        pass

    def _close_impl(self) -> None:
        pass

    def _set_velocity_impl(self, v_mm_s: float) -> None:
        pass

    def _is_homed_impl(self) -> bool:
        return all(self._homed.values())

    def _position_impl(self) -> np.ndarray:
        return self._pos + self.rng.normal(0.0, self.noise_mm, 3) if self.noise_mm else self._pos.copy()

    def _move_impl(self, target: np.ndarray, timeout: float) -> None:
        self.move_log.append(target.copy())
        if self.inject_errors:
            target = target + np.asarray(self.inject_errors.pop(0), float)
        start = self._pos.copy()
        dist = float(np.linalg.norm(target - start))
        travel = dist / self.max_velocity_mm_s
        if travel + self.settle_s > timeout:
            raise StageTimeout(f"simulated move needs {travel + self.settle_s:.2f} s > timeout {timeout} s")
        t0 = time.monotonic()
        while True:
            el = time.monotonic() - t0
            frac = 1.0 if travel <= 0 else min(1.0, el / travel)
            self._pos = start + frac * (target - start)
            if self._stop_event.is_set():
                raise StageStopped("move interrupted by stop()")
            if el >= travel + self.settle_s:
                break
            time.sleep(min(self.poll_s, max(0.0, travel + self.settle_s - el)))
        self._pos = target.copy()

    def _home_impl(self, axes: Tuple[str, ...]) -> None:
        for a in axes:
            self._pos[AXES.index(a)] = 0.0
            self._homed[a] = True

    def _stop_impl(self) -> None:
        pass      # the move loop polls the stop event
