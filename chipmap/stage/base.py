"""Abstract XYZ stage interface with soft limits and a latched stop."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

AXES = ("x", "y", "z")


class StageError(RuntimeError):
    """Base class for stage errors."""


class LimitError(StageError):
    """Target outside the soft travel limits (raised before any motion)."""


class StageTimeout(StageError):
    """Move did not complete within the timeout."""


class StageStopped(StageError):
    """Motion was interrupted by stop(); call clear_stop() before moving again."""


@dataclass
class Limits:
    """Soft travel limits per axis, (min, max) in mm, in chip-map stage coordinates."""

    x: Tuple[float, float] = (-np.inf, np.inf)
    y: Tuple[float, float] = (-np.inf, np.inf)
    z: Tuple[float, float] = (-np.inf, np.inf)

    @classmethod
    def from_dict(cls, d: Dict[str, Iterable[float]]) -> "Limits":
        return cls(**{a: tuple(map(float, d[a])) for a in AXES if a in d})

    def check(self, x: float, y: float, z: float) -> None:
        for name, val in zip(AXES, (x, y, z)):
            lo, hi = getattr(self, name)
            if not np.isfinite(val):
                raise LimitError(f"{name} target is not finite: {val}")
            if not lo <= val <= hi:
                raise LimitError(f"{name} = {val:.4f} mm outside soft limits [{lo}, {hi}] mm")


class Stage(ABC):
    """XYZ stage in millimetres.

    Safety contract implemented here (backends only provide the ``_*`` hooks):

    * soft limits are checked *before* any axis is commanded;
    * :meth:`stop` is thread-safe and *latches*: every later :meth:`move_to`
      raises :class:`StageStopped` until :meth:`clear_stop` is called, so a
      scan thread cannot silently resume motion after an E-stop request;
    * :meth:`move_to` blocks until the move is complete or ``timeout`` expires.
    """

    name = "abstract"
    simulated = False

    def __init__(self, limits: Optional[Limits] = None, max_velocity_mm_s: Optional[float] = None,
                 move_timeout_s: float = 30.0):
        self.limits = limits or Limits()
        self.max_velocity_mm_s = max_velocity_mm_s
        self.move_timeout_s = move_timeout_s
        self._stop_event = threading.Event()
        self._connected = False

    # ------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        self._connect_impl()
        self._connected = True
        if self.max_velocity_mm_s is not None:
            self.set_max_velocity(self.max_velocity_mm_s)

    def close(self) -> None:
        if self._connected:
            try:
                self._stop_impl()
            finally:
                self._close_impl()
                self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ motion
    def move_to(self, x_mm: float, y_mm: float, z_mm: float, timeout: Optional[float] = None) -> None:
        self._require_connected()
        self.limits.check(x_mm, y_mm, z_mm)          # before any motion
        if self._stop_event.is_set():
            raise StageStopped("stage is stopped; call clear_stop() first")
        self._move_impl(np.array([x_mm, y_mm, z_mm], float),
                        self.move_timeout_s if timeout is None else timeout)

    def position(self) -> np.ndarray:
        self._require_connected()
        return np.asarray(self._position_impl(), float)

    def home(self, axes: Iterable[str] = AXES) -> None:
        self._require_connected()
        axes = tuple(axes)
        bad = set(axes) - set(AXES)
        if bad:
            raise ValueError(f"unknown axes {bad}")
        if self._stop_event.is_set():
            raise StageStopped("stage is stopped; call clear_stop() first")
        self._home_impl(axes)

    def stop(self) -> None:
        """Immediate stop of all axes; safe to call from any thread (GUI, Ctrl-C handler)."""
        self._stop_event.set()
        if self._connected:
            self._stop_impl()

    def clear_stop(self) -> None:
        self._stop_event.clear()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def set_max_velocity(self, v_mm_s: float) -> None:
        if v_mm_s <= 0:
            raise ValueError("velocity must be > 0")
        self.max_velocity_mm_s = float(v_mm_s)
        if self._connected:
            self._set_velocity_impl(self.max_velocity_mm_s)

    @property
    def is_homed(self) -> bool:
        return self._is_homed_impl()

    def _require_connected(self) -> None:
        if not self._connected:
            raise StageError(f"{self.name}: not connected")

    # ------------------------------------------------------------ backend hooks
    @abstractmethod
    def _connect_impl(self) -> None: ...

    @abstractmethod
    def _close_impl(self) -> None: ...

    @abstractmethod
    def _move_impl(self, target: np.ndarray, timeout: float) -> None: ...

    @abstractmethod
    def _position_impl(self) -> np.ndarray: ...

    @abstractmethod
    def _home_impl(self, axes: Tuple[str, ...]) -> None: ...

    @abstractmethod
    def _stop_impl(self) -> None: ...

    @abstractmethod
    def _set_velocity_impl(self, v_mm_s: float) -> None: ...

    def _is_homed_impl(self) -> bool:
        return False
