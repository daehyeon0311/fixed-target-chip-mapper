"""Thorlabs Kinesis backend: three single-axis controllers via pylablib.

Validation status: this backend targets the Thorlabs Kinesis motor-controller
family (e.g. KDC101, TDC001, KST101, KBD101) through
``pylablib.devices.Thorlabs.KinesisMotor``, so the same scan code can drive
different Thorlabs stages. Controller-by-controller hardware validation is in
progress; CI runs against a mock of the pylablib API.

Only these pylablib calls are used: ``Thorlabs.list_kinesis_devices()``,
``Thorlabs.KinesisMotor(serial, scale=...)`` and the motor methods
``move_to``, ``wait_move``, ``get_position``, ``home``, ``stop``,
``setup_velocity`` and ``close``.

Coordinate convention per axis (from the JSON config)::

    chipmap_mm = sign * device_units + offset_mm
    device_units = (chipmap_mm - offset_mm) / sign        (sign = +1 or -1)

``scale`` is passed unchanged to ``KinesisMotor(scale=...)``: ``"stage"``
lets pylablib derive the units from the connected stage; a number is the
device steps per physical unit (see the pylablib docs). Soft limits are given
in chipmap coordinates and are checked before any axis moves.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .base import AXES, Limits, Stage, StageError, StageStopped, StageTimeout


def _import_thorlabs():
    try:
        from pylablib.devices import Thorlabs   # lazy: optional dependency
    except ImportError as e:  # pragma: no cover - depends on environment
        raise StageError("pylablib is required for the Thorlabs backend: pip install pylablib") from e
    return Thorlabs


def list_devices():
    """Return pylablib's list of connected Kinesis devices [(serial, description), ...]."""
    return _import_thorlabs().list_kinesis_devices()


@dataclass
class AxisConfig:
    serial: str
    scale: Union[str, float] = "stage"
    sign: int = 1
    offset_mm: float = 0.0
    limits_mm: Tuple[float, float] = (-np.inf, np.inf)

    def __post_init__(self):
        if self.sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")
        self.serial = str(self.serial)
        self.limits_mm = tuple(map(float, self.limits_mm))

    def to_device(self, mm: float) -> float:
        return (mm - self.offset_mm) / self.sign

    def from_device(self, units: float) -> float:
        return self.sign * units + self.offset_mm


def load_config(path_or_dict: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return path_or_dict
    with open(path_or_dict, encoding="utf-8") as f:
        return json.load(f)


class ThorlabsKinesisStage(Stage):
    name = "thorlabs-kinesis"
    simulated = False

    def __init__(self, axes: Dict[str, AxisConfig], max_velocity_mm_s: Optional[float] = None,
                 move_timeout_s: float = 30.0, home_timeout_s: float = 120.0, poll_s: float = 0.1):
        missing = set(AXES) - set(axes)
        if missing:
            raise ValueError(f"config is missing axes {sorted(missing)}")
        self.axis_cfg = axes
        limits = Limits(**{a: axes[a].limits_mm for a in AXES})
        super().__init__(limits, max_velocity_mm_s, move_timeout_s)
        self.home_timeout_s = home_timeout_s
        self.poll_s = poll_s
        self.motors: Dict[str, Any] = {}
        self._homed = {a: False for a in AXES}

    @classmethod
    def from_config(cls, cfg: Union[str, Path, Dict[str, Any]]) -> "ThorlabsKinesisStage":
        cfg = load_config(cfg)
        axes = {a: AxisConfig(**cfg["axes"][a]) for a in AXES}
        return cls(axes, max_velocity_mm_s=cfg.get("max_velocity_mm_s"),
                   move_timeout_s=cfg.get("move_timeout_s", 30.0),
                   home_timeout_s=cfg.get("home_timeout_s", 120.0))

    # ------------------------------------------------------------ hooks
    def _connect_impl(self) -> None:
        Thorlabs = _import_thorlabs()
        opened = {}
        try:
            for a in AXES:
                c = self.axis_cfg[a]
                opened[a] = Thorlabs.KinesisMotor(c.serial, scale=c.scale)
        except Exception:
            for m in opened.values():
                try:
                    m.close()
                except Exception:
                    pass
            raise
        self.motors = opened

    def _close_impl(self) -> None:
        for m in self.motors.values():
            try:
                m.close()
            except Exception:
                pass
        self.motors = {}

    def _set_velocity_impl(self, v_mm_s: float) -> None:
        # velocity is a magnitude; pylablib applies the same scale as positions
        for m in self.motors.values():
            m.setup_velocity(max_velocity=v_mm_s)

    def _position_impl(self) -> np.ndarray:
        return np.array([self.axis_cfg[a].from_device(self.motors[a].get_position()) for a in AXES])

    def _is_homed_impl(self) -> bool:
        return all(self._homed.values())

    def _move_impl(self, target: np.ndarray, timeout: float) -> None:
        for a, val in zip(AXES, target):       # start all three axes, then wait
            self.motors[a].move_to(self.axis_cfg[a].to_device(float(val)))
        deadline = time.monotonic() + timeout
        pending = list(AXES)
        while pending:
            if self._stop_event.is_set():
                self._stop_impl()
                raise StageStopped("move interrupted by stop()")
            if time.monotonic() > deadline:
                self._stop_impl()
                raise StageTimeout(f"move not finished within {timeout} s (axes {pending})")
            a = pending[0]
            try:
                self.motors[a].wait_move(timeout=self.poll_s)
                pending.pop(0)
            except Exception:
                # pylablib raises on wait timeout; keep polling until the deadline
                pass

    def _home_impl(self, axes: Tuple[str, ...]) -> None:
        for a in axes:
            if self._stop_event.is_set():
                raise StageStopped("homing interrupted by stop()")
            self.motors[a].home(sync=True, force=True, timeout=self.home_timeout_s)
            self._homed[a] = True

    def _stop_impl(self) -> None:
        for m in self.motors.values():
            try:
                m.stop(immediate=True, sync=False)
            except Exception:
                pass
