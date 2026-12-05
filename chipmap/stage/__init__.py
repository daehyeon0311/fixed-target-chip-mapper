"""Stage control: abstract interface and backends."""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from .base import AXES, Limits, LimitError, Stage, StageError, StageStopped, StageTimeout
from .simulated import SimulatedStage

__all__ = ["AXES", "Limits", "LimitError", "Stage", "StageError", "StageStopped", "StageTimeout",
           "SimulatedStage", "create_stage"]


def create_stage(config: Optional[Union[str, Dict[str, Any]]] = None) -> Stage:
    """Build a stage from a JSON config path/dict. ``None`` -> SimulatedStage."""
    if config is None:
        return SimulatedStage()
    from .thorlabs import ThorlabsKinesisStage, load_config
    cfg = load_config(config)
    backend = cfg.get("backend", "simulated")
    if backend == "simulated":
        lim = cfg.get("limits_mm")
        return SimulatedStage(limits=Limits.from_dict(lim) if lim else None,
                              max_velocity_mm_s=cfg.get("max_velocity_mm_s", 10.0))
    if backend == "thorlabs_kinesis":
        return ThorlabsKinesisStage.from_config(cfg)
    raise ValueError(f"unknown backend {backend!r}")
