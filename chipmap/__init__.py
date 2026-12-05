"""chipmap: fiducial-based coordinate mapping and scanning for fixed-target chips.

Core modules (numpy only): geometry, frame, plan, scan, stage.
The PyQt5 GUI lives in :mod:`chipmap.gui`.
"""

from .frame import AffineFrame, RigidFrame, Tolerances, diagnose, make_frame
from .geometry import PRESETS, ChipGeometry, get_preset
from .plan import build_plan, write_csv

__version__ = "0.2.0"

__all__ = ["AffineFrame", "RigidFrame", "Tolerances", "diagnose", "make_frame",
           "PRESETS", "ChipGeometry", "get_preset", "build_plan", "write_csv"]
