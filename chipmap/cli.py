"""Command-line workflow.

Enter three measured fiducials (stage coordinates, mm), print the chip
orientation, diagnostics and leveling correction, then query cells, export a
plan to CSV, or run a scan on a stage (simulated by default).

Examples::

    python -m chipmap.cli --preset user-333x333 --example
    python -m chipmap.cli --preset user-8x8-demo --f1 10,5,0 --f2 451.6,5.2,0.1 \
        --f3 451.4,446.6,0.3 --cell 1 --label H8 --export plan.csv
    python -m chipmap.cli --preset dls-style-8x8-blocks-20x20 --example \
        --blocks A1,B2 --scan --dwell 0.01 --log scan_log.csv
    python -m chipmap.cli ... --scan --stage-config configs/thorlabs_example.json
"""

from __future__ import annotations

import argparse
import signal
import sys
from typing import List, Optional, Sequence

import numpy as np

from .frame import Tolerances, diagnose, make_frame, synthetic_fiducials
from .geometry import DEFAULT_PRESET, PRESETS, ChipGeometry, get_preset, parse_label
from .plan import build_plan, write_csv


def _vec(s: str) -> np.ndarray:
    v = np.array([float(x) for x in s.replace(" ", "").split(",")])
    if v.shape != (3,):
        raise argparse.ArgumentTypeError("expected x,y,z")
    return v


def example_fiducials(geom: ChipGeometry) -> np.ndarray:
    """A small, realistic misalignment of the nominal chip (for demos)."""
    return synthetic_fiducials(geom, yaw=0.2, pitch=-0.05, roll=0.08, offset=(12.0, 8.0, 1.5))


def describe_cell(geom: ChipGeometry, frame, row: int, col: int, rel: Optional[np.ndarray]) -> str:
    q = geom.cell_center_chip(row, col)
    p = frame.chip_to_stage(q)
    if rel is not None:
        p = p - rel
    return (f"cell {geom.rc_to_label(row, col)} (index {geom.rc_to_index(row, col)}): "
            f"chip ({q[0]:.4f}, {q[1]:.4f}) mm -> stage X={p[0]:.4f} Y={p[1]:.4f} Z={p[2]:.4f} mm")


def _query(geom: ChipGeometry, s: str):
    s = s.strip().lstrip("﻿")
    return geom.index_to_rc(int(s)) if s.isdigit() else geom.label_to_rc(s)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="chipmap", description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default=DEFAULT_PRESET, choices=sorted(PRESETS))
    ap.add_argument("--f1", type=_vec, help="measured F1 x,y,z (mm)")
    ap.add_argument("--f2", type=_vec, help="measured F2 x,y,z (mm)")
    ap.add_argument("--f3", type=_vec, help="measured F3 x,y,z (mm)")
    ap.add_argument("--example", action="store_true", help="use synthetic example fiducials")
    ap.add_argument("--model", choices=("rigid", "affine"), default="rigid")
    ap.add_argument("--relative", action="store_true", help="report positions relative to F1")
    ap.add_argument("--cell", action="append", default=[], help="1-based row-major cell index")
    ap.add_argument("--label", action="append", default=[], help="cell label, e.g. A1")
    ap.add_argument("--interactive", action="store_true", help="prompt for cell indices/labels")
    ap.add_argument("--blocks", help="comma-separated block labels for the plan (default: all)")
    ap.add_argument("--export", help="write the scan plan to this CSV file")
    ap.add_argument("--scale-tol-pct", type=float, default=Tolerances.scale_pct)
    ap.add_argument("--skew-tol-deg", type=float, default=Tolerances.skew_deg)
    ap.add_argument("--model-tol-um", type=float, default=Tolerances.model_diff_mm * 1000)
    ap.add_argument("--scan", action="store_true", help="run the plan on a stage")
    ap.add_argument("--stage-config", help="stage JSON config (default: simulated stage)")
    ap.add_argument("--dwell", type=float, default=0.0, help="dwell per target, s")
    ap.add_argument("--tolerance-um", type=float, default=2.0, help="in-position tolerance")
    ap.add_argument("--log", help="scan log CSV")
    ap.add_argument("--start-index", type=int, default=0, help="resume from this plan index")
    args = ap.parse_args(argv)

    geom = get_preset(args.preset)
    if args.example:
        fid = example_fiducials(geom)
    elif args.f1 is not None and args.f2 is not None and args.f3 is not None:
        fid = np.vstack([args.f1, args.f2, args.f3])
    else:
        ap.error("give --f1 --f2 --f3 or --example")

    tol = Tolerances(scale_pct=args.scale_tol_pct, skew_deg=args.skew_tol_deg,
                     model_diff_mm=args.model_tol_um / 1000)
    frame = make_frame(args.model, fid, geom)
    rel = fid[0] if args.relative else None

    print(f"== preset {geom.name}: {geom.description}")
    print(f"   fiducial spacing (nominal) {geom.fid_dx_mm} mm -- verify against your chip drawing")
    for k, f in enumerate(fid, 1):
        print(f"   F{k} = ({f[0]:.4f}, {f[1]:.4f}, {f[2]:.4f}) mm")
    print(f"== model: {args.model}" + (" (positions relative to F1)" if rel is not None else ""))
    print(diagnose(fid, geom, tol).summary())

    for s in args.cell + args.label:
        print(describe_cell(geom, frame, *_query(geom, s), rel))

    if args.interactive:
        while True:
            try:
                s = input(f"cell index (1..{geom.n_cells}) or label, q to quit: ")
            except EOFError:
                break
            if s.strip().lower() in ("q", "quit", ""):
                break
            try:
                print(describe_cell(geom, frame, *_query(geom, s), rel))
            except (ValueError, IndexError) as e:
                print("error:", e)

    blocks = None
    if args.blocks:
        blocks = [parse_label(b) for b in args.blocks.split(",")]
    if args.export or args.scan:
        plan = build_plan(geom, frame, blocks=blocks, relative_to=rel)
        if args.export:
            write_csv(plan, args.export)
            print(f"wrote {len(plan)} targets to {args.export}")
        if args.scan:
            return run_scan(plan, args)
    return 0


def run_scan(plan, args) -> int:
    from .scan import ScanRunner
    from .stage import create_stage

    stage = create_stage(args.stage_config)
    banner = "SIMULATED STAGE - nothing moves" if stage.simulated else f"HARDWARE STAGE ({stage.name})"
    print(f"== {banner}")
    stage.connect()
    holder = {}

    def on_sigint(*_):
        print("\nCtrl-C: stopping stage")
        stage.stop()
        if "runner" in holder:
            holder["runner"].abort()

    prev = signal.signal(signal.SIGINT, on_sigint)
    try:
        print("homing all axes ...")
        stage.home()

        def progress(r, row):
            if row.idx % max(1, len(plan) // 20) == 0 or row.idx == len(plan) - 1:
                print(f"  {r.next_index}/{len(plan)}  err {row.error_um:.2f} um  ETA {r.eta_s:.1f} s")

        def state(r, st, msg):
            if st == r.PAUSED:
                print(f"PAUSED: {msg} -- aborting (CLI does not resume interactively)")
                r.abort()

        runner = ScanRunner(stage, plan, dwell_s=args.dwell, tolerance_mm=args.tolerance_um / 1000,
                            log_path=args.log, on_progress=progress, on_state=state)
        holder["runner"] = runner
        s = runner.run(start_index=args.start_index)
        print(f"== {s.state}: {s.n_done}/{s.n_targets} targets, max err {s.max_error_um:.2f} um, "
              f"rms {s.rms_error_um:.2f} um, {s.elapsed_s:.1f} s. {s.message}")
        return 0 if s.state == runner.FINISHED else 1
    finally:
        signal.signal(signal.SIGINT, prev)
        stage.close()


if __name__ == "__main__":
    sys.exit(main())
