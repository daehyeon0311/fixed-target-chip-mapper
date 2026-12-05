# fixed-target-chip-mapper (`chipmap`)

Coordinate mapping, alignment diagnostics and stage scanning for **fixed-target
chips** used in serial crystallography: measure three fiducials on the chip,
get the stage position of every aperture, check that the measurement is
trustworthy, then drive an XYZ stage through a serpentine scan plan.

![GUI with a simulated scan in progress](docs/screenshot.png)

*Screenshot: the example chip has a 0.2° yaw and one fiducial deliberately
entered 30 µm off, so the diagnostics panel flags a +0.12 % y-scale error and a
30 µm rigid/affine disagreement. The scan runs on the **simulated** stage.*

## The problem

A chip is never mounted exactly parallel to the stage axes. If you assume it is,
the targeting error grows with distance from the reference point:

    error ≈ L · tan(yaw)
    0.2° yaw over L = 40 mm  ->  40 mm × tan(0.2°) ≈ 0.14 mm = 140 µm

which is larger than a 100 µm aperture (120 µm pitch). Tilt (pitch/roll)
adds a position-dependent focus (Z) error on top. Every aperture therefore
needs its own transformed stage coordinate.

## Method

![Frame construction](docs/frame_diagram.png)

1. **Three fiducials** F1, F2, F3 are located on the stage (best focus) and their
   stage coordinates (mm) are entered.
2. **Chip-to-stage transform** `p = t + M q`, with `t` = measured F1 and `q` the
   chip-local point (A1 offset + row/col × pitch).
   * **Rigid (default):** `M = R = [u v w]` by Gram–Schmidt —
     `u = unit(F2 − F1)`, `v = unit(in-plane component of F3 − F1 ⟂ u)`,
     `w = u × v`. Only directions are used; nominal distances are trusted.
   * **Affine:** the in-plane columns of `M` are solved so all three measured
     fiducials are reproduced exactly from their nominal chip positions (absorbs
     chip/stage scale error and skew); third column = unit normal.
3. **Orientation** reported as yaw/pitch/roll, **ZYX convention, degrees**:
   `R = Rz(yaw) · Ry(pitch) · Rx(roll)`, right-handed about the stage axes
   (tested in `tests/test_frame.py::test_ypr_convention_is_zyx`).
4. **Diagnostics** (because the rigid fit silently accepts a mis-measured
   fiducial): measured vs nominal F1–F2 / F1–F3 distances, per-axis scale error
   (% and ppm), in-plane angle F2–F1–F3 vs nominal and axis skew, out-of-plane
   tilt, and the **rigid-vs-affine difference at the grid corners** as a single
   quality number. Each check warns above a configurable tolerance
   (defaults: 0.1 %, 0.05°, 1°, 10 µm).
5. **Leveling correction:** roll (about X) then pitch (about Y) that make the chip
   normal parallel to +Z: `Ry(pitch) · Rx(roll) · n ∥ +Z`. Yaw does not affect
   leveling. Check the sign convention against your goniometer.
6. **Stage calibration (optional):** scale factors and an XY non-orthogonality as
   a proper shear, `c = S(δ) · diag(sx, sy, sz) · p` with
   `S = [[1, tan δ, 0], [0, 1, 0], [0, 0, 1]]` (X is the reference axis; Y motion
   gets a proportional X correction; X never leaks into Y).

The chip layout convention (fiducials at the corners, "city blocks" of apertures
addressed by letter/number) follows the published Oxford/DLS-style fixed-target
chip literature; no code or text from those sources is included here.

## Install and run

```bash
pip install -r requirements.txt          # numpy, PyQt5, matplotlib (+ pytest)
python -m chipmap.gui                    # GUI
python -m chipmap.cli --preset user-333x333 --example --cell 1 --label LU333
python -m chipmap.cli --preset user-8x8-demo --f1 10,5,0 --f2 451.6,5.2,0.1 \
       --f3 451.4,446.6,0.3 --relative --export cells.csv
python -m chipmap.cli --preset dls-style-8x8-blocks-20x20 --example \
       --blocks A1,B2 --scan --log scan_log.csv              # simulated stage
python -m pytest                          # tests (numpy only)
python scripts/make_figures.py            # regenerate docs/*.png (offscreen Qt)
```

GUI: hover a cell for a preview, click to select, *Copy selected cell* puts the
coordinates on the clipboard, *Export all cells* writes every aperture to CSV.
Right-click blocks to select them for a partial scan. *Report relative to F1*
is display/export only — motion always uses absolute stage coordinates.

### Chip presets (`chipmap/geometry.py`)

| preset | fiducial F1→F2 | F3 (chip) | grid | pitch | A1 centre |
|---|---|---|---|---|---|
| `user-8x8-demo` | 441.60 mm | (441.60, 441.60) | 8×8 | 0.120 mm | (2.060, 2.060) |
| `user-333x333` | 441.60 mm | (441.60, 441.60) | 333×333 | 0.120 mm (100 µm + 20 µm gap) | (2.060, 2.060) |
| `dls-style-8x8-blocks-20x20` | 25.4 mm | (0, 25.4) | 8×8 blocks × 20×20 | 25.4/159 mm | (0, 0) |

Values are exactly as found in the original scripts. Cell index is 1-based
row-major (`1 = A1`); labels are spreadsheet-style row letters + column
(`A1 … H8`, `… LU333`).

### CSV formats

* plan / all cells: `idx, cell_index, label, block_row, block_col, row, col,
  chip_x_mm, chip_y_mm, stage_x_mm, stage_y_mm, stage_z_mm`
* scan log: `idx, label, cell_index, target_{x,y,z}_mm, readback_{x,y,z}_mm,
  error_um, attempts, status, trigger, timestamp` (one row per visit; resume with
  `--start-index` or `chipmap.scan.resume_index_from_log`).

## Stage control

`chipmap/stage/` defines an abstract `Stage`: `connect()`, `close()`,
`move_to(x, y, z, timeout)` (blocking until in position), `position()`,
`home(axes)`, `stop()`, `set_max_velocity()`. Soft travel limits are checked
**before** any axis is commanded, and `stop()` is thread-safe and **latched**
(no further motion until `clear_stop()`), so a scan thread cannot resume moving
after an abort.

The scan runner (`chipmap/scan.py`, background thread) does, for each target:
move → verify readback within tolerance (retry once, then pause and report) →
dwell → **trigger hook** → log. Pause/resume/abort, resume from an index,
progress/ETA and an end-of-scan summary (max/rms position error) are built in.
The trigger hook `trigger(target, readback)` is where a detector or shutter
would be driven; the default does nothing, and the random hit/miss from the
original planner is kept only as an opt-in *demo* trigger.

Backends:

* `SimulatedStage` (default) — finite velocity, settle time, noisy readback.
  Used by the tests and the GUI demo; the GUI shows an orange
  **SIMULATED STAGE** banner.
* `ThorlabsKinesisStage` — three single-axis Kinesis controllers through
  [pylablib](https://pylablib.readthedocs.io/) (`pip install pylablib`),
  imported lazily.

### Thorlabs wiring and configuration

Connect each controller by USB, install the Thorlabs Kinesis software/drivers,
and list the serial numbers with
`python -c "from chipmap.stage.thorlabs import list_devices; print(list_devices())"`.
Then copy `configs/thorlabs_example.json` (placeholder serials `2700000x`) and edit:

```json
"x": {"serial": "27000001", "scale": "stage", "sign": 1, "offset_mm": 0.0, "limits_mm": [0.0, 25.0]}
```

* `scale` is passed to `KinesisMotor(scale=...)`: `"stage"` lets pylablib derive
  units from the connected stage, a number gives device steps per mm.
* `sign`/`offset_mm` map device units to chip-map coordinates:
  `chipmap_mm = sign · device + offset_mm`.
* `limits_mm` are soft limits in chip-map coordinates; set them to the real safe
  travel of the assembly. `max_velocity_mm_s`, `move_timeout_s`, `home_timeout_s`
  apply to all axes.

Use it with `--stage-config my_stage.json` (CLI) or *Backend → Thorlabs Kinesis*
in the GUI.

### Supported controllers / validation status

The Thorlabs backend targets the Kinesis motor-controller family through
pylablib so the same scan code can drive different Thorlabs stages.
Controller-by-controller hardware validation is in progress; CI runs against a
mock of the pylablib API (`tests/test_thorlabs_mock.py`). No hardware results
are claimed in this repository.

| Controller | Typical stage | Interface | Status |
|---|---|---|---|
| KDC101 (K-Cube DC servo) | Z8xx / Z9xx actuators, MTS25/50 | Kinesis via pylablib `KinesisMotor` | mock-tested · lab validation in progress |
| TDC001 (T-Cube DC servo) | Z8xx / Z9xx actuators, MTS25/50 | Kinesis via pylablib `KinesisMotor` | mock-tested · lab validation in progress |
| KST101 (K-Cube stepper) | ZFS-series actuators | Kinesis via pylablib `KinesisMotor` | mock-tested · lab validation in progress |
| KBD101 (K-Cube brushless DC) | DDS-series direct-drive stages | Kinesis via pylablib `KinesisMotor` | mock-tested · lab validation in progress |

Multi-channel benchtop controllers (e.g. BBD20x) are not listed; check the
pylablib documentation for their support before use.

### Safety

* **Home first.** Scans refuse to start on an un-homed stage.
* **Soft limits** for every axis in the config; the whole plan is checked against
  them before the first move, and each move is checked again.
* **Velocity**: start with a low `max_velocity_mm_s` and raise it only after a
  dry run.
* **Beam**: keep the X-ray shutter closed during moves; open it only inside the
  trigger hook (called after the stage is in position) and close it before
  returning.
* **E-stop = Abort + hardware stop.** *Abort*/*STOP* (GUI) and Ctrl-C (CLI) send
  an immediate software stop to all axes; the controller/hardware emergency stop
  remains the primary safety device.

## What is and is not implemented

* Implemented: fiducial frames (rigid and affine), diagnostics, leveling,
  stage calibration, aperture indexing, block selection, serpentine plans, CSV
  export, a stage abstraction with a simulated backend and a thin Thorlabs
  Kinesis backend, a threaded scan runner, CLI and GUI.
* Not implemented: detector/shutter drivers (the trigger hook is a no-op by
  default), automatic fiducial finding (fiducial positions are entered by
  hand), closed-loop Z autofocus, other motion vendors.
* Alternative to driving motors directly: export the plan CSV and load it into
  the beamline's own motion-control software.

## Open questions (please verify)

* **Fiducial spacing.** The original GUI/CLI use 441.60 mm between F1 and F2, but
  the 333×333 grid only spans 2.06 + 332 × 0.12 = 41.9 mm, which suggests the
  real spacing is about 44 mm (e.g. 44.16 mm if 441.60 is a ×10 typo). The
  "Mapping Lite" planner used 25.4 mm. **Verify the fiducial spacing against your
  chip drawing** and adjust the preset. With the rigid model the spacing only
  affects diagnostics; with the affine model it scales every target.
* F3 nominal position for the user presets is taken as (F1→F2 spacing, same in Y),
  i.e. diagonal from F1, as in the original GUI defaults.
* Leveling signs depend on how the goniometer defines positive roll/pitch.

## Changes relative to the original scripts

1. **F1 was fixed at (0, 0, 0)** (inputs disabled) and the transform ignored its
   origin argument, so all outputs were relative to F1. F1 is now editable and is
   the origin `t`; "zero at F1" remains as a display option.
2. **No sanity check** on fiducials in the orthonormal model → diagnostics plus an
   affine model, with the rigid/affine corner difference as a quality indicator.
3. **Inconsistent chip constants** (441.60 vs 25.4 mm, ~42 mm grid) → geometry is a
   dataclass with named presets; the discrepancy is listed above instead of guessed.
4. **Stage non-orthogonality** was a symmetric X/Y mix (changed Y for pure X
   motion) → proper shear with scale factors and an inverse.
5. **Angle convention** made explicit (ZYX, degrees) and tested; leveling uses the
   exact form (the original pitch formula agreed only to second order).
6. Scanning: the timer-based simulation became a real scan runner with a stage
   interface; the random hit/miss is now an optional demo trigger.

## Layout

```
chipmap/
  geometry.py        chip presets, indexing (index <-> (row, col) <-> label), blocks
  frame.py           rigid/affine frames, ZYX angles, diagnostics, leveling, calibration
  plan.py            block selection, serpentine order, CSV export
  scan.py            threaded scan runner, trigger hooks, scan log
  stage/             Stage interface, SimulatedStage, ThorlabsKinesisStage
  cli.py             command-line workflow
  gui/               PyQt5 GUI (app.py, chip_map_widget.py, orientation_widget.py)
configs/             stage configs (simulated, Thorlabs example with placeholder serials)
scripts/make_figures.py
tests/               pytest, numpy only (no Qt, no hardware)
docs/                screenshot.png, frame_diagram.png
```
