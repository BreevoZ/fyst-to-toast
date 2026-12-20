r"""Schedule a patch with FYST and export its per-sample ECSV (the default entry point).

FYST's scheduler decides when to observe: a crossing CES, a CES over a fixed
azimuth window (scan_params az_min/az_max), pong or daisy, with optional
calibrations and an optional Prime-Cam module. To replay a given observing-plan
row at its own start time, use window-ces-to-ecsv instead.

Writes schedule.ecsv and fyst_trajectory.ecsv for scheduled science.
Use --debug to save full_timeline.ecsv and report.json even if no science runs.

Examples (from the repository root):
  patch-to-ecsv ces  # or daisy, pong
  patch-to-ecsv --patch-file examples/patches/ces.yaml \
      --start 2026-08-02T01:25:00.000 --duration-s 10800
  patch-to-ecsv ces --with-calibrations
  patch-to-ecsv ces --sample-rate 5
  patch-to-ecsv --patch-file examples/patches/ces_window.yaml \
      --start 2026-08-13T03:20:45.147 --duration-s 16080

Patch YAML requires onsky_velocity (on-sky deg/s) for every scan type.
For CES, FYST divides this speed by cos(elevation) to get the azimuth rate.
Use module: IM6 for one Prime-Cam bay
or module: [IM5, IM6] for the midpoint of two bays. See examples/patches/.
Minimal CES (angles in deg, timestep in s):
  name: my CES
  ra_center: 330
  dec_center: -50
  width: 30
  height: 8
  scan_type: constant_el
  onsky_velocity: 0.75
  elevation: 50
  scan_params: {timestep: 0.1, az_accel: 1.0}

Adapted from the author's earlier local scheduling and trajectory examples.
Call native APIs and save their arrays without rescheduling, splitting, or resampling.
"""

import argparse
from collections.abc import Mapping
import math
import os
from pathlib import Path
from tempfile import gettempdir

from ._common import (
    checkout_root, configure_serial, finish_generation, generation_warnings, read_yaml_input,
    runtime_error,
)


REPO = checkout_root()
PATCH_DIR = REPO / "examples/patches" if REPO else None
DEFAULT_DURATION_S = 10800
# The Orion Nebula and Orion A field T both rise below El 60 deg in this window.
ORION_START = "2027-04-28T15:58:00"
ORION_DURATION_S = 5400
DEFAULT_START = {
    "ces": "2026-08-02T01:25:00",
    "daisy": ORION_START,
    "pong": ORION_START,
}


def _load_patch_with_module(path):
    """Read the patch, optional PrimeCam module label and YAML provenance."""
    import yaml
    from fyst_to_toast.generate import make_observing_patch, resolve_module

    path = Path(path).expanduser()
    try:
        data, yaml_source = read_yaml_input(path)
        if not isinstance(data, Mapping):
            raise ValueError("expected a YAML mapping of ObservingPatch arguments")
        for key in ("velocity", "az_velocity"):
            if key in data:
                raise ValueError(f"Unsupported YAML key {key!r}. Use onsky_velocity (on-sky deg/s).")
        if "onsky_velocity" not in data:
            raise ValueError("Patch YAML requires onsky_velocity (on-sky deg/s).")
        if "module" in data:
            offset, label = resolve_module(data.pop("module"))
            return make_observing_patch(data, detector_offset=offset), label, yaml_source
        return make_observing_patch(data), None, yaml_source
    except (OSError, yaml.YAMLError, TypeError, ValueError, KeyError) as error:
        raise ValueError(f"Cannot load patch {path}: {error}") from error


def load_patch(path):
    """Load an ObservingPatch from YAML, resolving its optional module."""
    patch, _, _ = _load_patch_with_module(path)
    return patch


def _example_path(case):
    if case not in DEFAULT_START:
        raise ValueError(f"Unknown case: {case}")
    if PATCH_DIR is None:
        raise ValueError("Case shortcuts require a source checkout. Use --patch-file PATH and --start UTC.")
    return PATCH_DIR / f"{case}.yaml"


def example_patch(case):
    """Read one of the quick-start YAML templates."""
    return load_patch(_example_path(case))


def main():
    configure_serial()
    parser = argparse.ArgumentParser(
        prog="patch-to-ecsv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "case", nargs="?", choices=["ces", "daisy", "pong"],
        help="Source checkout shortcut for examples/patches/<case>.yaml",
    )
    parser.add_argument("--patch-file", type=Path, help="YAML ObservingPatch; requires --start")
    parser.add_argument(
        "--start", help="UTC ISO time; required with --patch-file, otherwise the case reference date"
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        help=f"Scheduling window including overhead (daisy and pong shortcuts {ORION_DURATION_S} s, "
             f"otherwise {DEFAULT_DURATION_S} s)",
    )
    parser.add_argument(
        "--sample-rate", type=float, default=None, metavar="HZ",
        help="Override the patch timestep (FYST default: 10 Hz). The scheduler accepts at most "
             "20 Hz (Go TCS /path minimum interval: 0.05 s).",
    )
    parser.add_argument(
        "--with-calibrations", action="store_true", help="Use FYST's default calibrations"
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Default: output/generated/<case or YAML stem>/ under the checkout or current directory"
    )
    parser.add_argument(
        "--iers-file", type=Path, help="Offline IERS-A table; defaults to Astropy bundled data"
    )
    parser.add_argument(
        "--debug", action="store_true", help="Also save full_timeline.ecsv and report.json and print the report",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace generation outputs and remove stale diagnostics",
    )
    args = parser.parse_args()
    if (args.case is None) == (args.patch_file is None):
        parser.error("Exactly one of case or --patch-file is required")
    if args.patch_file is not None and args.start is None:
        parser.error("--start is required with --patch-file")
    if args.duration_s is None:
        args.duration_s = ORION_DURATION_S if args.case in ("daisy", "pong") else DEFAULT_DURATION_S
    if not math.isfinite(args.duration_s) or args.duration_s <= 0:
        parser.error("duration-s must be finite and positive")
    if args.sample_rate is not None and (not math.isfinite(args.sample_rate) or args.sample_rate <= 0):
        parser.error("--sample-rate must be finite and positive")
    try:
        patch_path = (
            args.patch_file.expanduser().resolve()
            if args.patch_file is not None
            else _example_path(args.case)
        )
        patch, label, yaml_source = _load_patch_with_module(patch_path)
    except ValueError as error:
        parser.error(str(error))

    from fyst_to_toast.generate import (
        OUTPUT_NAMES, default_overhead, generate_trajectory, science_only_overhead,
    )

    folder = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else (REPO or Path.cwd()) / "output/generated" / (args.case or patch_path.stem)
    )
    outputs = [folder / name for name in OUTPUT_NAMES]
    if not args.overwrite and any(path.exists() for path in outputs):
        parser.error("Outputs exist; choose a new --output-dir or specify --overwrite.")
    iers_path = args.iers_file.expanduser().resolve() if args.iers_file else None
    if iers_path is not None:
        if not iers_path.is_file():
            parser.error(f"IERS file not found: {iers_path}")
        if iers_path in outputs:
            parser.error("Outputs must not overwrite the input IERS file")

    for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
        default_cache = Path(gettempdir()) / "fyst-to-toast" / key.lower()
        cache = Path(os.environ.setdefault(key, str(default_cache)))
        cache.mkdir(parents=True, exist_ok=True)

    from astropy.coordinates import solar_system_ephemeris
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    # Offline runs may use bundled predictions older than Astropy's age limit.
    iers.conf.auto_max_age = None
    iers.conf.iers_degraded_accuracy = "error"
    if iers_path is not None:
        iers.earth_orientation_table.set(iers.IERS_A.open(str(iers_path)))
    solar_system_ephemeris.set("builtin")
    try:
        start = Time(
            args.start if args.start is not None else DEFAULT_START[args.case],
            scale="utc", precision=3,
        )
    except ValueError as error:
        parser.error(f"Cannot parse UTC start: {error}")
    overhead_model = default_overhead() if args.with_calibrations else science_only_overhead()
    try:
        with generation_warnings(args.debug):
            report = generate_trajectory(
                patch,
                folder,
                start=start,
                duration_s=args.duration_s,
                sample_rate_hz=args.sample_rate,
                iers_file=iers_path,
                overwrite=args.overwrite, debug=args.debug,
                overhead_model=overhead_model,
                detector_label=label,
                yaml_source=yaml_source,
            )
    except ValueError as error:
        # FYST uses plain ValueError for these two scheduler refusals.
        message = str(error)
        prefix = "constant-elevation patches whose scan can never be run: "
        if message.startswith(prefix):
            if not args.debug:
                message = message.removeprefix(prefix)
            runtime_error(parser, f"{message}. Lower onsky_velocity or az_accel.")
        if message.startswith("patches whose sample interval is under the Go TCS /path minimum of "):
            runtime_error(parser, message)
        raise
    finish_generation(report, folder, debug=args.debug)


if __name__ == "__main__":
    main()
