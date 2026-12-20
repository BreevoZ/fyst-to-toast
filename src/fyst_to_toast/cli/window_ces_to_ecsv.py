r"""Replay one fixed-azimuth-window CES at a given start time and duration.

Use this to reproduce a row of an observing plan (azimuth window, elevation,
start, duration), such as a line of the Prime-Cam season schedule. FYST's
planner runs directly: no scheduler, calibrations or wait for the field's pass.
To let FYST choose the time, use patch-to-ecsv with az_min/az_max.

Writes schedule.ecsv and fyst_trajectory.ecsv. Use --debug to save report.json.

Examples (from the repository root):
  window-ces-to-ecsv \
      --window-file examples/windows/deep56_e50_rising.yaml \
      --start 2026-08-13T03:48:45.147 --duration-s 14400

Window YAML requires onsky_velocity (on-sky deg/s). FYST divides it by
cos(elevation) to obtain the mount azimuth rate.

YAML keys (see examples/windows/):
  az_window: [LO, HI]  required, deg
  elevation: DEG      required, deg
  onsky_velocity: DEG/S  required, on-sky speed
  az_accel: DEG/S^2   optional, default 1.0
  timestep: S         optional, FYST default; --sample-rate HZ overrides it
  module: IM6         optional, one Prime-Cam bay or [IM5, IM6] for their midpoint
  field:              optional, used only for FYST drift warnings; all in deg
    ra_center: RA
    dec_center: DEC
    width: W
    height: H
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


def load_window(path):
    """Validate a YAML scan definition and resolve its FYST planner arguments."""
    import yaml
    from fyst_to_toast.generate import make_field_region, resolve_module

    def check_keys(data, required, optional=(), prefix=""):
        if not isinstance(data, Mapping):
            raise ValueError(f"{prefix or 'scan definition'} must be a YAML mapping")
        if not prefix:
            for key in ("velocity", "az_velocity"):
                if key in data:
                    raise ValueError(f"Unsupported YAML key {key!r}. Use onsky_velocity (on-sky deg/s).")
        unknown = data.keys() - set(required) - set(optional)
        missing = set(required) - data.keys()
        errors = []
        if unknown:
            errors.append("unknown keys: " + ", ".join(sorted(f"{prefix}{key!r}" for key in unknown)))
        if missing:
            errors.append("missing keys: " + ", ".join(sorted(f"{prefix}{key}" for key in missing)))
        if errors:
            raise ValueError("; ".join(errors))

    def number(value, key, positive=False):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or (positive and value <= 0):
            raise ValueError(f"{key} must be finite" + (" and positive" if positive else ""))

    path = Path(path).expanduser()
    try:
        data, yaml_source = read_yaml_input(path)
        check_keys(data, ("az_window", "elevation", "onsky_velocity"),
                   ("az_accel", "timestep", "module", "field"))
        window = data["az_window"]
        if not isinstance(window, list) or len(window) != 2:
            raise ValueError("az_window must be a sequence of two numbers")
        for index, value in enumerate(window):
            number(value, f"az_window[{index}]")
        number(data["elevation"], "elevation")
        number(data["onsky_velocity"], "onsky_velocity", positive=True)
        number(data.get("az_accel", 1.0), "az_accel", positive=True)
        if "timestep" in data:
            number(data["timestep"], "timestep", positive=True)
        offset = label = None
        if "module" in data:
            offset, label = resolve_module(data["module"])
        field = None
        if "field" in data:
            check_keys(data["field"], ("ra_center", "dec_center", "width", "height"),
                       prefix="field.")
            for key, value in data["field"].items():
                number(value, f"field.{key}")
            try:
                field = make_field_region(data["field"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"field: {error}") from error
        return {
            "az_window": window, "elevation": data["elevation"],
            "onsky_velocity": data["onsky_velocity"], "az_accel": data.get("az_accel", 1.0),
            "sample_rate_hz": 1.0 / data["timestep"] if "timestep" in data else None,
            "detector_offset": offset, "detector_label": label, "field": field,
            "yaml_source": yaml_source,
        }
    except (OSError, UnicodeError, yaml.YAMLError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot load window {path}: {error}") from error


def _dynamics_summary(breaches):
    """Combine readings from positions and velocity columns for the same limit."""
    peaks = {}
    for breach in breaches:
        key = (breach.axis, breach.quantity)
        if key not in peaks or breach.peak > peaks[key].peak:
            peaks[key] = breach
    readings = []
    for breach in peaks.values():
        unit = "deg/s" if breach.quantity == "velocity" else "deg/s^2"
        readings.append(f"{breach.axis} {breach.quantity} {breach.peak:.3g} > {breach.limit} {unit}")
    return f"exceeds the Go TCS limit: {'; '.join(readings)}. Lower onsky_velocity or az_accel."


def main():
    configure_serial()
    parser = argparse.ArgumentParser(
        prog="window-ces-to-ecsv", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--window-file", type=Path, required=True, metavar="PATH", help="YAML scan definition",
    )
    parser.add_argument("--start", required=True, metavar="UTC", help="UTC ISO time (milliseconds)")
    parser.add_argument("--duration-s", type=float, required=True, metavar="S")
    parser.add_argument(
        "--max-block-s", type=float, metavar="S",
        help="Split the built scan into equal blocks of at most S seconds; "
             "omit or set S >= the built duration to keep one identical block",
    )
    parser.add_argument(
        "--sample-rate", type=float, metavar="HZ",
        help="Override YAML timestep; otherwise FYST default if absent",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="Default: output/generated/<YAML stem>/ under the checkout or current directory",
    )
    parser.add_argument(
        "--iers-file", type=Path, help="Offline IERS-A table; defaults to Astropy bundled data",
    )
    parser.add_argument(
        "--debug", action="store_true", help="Also save report.json and print the report",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace generation outputs and remove stale diagnostics",
    )
    args = parser.parse_args()
    for name in ("duration_s", "sample_rate", "max_block_s"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    window_path = args.window_file.expanduser().resolve()
    try:
        window = load_window(window_path)
    except ValueError as error:
        parser.error(str(error))
    if args.sample_rate is not None:
        window["sample_rate_hz"] = args.sample_rate

    folder = (
        args.output_dir.expanduser().resolve()
        if args.output_dir else (REPO or Path.cwd()) / "output/generated" / window_path.stem
    )
    from fyst_to_toast.generate import OUTPUT_NAMES, generate_window_ces, is_dynamics_error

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
    solar_system_ephemeris.set("builtin")
    try:
        start = Time(args.start, scale="utc", precision=3)
    except ValueError as error:
        parser.error(f"Cannot parse UTC start: {error}")
    try:
        if iers_path is not None:
            iers.earth_orientation_table.set(iers.IERS_A.open(str(iers_path)))
        with generation_warnings(args.debug):
            report = generate_window_ces(
                folder, **window, start=start, duration_s=args.duration_s,
                max_block_s=args.max_block_s,
                iers_file=iers_path, overwrite=args.overwrite, debug=args.debug,
            )
    except (ValueError, TypeError, OSError) as error:
        if is_dynamics_error(error):
            runtime_error(parser, str(error) if args.debug else _dynamics_summary(error.breaches))
        parser.error(f"Window {window_path}: {error}")
    finish_generation(report, folder, debug=args.debug)


if __name__ == "__main__":
    main()
