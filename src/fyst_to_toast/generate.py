"""Native FYST scheduling and per-sample ECSV generation.

Adapted from the author's earlier local scheduling and trajectory examples.
Only this module imports FYST, lazily. Callers configure IERS / ephemeris and
MPI / thread settings; importing the package never configures the process.
"""

import hashlib
import json
import math
import warnings
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path

from fyst_to_toast import trajectory_h5 as schema

SCAN_TYPE_LABELS = {"constant_el": "ces", "daisy": "daisy", "pong": "pong"}
OUTPUT_NAMES = (
    "full_timeline.ecsv",
    "schedule.ecsv",
    "fyst_trajectory.ecsv",
    "report.json",
)


def sha256(path):
    """Return a file's byte hash for provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def is_fyst_warning(category):
    """Identify FYST warnings for reporting and CLI display."""
    return category.__module__.split(".", 1)[0] == "fyst_trajectories"


def is_dynamics_error(error):
    """Identify a Go TCS refusal without importing FYST in the CLI."""
    from fyst_trajectories import TrajectoryDynamicsError

    return isinstance(error, TrajectoryDynamicsError)


def is_dynamics_warning(category):
    """Identify the two planner warnings covered by a Go TCS refusal."""
    from fyst_trajectories import AccelerationLimitWarning, VelocityLimitWarning

    return issubclass(category, (AccelerationLimitWarning, VelocityLimitWarning))


@contextmanager
def _capture_fyst_warnings():
    """Record warnings that pass caller filters, forwarding their normal display."""
    records, entries = [], {}
    original_showwarning = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        if is_fyst_warning(category):
            key = (category.__name__, str(message))
            if key not in entries:
                entry = {"category": key[0], "message": key[1], "count": 0}
                entries[key] = entry
                records.append(entry)
            entries[key]["count"] += 1
        original_showwarning(message, category, filename, lineno, file, line)

    warnings.showwarning = showwarning
    try:
        yield records
    finally:
        warnings.showwarning = original_showwarning


def resolve_module(module):
    """Return the Prime-Cam offset and label for one bay or a two-bay midpoint."""
    from fyst_trajectories import InstrumentOffset, get_primecam_offset, resolve_module_tag

    try:
        if isinstance(module, str):
            return get_primecam_offset(module), module
        if not isinstance(module, (list, tuple)) or not all(isinstance(m, str) for m in module):
            raise ValueError("module must be a string or a list of two strings")
        offsets = resolve_module_tag(list(module))
    except KeyError as error:
        raise ValueError(f"module: {error.args[0]}") from error

    # FYST drops duplicate bays (including aliases) and blank names.
    if len(module) != 2 or len(offsets) != 2:
        raise ValueError("module: expected exactly two distinct Prime-Cam bays")
    first, second = offsets
    if first.instrument_rotation != second.instrument_rotation:
        raise ValueError("module: both bays must have the same instrument_rotation")
    label = "+".join(name.strip() for name in module)
    midpoint = InstrumentOffset(
        dx=math.fsum((first.dx, second.dx)) / 2,
        dy=math.fsum((first.dy, second.dy)) / 2,
        name=f"PrimeCam-{label}",
        instrument_rotation=first.instrument_rotation,
    )
    return midpoint, label


def make_observing_patch(parameters, **kwargs):
    """Build a FYST patch from YAML arguments and an optional resolved offset."""
    from fyst_trajectories.overhead import ObservingPatch

    return ObservingPatch(**parameters, **kwargs)


def make_field_region(parameters):
    """Build the optional field for FYST's window drift warnings."""
    from fyst_trajectories.planning import FieldRegion

    return FieldRegion(**parameters)


def default_overhead():
    """Return FYST's default overhead model with calibrations."""
    from fyst_trajectories.overhead import OverheadModel

    return OverheadModel()


def science_only_overhead():
    """Disable calibrations while retaining FYST's settling and scan limits."""
    return replace(
        default_overhead(),
        retune_duration=0.0,
        pointing_cal_duration=0.0,
        focus_duration=0.0,
        skydip_duration=0.0,
        planet_cal_duration=0.0,
        beam_map_duration=0.0,
    )


def generate_observing_timeline(patch, start, duration_s, overhead_model=None):
    """Run the FYST scheduler with the given overhead and a 30 s scheduler step.

    ``overhead_model=None`` means FYST's default calibrations, as in FYST.
    Pass ``science_only_overhead()`` for science-only scheduling.
    """
    from astropy.time import TimeDelta
    from fyst_trajectories import get_fyst_site
    from fyst_trajectories.overhead import OverheadModel, generate_timeline

    if overhead_model is not None and not isinstance(overhead_model, OverheadModel):
        raise TypeError("overhead_model must be a fyst_trajectories.overhead.OverheadModel")
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration-s must be finite and positive")
    return generate_timeline(
        patches=[patch],
        site=get_fyst_site(),
        start_time=start,
        end_time=start + TimeDelta(duration_s, format="sec"),
        overhead_model=overhead_model,
        time_step=30,
    )


def write_timeline_ecsv(timeline, output_dir, *, include_full=True):
    """Write the science schedule and optionally the full timeline with native FYST IO.

    Return the schedule path, or None when FYST scheduled no science.
    """
    from fyst_trajectories.overhead import write_timeline

    if not include_full and not timeline.science_blocks:
        return None
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if include_full:
        write_timeline(timeline, folder / "full_timeline.ecsv")
    if not timeline.science_blocks:
        return None
    source = folder / "schedule.ecsv"
    write_timeline(replace(timeline, blocks=timeline.science_blocks), source)
    return source


def reconstruct_trajectories(source, science):
    """Re-read the written schedule, preserving native scan/subscan reconstruction."""
    from fyst_trajectories.overhead import read_timeline, schedule_to_trajectories

    science_timeline = read_timeline(source)
    pairs = schedule_to_trajectories(science_timeline)
    expected = [(b.scan_index, b.subscan_index) for b in science]
    actual = [(b.scan_index, b.subscan_index) for b, _ in pairs]
    if actual != expected:
        raise RuntimeError(f"Native reconstruction skipped blocks: {expected=}, {actual=}")

    return science_timeline, pairs


def toast_boresight_roll_deg(el_deg, site):
    """TOAST roll from FYST's Nasmyth rotation: -nasmyth_sign*El."""
    from fyst_trajectories import InstrumentOffset, compute_focal_plane_rotation

    # FYST +x is TOAST local -Y, so the same physical rotation has opposite sign.
    # Keep parallactic_angle=0: TOAST's azel_to_radec handles the sky rotation.
    # Module clocking belongs in focalplane detector quaternions, not roll.
    return -compute_focal_plane_rotation(
        el_deg, site=site, offset=InstrumentOffset(dx=0.0, dy=0.0)
    )


def build_trajectory_table(
    label, science_timeline, pairs, source, *,
    generator="fyst_trajectories.overhead.schedule_to_trajectories",
    scan_clock=None,
):
    """Keep native arrays, units and half-open block slices; do not resample."""
    import numpy as np
    from astropy import units as u
    from astropy.table import QTable, vstack
    from fyst_trajectories import get_absolute_times

    origin = science_timeline.start_time
    chunks, blocks = [], []
    offset = 0
    for block, planned in pairs:
        trajectory = planned.trajectory
        # A split window keeps its original absolute clock. Re-adding a block's
        # re-zeroed times to its first instant can round differently in Astropy.
        if scan_clock is None:
            absolute = get_absolute_times(trajectory)
        else:
            absolute = scan_clock[offset:offset + len(trajectory.times)]
        chunk = QTable()
        chunk[schema.ECSV_TIME] = (absolute - origin).sec * u.s
        chunk[schema.ECSV_BLOCK_TIME] = trajectory.times * u.s
        chunk[schema.ECSV_UNIX_TIME] = absolute.unix * u.s
        chunk[schema.ECSV_AZ] = trajectory.az * u.deg
        chunk[schema.ECSV_EL] = trajectory.el * u.deg
        chunk[schema.ECSV_AZ_VELOCITY] = trajectory.az_vel * u.deg / u.s
        chunk[schema.ECSV_EL_VELOCITY] = trajectory.el_vel * u.deg / u.s
        chunk[schema.ECSV_SCAN_FLAG] = trajectory.scan_flag
        chunk[schema.ECSV_SCAN_INDEX] = np.full(
            len(chunk), block.scan_index, dtype=np.int32
        )
        chunk[schema.ECSV_SUBSCAN_INDEX] = np.full(
            len(chunk), block.subscan_index, dtype=np.int32
        )
        chunk[schema.ECSV_BORESIGHT_ROLL] = (
            np.asarray(
                toast_boresight_roll_deg(
                    trajectory.el, science_timeline.site
                ),
                dtype=np.float64,
            )
            * u.deg
        )
        if len(chunk) < 2:
            raise RuntimeError(
                "Science block has fewer than two samples; cannot compute native timestep"
            )
        chunks.append(chunk)
        blocks.append(
            {
                schema.ECSV_SCAN_INDEX: block.scan_index,
                schema.ECSV_SUBSCAN_INDEX: block.subscan_index,
                schema.ECSV_FIRST: offset,
                schema.ECSV_LAST: offset + len(chunk),
                schema.ECSV_START_S: float((block.t_start - origin).sec),
                schema.ECSV_STOP_S: float((block.t_stop - origin).sec),
                schema.ECSV_FIRST_SAMPLE_S: float(chunk[schema.ECSV_TIME][0].value),
                schema.ECSV_LAST_SAMPLE_S: float(chunk[schema.ECSV_TIME][-1].value),
                schema.ECSV_SAMPLES: len(chunk),
                schema.ECSV_NATIVE_TIMESTEP_S: float(
                    np.median(np.diff(trajectory.times))
                ),
                schema.ECSV_REQUESTED_TIMESTEP_S: float(
                    planned.config.timestep
                ),
            }
        )
        offset += len(chunk)
    samples = vstack(chunks)
    for name, description in schema.ECSV_DESCRIPTIONS.items():
        samples[name].info.description = description
    if not np.all(np.diff(samples[schema.ECSV_UNIX_TIME].value) > 0):
        raise RuntimeError("Native timestamps must be strictly increasing")
    samples.meta = {
        schema.ECSV_CASE: label,
        schema.ECSV_COORDINATE_FRAME: "mount AltAz",
        schema.ECSV_START_UTC: origin.utc.isot,
        schema.ECSV_GENERATOR: generator,
        schema.ECSV_SOURCE_SCHEDULE_SHA256: sha256(source),
        schema.ECSV_BLOCKS: blocks,
        schema.ECSV_TIME_NOTE: "time since timeline start; block_time is unchanged Trajectory.times",
        schema.ROLL_SOURCE_KEY: schema.ROLL_SOURCE_FYST,
        schema.ROLL_CONVENTION_KEY: schema.ROLL_CONVENTION,
        schema.ROLL_NASMYTH_PORT_KEY: science_timeline.site.nasmyth_port,
    }
    return samples


def _plain_config(value):
    """Convert FYST read-only dicts, tuples and NumPy scalars to plain YAML values."""
    import numpy as np

    if isinstance(value, dict):
        return {key: _plain_config(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_config(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_trajectory(samples, schedule, generation, offset, label, yaml_source):
    """Attach the schedule's site and the effective inputs before writing samples."""
    from astropy import units as u
    from astropy.table import QTable

    meta = QTable.read(schedule).meta
    for key in schema.ECSV_SITE_KEYS:
        value = meta[key]
        if isinstance(value, u.Quantity):
            # Independent unit objects keep YAML anchors in the original column header.
            value = u.Quantity(value.value, copy(value.unit), dtype=value.dtype)
        samples.meta[key] = value

    if offset is not None and label is None and offset.name:
        label = offset.name.removeprefix("PrimeCam-")
    generation["module"] = None if offset is None else {
        "label": label, "name": offset.name,
        "dx_arcmin": offset.dx, "dy_arcmin": offset.dy,
        "instrument_rotation_deg": offset.instrument_rotation,
    }
    if yaml_source is not None:
        filename, digest = yaml_source
        generation["input_file"] = Path(filename).name
        generation["input_sha256"] = digest
    samples.meta[schema.ECSV_GENERATION] = _plain_config(generation)
    samples.write(schedule.with_name("fyst_trajectory.ecsv"), format="ascii.ecsv")


def _scheduler_refusals(blocks):
    """Group labelled idle time by reason. A retry can add another row for the same scan."""
    from fyst_trajectories.overhead import BlockType, DeferralReason as Reason

    waiting = {
        Reason.OK, Reason.NOTHING_AVAILABLE, Reason.SCRIPT_WAITING,
        Reason.WAITING_FOR_PASS, Reason.WINDOW_CLOSED,
    }
    descriptions = {
        Reason.AXIS_DYNAMICS: "an axis would exceed a Go TCS limit",
        Reason.SUN_SCAN: "the scan would enter the Sun exclusion zone",
        Reason.UNPLANNABLE: "FYST could not build an executable scan",
        Reason.NO_ESCAPE: "no safe escape from the Sun exclusion zone",
        Reason.SUN_POINT: "the pointing would be too close to the Sun",
        Reason.SUN_PATH: "the slew would enter the Sun exclusion zone",
        Reason.NO_WRAP: "no reachable azimuth wrap",
        Reason.LIMITS: "the target is outside the mount limits",
        Reason.BELOW_BAND: "the target is below the elevation band",
        Reason.ABOVE_BAND: "the target is above the elevation band",
        Reason.CROSSING_TOO_SLOW: "the target crosses too slowly",
        Reason.MOON: "the target is too close to the Moon",
    }
    durations = {}
    for block in blocks:
        if block.block_type != BlockType.IDLE:
            continue
        reason = block.metadata.get("reason")
        if reason and reason not in waiting:
            durations.setdefault(str(reason), []).append(block.duration)
    # The scheduler clips ticks and can emit a single idle for the remaining window.
    return [
        {"reason": reason, "description": descriptions.get(reason),
         "idle_rows": len(times), "duration_s": round(math.fsum(times), 6)}
        for reason, times in durations.items()
    ]


def _initial_report(
    patch, label, timeline, start, duration_s, iers_path
):
    from astropy.utils import iers

    import fyst_trajectories
    from fyst_trajectories.overhead import OverheadModel, io as overhead_io

    if timeline.overhead_model == science_only_overhead():
        overhead_preset = "science_only"
    elif timeline.overhead_model == OverheadModel():
        overhead_preset = "fyst_default"
    else:
        overhead_preset = "custom"
    science = timeline.science_blocks
    timestep = patch.scan_params.get("timestep")
    report = {
        "case": label,
        "patch_name": patch.name,
        "scan_type": patch.scan_type,
        "status": "scheduled",
        "fyst": {
            "__version__": fyst_trajectories.__version__,
            "__file__": fyst_trajectories.__file__,
            "overhead_io_file": overhead_io.__file__,
            "overhead_io_sha256": sha256(Path(overhead_io.__file__)),
        },
        "overhead_model": asdict(timeline.overhead_model),
        "overhead_preset": overhead_preset,
        "window_start_utc": start.utc.isot,
        "window_stop_utc": timeline.end_time.utc.isot,
        "window_s": float(duration_s),
        "requested_sample_rate_hz": 1.0 / float(timestep) if timestep is not None else None,
        "scheduler_time_step_s": 30,
        "iers_file": str(iers_path) if iers_path else None,
        "iers_sha256": sha256(iers_path) if iers_path else None,
        "iers_auto_download": iers.conf.auto_download,
        "block_counts": dict(Counter(str(b.block_type) for b in timeline.blocks)),
        "science_blocks": [
            {
                "scan_index": b.scan_index,
                "subscan_index": b.subscan_index,
                "start_utc": b.t_start.utc.isot,
                "stop_utc": b.t_stop.utc.isot,
                "duration_s": b.duration,
                "samples": None,
            }
            for b in science
        ],
        "total_science_samples": 0,
        "flag_value_counts": {},
    }

    refusals = _scheduler_refusals(timeline.blocks)
    if refusals:
        report["scheduler_refusals"] = refusals
    return report


def generate_trajectory(
    patch,
    output_dir,
    *,
    start,
    duration_s,
    sample_rate_hz=None,
    overhead_model=None,
    detector_label=None,
    iers_file=None,
    overwrite=False,
    debug=False,
    yaml_source=None,
):
    """Generate artifacts from a FYST ObservingPatch and return their report.

    ``start`` is an Astropy Time or UTC ISO string; ``duration_s`` is the
    scheduling window including overhead. Both must be supplied by the caller.

    ``overhead_model=None`` means FYST's default calibrations, as in FYST.
    Pass ``science_only_overhead()`` to zero calibration durations while keeping
    slews, settling and scan limits, or another ``OverheadModel`` instance for
    custom overhead.

    IERS / ephemeris configuration belongs to the caller. ``iers_file`` records
    the caller's selected table and hash; it does not install that table.
    By default write only the science schedule and trajectory, or nothing if
    no science is scheduled. With ``debug=True``, also save the full timeline and
    report, including for a no-science run. Always return the full report.
    ``sample_rate_hz`` overrides the timestep on a copy, leaving ``patch``
    unchanged. If omitted, use the patch timestep or FYST's default.
    Optional ``detector_label`` records the module name in the report and schedule.
    When the scheduler idles on a refusal, ``scheduler_refusals`` records idle
    rows and elapsed seconds per reason, including on a no-science run.
    The CLI supplies ``yaml_source=(filename, sha256)`` for the trajectory header.
    """
    import numpy as np
    from astropy.time import Time

    from fyst_trajectories.overhead import ObservingPatch, OverheadModel

    if not isinstance(patch, ObservingPatch):
        raise TypeError("patch must be a fyst_trajectories.overhead.ObservingPatch")
    if overhead_model is not None and not isinstance(overhead_model, OverheadModel):
        raise TypeError("overhead_model must be a fyst_trajectories.overhead.OverheadModel")
    try:
        label = SCAN_TYPE_LABELS[patch.scan_type]
    except KeyError:
        raise ValueError(f"Unknown scan_type: {patch.scan_type}") from None
    if sample_rate_hz is not None:
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        patch = replace(
            patch, scan_params={**dict(patch.scan_params), "timestep": 1.0 / sample_rate_hz}
        )
    start = Time(start, scale="utc", precision=3)
    folder = Path(output_dir).expanduser().resolve()
    outputs = [folder / name for name in OUTPUT_NAMES]
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Outputs exist; choose a new output_dir or specify overwrite.")
    iers_path = Path(iers_file).expanduser().resolve() if iers_file else None
    if iers_path is not None:
        if not iers_path.is_file():
            raise FileNotFoundError(f"IERS file not found: {iers_path}")
        if iers_path in outputs:
            raise ValueError("Outputs must not overwrite the input IERS file")

    with _capture_fyst_warnings() as fyst_warnings:
        timeline = generate_observing_timeline(patch, start, duration_s, overhead_model)
        report = _initial_report(patch, label, timeline, start, duration_s, iers_path)
        if detector_label is not None:
            timeline.metadata["detector_label"] = detector_label
            report["detector_label"] = detector_label
        report["fyst_warnings"] = fyst_warnings
        if overwrite:
            # A no-science run must not leave a stale trajectory; never touch H5.
            for path in outputs:
                path.unlink(missing_ok=True)
        source = write_timeline_ecsv(timeline, folder, include_full=debug)
        report_path = folder / "report.json"
        if source is None:
            report["status"] = "no_science"
            if debug:
                report_path.write_text(json.dumps(report, indent=2) + "\n")
            return report
        report["source_schedule_sha256"] = sha256(source)
        if debug:
            report_path.write_text(json.dumps(report, indent=2) + "\n")

        science_timeline, pairs = reconstruct_trajectories(source, timeline.science_blocks)
        samples = build_trajectory_table(
            label, science_timeline, pairs, source
        )
        generation = {
            "patch": asdict(patch),
            "overhead_preset": report["overhead_preset"],
            "start_utc": report["window_start_utc"],
            "duration_s": report["window_s"],
            "requested_sample_rate_hz": report["requested_sample_rate_hz"],
        }
        _write_trajectory(samples, source, generation, patch.detector_offset, detector_label, yaml_source)
        for summary, block in zip(
            report["science_blocks"], samples.meta[schema.ECSV_BLOCKS], strict=True
        ):
            summary.update(block)
        values, counts = np.unique(samples[schema.ECSV_SCAN_FLAG], return_counts=True)
        report["flag_value_counts"] = {
            str(int(value)): int(count) for value, count in zip(values, counts, strict=True)
        }
        report["total_science_samples"] = len(samples)
        report["status"] = "complete"
        if debug:
            report_path.write_text(json.dumps(report, indent=2) + "\n")
        return report


def _window_spans(planned, max_block_s):
    """Shared edges of equal-duration blocks, or FYST's whole-scan sentinel."""
    import numpy as np
    from astropy.time import Time, TimeDelta

    if max_block_s is None or max_block_s >= planned.duration:
        return [None]
    start = planned.trajectory.start_time
    if start.unix != Time(start.utc.isot, scale="utc").unix:
        raise ValueError("Split window start must be representable to the millisecond in ECSV")
    ratio = planned.duration / max_block_s
    if ratio > len(planned.trajectory.times) // 2:
        raise ValueError("max_block_s is too short for two samples per block")
    offsets = np.linspace(0, planned.duration, math.ceil(ratio) + 1)
    edges = start + TimeDelta(offsets, format="sec")
    # FYST uses the stored millisecond form of these shared edges in memory too.
    return pairwise(edges)


def _window_pairs(timeline, planned, absolute):
    """Check that FYST's replayed block clocks partition the original clock."""
    import numpy as np
    from fyst_trajectories.overhead import schedule_to_trajectories

    if len(timeline.blocks) == 1:
        return [(timeline.blocks[0], planned)]
    pairs = schedule_to_trajectories(timeline)
    if len(pairs) != len(timeline.blocks):
        raise RuntimeError("FYST skipped a window block during replay")
    first = 0
    for _, scan in pairs:
        traj = scan.trajectory
        last = first + len(traj.times)
        expected = planned.trajectory.times[first:last]
        # The native slice resets its local clock. Check its origin as well,
        # since distinct blocks can have identical local times.
        if (last > len(absolute) or traj.start_time.unix != absolute[first].unix
                or not np.array_equal(traj.times, expected - expected[0])):
            raise ValueError("Window spans do not partition the scan at FYST's time precision")
        first = last
    if first != len(absolute):
        raise ValueError("Window spans do not cover the end of the scan")
    return pairs


def generate_window_ces(
    output_dir,
    *,
    az_window,
    elevation,
    start,
    duration_s,
    onsky_velocity=None,
    az_velocity=None,
    max_block_s=None,
    sample_rate_hz=None,
    az_accel=1.0,
    detector_offset=None,
    detector_label=None,
    field=None,
    iers_file=None,
    overwrite=False,
    debug=False,
    yaml_source=None,
):
    """Export a native fixed-azimuth-window CES without running the scheduler.

    Supply exactly one of ``onsky_velocity`` (on-sky speed) and ``az_velocity``
    (mount azimuth rate), in deg/s. FYST converts between them. The report's
    ``planner_inputs`` retains the inputs and both speeds from FYST under
    ``computed_onsky_velocity`` and ``computed_az_velocity``.
    A Go TCS rate breach raises FYST's ``TrajectoryDynamicsError`` before
    splitting the scan or touching any outputs.

    ``start`` is an Astropy Time or UTC ISO string. FYST validates the planner
    inputs and rounds ``duration_s`` to whole scan legs; output bounds use the
    actual first and last samples. ``detector_offset`` is a FYST InstrumentOffset
    or None, and ``field`` is an optional FieldRegion for FYST's drift warnings.
    Optional ``detector_label`` records the module name in the report and schedule.
    The CLI supplies ``yaml_source=(filename, sha256)`` for the trajectory header.
    Omit ``sample_rate_hz`` to retain FYST's default timestep.
    A finite positive ``max_block_s`` splits the built duration D into
    ceil(D / max_block_s) equal spans. None or a limit >= D keeps the whole
    scan. Split schedules use millisecond UTC and require two samples per block.

    The schedule records the commanded boresight envelope and the inputs
    for FYST's ``schedule_to_trajectories`` to replay the whole scan.
    Always return the full report. Only ``debug=True`` writes report.json
    alongside the schedule and trajectory. No full timeline is written.
    IERS / ephemeris configuration belongs to
    the caller; ``iers_file`` only records the selected table and its hash.
    """
    import numpy as np
    from astropy.time import Time
    from astropy.utils import iers

    import fyst_trajectories
    from fyst_trajectories import get_absolute_times, get_fyst_site
    from fyst_trajectories.overhead import (
        CalibrationPolicy, ObservingTimeline, TimelineBlock, write_timeline,
        io as overhead_io,
    )
    from fyst_trajectories.planning import plan_constant_el_scan
    from fyst_trajectories.trajectory_utils import _refuse_past_go_tcs_limits

    if (onsky_velocity is None) == (az_velocity is None):
        raise ValueError("Specify exactly one of onsky_velocity and az_velocity (deg/s).")
    sampling = {}
    if max_block_s is not None and (not math.isfinite(max_block_s) or max_block_s <= 0):
        raise ValueError("max_block_s must be finite and positive")
    if sample_rate_hz is not None:
        if not math.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be finite and positive")
        sampling["timestep"] = 1.0 / sample_rate_hz
    start = Time(start, scale="utc", precision=3)
    folder = Path(output_dir).expanduser().resolve()
    # A window can replace a patch run in the same folder.
    outputs = [folder / name for name in OUTPUT_NAMES]
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Outputs exist; choose a new output_dir or specify overwrite.")
    iers_path = Path(iers_file).expanduser().resolve() if iers_file else None
    if iers_path is not None:
        if not iers_path.is_file():
            raise FileNotFoundError(f"IERS file not found: {iers_path}")
        if iers_path in outputs:
            raise ValueError("Outputs must not overwrite the input IERS file")

    planner = "fyst_trajectories.planning.plan_constant_el_scan"
    site = get_fyst_site()
    with _capture_fyst_warnings() as fyst_warnings:
        planned = plan_constant_el_scan(
            field, az_window=az_window, elevation=elevation,
            onsky_velocity=onsky_velocity, az_velocity=az_velocity,
            duration=duration_s, site=site, start_time=start, az_accel=az_accel,
            detector_offset=detector_offset, **sampling,
        )
        # FYST 0.16's path writers use the scheduler's _go_tcs_breaches here.
        # The public position check misses commanded rates and turnaround peaks.
        _refuse_past_go_tcs_limits(planned.trajectory)
        absolute = get_absolute_times(planned.trajectory)
        window = [float(value) for value in az_window]
        offset = asdict(detector_offset) if detector_offset is not None else None
        blocks = [
            TimelineBlock.from_window_scan(
                planned, site=site, patch_name="window_ces", scan_index=0, subscan_index=i,
                field=field, detector_offset=detector_offset, span=span,
            )
            for i, span in enumerate(_window_spans(planned, max_block_s))
        ]
        timeline = ObservingTimeline(
            blocks=blocks, site=site, start_time=blocks[0].t_start, end_time=blocks[-1].t_stop,
            overhead_model=science_only_overhead(), calibration_policy=CalibrationPolicy(),
            metadata={
                "planner": planner,
                "requested_az_window": window,
                "requested_duration_s": float(duration_s),
                "detector_offset": {key: offset[key] for key in ("dx", "dy")} if offset else None,
            },
        )
        report = {
            "case": "ces_window",
            "status": "complete",
            "fyst": {
                "__version__": fyst_trajectories.__version__,
                "__file__": fyst_trajectories.__file__,
                "overhead_io_file": overhead_io.__file__,
                "overhead_io_sha256": sha256(Path(overhead_io.__file__)),
            },
            "planner": planner,
            "planner_inputs": {
                "az_window": window, "elevation": float(elevation),
                "onsky_velocity": float(onsky_velocity) if onsky_velocity is not None else None,
                "az_velocity": float(az_velocity) if az_velocity is not None else None,
                "computed_onsky_velocity": float(planned.computed_params["onsky_velocity"]),
                "computed_az_velocity": float(planned.computed_params["az_velocity"]),
                "start_utc": start.utc.isot,
                "duration_s": float(duration_s), "az_accel": float(az_accel),
                "sample_rate_hz": float(sample_rate_hz) if sample_rate_hz is not None else None,
                "timestep": float(planned.config.timestep),
                "field": asdict(field) if field is not None else None,
            },
            "computed_params": dict(planned.computed_params),
            "detector_offset": offset,
            "first_sample_utc": absolute[0].utc.isot,
            "last_sample_utc": absolute[-1].utc.isot,
            "end_time_note": "FYST's end_time_iso is the requested end; the actual end is the last sample.",
            "fyst_warnings": fyst_warnings,
            "iers_file": str(iers_path) if iers_path else None,
            "iers_sha256": sha256(iers_path) if iers_path else None,
            "iers_auto_download": iers.conf.auto_download,
        }
        if detector_label is not None:
            timeline.metadata["detector_label"] = detector_label
            report["detector_label"] = detector_label
        pairs = _window_pairs(timeline, planned, absolute)
        if overwrite:
            for path in outputs:
                path.unlink(missing_ok=True)
        folder.mkdir(parents=True, exist_ok=True)
        source = folder / "schedule.ecsv"
        write_timeline(timeline, source)
        samples = build_trajectory_table(
            "ces_window", timeline, pairs, source, generator=planner,
            scan_clock=absolute if len(blocks) > 1 else None,
        )
        generation = dict(report["planner_inputs"])
        if len(blocks) > 1:
            generation["max_block_s"] = float(max_block_s)
        _write_trajectory(samples, source, generation, detector_offset, detector_label, yaml_source)
        values, counts = np.unique(samples[schema.ECSV_SCAN_FLAG], return_counts=True)
        report["flag_value_counts"] = {
            str(int(value)): int(count) for value, count in zip(values, counts, strict=True)
        }
        report["total_science_samples"] = len(samples)
        report["science_blocks"] = samples.meta[schema.ECSV_BLOCKS]
        report["source_schedule_sha256"] = sha256(source)
        if debug:
            (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
