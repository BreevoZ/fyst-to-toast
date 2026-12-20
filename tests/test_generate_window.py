"""Fixed-window CES export preserves the planner's samples and IO contract."""

import os

for key in ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from dataclasses import asdict
import json
import warnings

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import solar_system_ephemeris
from astropy.table import QTable
from astropy.time import Time
from astropy.utils import iers

pytest.importorskip("fyst_trajectories", exc_type=ImportError)

from fyst_trajectories import get_absolute_times, get_primecam_offset
from fyst_trajectories.overhead import CalibrationPolicy, read_timeline, schedule_to_trajectories
from fyst_to_toast import trajectory_h5 as schema
from fyst_to_toast.generate import generate_window_ces, science_only_overhead, sha256

START = "2026-08-13T03:48:45.147"
PLANNER = "fyst_trajectories.planning.plan_constant_el_scan"
OUTPUTS = {"schedule.ecsv", "fyst_trajectory.ecsv", "report.json"}


@pytest.fixture(autouse=True)
def offline_geometry():
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
        solar_system_ephemeris.set("builtin"),
    ):
        yield


def generate(folder, **kwargs):
    inputs = dict(az_window=(50, 76), elevation=50, start=START, duration_s=120)
    if "onsky_velocity" not in kwargs:
        inputs["az_velocity"] = 1
    inputs.update(kwargs)
    return generate_window_ces(folder, **inputs)


@pytest.mark.parametrize("speeds", [{}, {"onsky_velocity": 0.75, "az_velocity": 1}])
def test_window_requires_exactly_one_speed(tmp_path, speeds):
    folder = tmp_path / "output"
    with pytest.raises(ValueError, match="exactly one of onsky_velocity and az_velocity"):
        generate_window_ces(
            folder, az_window=(50, 76), elevation=50, start=START, duration_s=120, **speeds,
        )
    assert not folder.exists()


@pytest.mark.parametrize("speed,accel,source", [
    (2.0, 1.0, "velocity_column"),
    # At 10 Hz the sampled acceleration is below 6, but 1.5 x 4.5 exceeds it.
    (0.75, 4.5, "turnaround"),
])
def test_window_refuses_like_path_writer(tmp_path, speed, accel, source):
    from fyst_trajectories import TrajectoryDynamicsError, get_fyst_site, to_path_format
    from fyst_trajectories.exceptions import PointingWarning
    from fyst_trajectories.planning import plan_constant_el_scan

    folder = tmp_path / "output"
    with warnings.catch_warnings():
        # Refusal must work even when callers silence all planner advisories.
        warnings.simplefilter("ignore", PointingWarning)
        scan = plan_constant_el_scan(
            None, site=get_fyst_site(), az_window=(50, 76), elevation=50, start_time=Time(START),
            duration=120, onsky_velocity=speed, az_accel=accel, timestep=0.1,
        )
        with pytest.raises(TrajectoryDynamicsError) as writer:
            to_path_format(scan.trajectory)
        with pytest.raises(TrajectoryDynamicsError) as exported:
            generate(folder, onsky_velocity=speed, az_accel=accel, sample_rate_hz=10,
                     max_block_s=30, debug=True)
    assert any(b.source == source for b in writer.value.breaches)
    assert exported.value.breaches == writer.value.breaches
    assert str(exported.value) == str(writer.value)
    assert not folder.exists()


def test_window_equivalent_speeds(tmp_path):
    offset = get_primecam_offset("IM6")
    sky = generate(tmp_path / "sky", onsky_velocity=0.75, detector_offset=offset)
    rate = sky["computed_params"]["az_velocity"]
    assert rate == pytest.approx(0.75 / np.cos(np.deg2rad(50)), rel=1e-14)
    mount = generate(tmp_path / "mount", az_velocity=rate, detector_offset=offset)
    for report, onsky, az in [(sky, 0.75, None), (mount, None, rate)]:
        inputs = report["planner_inputs"]
        assert inputs["onsky_velocity"] == onsky
        assert inputs["az_velocity"] == az
        assert inputs["computed_az_velocity"] == report["computed_params"]["az_velocity"] == rate
        assert inputs["computed_onsky_velocity"] == report["computed_params"]["onsky_velocity"]
        assert inputs["computed_onsky_velocity"] == pytest.approx(0.75)
    reference = QTable.read(tmp_path / "sky" / "fyst_trajectory.ecsv")
    samples = QTable.read(tmp_path / "mount" / "fyst_trajectory.ecsv")
    for name in reference.colnames:
        np.testing.assert_array_equal(samples[name], reference[name])


@pytest.mark.parametrize("with_offset", [False, True])
def test_window_geometry_and_contract(tmp_path, with_offset):
    offset = get_primecam_offset("IM1") if with_offset else None
    report = generate(tmp_path, detector_offset=offset, debug=True)
    assert {path.name for path in tmp_path.iterdir()} == OUTPUTS
    samples = QTable.read(tmp_path / "fyst_trajectory.ecsv")
    assert tuple(samples.colnames) == schema.TRAJECTORY_COLUMNS
    assert {k: samples[k].info.description for k in samples.colnames} == schema.ECSV_DESCRIPTIONS
    assert set(samples.meta) == set(schema.TRAJECTORY_META_KEYS)
    schedule = QTable.read(tmp_path / "schedule.ecsv")
    for key in schema.ECSV_SITE_KEYS:
        assert samples.meta[key] == schedule.meta[key]
    for key in ("site_lat", "site_lon", "site_alt"):
        assert samples.meta[key].unit == schedule.meta[key].unit
    assert samples.meta["generation"] == {
        **report["planner_inputs"],
        "module": None if offset is None else {
            "label": "IM1", "name": offset.name, "dx_arcmin": offset.dx,
            "dy_arcmin": offset.dy, "instrument_rotation_deg": offset.instrument_rotation,
        },
    }
    assert samples.meta[schema.ECSV_GENERATOR] == PLANNER
    assert samples.meta[schema.ECSV_CASE] == "ces_window"
    assert len(samples.meta[schema.ECSV_BLOCKS]) == 1
    metadata = samples.meta[schema.ECSV_BLOCKS][0]
    assert set(metadata) == set(schema.TRAJECTORY_BLOCK_KEYS)
    assert metadata["start_s"] == metadata["first_sample_s"] == 0.0
    assert metadata["stop_s"] == metadata["last_sample_s"]
    assert samples["unix_time"][0].to_value(u.s) == Time(START, scale="utc").unix
    np.testing.assert_allclose(np.diff(samples["block_time"].value), 0.1, atol=1e-9, rtol=0)
    assert report["first_sample_utc"] == START
    assert report["last_sample_utc"] == read_timeline(tmp_path / "schedule.ecsv").end_time.utc.isot
    assert report["total_science_samples"] == len(samples)
    assert sum(report["flag_value_counts"].values()) == len(samples)
    assert report["computed_params"]["end_time_iso"] == "2026-08-13 03:50:45.147"
    assert report["computed_params"]["duration"] == pytest.approx(metadata["stop_s"])
    assert json.loads((tmp_path / "report.json").read_text()) == report
    az = samples["az"].value
    el = samples["el"].value
    if with_offset:
        np.testing.assert_allclose(el, 51.40406372647897, rtol=0, atol=1e-9)
        np.testing.assert_allclose([az.min(), az.max()], [51.10232411073114, 78.35232411073115], atol=1e-9, rtol=0)
        assert az.min() - 49.375 == pytest.approx(1.73, abs=0.01)
        assert report["detector_offset"] == asdict(offset)
    else:
        np.testing.assert_array_equal(el, np.full(len(samples), 50.0))
        np.testing.assert_allclose([az.min(), az.max()], [49.375, 76.625], atol=1e-9, rtol=0)
        assert report["detector_offset"] is None
    timeline = read_timeline(tmp_path / "schedule.ecsv")
    block, = timeline.science_blocks
    assert block.rising
    assert (block.scan_index, block.subscan_index, block.scan_type, block.patch_name) == (0, 0, "constant_el", "window_ces")
    assert block.az_start == az.min() and block.az_end == az.max()
    assert block.elevation == el[0]
    assert block.az_final == az[-1]
    assert timeline.overhead_model == science_only_overhead()
    assert timeline.calibration_policy == CalibrationPolicy()
    assert timeline.metadata == {
        "planner": PLANNER, "requested_az_window": [50.0, 76.0], "requested_duration_s": 120.0,
        "detector_offset": {"dx": offset.dx, "dy": offset.dy} if offset else None,
    }


def test_detector_label_metadata(tmp_path):
    report = generate(tmp_path, detector_offset=get_primecam_offset("IM1"), detector_label="IM1",
                      debug=True)
    assert report["detector_label"] == "IM1"
    assert json.loads((tmp_path / "report.json").read_text())["detector_label"] == "IM1"
    assert read_timeline(tmp_path / "schedule.ecsv").metadata["detector_label"] == "IM1"


def test_setting_window(tmp_path):
    generate(tmp_path, az_window=(283, 309), start="2026-09-11T06:32:37.457")
    block, = read_timeline(tmp_path / "schedule.ecsv").science_blocks
    assert not block.rising
    assert block.az_start == 282.375 and block.az_end == 309.625


def test_window_h5_to_simfyst(tmp_path):
    report = generate(tmp_path, detector_offset=get_primecam_offset("IM1"), sample_rate_hz=10)
    check_h5_to_simfyst(tmp_path, report, 1)


def check_h5_to_simfyst(tmp_path, report, block_count):
    from toast import Data
    from toast.instrument import GroundSite, Telescope
    from toast.instrument_sim import fake_boresight_focalplane
    from toast.mpi import Comm
    from fyst_to_toast.sim_fyst import SimFYST

    source = tmp_path / "fyst_trajectory.ecsv"
    samples = QTable.read(source)
    meta = QTable.read(tmp_path / "schedule.ecsv").meta
    folder = tmp_path / "hdf5"
    folder.mkdir()
    names = schema.write_trajectory_blocks(
        samples, site_name=meta["site_name"], latitude_deg=meta["site_lat"].to_value(u.deg),
        longitude_deg=meta["site_lon"].to_value(u.deg), height_m=meta["site_alt"].to_value(u.m),
        output_dir=folder, source_sha256=sha256(source),
    )
    assert len(names) == block_count
    telescope = Telescope(
        "window-test", site=GroundSite(meta["site_name"], meta["site_lat"], meta["site_lon"], meta["site_alt"]),
        focalplane=fake_boresight_focalplane(n_pix=1, sample_rate=10 * u.Hz),
    )
    data = Data(Comm(world=None))
    try:
        paths = [str(folder / name) for name in names]
        inputs = {"trajectory_file": paths[0]} if block_count == 1 else {"trajectory_files": paths}
        SimFYST(telescope=telescope, **inputs).apply(data)
        assert len(data.obs) == block_count
        assert sum(obs.n_all_samples for obs in data.obs) == report["total_science_samples"]
        for obs, block in zip(data.obs, report["science_blocks"], strict=True):
            assert json.loads(obs["trajectory_info"])["generation"] == samples.meta["generation"]
            sl = slice(block["first"], block["last"])
            np.testing.assert_array_equal(obs.shared["times"].data, samples["unix_time"][sl].value)
            info = json.loads(obs["simfyst_info"])
            assert info["rate_check"]["rtol"] == info["stored_rate_check"]["rtol"] == 1e-3
    finally:
        data.clear()


def test_split_deep56_window(tmp_path):
    from fyst_trajectories.planning import FieldRegion

    # Match the Deep56 IM6 example. Its 0.75 deg/s sky rate fits 585 sweeps.
    inputs = {
        "duration_s": 14400, "field": FieldRegion(20, -3, 60, 14), "onsky_velocity": 0.75,
        "detector_offset": get_primecam_offset("IM6"), "detector_label": "IM6", "sample_rate_hz": 10,
    }
    whole = tmp_path / "whole"
    generate(whole, **inputs)
    reference = QTable.read(whole / "fyst_trajectory.ecsv")
    folder = tmp_path / "split"
    report = generate(folder, max_block_s=3600, **inputs)
    timeline = read_timeline(folder / "schedule.ecsv")
    samples = QTable.read(folder / "fyst_trajectory.ecsv")
    assert report["computed_params"]["n_scans"] == 585
    assert report["computed_params"]["duration"] == pytest.approx(14398.546796772738, abs=1e-9, rel=0)
    assert len(timeline.blocks) == 4
    assert samples.meta["generation"] == {**reference.meta["generation"], "max_block_s": 3600}
    assert samples.meta["generation"]["field"] == asdict(inputs["field"])
    assert len(samples) == len(reference) == report["total_science_samples"] == 143986
    # Only the subscan ID and the block-local clock change on splitting.
    for name in set(reference.colnames) - {"subscan_index", "block_time"}:
        np.testing.assert_array_equal(samples[name], reference[name])
    pairs = schedule_to_trajectories(timeline)
    assert len(pairs) == 4
    first = 0
    for i, ((block, scan), meta) in enumerate(zip(pairs, report["science_blocks"], strict=True)):
        assert (block.scan_index, block.subscan_index) == (0, i)
        # ECSV rounds shared edges to milliseconds, leaving the second block 1 ms shorter.
        expected_s = 3599.636 if i == 1 else 3599.637
        assert block.duration == pytest.approx(expected_s, abs=1e-9, rel=0)
        if i:
            assert block.t_start == pairs[i - 1][0].t_stop
        trajectory = scan.trajectory
        last = first + len(trajectory.times)
        assert (meta["first"], meta["last"]) == (first, last)
        chunk = samples[first:last]
        np.testing.assert_array_equal(chunk["subscan_index"], i)
        # The export keeps the whole-scan clock exactly (checked above).
        # Re-adding a slice's zero-based times can round Unix seconds by one ULP.
        clock = reference["block_time"].value[first:last]
        assert trajectory.start_time.unix == chunk["unix_time"].value[0]
        np.testing.assert_array_equal(trajectory.times, clock - clock[0])
        np.testing.assert_array_max_ulp(chunk["unix_time"].value, get_absolute_times(trajectory).unix, maxulp=1)
        for column, native in [("block_time", "times"), ("az", "az"), ("el", "el"),
                               ("az_velocity", "az_vel"), ("el_velocity", "el_vel"), ("scan_flag", "scan_flag")]:
            np.testing.assert_array_equal(chunk[column].value, getattr(trajectory, native))
        first = last
    assert first == len(reference)
    check_h5_to_simfyst(folder, report, 4)


@pytest.mark.parametrize("limit", [110, 120])
def test_whole_scan_limit_is_byte_identical(tmp_path, limit):
    default = tmp_path / "default"
    report = generate(default, debug=True)
    assert report["computed_params"]["duration"] == 110
    limited = tmp_path / "limited"
    generate(limited, max_block_s=limit, debug=True)
    for name in OUTPUTS:
        assert (limited / name).read_bytes() == (default / name).read_bytes()


def test_rounded_split_edges(tmp_path):
    report = generate(tmp_path, max_block_s=40)
    timeline = read_timeline(tmp_path / "schedule.ecsv")
    samples = QTable.read(tmp_path / "fyst_trajectory.ecsv")
    pairs = schedule_to_trajectories(timeline)
    # A 110 s scan split in thirds needs millisecond rounding at both joins.
    assert [round(block.duration * 1000) for block, _ in pairs] == [36667, 36666, 36667]
    times = np.concatenate([get_absolute_times(scan.trajectory).unix for _, scan in pairs])
    np.testing.assert_array_equal(times, samples["unix_time"].value)
    assert (np.diff(times) > 0).all()
    assert len(times) == report["total_science_samples"] == 1101


@pytest.mark.parametrize("limit", [0, -1, np.inf, -np.inf, np.nan])
def test_invalid_block_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="max_block_s must be finite and positive"):
        generate(tmp_path, max_block_s=limit)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("limit,start,message", [
    (0.05, START, "two samples"),
    (40, "2026-08-13T03:48:45.147320", "millisecond"),
], ids=["too-few-samples", "submillisecond-start"])
def test_unrepresentable_split(tmp_path, limit, start, message):
    with pytest.raises(ValueError, match=message):
        generate(tmp_path, max_block_s=limit, start=start)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("rate", [None, 10.0, 20.0])
def test_planner_inputs_warnings_and_iers(tmp_path, monkeypatch, rate):
    from fyst_trajectories import planning
    from fyst_trajectories.exceptions import PointingWarning

    original = planning.plan_constant_el_scan
    calls = []

    def capture(field, **kwargs):
        calls.append((field, kwargs))
        warnings.warn("window test advisory", PointingWarning)
        return original(field, **kwargs)

    monkeypatch.setattr(planning, "plan_constant_el_scan", capture)
    field = planning.FieldRegion(ra_center=20, dec_center=-3, width=60, height=14)
    iers_file = tmp_path / "iers-provenance.txt"
    iers_file.write_text("Provenance only: the caller keeps the bundled IERS table.\n")
    with pytest.warns(PointingWarning, match="window test advisory"):
        report = generate(tmp_path / "output", field=field, sample_rate_hz=rate, iers_file=iers_file)
    passed_field, kwargs = calls[0]
    assert passed_field is field
    assert set(kwargs) == {
        "az_window", "elevation", "onsky_velocity", "az_velocity", "duration", "site",
        "start_time", "az_accel", "detector_offset",
    } | ({"timestep"} if rate is not None else set())
    assert kwargs["az_velocity"] == 1 and kwargs["onsky_velocity"] is None
    assert kwargs["start_time"].precision == 3
    if rate is not None:
        assert kwargs["timestep"] == 1 / rate
    assert report["planner_inputs"]["field"] == asdict(field)
    assert report["iers_file"] == str(iers_file.resolve())
    assert report["iers_sha256"] == sha256(iers_file)
    assert report["iers_auto_download"] is False
    assert {"category": "PointingWarning", "message": "window test advisory", "count": 1} in report["fyst_warnings"]


@pytest.mark.parametrize("name", sorted(OUTPUTS | {"full_timeline.ecsv"}))
def test_existing_output_refused(tmp_path, name):
    source = tmp_path / name
    source.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="Outputs exist"):
        generate(tmp_path)
    assert source.read_bytes() == b"keep"
    assert len(list(tmp_path.iterdir())) == 1


def test_overwrite_preserves_other_files_and_failed_plan(tmp_path):
    from fyst_trajectories import TrajectoryDynamicsError, VelocityLimitWarning

    report = generate(tmp_path, debug=True)
    before = {name: (tmp_path / name).read_bytes() for name in OUTPUTS}
    other = tmp_path / "unrelated.h5"
    other.write_bytes(b"keep")
    with pytest.raises(ValueError, match="az_window"):
        generate(tmp_path, az_window=(76, 50), overwrite=True)
    with pytest.warns(VelocityLimitWarning), pytest.raises(TrajectoryDynamicsError):
        generate(tmp_path, onsky_velocity=2.0, overwrite=True)
    assert before == {name: (tmp_path / name).read_bytes() for name in OUTPUTS}
    assert generate(tmp_path, overwrite=True, debug=True) == report
    assert before == {name: (tmp_path / name).read_bytes() for name in OUTPUTS}
    assert other.read_bytes() == b"keep"
    (tmp_path / "full_timeline.ecsv").write_text("stale patch timeline")
    assert generate(tmp_path, overwrite=True) == report
    assert {p.name for p in tmp_path.iterdir()} == {
        "schedule.ecsv", "fyst_trajectory.ecsv", "unrelated.h5",
    }
    assert other.read_bytes() == b"keep"


@pytest.mark.parametrize("rate", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_rate_creates_no_output(tmp_path, rate):
    folder = tmp_path / "output"
    with pytest.raises(ValueError, match="sample_rate_hz must be finite and positive"):
        generate(folder, sample_rate_hz=rate)
    assert not folder.exists()


@pytest.mark.parametrize("name", sorted(OUTPUTS | {"full_timeline.ecsv"}))
def test_iers_output_collision(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"keep")
    with pytest.raises(ValueError, match="Outputs must not overwrite the input IERS file"):
        generate(tmp_path, iers_file=path, overwrite=True)
    assert path.read_bytes() == b"keep"


def test_missing_iers_creates_no_output(tmp_path):
    folder = tmp_path / "output"
    with pytest.raises(FileNotFoundError, match="IERS file not found"):
        generate(folder, iers_file=tmp_path / "missing")
    assert not folder.exists()


@pytest.mark.parametrize("module,az_velocity", [(None, 1), ("IM1", 1), (None, 3)])
def test_window_schedule_replays_exported_samples(tmp_path, module, az_velocity):
    offset = get_primecam_offset(module) if module else None
    report = generate(tmp_path, duration_s=100, az_velocity=az_velocity, detector_offset=offset, sample_rate_hz=10)
    samples = QTable.read(tmp_path / "fyst_trajectory.ecsv")
    timeline = read_timeline(tmp_path / "schedule.ecsv")
    block, = timeline.blocks
    assert block.metadata["window_scan"]["az_window"] == [50, 76]
    (_, scan), = schedule_to_trajectories(timeline)
    trajectory = scan.trajectory
    absolute = get_absolute_times(trajectory)
    np.testing.assert_array_equal(trajectory.times, samples["block_time"].to_value(u.s))
    np.testing.assert_array_equal((absolute - timeline.start_time).sec, samples["time"].to_value(u.s))
    np.testing.assert_array_equal(absolute.unix, samples["unix_time"].to_value(u.s))
    np.testing.assert_array_equal(trajectory.az, samples["az"].to_value(u.deg))
    np.testing.assert_array_equal(trajectory.el, samples["el"].to_value(u.deg))
    np.testing.assert_array_equal(trajectory.scan_flag, samples["scan_flag"])
    assert report["first_sample_utc"] == absolute[0].utc.isot
    assert report["last_sample_utc"] == absolute[-1].utc.isot
    if az_velocity == 3:
        assert 0 < abs((block.t_stop - absolute[-1]).to_value(u.ms)) <= 0.5
