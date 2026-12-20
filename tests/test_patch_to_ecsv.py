"""Optional FYST contracts for YAML templates and the patch CLI."""

import os

for key in ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import sys

import numpy as np
import pytest

pytest.importorskip("fyst_trajectories", exc_type=ImportError)

import yaml
from astropy.table import QTable
from fyst_trajectories import get_fyst_site
from fyst_trajectories.overhead import ObservingPatch, OverheadModel

from fyst_to_toast.generate import science_only_overhead


@pytest.mark.parametrize("case,scan_type,timestep_index", [
    ("ces", "constant_el", 0), ("daisy", "daisy", -1), ("pong", "pong", -1),
])
def test_template_loads(quickstart, case, scan_type, timestep_index):
    path = quickstart.PATCH_DIR / f"{case}.yaml"
    patch = quickstart.example_patch(case)
    assert isinstance(patch, ObservingPatch)
    assert patch.scan_type == scan_type
    assert patch.scan_params["timestep"] == 0.1
    assert list(patch.scan_params)[timestep_index] == "timestep"
    assert patch == quickstart.load_patch(path)
    assert patch.az_velocity is None
    assert patch.onsky_velocity == {"ces": 0.75, "daisy": 0.3, "pong": 0.5}[case]
    if case == "daisy":
        # FYST's Orion Nebula example, with a box covering the full petal reach.
        assert (patch.ra_center, patch.dec_center) == (83.82, -5.39)
        assert (patch.width, patch.height) == (1.5, 1.5)
        assert patch.scan_params == {
            "radius": 0.5, "turn_radius": 0.2, "avoidance_radius": 0.0,
            "start_acceleration": 0.5, "timestep": 0.1,
        }


def test_window_template_loads(quickstart):
    from fyst_trajectories import get_primecam_offset

    patch = quickstart.load_patch(quickstart.PATCH_DIR / "ces_window.yaml")
    assert patch.scan_type == "constant_el"
    assert (patch.scan_params["az_min"], patch.scan_params["az_max"]) == (50, 76)
    # The Deep56 template targets the planned 280 GHz position at El 50.
    assert patch.detector_offset == get_primecam_offset("IM6")
    assert (patch.onsky_velocity, patch.az_velocity, patch.elevation) == (0.75, None, 50)


@pytest.mark.parametrize("case,seconds,counts", [
    # Pong fits seven and four complete 480 s cycles. Daisy uses the remaining time after slews.
    ("pong", "5280.000", [33601, 19201]),
    # Faster FYST 0.16 slews start Daisy 1.501 s earlier and allow 21 more samples.
    ("daisy", "5355.077", [36000, 17551]),
])
def test_orion_shortcuts_within_mount_limits(quickstart, tmp_path, monkeypatch, capsys, case, seconds, counts):
    monkeypatch.setattr(sys, "argv", ["patch-to-ecsv", case, "--output-dir", str(tmp_path)])
    quickstart.main()
    console = capsys.readouterr()
    assert console.err == ""
    assert console.out == f"complete | 2 science blocks | {seconds} s | {tmp_path}\n"
    samples = QTable.read(tmp_path / "fyst_trajectory.ecsv")
    generation = samples.meta["generation"]
    assert generation["start_utc"] == "2027-04-28T15:58:00.000"
    assert generation["duration_s"] == 5400
    assert samples["el"].value.max() < 60
    assert [b["samples"] for b in samples.meta["blocks"]] == counts
    limits = get_fyst_site().telescope_limits
    for block in samples.meta["blocks"]:
        # Differentiate inside each native block, never across the gap.
        part = samples[block["first"]:block["last"]]
        times = part["block_time"].value
        for axis, limit in [("az", limits.azimuth), ("el", limits.elevation)]:
            velocity = part[f"{axis}_velocity"].value
            np.testing.assert_allclose(velocity, np.gradient(part[axis].value, times),
                                       rtol=0, atol=1e-10)
            assert np.max(np.abs(velocity)) <= limit.max_velocity
            assert np.max(np.abs(np.gradient(velocity, times))) <= limit.max_acceleration


@pytest.fixture
def custom_patch_file(tmp_path):
    path = tmp_path / "small_field.yaml"
    path.write_text(
        "name: custom YAML Pong\nra_center: 185\ndec_center: -35\n"
        "width: 1.2\nheight: 1.0\nscan_type: pong\nonsky_velocity: 0.3\n"
        "scan_params:\n  spacing: 0.1\n  num_terms: 4\n"
        "  timestep: 0.25\n  angle: 15.0\n"
    )
    return path


@pytest.mark.parametrize("rate", [None, 5.0])
def test_cli_custom_yaml_completes(quickstart, custom_patch_file, tmp_path, monkeypatch, rate):
    folder = tmp_path / "generated"
    original = custom_patch_file.read_bytes()
    argv = [
        "patch-to-ecsv", "--patch-file", str(custom_patch_file),
        "--start", "2026-03-15T04:00:00", "--duration-s", "1800",
        "--output-dir", str(folder), "--debug",
    ]
    if rate is not None:
        argv.extend(["--sample-rate", str(rate)])
    monkeypatch.setattr(sys, "argv", argv)
    quickstart.main()
    report = json.loads((folder / "report.json").read_text())
    assert report["status"] == "complete"
    assert report["iers_auto_max_age"] is None
    assert report["case"] == "pong"
    assert report["patch_name"] == "custom YAML Pong"
    assert report["requested_sample_rate_hz"] == (4.0 if rate is None else rate)
    samples = QTable.read(folder / "fyst_trajectory.ecsv")
    assert samples.meta["case"] == "pong"
    assert len(samples) == report["total_science_samples"] > 0
    expected_step = 0.25 if rate is None else 1.0 / rate
    generation = samples.meta["generation"]
    assert generation["input_file"] == custom_patch_file.name
    assert generation["input_sha256"] == hashlib.sha256(original).hexdigest()
    assert generation["patch"]["scan_params"]["timestep"] == expected_step
    assert generation["requested_sample_rate_hz"] == report["requested_sample_rate_hz"]
    assert generation["module"] is None
    assert str(tmp_path) not in json.dumps(generation)
    assert all(block["requested_timestep_s"] == expected_step for block in samples.meta["blocks"])
    assert custom_patch_file.read_bytes() == original


@pytest.mark.parametrize("debug", [False, True])
def test_cli_no_science(quickstart, tmp_path, monkeypatch, debug):
    folder = tmp_path / "generated"
    argv = ["patch-to-ecsv", "ces", "--duration-s", "1", "--output-dir", str(folder)]
    if debug:
        argv.append("--debug")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    if debug:
        assert "saved full_timeline.ecsv" in str(error.value.code)
        assert {p.name for p in folder.iterdir()} == {"full_timeline.ecsv", "report.json"}
        assert json.loads((folder / "report.json").read_text())["status"] == "no_science"
    else:
        assert error.value.code == (
            "No science was scheduled. Use --debug to save full_timeline.ecsv and report.json."
        )
        assert not folder.exists()


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("speed,start,duration", [
    (1.0, "15:58", "360"), (0.88, "17:15", "720"),
], ids=["no-science", "partial"])
def test_cli_scheduler_refusals(quickstart, tmp_path, monkeypatch, capsys, speed, start, duration, debug):
    patch = yaml.safe_load((quickstart.PATCH_DIR / "pong.yaml").read_text())
    patch["onsky_velocity"] = speed
    path = tmp_path / "orion.yaml"
    path.write_text(yaml.safe_dump(patch))
    folder = tmp_path / "output"
    argv = ["patch-to-ecsv", "--patch-file", str(path), "--start", f"2027-04-28T{start}:00",
            "--duration-s", duration, "--output-dir", str(folder)]
    monkeypatch.setattr(sys, "argv", argv + (["--debug"] if debug else []))
    if speed == 1.0:
        with pytest.raises(SystemExit) as error:
            quickstart.main()
        message = str(error.value.code)
        assert "idle row" not in message and "usage:" not in message
        if debug:
            assert "unplannable: FYST could not build an executable scan, 30 s" in message
            assert str(folder / "report.json") in message
        else:
            assert message == (
                "No science scheduled: FYST refused the scans "
                "(axis_dynamics: an axis would exceed a Go TCS limit, 90 s; unplannable, 30 s).\n"
                "Lower onsky_velocity, Pong spacing or az_accel. Use --debug for the full timeline."
            )
        assert folder.exists() == debug
    else:
        quickstart.main()
        if not debug:
            summary, refusals = capsys.readouterr().out.splitlines()
            assert summary.startswith("complete | 1 science block")
            assert refusals == "FYST refused 150 s of scans: axis_dynamics (an axis would exceed a Go TCS limit)."
        assert (folder / "fyst_trajectory.ecsv").is_file()
    if debug:
        report = json.loads((folder / "report.json").read_text())
        rows = report["scheduler_refusals"]
        assert rows[0]["reason"] == "axis_dynamics"
        assert rows[0]["idle_rows"] == (3 if speed == 1.0 else 5)
        assert rows[0]["duration_s"] == (90 if speed == 1.0 else 150)
    else:
        assert not (folder / "report.json").exists()


def test_refusal_rounding_only_affects_display(tmp_path, capsys):
    from fyst_to_toast.cli._common import finish_generation

    refusal = {"reason": "new_label", "description": None, "idle_rows": 2, "duration_s": 31.625}
    report = {"status": "no_science", "scheduler_refusals": [refusal]}
    with pytest.raises(SystemExit) as error:
        finish_generation(report, tmp_path, debug=False)
    assert "(new_label, 32 s)" in str(error.value.code)
    report.update(status="complete", science_blocks=[{"start_s": 1, "stop_s": 2}])
    finish_generation(report, tmp_path, debug=False)
    assert capsys.readouterr().out.splitlines()[-1] == "FYST refused 32 s of scans: new_label."
    finish_generation(report, tmp_path, debug=True)
    saved = json.loads((tmp_path / "report.json").read_text())["scheduler_refusals"]
    assert saved[0]["duration_s"] == 31.625 and saved[0]["idle_rows"] == 2


def test_cli_default_summary_and_warnings(quickstart, custom_patch_file, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(custom_patch_file),
        "--start", "2026-03-15T04:00:00", "--duration-s", "1800", "--output-dir", str(folder),
    ])
    quickstart.main()
    console = capsys.readouterr()
    assert {p.name for p in folder.iterdir()} == {"schedule.ecsv", "fyst_trajectory.ecsv"}
    blocks = QTable.read(folder / "fyst_trajectory.ecsv").meta["blocks"]
    seconds = sum(b["stop_s"] - b["start_s"] for b in blocks)
    assert console.out == f"complete | 1 science block | {seconds:.3f} s | {folder}\n"
    assert "PointingWarning: High elevation" in console.err
    assert "AccelerationLimitWarning:" not in console.err
    assert len(console.err.splitlines()) == len(set(console.err.splitlines()))


def test_cli_reports_go_tcs_rate_limit(quickstart, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "ces", "--sample-rate", "25", "--output-dir", str(tmp_path),
    ])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr == (
        "patch-to-ecsv: error: patches whose sample interval is under the Go TCS /path minimum of 0.05 s: "
        "native CES (timestep 0.04 s)\n"
    )


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("key,value,quantity", [
    ("onsky_velocity", 2.0, "velocity"), ("az_accel", 5.0, "acceleration"),
])
def test_cli_reports_too_fast_ces(quickstart, tmp_path, monkeypatch, capsys, key, value, quantity, debug):
    data = yaml.safe_load((quickstart.PATCH_DIR / "ces.yaml").read_text())
    target = data["scan_params"] if key == "az_accel" else data
    target[key] = value
    path = tmp_path / "too_fast.yaml"
    path.write_text(yaml.safe_dump(data))
    folder = tmp_path / "generated"
    argv = [
        "patch-to-ecsv", "--patch-file", str(path), "--start", quickstart.DEFAULT_START["ces"],
        "--output-dir", str(folder),
    ]
    monkeypatch.setattr(sys, "argv", argv + (["--debug"] if debug else []))
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    prefix = "constant-elevation patches whose scan can never be run: " if debug else ""
    assert stderr.startswith(f"patch-to-ecsv: error: {prefix}{data['name']}: {key} {value}")
    assert f"Go TCS azimuth {quantity} limit" in stderr
    assert stderr.endswith(". Lower onsky_velocity or az_accel.\n")
    assert len(stderr.splitlines()) == 1
    assert not folder.exists()


@pytest.mark.parametrize("case", ["ces", "pong"])
def test_cli_patch_module(quickstart, tmp_path, monkeypatch, case):
    from dataclasses import asdict

    from fyst_trajectories import get_primecam_offset
    from fyst_trajectories.overhead import read_timeline

    path = tmp_path / f"{case}.yaml"
    # Enable the example bay exactly as a user would in the shipped template.
    path.write_text((quickstart.PATCH_DIR / path.name).read_text().replace("# module: IM6", "module: IM6"))
    patch = quickstart.load_patch(path)
    offset = get_primecam_offset("IM6")
    assert patch.detector_offset == offset
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(path), "--start", quickstart.DEFAULT_START[case],
        "--duration-s", "1800", "--output-dir", str(folder), "--debug",
    ])
    quickstart.main()
    report = json.loads((folder / "report.json").read_text())
    schedule = read_timeline(folder / "schedule.ecsv")
    assert report["detector_label"] == schedule.metadata["detector_label"] == "IM6"
    assert schedule.science_blocks
    for block in schedule.science_blocks:
        assert block.metadata["detector_offset"] == asdict(offset)
        if case == "ces":
            assert block.metadata["detector_elevation"] == patch.elevation
            assert block.elevation != patch.elevation
        else:
            assert "detector_elevation" not in block.metadata
    if case == "ces":
        samples = QTable.read(folder / "fyst_trajectory.ecsv")
        assert (samples["el"].value == schedule.science_blocks[0].elevation).all()


def test_cli_patch_midpoint(quickstart, tmp_path, monkeypatch):
    from fyst_trajectories.overhead import read_timeline

    path = tmp_path / "pong.yaml"
    path.write_text((quickstart.PATCH_DIR / path.name).read_text() + "module: [IM5, IM6]\n")
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(path), "--start", quickstart.DEFAULT_START["pong"],
        "--duration-s", "1800", "--output-dir", str(folder), "--debug",
    ])
    quickstart.main()
    report = json.loads((folder / "report.json").read_text())
    schedule = read_timeline(folder / "schedule.ecsv")
    assert report["detector_label"] == schedule.metadata["detector_label"] == "IM5+IM6"
    assert schedule.science_blocks[0].metadata["detector_offset"]["name"] == "PrimeCam-IM5+IM6"
    generation = QTable.read(folder / "fyst_trajectory.ecsv").meta["generation"]
    offset = schedule.science_blocks[0].metadata["detector_offset"]
    assert generation["patch"]["detector_offset"] == offset
    assert generation["module"] == {
        "label": "IM5+IM6", "name": "PrimeCam-IM5+IM6",
        "dx_arcmin": offset["dx"], "dy_arcmin": offset["dy"],
        "instrument_rotation_deg": offset["instrument_rotation"],
    }


@pytest.mark.parametrize("module", ["i6", "unknown-module"])
def test_cli_rejects_patch_module(quickstart, custom_patch_file, tmp_path, monkeypatch,
                                  capsys, module):
    from fyst_trajectories import get_primecam_offset

    with custom_patch_file.open("a") as stream:
        stream.write(f"module: {module}\n")
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(custom_patch_file),
        "--start", quickstart.DEFAULT_START["pong"], "--output-dir", str(folder),
    ])
    with pytest.raises(KeyError) as native:
        get_primecam_offset(module)
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    assert native.value.args[0] in capsys.readouterr().err
    assert not folder.exists()


def test_cli_propagates_other_generation_errors(quickstart, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("unrelated generation error")

    monkeypatch.setattr("fyst_to_toast.generate.generate_trajectory", fail)
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "ces", "--sample-rate", "25", "--output-dir", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="unrelated generation error"):
        quickstart.main()


@pytest.mark.parametrize("selection,message", [
    ([], "Exactly one of case or --patch-file"),
    (["ces", "--patch-file", "field.yaml"], "Exactly one of case or --patch-file"),
    (["--patch-file", "field.yaml"], "--start is required with --patch-file"),
])
def test_cli_requires_one_input_and_custom_start(quickstart, tmp_path, monkeypatch, capsys,
                                             selection, message):
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", ["patch-to-ecsv", *selection, "--output-dir", str(folder)])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.startswith("usage: patch-to-ecsv") and message in stderr
    assert not folder.exists()


@pytest.mark.parametrize("key", ["velocity", "az_velocity"])
def test_cli_rejects_non_sky_speed(quickstart, tmp_path, monkeypatch, capsys, key):
    data = yaml.safe_load((quickstart.PATCH_DIR / "ces.yaml").read_text())
    data[key] = data.pop("onsky_velocity")
    path = tmp_path / "patch.yaml"
    path.write_text(yaml.safe_dump(data))
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(path), "--start", quickstart.DEFAULT_START["ces"],
        "--output-dir", str(folder),
    ])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert stderr.startswith("usage: patch-to-ecsv")
    assert str(path) in stderr and repr(key) in stderr
    assert "onsky_velocity (on-sky deg/s)" in stderr
    assert not folder.exists()


@pytest.mark.parametrize("key,value", [
    ("unknown_field", 1), ("width", -1), ("scan_type", "unknown_pattern"),
    ("scan_params", {"bad_scan_key": 1}),
])
def test_cli_rejects_invalid_patch(quickstart, custom_patch_file, tmp_path, monkeypatch,
                                  capsys, key, value):
    data = yaml.safe_load(custom_patch_file.read_text())
    data[key] = value
    custom_patch_file.write_text(yaml.safe_dump(data, sort_keys=False))
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(custom_patch_file),
        "--start", "2026-03-15T04:00:00", "--output-dir", str(folder),
    ])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert str(custom_patch_file) in stderr
    assert ("bad_scan_key" if key == "scan_params" else key) in stderr
    assert not folder.exists()


@pytest.mark.parametrize("content", ["", "- a\n- b\n", "a scalar", "name: [broken"])
def test_cli_rejects_invalid_yaml(quickstart, tmp_path, monkeypatch, capsys, content):
    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        "patch-to-ecsv", "--patch-file", str(path),
        "--start", "2026-03-15T04:00:00", "--output-dir", str(folder),
    ])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    stderr = capsys.readouterr().err
    assert str(path) in stderr and "Cannot load patch" in stderr
    assert not folder.exists()


@pytest.mark.parametrize("custom,checkout", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize("with_calibrations", [False, True])
def test_cli_default_output_directory(
    quickstart, custom_patch_file, tmp_path, monkeypatch, custom, checkout, with_calibrations,
):
    # Capture the destination without writing into the repository's default output/.
    calls = []

    def capture(patch, output_dir, **kwargs):
        calls.append((patch, output_dir, kwargs))
        output_dir.mkdir(parents=True)
        return {"status": "complete", "science_blocks": [{"start_s": 30, "stop_s": 90}]}

    monkeypatch.setattr(quickstart, "REPO", tmp_path if checkout else None)
    if not checkout:
        monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("fyst_to_toast.generate.generate_trajectory", capture)
    selection = (["--patch-file", str(custom_patch_file), "--start", "2026-03-15T04:00:00"]
                 if custom else ["ces"])
    if with_calibrations:
        selection.append("--with-calibrations")
    monkeypatch.setattr(sys, "argv", ["patch-to-ecsv", *selection])
    quickstart.main()
    patch, folder, kwargs = calls[0]
    assert isinstance(patch, ObservingPatch)
    assert folder == tmp_path / "output/generated" / (custom_patch_file.stem if custom else "ces")
    assert kwargs["sample_rate_hz"] is None
    assert kwargs["debug"] is False
    assert kwargs["duration_s"] == 10800
    if with_calibrations:
        assert kwargs["overhead_model"] == OverheadModel()
    else:
        assert kwargs["overhead_model"] == science_only_overhead()
    if not custom:
        assert kwargs["start"].utc.isot == quickstart.DEFAULT_START["ces"] + ".000"
