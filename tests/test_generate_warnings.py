"""FYST warning reports preserve caller filters and warning display."""

import os

for key in ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from collections import Counter
import json
import warnings

import pytest
from astropy.coordinates import solar_system_ephemeris
from astropy.utils import iers

pytest.importorskip("fyst_trajectories", exc_type=ImportError)

from fyst_trajectories.exceptions import (
    AccelerationLimitWarning, PointingWarning, VelocityLimitWarning,
)
from fyst_trajectories.overhead import ObservingPatch

from fyst_to_toast import generate


@pytest.fixture(autouse=True)
def offline_geometry():
    with iers.conf.set_temp("auto_download", False), solar_system_ephemeris.set("builtin"):
        yield


def _fast_pong(folder, *, debug=False):
    patch = ObservingPatch(
        name="fast small Pong", ra_center=185, dec_center=-35,
        width=1, height=1, scan_type="pong", onsky_velocity=0.4,
        scan_params={"spacing": 0.1, "num_terms": 4, "timestep": 0.1},
    )
    return generate.generate_trajectory(
        patch, folder, start="2026-03-15T04:00:00", duration_s=1800, debug=debug,
    )


def _high_window(folder, *, debug=False):
    # At 70 degrees the high-elevation advisory applies, but the mount rate
    # stays within limits, so the window still has a report and samples.
    return generate.generate_window_ces(
        folder, az_window=(50, 76), elevation=70, onsky_velocity=0.75,
        start="2026-08-13T03:48:45.147", duration_s=120, sample_rate_hz=10, debug=debug,
    )


def _fast_window(folder):
    # The 10 Hz position gradients peak at 6.5272 deg/s^2, above 6.0.
    # A caller's error filter raises during planning, before the export check.
    return generate.generate_window_ces(
        folder, az_window=(50, 76), elevation=50, onsky_velocity=0.75, az_accel=5.0,
        start="2026-08-13T03:48:45.147", duration_s=120, sample_rate_hz=10,
    )


WARNING_CASES = [
    pytest.param(_fast_pong, PointingWarning, id="pong"),
    pytest.param(_high_window, PointingWarning, id="high-window"),
]


@pytest.mark.parametrize("run,expected", WARNING_CASES)
@pytest.mark.parametrize("debug", [False, True])
def test_records_and_forwards_warnings(tmp_path, run, expected, debug):
    with warnings.catch_warnings(record=True) as displayed:
        warnings.simplefilter("always")
        report = run(tmp_path, debug=debug)
    assert report["status"] == "complete"
    counts = Counter(
        (item.category.__name__, str(item.message)) for item in displayed
        if issubclass(item.category, (AccelerationLimitWarning, VelocityLimitWarning, PointingWarning))
    )
    assert report["fyst_warnings"] == [
        {"category": category, "message": message, "count": count}
        for (category, message), count in counts.items()
    ]
    assert any(category == expected.__name__ and count > 0
               for (category, _), count in counts.items())
    if debug:
        assert json.loads((tmp_path / "report.json").read_text())["fyst_warnings"] == report["fyst_warnings"]
    else:
        assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("duration,status", [(1, "no_science"), (1800, "complete")])
def test_no_fyst_warnings_records_empty_list(tmp_path, quickstart, duration, status):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        report = generate.generate_trajectory(
            quickstart.example_patch("ces"), tmp_path,
            start=quickstart.DEFAULT_START["ces"], duration_s=duration, debug=True,
        )
    assert report["status"] == status
    assert report["fyst_warnings"] == []
    assert json.loads((tmp_path / "report.json").read_text())["fyst_warnings"] == []


@pytest.mark.parametrize("run,expected", [
    *WARNING_CASES, pytest.param(_fast_window, AccelerationLimitWarning, id="fast-window"),
])
def test_warning_error_filter_still_raises(tmp_path, run, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error", expected)
        original_handler = warnings.showwarning
        original_filters = warnings.filters[:]
        with pytest.raises(expected):
            run(tmp_path)
        assert warnings.showwarning is original_handler
        assert warnings.filters == original_filters


def test_cli_summary_deduplicates_display_but_counts_every_warning(capsys):
    from fyst_to_toast.cli._common import generation_warnings

    with warnings.catch_warnings(record=True) as other:
        warnings.simplefilter("always")
        handler = warnings.showwarning
        with generation_warnings(debug=False), generate._capture_fyst_warnings() as records:
            warnings.warn("high elevation", PointingWarning)
            warnings.warn("outside FYST", UserWarning)
            warnings.warn("high elevation", PointingWarning)
        assert warnings.showwarning is handler
    assert capsys.readouterr().err == "PointingWarning: high elevation\n"
    assert records == [{"category": "PointingWarning", "message": "high elevation", "count": 2}]
    assert [(item.category, str(item.message)) for item in other] == [(UserWarning, "outside FYST")]


def test_capture_preserves_custom_display_handler(monkeypatch):
    displayed = []

    def display(*args):
        displayed.append(args)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        monkeypatch.setattr(warnings, "showwarning", display)
        with generate._capture_fyst_warnings() as records:
            warnings.warn_explicit("limit", AccelerationLimitWarning, "source.py", 12)
            warnings.warn_explicit("other", UserWarning, "source.py", 34)
        assert warnings.showwarning is display
    assert records == [{"category": "AccelerationLimitWarning", "message": "limit", "count": 1}]
    assert [(str(message), *args) for message, *args in displayed] == [
        ("limit", AccelerationLimitWarning, "source.py", 12, None, None),
        ("other", UserWarning, "source.py", 34, None, None),
    ]


@pytest.mark.parametrize("action", ["always", "default", "ignore"])
@pytest.mark.parametrize("duration", [1, 1800])
def test_warning_counts_order_filters_and_non_fyst_passthrough(
    tmp_path, quickstart, monkeypatch, action, duration,
):
    schedule = generate.generate_observing_timeline
    reconstruct = generate.reconstruct_trajectories

    def schedule_with_warnings(*args):
        for _ in range(2):
            warnings.warn("repeated limit", AccelerationLimitWarning)
        warnings.warn("outside FYST", UserWarning)
        warnings.warn("second limit", VelocityLimitWarning)
        return schedule(*args)

    def reconstruct_with_warning(*args):
        warnings.warn("repeated limit", AccelerationLimitWarning)
        return reconstruct(*args)

    monkeypatch.setattr(generate, "generate_observing_timeline", schedule_with_warnings)
    monkeypatch.setattr(generate, "reconstruct_trajectories", reconstruct_with_warning)
    with warnings.catch_warnings(record=True) as displayed:
        warnings.simplefilter("always")
        warnings.simplefilter(action, AccelerationLimitWarning)
        original_handler = warnings.showwarning
        original_filters = warnings.filters[:]
        report = generate.generate_trajectory(
            quickstart.example_patch("ces"), tmp_path,
            start=quickstart.DEFAULT_START["ces"], duration_s=duration, debug=True,
        )
        assert warnings.showwarning is original_handler
        assert warnings.filters == original_filters
    expected = []
    if action != "ignore":
        count = (2 if action == "always" else 1) + (duration == 1800)
        expected.append({"category": "AccelerationLimitWarning", "message": "repeated limit", "count": count})
    expected.append({"category": "VelocityLimitWarning", "message": "second limit", "count": 1})
    assert report["status"] == ("no_science" if duration == 1 else "complete")
    assert report["fyst_warnings"] == expected
    assert json.loads((tmp_path / "report.json").read_text())["fyst_warnings"] == expected
    assert len(displayed) == sum(item["count"] for item in expected) + 1
    assert sum(item.category is UserWarning and str(item.message) == "outside FYST"
               for item in displayed) == 1
