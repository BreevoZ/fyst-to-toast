"""CES schedule replay and signed mount rates through the TOAST file boundary."""

import os

for key in ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import solar_system_ephemeris
from astropy.table import QTable
from astropy.utils import iers

pytest.importorskip("fyst_trajectories", exc_type=ImportError)

import yaml
from fyst_trajectories.overhead import read_timeline, schedule_to_trajectories
from toast import Data
from toast.instrument import GroundSite, Telescope
from toast.instrument_sim import fake_boresight_focalplane
from toast.mpi import Comm

from fyst_to_toast.cli import patch_to_ecsv, save_trajectory_h5, window_ces_to_ecsv
from fyst_to_toast.generate import build_trajectory_table, sha256
from fyst_to_toast.sim_fyst import SimFYST

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def offline_geometry():
    with (
        iers.conf.set_temp("auto_download", False),
        iers.conf.set_temp("auto_max_age", None),
        iers.conf.set_temp("iers_degraded_accuracy", "error"),
        solar_system_ephemeris.set("builtin"),
    ):
        yield


def _check_export(folder, samples, native, output, monkeypatch):
    """Compare every stage with the signed FYST array, including turnarounds."""
    assert samples["az_velocity"].unit == u.deg / u.s
    np.testing.assert_array_equal(samples["az_velocity"].value, native)
    monkeypatch.setattr(sys, "argv", [
        "save-trajectory-h5", str(folder / "fyst_trajectory.ecsv"), "--output-dir", str(output),
    ])
    save_trajectory_h5.main()
    name, = json.loads((output / "files.json").read_text())
    path = output / name
    meta = samples.meta
    with h5py.File(path, "r") as saved:
        rate = saved["shared/fyst_az_velocity"]
        assert rate.attrs["units"] == "deg/s"
        np.testing.assert_array_equal(rate[()], native)
        info = json.loads(saved["metadata/other"].attrs["trajectory_info"])
        assert info["generation"] == meta["generation"]

    site = GroundSite(meta["site_name"], meta["site_lat"], meta["site_lon"], meta["site_alt"])
    hz = 1 / meta["blocks"][0]["requested_timestep_s"]
    focalplane = fake_boresight_focalplane(n_pix=1, sample_rate=hz * u.Hz)
    telescope = Telescope("test", site=site, focalplane=focalplane)
    data = Data(Comm(world=None))
    try:
        SimFYST(telescope=telescope, trajectory_file=str(path)).apply(data)
        obs, = data.obs
        assert obs["shared_units"]["fyst_az_velocity"] == "deg/s"
        np.testing.assert_array_equal(obs.shared["fyst_az_velocity"].data, native)
        assert json.loads(obs["trajectory_info"])["generation"] == meta["generation"]
    finally:
        data.clear()


def test_legacy_ces_replay_and_generation(tmp_path, monkeypatch):
    """Unedited fyst-to-toast 0.5.0 / FYST 0.15.0 output from
    patch-to-ecsv ces --start 2026-08-02T01:44:00 --duration-s 210 --sample-rate 1
    """
    folder = ROOT / "data/legacy_ces"
    schedule = folder / "schedule.ecsv"
    samples = QTable.read(folder / "fyst_trajectory.ecsv")
    old_rate = samples.meta["generation"]["patch"]["velocity"]
    assert QTable.read(schedule)["velocity"][0] == old_rate == 1.1668
    assert samples.meta["source_schedule_sha256"] == sha256(schedule)
    timeline = read_timeline(schedule)
    pairs = schedule_to_trajectories(timeline)
    (block, scan), = pairs
    assert block.metadata["az_velocity"] == old_rate
    rebuilt = build_trajectory_table("ces", timeline, pairs, schedule)
    assert rebuilt.colnames == samples.colnames
    assert len(rebuilt) == len(samples) == 145
    for key in samples.colnames:
        assert rebuilt[key].unit == samples[key].unit
        assert rebuilt[key].dtype == samples[key].dtype
        np.testing.assert_array_equal(rebuilt[key], samples[key], err_msg=key)
    _check_export(folder, samples, scan.trajectory.az_vel, tmp_path / "h5", monkeypatch)


@pytest.mark.parametrize("cli,option,template,start,duration", [
    (patch_to_ecsv, "--patch-file", "patches/ces.yaml", "2026-08-02T01:44:00", "210"),
    (window_ces_to_ecsv, "--window-file", "windows/deep56_e50_rising.yaml", "2026-08-13T04:04:00", "120"),
], ids=["patch", "window"])
def test_yaml_onsky_to_simfyst_signed_az_velocity(tmp_path, monkeypatch, cli, option, template, start, duration):
    path = ROOT / "examples" / template
    config = yaml.safe_load(path.read_text())
    folder = tmp_path / "generated"
    monkeypatch.setattr(sys, "argv", [
        cli.__name__, option, str(path), "--start", start, "--duration-s", duration,
        "--output-dir", str(folder),
    ])
    cli.main()
    samples = QTable.read(folder / "fyst_trajectory.ecsv")
    assert samples.meta["generation"]["input_sha256"] == sha256(path)
    timeline = read_timeline(folder / "schedule.ecsv")
    (_, scan), = schedule_to_trajectories(timeline)
    assert scan.computed_params["onsky_velocity"] == config["onsky_velocity"]
    # Use the requested elevation (IM6 for the window), even when the boresight differs.
    rate = config["onsky_velocity"] / np.cos(np.deg2rad(config["elevation"]))
    assert scan.computed_params["az_velocity"] == pytest.approx(rate, rel=1e-13)
    native = scan.trajectory.az_vel
    np.testing.assert_allclose([native.min(), native.max()], [-rate, rate], rtol=1e-13)
    assert np.any(np.abs(native) < rate / 2)
    _check_export(folder, samples, native, tmp_path / "h5", monkeypatch)
