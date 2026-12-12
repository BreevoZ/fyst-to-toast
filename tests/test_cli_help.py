"""CLI imports, checkout detection and copy-pasteable help examples."""

from pathlib import Path
import subprocess
import sys

import pytest

from fyst_to_toast.cli import _common


@pytest.mark.parametrize("module,example", [
    ("patch_to_ecsv", "  patch-to-ecsv ces --sample-rate 5\n"),
    ("window_ces_to_ecsv", "      --window-file examples/windows/deep56_e50_rising.yaml \\\n"),
    ("save_trajectory_h5", "  save-trajectory-h5 output/generated/ces/fyst_trajectory.ecsv\n"),
])
def test_cli_help(module, example):
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", f"fyst_to_toast.cli.{module}", "--help"],
        cwd=repo, text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert f"usage: {module.replace('_', '-')}" in result.stdout
    assert "\nExamples (from the repository root" in result.stdout
    assert example in result.stdout


@pytest.mark.parametrize("module", ["patch_to_ecsv", "window_ces_to_ecsv", "save_trajectory_h5"])
def test_cli_import_is_light(module):
    code = f"""
import os, sys
keys = ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
before = [os.environ.get(key) for key in keys]
import fyst_to_toast.cli.{module}
assert before == [os.environ.get(key) for key in keys]
assert not {{"numpy", "toast", "fyst_trajectories"}}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_checkout_requires_both_markers(tmp_path, monkeypatch):
    module = tmp_path / "src/fyst_to_toast/cli/_common.py"
    monkeypatch.setattr(_common, "__file__", str(module))
    project = tmp_path / "pyproject.toml"
    project.touch()
    assert _common.checkout_root() is None
    (tmp_path / "examples/patches").mkdir(parents=True)
    assert _common.checkout_root() == tmp_path
    project.unlink()
    assert _common.checkout_root() is None


def test_shortcuts_require_checkout(quickstart, monkeypatch, capsys):
    monkeypatch.setattr(quickstart, "PATCH_DIR", None)
    monkeypatch.setattr(sys, "argv", ["patch-to-ecsv", "pong"])
    with pytest.raises(SystemExit) as error:
        quickstart.main()
    assert error.value.code == 2
    assert "Use --patch-file PATH and --start UTC" in capsys.readouterr().err
