# fyst-to-toast

Feed FYST telescope trajectories into TOAST simulations. FYST plans the scan and
generates per-sample motion; `SimFYST` turns those samples into TOAST Observations
without resampling.

```text
FYST scheduler ─► schedule.ecsv ────────────────────────────► TOAST SimGround (CES only)
               └► fyst_trajectory.ecsv ─► one H5 per block ─► SimFYST (CES, Daisy, Pong)
```

Experimental **0.5.0**, tested with TOAST 3.0.5 and FYST trajectories 0.15.0. Serial only
(no MPI); the included focalplanes are demonstrations.

## Installation

In a Python 3.10+ environment that already has TOAST (setuptools 77+), from a clone:

```bash
python -m pip install --no-deps --no-build-isolation -e .
python -m pip install "fyst-trajectories @ git+https://github.com/ccatobs/fyst-trajectories.git@v0.15.0"
export MPI_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # before importing NumPy/TOAST
```

The `fyst` extra includes FYST and PyYAML for trajectory generation. Reading H5 files
and running SimFYST do not require FYST. Refresh an existing editable install with
the first command above to register the CLI commands in the active environment.

## Quick start

```bash
export RUN_DIR=output/quickstart
patch-to-ecsv ces --output-dir "$RUN_DIR"           # or daisy, pong
save-trajectory-h5 "$RUN_DIR/fyst_trajectory.ecsv"  # writes $RUN_DIR/hdf5/
```

| Command | Equivalent module invocation | Purpose |
|---|---|---|
| `patch-to-ecsv` | `python -m fyst_to_toast.cli.patch_to_ecsv` | Schedule CES, Pong or Daisy with optional calibrations and Prime-Cam offsets |
| `window-ces-to-ecsv` | `python -m fyst_to_toast.cli.window_ces_to_ecsv` | Replay one observing-plan row at its own start time |
| `save-trajectory-h5` | `python -m fyst_to_toast.cli.save_trajectory_h5` | Write one TOAST H5 file per trajectory block |

The `ces`, `daisy` and `pong` shortcuts use templates in the source checkout.
With a wheel, use `patch-to-ecsv --patch-file PATH --start UTC`.

The CES examples scan at 0.75 deg/s on the sky at 50° elevation. Both Deep56
templates use IM6 as the example bay for the planned 280 GHz position.
`patch-to-ecsv daisy` tracks the Orion Nebula and `patch-to-ecsv pong` scans
Orion A field T. Both use a 90-minute window starting at 2027-04-28 15:58 UTC
to keep the boresight below 60°.

Both generators write `schedule.ecsv` and `fyst_trajectory.ecsv`. The H5 writer
saves one file per block and a `files.json` manifest for SimFYST. Each command
prints a one-line summary. FYST warnings remain visible on stderr.
Add `--debug` for detailed output, JSON reports and the full timeline for patches.
See [output files and overwrite rules](docs/usage.md#output-files).

## Documentation

- [Usage](docs/usage.md): patch YAML, options, Python API, loading the Observations, conventions, examples
- [Architecture](docs/architecture.md): contracts and limitations
- [TOAST issues](docs/toast_issues.md) met along the way

## Tests

```bash
python -m pytest -p no:cacheprovider
```

Tests that need FYST are skipped when it is not installed.

## License

[BSD-2-Clause](LICENSE). [sim_fyst.py](src/fyst_to_toast/sim_fyst.py) adapts parts of TOAST
SimGround ([BSD-2-Clause](LICENSES/TOAST-BSD-2-Clause.txt), [attribution](LICENSES/TOAST-AUTHORS.txt)).
