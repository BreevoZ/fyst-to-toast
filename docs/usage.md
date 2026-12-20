# Usage

Examples below use paths relative to the repository root. Each [command](../README.md#quick-start)
also runs as a Python module, e.g. `python -m fyst_to_toast.cli.patch_to_ecsv --help`.
The CLIs set `MPI_DISABLE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` before numerical
imports. Set these variables yourself for the Python API. Both generation commands use
Astropy's bundled IERS data offline. Use `--iers-file` to supply a local table.

Both generators default to `output/generated/<case or YAML stem>/` under the source
checkout for editable installs, or under the current directory for wheel installs.
Use `--output-dir` to choose another location.

## Output files

| Command | Default files | Extra files with `--debug` |
|---|---|---|
| `patch-to-ecsv` | `schedule.ecsv`, `fyst_trajectory.ecsv` | `full_timeline.ecsv`, `report.json` |
| `window-ces-to-ecsv` | `schedule.ecsv`, `fyst_trajectory.ecsv` | `report.json` |
| `save-trajectory-h5` | One `.h5` per block, `files.json` | `writer_report.json` |

On success each command prints a summary. The generators show status, block count,
total science seconds and output directory. The writer shows file and sample counts
and the directory. Each distinct FYST warning appears on stderr, with counts in
the report's `fyst_warnings` list. With `--debug`, the generators print the full
JSON report and the writer prints per-file details.

If FYST refuses some scans, `patch-to-ecsv` adds one line with the total time
in whole seconds and the reasons. Routine waits are omitted. For `axis_dynamics`,
lower `onsky_velocity`, adjust Pong spacing or lower `scan_params.az_accel`.

If FYST schedules no science, `patch-to-ecsv` includes any refusals in the error,
exits with status 1 and writes nothing by default. Add `--debug` to save the
full timeline and report. When present, `scheduler_refusals` gives the duration
and idle row count per reason. Several rows can be retries of one scan.

Even a lone diagnostic file blocks a new run. Use a fresh directory or
`--overwrite` to replace known outputs and remove stale diagnostics. Both generators
check all four generation filenames, including a previous patch's full timeline.
The writer checks its expected H5 names, manifest and writer report.

The Python functions `generate_trajectory` and `generate_window_ces` default to
`debug=False` and always return the full report dictionary. Use `debug=True` to save
diagnostics and `overwrite=True` to replace an earlier run.

## Inspecting a trajectory

You can read the site and scan settings from `fyst_trajectory.ecsv` alone.
For example, after generating the Pong shortcut in its default directory, run

```python
from astropy.table import QTable

samples = QTable.read("output/generated/pong/fyst_trajectory.ecsv")
print(samples["az"].unit, samples["az"].info.description)
meta = samples.meta
print(meta["site_name"], meta["site_lat"], meta["site_lon"], meta["site_alt"])
print(meta["generation"])
```

`generation` records the effective patch or window settings after any sample-rate
override. Its `module` is null for the boresight, or gives the label, name, offsets
in arcminutes and rotation in degrees for one bay or a midpoint. CLI runs include
the YAML basename and SHA-256 digest as `input_file` and `input_sha256`.

Keep `schedule.ecsv` for `save-trajectory-h5`. The writer checks its hash and
compares the site fields present in the trajectory. It also accepts older
trajectories without site or generation metadata.

Each ECSV column has a description. Read physical units from the column, the H5
dataset's `units` attribute or the SimFYST Observation's `shared_units` dictionary.

| ECSV column | ECSV unit | H5 and SimFYST shared fields (units) |
|---|---|---|
| `time`, `block_time` | s | `fyst_time`, `fyst_block_time` (s) |
| `unix_time` | s | `times` (s) |
| `az`, `el` | deg | `fyst_az`, `fyst_el` (deg) and `azimuth`, `elevation` (rad) |
| `az_velocity`, `el_velocity` | deg/s | `fyst_az_velocity`, `fyst_el_velocity` (deg/s) |
| `boresight_roll` | deg | `boresight_roll` (rad) |
| `scan_flag` | none | `fyst_scan_flag` (1), with derived TOAST `flags` (1) |
| `scan_index`, `subscan_index` | none | `scan_index`, `subscan_index` (1) |

`time` includes overhead and gaps since the timeline started. `block_time` follows
the native FYST block clock. `unix_time` gives the absolute UTC timestamp.
The writer and SimFYST accept older files with unit suffixes. They reject files
that contain both the old and new names for the same field.

## Scan speeds

Patch and window YAML both require `onsky_velocity` in deg/s. For CES, FYST
computes the mount azimuth rate as `onsky_velocity / cos(elevation)`. All three
CES templates use 0.75 deg/s at 50°. In the Deep56 examples, 50° refers to
IM6 (planned 280 GHz position). The boresight is at about 51.66°.

For Pong, `onsky_velocity` is the mean cruise speed. FYST's `PongScanConfig`
documents peaks about 9–18% higher with four or more Fourier terms. Daisy
holds the requested speed after its initial ramp.

Only Python callers can specify the CES mount rate directly. Pass exactly one
of `onsky_velocity` or `az_velocity` (deg/s) to `ObservingPatch` or `generate_window_ces`.

## Scheduled patches: `patch-to-ecsv`

FYST's scheduler decides when to observe. A patch is a YAML file of `ObservingPatch`
arguments plus an optional `module:`. The [templates](../examples/patches/) show
the YAML keys and defaults for each scan type.

| Template | Scan |
|---|---|
| [ces.yaml](../examples/patches/ces.yaml) | Crossing CES: FYST computes the azimuth range from the field |
| [ces_window.yaml](../examples/patches/ces_window.yaml) | Deep56 CES over a fixed azimuth window (`scan_params: {az_min, az_max}`) with IM6 |
| [pong.yaml](../examples/patches/pong.yaml) | Orion A field T rising, 0.5 deg/s on sky, 0.25° spacing |
| [daisy.yaml](../examples/patches/daisy.yaml) | FYST's Orion Nebula Daisy, 0.5° radius, 0.2° turn radius, 0.3 deg/s on sky |

The `daisy` and `pong` shortcuts start at 2027-04-28 15:58 UTC as Orion rises.
Both keep the boresight below 60° and produce two science blocks. Daisy scans
for 5355.077 s and Pong fits 11 full cycles (5280 s). To use the same window
with a copy of the YAML, run

```bash
cp examples/patches/pong.yaml my_patch.yaml
patch-to-ecsv --patch-file my_patch.yaml --start 2027-04-28T15:58:00 --duration-s 5400
```

- In a source checkout, use a shortcut (`ces`, `daisy`, `pong`) or supply your own YAML.
  Wheel installs require `--patch-file PATH --start UTC`. All custom patch files need
  `--start`. The default window is 5400 s for the `daisy` and `pong` shortcuts and
  10800 s for `ces` and all `--patch-file` inputs. Use `--duration-s` to override it.
- The CLI is science-only by default: calibration durations are 0, but slews and settle
  time remain. `--with-calibrations` uses FYST's default calibrations.
- Use `module: IM6` for one Prime-Cam bay (`IM0`..`IM6`) or `module: [IM5, IM6]` for
  the midpoint of exactly two distinct bays. FYST centres the scan there, and CES
  `elevation` applies to that point. The old ring labels `i1`..`i6` are refused.
- Sampling uses `scan_params.timestep` (0.1 s in the templates, FYST's default when unset);
  `--sample-rate HZ` overrides it. The scheduler accepts at most 20 Hz (Go TCS minimum
  interval 0.05 s).
- FYST uses Go TCS limits of 3.0 deg/s and 6.0 deg/s² in azimuth and 1.5 deg/s
  and 1.5 deg/s² in elevation. If a CES exceeds the azimuth speed or turnaround
  acceleration limit, `patch-to-ecsv` prints FYST's reason and exits with status 2.
  Lower `onsky_velocity` or `scan_params.az_accel` as indicated.

The Python API is `fyst_to_toast.generate.generate_trajectory`. It follows FYST:
`overhead_model=None` means FYST's default calibrations.

```python
from astropy.coordinates import solar_system_ephemeris
from astropy.utils import iers
from fyst_trajectories.overhead import ObservingPatch
from fyst_to_toast.generate import generate_trajectory, science_only_overhead
iers.conf.auto_download = False
patch = ObservingPatch(
    name="Orion A field T", ra_center=84.63, dec_center=-7.03,
    width=4.63, height=5.50, scan_type="pong", onsky_velocity=0.5,
    scan_params={"spacing": 0.25, "num_terms": 4, "angle": 0.0, "timestep": 0.1},
)
# Use the bundled IERS predictions offline, as the CLI does.
with iers.conf.set_temp("auto_max_age", None), solar_system_ephemeris.set("builtin"):
    report = generate_trajectory(patch, "output/my_patch", start="2027-04-28T15:58:00",
                                 duration_s=5400, overhead_model=science_only_overhead())
```

## Replaying a window: `window-ces-to-ecsv`

Reproduces one row of an observing plan (azimuth window, elevation, start, duration),
such as a line of the Prime-Cam season schedule. FYST's planner runs directly: no
scheduler, calibrations or wait for the field's pass.

```bash
export RUN_DIR=output/generated/deep56_e50_rising
window-ces-to-ecsv --window-file examples/windows/deep56_e50_rising.yaml \
    --start 2026-08-13T03:48:45.147 --duration-s 14400
save-trajectory-h5 "$RUN_DIR/fyst_trajectory.ecsv"
```

The [template](../examples/windows/deep56_e50_rising.yaml) requires `az_window`,
`elevation` and `onsky_velocity`. Optional keys are `az_accel`, `timestep`, `module` and `field`.
The CLI checks Go TCS speed and acceleration limits before splitting or writing.
The peak at a turnaround is `1.5 × az_accel`. A breach exits with status 2
and leaves outputs untouched. A high-elevation advisory alone allows export.

Use `module: IM6` for one bay or `module: [IM5, IM6]` for the midpoint of two distinct bays.
`field` only feeds FYST's drift warnings. `--max-block-s S` splits the scan into equal
consecutive blocks of at most S seconds, one H5 file and one TOAST Observation each.
The schedule records the scan, so FYST's `schedule_to_trajectories` rebuilds it sample
for sample.

## Loading the observations

`save-trajectory-h5` writes one H5 file per block and a `files.json` manifest
in `hdf5/` beside the trajectory unless you supply `--output-dir`.
`SimFYST` turns them into TOAST Observations without resampling.

```python
import os
from pathlib import Path
from astropy import units as u
from astropy.coordinates import solar_system_ephemeris
from astropy.table import QTable
from astropy.utils import iers
from toast import Data
from toast.instrument import GroundSite, Telescope
from toast.instrument_sim import fake_boresight_focalplane
from toast.mpi import Comm
from fyst_to_toast.sim_fyst import SimFYST

iers.conf.auto_download = False
run_dir = Path(os.environ["RUN_DIR"])
meta = QTable.read(run_dir / "schedule.ecsv").meta
site = GroundSite(meta["site_name"], meta["site_lat"],
                  meta["site_lon"], meta["site_alt"])
telescope = Telescope(
    "FYST-demo", site=site,
    focalplane=fake_boresight_focalplane(n_pix=1, sample_rate=10 * u.Hz),
)
data = Data(Comm(world=None))
try:
    with solar_system_ephemeris.set("builtin"):
        SimFYST(
            telescope=telescope,
            trajectory_files=[str(run_dir / "hdf5/files.json")],
        ).apply(data)
    print([(obs.name, obs.n_all_samples) for obs in data.obs])
    print(data.obs[0]["shared_units"])
    # Apply downstream TOAST operators here, before clearing the data.
finally:
    data.clear()
```

SimFYST checks `telescope.focalplane.sample_rate` against the stored H5 rate and the
timestamp rate with `sample_rate_rtol=1e-3` (FYST spreads samples evenly over each block,
so the measured rate differs slightly from the nominal one). It uses PyEphem for the
horizontal-to-equatorial transform by default (`use_ephem=True`). `weather="atacama"`
attaches a TOAST `SimWeather` to each block, as SimGround does.

| | Content of each Observation |
|---|---|
| Shared | `times`, `azimuth`, `elevation`, `boresight_azel`, `boresight_radec`, `position`, `velocity`, `flags`; original FYST arrays (`fyst_*`, scan/subscan indices) and `boresight_roll` |
| Flags | science 0, turnaround 4, unclassified/retune 1; the FYST enum stays in `fyst_scan_flag` |
| Intervals | `scanning`, `turnaround`, `fyst_invalid` and `throw` (half turn + scan + half turn). For left/right scans, see [AzimuthIntervals](architecture.md#flags-intervals-and-limitations). |
| Metadata | `scan_el`, `scan_min_el`, `scan_max_el`, `scan_min_az`, `scan_max_az` in SimGround's units; provenance |

## Conventions

- **Roll:** per sample, `boresight_roll = -nasmyth_sign * El`, with the port read from the
  FYST schedule. Since FYST 0.12.0, `boresight_angle` stores the TOAST roll, marked by
  `boresight_angle_convention: toast_roll`; `downstream_maps.py` preserves it and
  corrects older (<= 0.11) schedules for SimGround.
- **Clocking:** per module, in the focalplane detector quaternions as `Rz(-c) * Q_fp`, not in roll.
- **Time:** float64 Unix seconds, native samples and block boundaries; UTC strings use milliseconds.

## Examples and tools

| Example | Purpose |
|---|---|
| [simfyst_from_h5.py](../examples/simfyst_from_h5.py) | Load one H5 block and save the Observation |
| [pipeline_walkthrough.py](../examples/pipeline_walkthrough.py) | Step through generation, H5, loading and roll geometry, with a GIF. The default Daisy window is 6000 s to fit calibrations and two science blocks. |
| [downstream_maps.py](../examples/downstream_maps.py) | TOAST sky, noise and binned maps; `ces --compare-simground` compares with SimGround |

[Tools](../tools/README.md) browse ECSV/H5 files; [fixtures](../data/README.md) are small sample H5 files.
