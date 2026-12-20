# Architecture and data contracts

The implementation defines the contract in
[trajectory_h5.py](../src/fyst_to_toast/trajectory_h5.py) and
[sim_fyst.py](../src/fyst_to_toast/sim_fyst.py).

## Data flow and dependency boundary

```text
generate.py -> FYST scheduler or window planner -> schedule.ecsv
            -> FYST trajectory reconstruction -> fyst_trajectory.ecsv
save-trajectory-h5 -> native TOAST SaveHDF5 -> one H5 per block + files.json
SimFYST -> loader -> validated arrays -> caller Telescope -> TOAST Observations
```

Only [generate.py](../src/fyst_to_toast/generate.py) imports FYST within the runtime
package. The writer, loader, and SimFYST consume files without importing FYST;
examples and optional contract tests may import it directly.
Importing the [CLI modules](../src/fyst_to_toast/cli/) loads no NumPy, TOAST or FYST.
Each command's `main()` sets the serial environment before numerical imports and
configures offline IERS before coordinate transformations. Library callers configure
their own environment and IERS.

## Generation and ECSV

Generation requires FYST >= 0.16. Both YAML loaders accept only `onsky_velocity`
for scan speed (deg/s). For CES, FYST divides this speed by the cosine of the
requested elevation to obtain the mount azimuth rate. Python callers can supply
`az_velocity` instead in `ObservingPatch` or `generate_window_ces`.

Both `generate_trajectory` and `generate_window_ces` return a full report dictionary.
With the default `debug=False`, a successful scan produces only `schedule.ecsv` and
`fyst_trajectory.ecsv`. With `debug=True` (CLI `--debug`), both save `report.json`
and the patch generator also saves `full_timeline.ecsv`. Both check all four names
before writing. With `overwrite=True`, they clear only those names after planning,
so a previous run's diagnostics cannot survive a change of mode.

The generator supports CES, Daisy, and Pong. It calls the native FYST scheduler
with FYST's default overhead, then reconstructs science trajectories from the
written schedule. It preserves scan/subscan IDs, samples, and block boundaries.
`generate_trajectory(patch, output_dir, *, start, duration_s, sample_rate_hz=None,
overhead_model=None, detector_label=None, iers_file=None, overwrite=False, debug=False,
yaml_source=None)`
requires a FYST `ObservingPatch`, an Astropy
`Time` or UTC ISO start, and a scheduling duration including overhead.
`patch-to-ecsv` loads `ObservingPatch` arguments with `yaml.safe_load` from
`examples/patches/{ces,daisy,pong}.yaml` or a caller's `--patch-file PATH`.
Shortcuts require a source checkout, identified relative to the CLI module by
`pyproject.toml` and `examples/patches/`. Wheel users supply `--patch-file PATH`
and `--start UTC`. The CLI sets the reference starts and defaults to a 5400-second
window for the `daisy` and `pong` shortcuts and 10800 seconds otherwise. The YAML templates
set the scan parameters, including their 0.1-second timestep.
Invalid YAML or rejected constructor arguments produce a CLI error naming the file.
If the scheduler rejects a CES patch for exceeding a Go TCS azimuth speed or
turnaround acceleration limit, `patch-to-ecsv` reports the reason and exits with
status 2 before creating the output directory.
The library has no example inputs. If the scheduler finds no science, the library
returns a `no_science` report and the CLI exits with code 1. The default run writes
nothing. Debug mode saves just the full timeline and report.

For both complete and no-science runs, `generate_trajectory` adds
`scheduler_refusals` only when idle blocks carry refusal labels. Each entry
contains `reason`, `description`, `idle_rows` and `duration_s`. The bridge sums
actual block durations. A retry normally takes one 30 s tick, but a final idle
can cover the remaining window. Routine waits and unlabelled rows are excluded.
Unknown labels retain their raw text with a null description.

The Python API follows FYST: `overhead_model=None` uses FYST's default calibrations.
Pass `science_only_overhead()` to zero all six calibration durations while retaining
FYST's default settle time and min/max scan durations; slews and settling still consume time.
The CLI explicitly passes `science_only_overhead()` by default, or `OverheadModel()`
with `--with-calibrations`. Non-None values must be `OverheadModel` instances and
are validated before output is created. The report retains `overhead_model` and
adds `overhead_preset`: `science_only`, `fyst_default`, or `custom`, by model equality.
An optional finite, positive `sample_rate_hz` overrides the timestep on a copy of
the patch. Otherwise its `scan_params["timestep"]` is preserved, or FYST supplies
the default when unset. The CLI's `--sample-rate HZ` defaults to no override and
passes an explicit rate to the library without changing the YAML file.
The report records `patch_name`, `scan_type` and `requested_sample_rate_hz`
(the reciprocal of the requested timestep, or null when unspecified).
`fyst_warnings` lists FYST warnings that pass the caller's warning filters,
including in a `no_science` report. Entries contain `category`, `message` and
`count`, merging identical category/message pairs in first-seen order; none gives
`[]`. Warnings still use the caller's display handler, and error filters still raise.
The default generation CLIs display each distinct FYST warning once on stderr and
sum the science block durations for the summary. Debug mode keeps the standard
warning display and prints the JSON report and output directory.
The `case` label remains `ces`, `daisy` or `pong`, derived from `scan_type`
(`constant_el` maps to `ces`), preserving downstream H5 names. Other scan types
raise `ValueError`; non-patch inputs raise `TypeError`.

`window-ces-to-ecsv` calls `generate_window_ces`, which uses the window form of
`plan_constant_el_scan` without scheduler calibrations or slews. It writes one
`TimelineBlock.from_window_scan` block by default, or splits the scan with `--max-block-s`.
Before splitting or replacing outputs, the generator calls FYST's path-writer
check on the complete trajectory. It checks both axes using sampled positions,
commanded velocities and the `1.5 × az_accel` turnaround peak. A Go TCS breach
raises `TrajectoryDynamicsError` and the CLI exits with status 2. The decision
is independent of advisory warning filters.

The CLI requires `--window-file PATH`,
`--start UTC` and `--duration-s S`. The YAML mapping requires `az_window`, `elevation`
and `onsky_velocity`. Optional keys are `az_accel` (default 1.0), `timestep`, `module`
and `field`. Unknown/missing keys and invalid types fail before output is created.
`module` resolves FYST's offset and records `detector_label` in the report and
schedule header. `field` supplies exactly `ra_center`, `dec_center`, `width`,
`height` to `FieldRegion` for drift warnings. `--sample-rate HZ` overrides the YAML
timestep via the existing library API; omitting both retains FYST's default.
Both generation commands default to `output/generated/<case or YAML stem>/` under
the checkout root or, outside a checkout, the current directory. An explicit
`--output-dir` overrides this default.
The schedule records the scan for `schedule_to_trajectories`
to rebuild sample for sample. The trajectory ECSV holds the exported samples.
Both generation CLIs disable IERS downloads and set `auto_max_age=None` to allow
older bundled predictions, recording `iers_auto_max_age: null` in the report.
They retain `iers_degraded_accuracy="error"` and accept an offline `--iers-file`;
the library leaves IERS configuration to its caller.

The generator sets each column's Astropy `info.description` from
`trajectory_h5.ECSV_DESCRIPTIONS` and retains the native units.

| ECSV columns | Unit | Meaning |
|---|---|---|
| `time` | s | Elapsed time since timeline start, including overhead and gaps |
| `block_time` | s | Original FYST block-relative time |
| `unix_time` | s | Absolute UTC Unix time |
| `az`, `el` | deg | Mount azimuth and elevation |
| `az_velocity`, `el_velocity` | deg/s | Signed coordinate rates |
| `scan_flag` | none | Original FYST enum |
| `scan_index`, `subscan_index` | none | Original integer IDs |
| `boresight_roll` | deg | Per-sample float64 TOAST roll |

Metadata records `case`, `coordinate_frame`, `start_utc`, `generator`,
`source_schedule_sha256`, `time_note`, `blocks`, `roll_source`,
`roll_convention`, and `roll_nasmyth_port`.
Each block records IDs, half-open `first/last` array slices, sample count,
nominal start/stop, actual first/last sample times, and native/requested timesteps.
Absolute sample times retain their precision; generated UTC text uses milliseconds.

Both generators copy the schedule's `site_*` fields and `telescope_name` into the
trajectory header. `site_lat`, `site_lon` and `site_alt` retain their Astropy Quantities.
The site keys in `trajectory_h5.ECSV_SITE_KEYS` also cover the Nasmyth port, plate
scale, Sun settings and axis limits.

The `generation` mapping contains plain YAML values for the requested scan.

- Both paths record `start_utc`, `duration_s` and `module`. A module is null or
  contains `label`, `name`, `dx_arcmin`, `dy_arcmin` and `instrument_rotation_deg`.
- A patch stores all `ObservingPatch` fields under `patch` after the timestep override,
  plus `overhead_preset` and `requested_sample_rate_hz`.
- A window stores the report's `planner_inputs`, including `az_window`, `elevation`,
  `az_accel`, `timestep`, `sample_rate_hz` and optional `field`. Exactly one of
  `onsky_velocity` and `az_velocity` is set. The other is null. The bridge records
  both rates from FYST as `computed_onsky_velocity` and `computed_az_velocity`.
  Only a split scan records `max_block_s`.
- The CLIs pass `yaml_source=(filename, sha256)`. The header stores only the basename
  in `input_file` and the digest of the exact YAML bytes parsed in `input_sha256`.

Roll is `-nasmyth_sign * El`, excluding module clocking and parallactic rotation.
FYST 0.12.0 writes this TOAST roll per schedule row into `boresight_angle`, marked
by `boresight_angle_convention: toast_roll`. The example `downstream_maps.py`
preserves marked schedules and corrects older (<= 0.11) schedules for SimGround.
Per-row schedule roll does not replace per-sample roll for changing elevation.
The convention `toast_q0_rz_local_z_v1` is
`qa.from_lonlat_angles(-az, el, 0) * Rz(roll)`.
Clocking belongs in each module's detector quaternions as `Rz(-c) * Q_fp`.
An all-zero roll skips quaternion multiplication to preserve unrotated bytes.

The writer CLI checks the schedule hash, nonempty contiguous block coverage,
unique output names, and strictly increasing timestamps. Before writing anything,
it applies the loader's checks below to every block, so it never writes an H5 that
SimFYST would reject. It reads the site from the schedule and checks every site
key present in the trajectory for matching values and units before creating output.
Older trajectories can omit the site keys and `generation`. The writer does not
split blocks, fill gaps, or resample.

## H5 arrays and metadata

The writer uses native TOAST `SaveHDF5`, with one Observation per file named
`fyst_<case>_<scan:03d>_<subscan:03d>.h5`. Its five-detector focalplane is illustrative.
It saves no detector signal or detector flags (`detdata=[]`).
The CLI always writes `files.json` as a list of H5 basenames for SimFYST. By default,
it prints a single summary and keeps TOAST warnings visible. With `--debug` it also
writes `writer_report.json` and shows detailed progress. The writer checks for
an existing report in either mode and removes it on `--overwrite`.

After `SaveHDF5` closes each file, the writer sets the `units` attribute on
all 18 datasets in `/shared` from `trajectory_h5.SHARED_UNITS`. The string
`"1"` denotes dimensionless values.

| Shared arrays | `units` | Meaning |
|---|---|---|
| `times` | s | UTC Unix time |
| `azimuth`, `elevation` | rad | TOAST mount angles |
| `fyst_time`, `fyst_block_time` | s | Preserved timeline and block clocks |
| `fyst_az`, `fyst_el` | deg | Original FYST angles |
| `fyst_az_velocity`, `fyst_el_velocity` | deg/s | Original FYST rates |
| `fyst_scan_flag`, `scan_index`, `subscan_index` | 1 | Raw enum and IDs |
| `boresight_roll` | rad | Float64 roll, shape `(N,)` |
| `flags` | 1 | Derived uint8 TOAST bitmask |
| `boresight_azel`, `boresight_radec` | 1 | Quaternions, shape `(N, 4)` |
| `position`, `velocity` | km, km/s | TOAST site motion |

JSON `trajectory_info` records the input hash, case, start time, block, roll
source/convention, sample rate, and adapter policies.
When present, the ECSV `generation` mapping passes unchanged into each block's
`trajectory_info.generation`, including any legacy `velocity` value. On replay,
FYST reads the `velocity` column of older CES schedules as the mount azimuth rate.
The H5 writer and SimFYST copy the signed `az_velocity` samples as
`fyst_az_velocity` in deg/s without deriving rates from metadata.
`trajectory_info.sample_rate_hz` is `1 / block.native_timestep_s`, which may
differ slightly from the requested rate because FYST supplies the native grid.
JSON `shared_array_sha256` hashes each shared array's contiguous bytes.

Per-sample ECSV roll takes precedence; a nonzero `--roll-deg` alongside it is rejected.
Legacy ECSV without roll uses the CLI's scalar `--roll-deg` (default zero).
Legacy H5 without `boresight_roll` uses `trajectory_info.roll_deg`, converted to radians
and broadcast by the loader; source metadata is preserved.

## Validation

The ECSV reader and H5 loader use one alias table in `trajectory_h5.py` for
files written before 0.5.0. They reject simultaneous old and
new names for the same field. The loader checks source hashes under the original
dataset names. Writers and SimFYST expose only current names. Per-block metadata
keys such as `start_s` and all report keys retain their original spelling.

The loader uses native `LoadHDF5(detdata=[], force_serial=True)`, requiring one
Observation with at least two samples. It checks required arrays for finite,
one-dimensional, equal-length values; block sample count; valid metadata JSON;
and raw flags in `{0, 1, 2, 3}`. If a hash manifest exists, every loaded shared
array must have a matching hash.
Present per-sample roll must be float64, finite, length `N`, with the supported
convention and a nonempty source label.

Times must be float64 Unix seconds, strictly increase and follow a uniform clock. The maximum phase
residual against an endpoint-derived grid must be at most
`max(1e-9, 2 * max(spacing(abs(times))))` seconds.
The actual rate is `(N-1)/(times[-1]-times[0])`; the grid is only a check.
The loader returns owned copies of the 12 input arrays plus roll, then clears
temporary TOAST storage.

Like SimGround, SimFYST takes the nominal rate from
`telescope.focalplane.sample_rate.to_value(u.Hz)`. It checks that rate against both
`trajectory_info.sample_rate_hz` and the timestamp-derived actual rate, requiring
`abs(nominal-compared)/compared <= sample_rate_rtol` for each (default `1e-3`).
FYST spreads samples evenly over each block, so the measured rate can differ slightly
from the nominal one. Set `sample_rate_rtol=1e-6` for the old strict check.
The tolerance must be finite and nonnegative; invalid values raise `ValueError`
before loading or creating an Observation. A mismatch raises `RuntimeError`
with the file and both rates; malformed metadata and clocks still raise `ValueError`.
If the stored rate is absent, legacy files fall back to the timestamp-derived rate.
Both bundled H5 fixtures have a stored rate. `simfyst_info.rate_check` records the
timestamp comparison; `stored_rate_check` records the stored-rate comparison and
its `source` (`trajectory_info.sample_rate_hz` or `timestamps` for the fallback).
Both records contain `nominal_rate_hz`, the compared value as `actual_rate_hz`,
`relative_error`, and `rtol`. The caller and source sites must be within 1 mm in
Earth-centered Cartesian coordinates. These checks never alter input samples.

## SimFYST trajectory mode

Supply either `trajectory_file` for one H5 or `trajectory_files` for H5 paths
and/or JSON manifests. Manifest entries resolve relative to that manifest.
Lists reject duplicate paths, directories, glob patterns, and nested manifests.
Inputs must have unique Observation names and nonoverlapping sample time ranges.

All inputs are validated first, then sorted by their first sample time.
One Observation with the caller's telescope name, UID and focalplane is built per
native block. Construction is all-or-nothing: failure clears newly created
Observations and leaves `data.obs` empty.
The caller must provide empty Data, a GroundSite, and a nonempty focalplane,
with no MPI communicator and world/group sizes of one.

SimFYST preserves input arrays, recomputes geometry, and derives shared flags
and intervals. It initializes detector signal/flags for the caller's detectors.
TOAST shared arrays have no unit property. `obs["shared_units"]` maps the actual
shared output names to the unit strings above, including custom names and
observations loaded from older H5 files without unit attributes.
`trajectory_boresight_angle=None` uses input roll; a finite scalar angular Quantity
overrides it for all samples and records that choice.
`trajectory_info` and `source_shared_array_sha256` retain source provenance;
`simfyst_info` records current geometry settings, rate checks, roll, and classifications.
Multi-file input also records the original expanded input index.
With `weather` set, each block gets a copied site and a TOAST `SimWeather` at its
sample-time midpoint, with SimGround's name/file fallback, `realization`, `max_pwv`
and `median_weather` settings. That site is used for geometry and the observation
Telescope. `weather=None` preserves the caller site and any existing weather;
the caller Telescope and site are not modified. As in SimGround, `max_pwv` truncates
TOAST's process-wide weather tables, so later simulations in the same process inherit
the cap ([TOAST issue 1](toast_issues.md)).
SimFYST has no schedule-driven path: it raises `ValueError` without trajectory input,
and rejects unknown or removed SimGround parameters (schedule, scan rates, el_mod,
elnod, HWP, distribution, direction and Sun options) with `TypeError`.
Schedule-driven CES uses TOAST's native `SimGround`.

## Flags, intervals, and limitations

Default TOAST masks map science enum 1 to 0, turnaround enum 2 to 4, and
unclassified/retune enums 0/3 to 1; the turnaround mask is configurable.
The original enum is retained separately. SimFYST builds `scanning`, `turnaround`,
and `fyst_invalid` intervals from contiguous integer `[first,last)` spans.
`throw` runs between turnaround time midpoints: half turn + scan + half turn,
using TOAST's left-search time-to-sample conversion. Block edges and invalid samples
also cut throws; even truncated turnarounds are split at their observed midpoint,
retaining partial edge pieces. Throws partition scanning + turnaround without
overlap, including the final sample. The same rule applies to Daisy/Pong:
few or no flagged turns produce long throws, while frequent turns split them.
Midpoints follow flagged time spans and are not adjusted to sampled azimuth extrema.

SimFYST omits direction, elevation-nod and Sun intervals. Empty direction lists
can silently select no samples for the left/right split in TOAST's `GroundFilter`
or `FilterBin`. Missing names raise an error when the operator requests them.

For CES and other azimuth-dominated scans, run TOAST 3.0.5's `AzimuthIntervals`
after SimFYST to add `scan_leftright`, `scan_rightleft` and the corresponding
directional throws. Separate names and a flag copy preserve the original intervals
and flags. TOAST also recomputes `scan_min_az` and `scan_max_az`.

```python
from toast.ops import AzimuthIntervals, Copy
Copy(shared=[("flags", "az_flags")]).apply(data)
AzimuthIntervals(scanning_interval="az_scanning", turnaround_interval="az_turnaround",
                 throw_interval="az_throw", shared_flags="az_flags").apply(data)
```

Metadata uses science + turnaround samples (all samples if none are valid):
`scan_el` is mean elevation in deg for CES/Daisy/Pong; `scan_min_el`, `scan_max_el`,
`scan_min_az`, `scan_max_az` are extrema in rad. All five are scalar Quantities.
Azimuth is unwrapped before selection and retains the native branch, keeping
FilterBin phase consistent with the unchanged shared arrays.

SimFYST rejects detector filtering and MPI communicators.
Irregular clocks and MPI are unsupported.
Real focalplane geometry, module clocking, independent sky astrometry, and scan
dynamics are not validated by this adapter. FYST dynamics warnings require separate
assessment; successful file conversion is not a scan-feasibility check.
