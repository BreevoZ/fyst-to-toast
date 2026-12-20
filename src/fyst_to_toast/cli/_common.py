"""Shared CLI setup and output. Keep module-level imports in the standard library."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import warnings


def configure_serial():
    """Run before importing NumPy, TOAST or FYST."""
    for key in ("MPI_DISABLE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"


def checkout_root():
    """Recognize the source layout relative to this module, independent of cwd."""
    src = Path(__file__).resolve().parents[2]
    root = src.parent
    if (src.name == "src" and (root / "pyproject.toml").is_file()
            and (root / "examples/patches").is_dir()):
        return root
    return None


def read_yaml_input(path):
    """Parse and hash the same bytes, retaining only the input basename."""
    import yaml

    raw = path.read_bytes()
    return yaml.safe_load(raw), (path.name, hashlib.sha256(raw).hexdigest())


@contextmanager
def generation_warnings(debug):
    """Wait for the result so a dynamics refusal can replace its duplicate warnings."""
    from fyst_to_toast.generate import is_dynamics_error, is_dynamics_warning, is_fyst_warning

    with warnings.catch_warnings():
        original = warnings.showwarning
        seen = set()
        pending = []

        def display(message, category, filename, lineno, file=None, line=None):
            if not is_fyst_warning(category):
                return original(message, category, filename, lineno, file, line)
            key = (category, str(message))
            if debug or key not in seen:
                seen.add(key)
                pending.append((message, category, filename, lineno, file, line))

        warnings.showwarning = display
        refused = False
        try:
            yield
        except ValueError as error:
            refused = is_dynamics_error(error)
            raise
        finally:
            for args in pending:
                message, category = args[:2]
                if refused and is_dynamics_warning(category):
                    continue
                if debug:
                    original(*args)
                else:
                    print(f"{category.__name__}: {message}", file=sys.stderr)


def runtime_error(parser, message):
    """Exit with code 2 without printing argument usage for a runtime refusal."""
    parser.exit(2, f"{parser.prog}: error: {message}\n")


def _no_science_message(refusals, folder, debug):
    if not refusals:
        if debug:
            return f"No science in this window; saved full_timeline.ecsv and {folder / 'report.json'}"
        return "No science was scheduled. Use --debug to save full_timeline.ecsv and report.json."

    reasons = []
    for i, item in enumerate(refusals):
        label = item["reason"]
        if (i == 0 or debug) and item["description"]:
            label += f": {item['description']}"
        reasons.append(f"{label}, {item['duration_s']:.0f} s")
    hint = ("Lower onsky_velocity, Pong spacing or az_accel."
            if any(item["reason"] == "axis_dynamics" for item in refusals)
            else "Check the observing time and scan geometry.")
    detail = (f"Saved full_timeline.ecsv and {folder / 'report.json'}."
              if debug else "Use --debug for the full timeline.")
    return f"No science scheduled: FYST refused the scans ({'; '.join(reasons)}).\n{hint} {detail}"


def finish_generation(report, folder, *, debug):
    """Print the CLI summary or save and display the full diagnostic report."""
    refusals = report.get("scheduler_refusals")
    if debug:
        from astropy.utils import iers

        report["iers_auto_max_age"] = iers.conf.auto_max_age
        text = json.dumps(report, indent=2)
        (folder / "report.json").write_text(text + "\n")
        if report["status"] != "no_science":
            print(text)
            print(f"Output: {folder}")
            return

    if report["status"] == "no_science":
        raise SystemExit(_no_science_message(refusals, folder, debug))
    blocks = report["science_blocks"]
    seconds = math.fsum(block["stop_s"] - block["start_s"] for block in blocks)
    print(f"{report['status']} | {len(blocks)} science block{'' if len(blocks) == 1 else 's'} "
          f"| {seconds:.3f} s | {folder}")
    if refusals:
        total = math.fsum(item["duration_s"] for item in refusals)
        reasons = [item["reason"] + (f" ({item['description']})" if item["description"] else "")
                   for item in refusals]
        print(f"FYST refused {total:.0f} s of scans: {'; '.join(reasons)}.")
