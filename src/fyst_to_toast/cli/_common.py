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
    """Show each distinct FYST warning once on stderr outside debug mode."""
    if debug:
        yield
        return

    from fyst_to_toast.generate import is_fyst_warning

    with warnings.catch_warnings():
        original = warnings.showwarning
        seen = set()

        def display(message, category, filename, lineno, file=None, line=None):
            if not is_fyst_warning(category):
                return original(message, category, filename, lineno, file, line)
            key = (category, str(message))
            if key not in seen:
                seen.add(key)
                print(f"{category.__name__}: {message}", file=sys.stderr)

        warnings.showwarning = display
        yield


def finish_generation(report, folder, *, debug):
    """Print the CLI summary or save and display the full diagnostic report."""
    if debug:
        from astropy.utils import iers

        report["iers_auto_max_age"] = iers.conf.auto_max_age
        text = json.dumps(report, indent=2)
        (folder / "report.json").write_text(text + "\n")
        if report["status"] == "no_science":
            raise SystemExit(
                f"No science in this window; saved full_timeline.ecsv and {folder / 'report.json'}"
            )
        print(text)
        print(f"Output: {folder}")
        return

    if report["status"] == "no_science":
        raise SystemExit("No science was scheduled. Use --debug to save full_timeline.ecsv and report.json.")
    blocks = report["science_blocks"]
    seconds = math.fsum(block["stop_s"] - block["start_s"] for block in blocks)
    print(f"{report['status']} | {len(blocks)} science block{'' if len(blocks) == 1 else 's'} "
          f"| {seconds:.3f} s | {folder}")
