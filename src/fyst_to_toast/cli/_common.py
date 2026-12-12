"""Shared CLI setup. Keep imports here limited to the standard library."""

import os
from pathlib import Path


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
