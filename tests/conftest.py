"""Shared access to the patch CLI and its YAML template loader."""

import pytest


@pytest.fixture(scope="session")
def quickstart():
    from fyst_to_toast.cli import patch_to_ecsv

    return patch_to_ecsv
