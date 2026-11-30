"""Transfer tests never touch the live daemon or the operator's home."""
from __future__ import annotations

import pytest

from tests.transfer._harness import TransferHomes


@pytest.fixture(autouse=True)
def _no_live_daemon(isolated_daemon_endpoint):
    """Every transfer test runs with the daemon endpoint reported down."""


@pytest.fixture(autouse=True)
def _offline_passage_geometry(offline_passage_geometry):
    """Keep transfer import tests off model staging."""
    return offline_passage_geometry


@pytest.fixture
def homes(tmp_path) -> TransferHomes:
    return TransferHomes(tmp_path)
