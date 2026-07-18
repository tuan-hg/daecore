"""Authority harness for Archon domain tests that exercise canonical stores."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _archon_canonical_store_authority(canonical_store_authority):
    yield
