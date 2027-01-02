from __future__ import annotations

import pytest

from tests.sdk._plans import StandIn


@pytest.fixture
def relay(tmp_path):
    """A fake relay that answers as the test tells it to."""
    folder = tmp_path / 'relay'
    folder.mkdir()
    return StandIn(folder)
