"""Transfer tests never touch the live daemon or the operator's home."""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolated_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )
