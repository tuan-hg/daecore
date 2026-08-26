"""Daemon-aware pidfile fixtures for relay attachment tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore.daemon import pidfile as daemon_pidfile
from tests.scripts.mcp_relay._support import LOOPBACK

TOKEN = "attach-token-under-test"


def current_pidfile_document(**overrides) -> str:
    """Return one schema-current document exactly as the daemon writes it."""
    record = daemon_pidfile.running_record(
        pid=4321,
        host=LOOPBACK,
        port=7424,
        started_at=1_700_000_000.5,
        tool_timeout_sec=30.0,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=None,
        attach_token=TOKEN,
    )
    record.update(overrides)
    return json.dumps(record, indent=2, default=str)


def write_pidfile(home: Path, document: str) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "daemon.pid"
    path.write_text(document, encoding="utf-8")
    return path


__all__ = ["TOKEN", "current_pidfile_document", "write_pidfile"]
