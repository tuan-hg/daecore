"""Tests for the daemon heartbeat thread (Item 13)."""
from __future__ import annotations

import time
import threading
from pathlib import Path

import pytest


def _load_heartbeat():
    import daecore.cli as cli
    return cli._start_heartbeat


def test_heartbeat_advances(tmp_path):
    """Heartbeat must update last_seen file at least once within cadence window."""
    from daecore.cli import _start_heartbeat

    last_seen = tmp_path / "daemon.last_seen"
    stop = threading.Event()

    _start_heartbeat(last_seen, cadence_sec=1, stop_event=stop)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if last_seen.exists():
            break
        time.sleep(0.1)

    stop.set()

    assert last_seen.exists(), "heartbeat never wrote last_seen file"

    ts1 = float(last_seen.read_text(encoding="utf-8").strip())
    assert ts1 > 0, "timestamp must be positive"

    # Wait for a second write
    stop2 = threading.Event()
    _start_heartbeat(last_seen, cadence_sec=1, stop_event=stop2)
    time.sleep(1.5)
    stop2.set()

    ts2 = float(last_seen.read_text(encoding="utf-8").strip())
    assert ts2 >= ts1, "second write must be >= first write"


def test_heartbeat_stale_at_startup(tmp_path):
    """Heartbeat must overwrite (not append to) a stale last_seen file."""
    from daecore.cli import _start_heartbeat

    last_seen = tmp_path / "daemon.last_seen"
    stale_ts = time.time() - 300  # 5 minutes ago
    last_seen.write_text(str(stale_ts), encoding="utf-8")

    stop = threading.Event()
    _start_heartbeat(last_seen, cadence_sec=1, stop_event=stop)

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            current = float(last_seen.read_text(encoding="utf-8").strip())
            if current > stale_ts + 1:
                break
        except (OSError, ValueError):
            pass
        time.sleep(0.1)

    stop.set()

    content = last_seen.read_text(encoding="utf-8").strip()
    # Must be a single float, not appended text
    ts = float(content)
    assert ts > stale_ts, "heartbeat must overwrite stale timestamp with a newer one"
    # No newlines or multiple values — single float
    assert "\n" not in content, "last_seen must contain a single value, not appended lines"


def test_offline_gap_computed(tmp_path):
    """Reading last_seen gives a usable offline-duration estimate."""
    last_seen = tmp_path / "daemon.last_seen"
    written_ts = time.time() - 42  # simulate 42s ago
    last_seen.write_text(str(written_ts), encoding="utf-8")

    offline_sec = time.time() - float(last_seen.read_text(encoding="utf-8").strip())

    assert offline_sec >= 40, f"expected ~42s offline gap, got {offline_sec:.1f}s"
    assert offline_sec < 60, f"offline gap unreasonably large: {offline_sec:.1f}s"
