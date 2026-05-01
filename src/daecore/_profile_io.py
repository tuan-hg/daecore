"""Durable profile-line sink.

Phase 8b reframe (2026-05-09): stderr-only profile output doesn't survive
`/mcp` reconnect because the MCP subprocess stderr isn't captured anywhere
readable by Claude Code, and `/mcp` reconnect respawns daecore-mcp with the
parent's launch-time env (so a post-launch `DAECORE_PROFILE_RECALL=1` never
reaches the child).

This module gives the warmup and recall instrumentation a side channel that
captures every trace going forward — when the next 766s hang reproduces, the
LAST line in the log names the stage that completed before the stall, and
the absent next-stage line locates the hang.

Path resolution:
  * `DAECORE_PROFILE_LOG_PATH=<file>` — explicit override (tests redirect to
    a tempdir; persistent capture can redirect to a custom location).
  * Otherwise: `~/.daecore/profile.log` (the Daecore store dir, kept outside
    OneDrive to avoid sync-tax interference with file I/O).

Disable: `DAECORE_DISABLE_PROFILE_FILE=1`. The env-gated stderr path
(`DAECORE_PROFILE_RECALL=1` / `DAECORE_PROFILE_WARMUP=1`) is independent — if a
future investigation suspects file I/O itself, env-gated stderr remains a
clean control.

Bounding: handle-open-time rotation at 10MB to a single backup
(`profile.log.1`). No mid-write rotation — the diagnostic value lives in the
window since last rotation, not in indefinite retention.

Concurrency: a single module-level lock serialises writes through one held
file handle. The handle is opened lazily on first call and reused across
calls; if `DAECORE_PROFILE_LOG_PATH` changes between calls (test fixture
override) the handle is closed and reopened.

Best-effort: any `OSError` is swallowed silently and a permanent-failure
flag is set so the helper short-circuits on subsequent calls. Instrumentation
must never break the recall path.
"""
from __future__ import annotations

import os
import pathlib
import threading
import time
from typing import TextIO

_lock = threading.Lock()
_state: tuple[pathlib.Path, TextIO] | None = None
_failed = False


def _resolve_path() -> pathlib.Path | None:
    """Return the desired log path, or None if disabled."""
    if os.environ.get('DAECORE_DISABLE_PROFILE_FILE') == '1':
        return None
    custom = os.environ.get('DAECORE_PROFILE_LOG_PATH')
    if custom:
        return pathlib.Path(custom)
    return pathlib.Path.home() / '.daecore' / 'profile.log'


def profile_write(line: str) -> None:
    """Append `line` to the profile log with a UTC timestamp prefix.

    Format: `<YYYY-MM-DDTHH:MM:SSZ> <line>\\n`. The timestamp is the
    correlation key with `mcp-logs-daecore/*.jsonl`; tail the file during a
    suspected hang and the line printed last is the stage that completed
    before the stall.
    """
    global _state, _failed
    if _failed:
        return
    desired = _resolve_path()
    if desired is None:
        return
    try:
        with _lock:
            if _state is None or _state[0] != desired:
                # First call, or path changed (test fixture override).
                if _state is not None:
                    try:
                        _state[1].close()
                    except OSError:
                        pass
                    _state = None
                desired.parent.mkdir(parents=True, exist_ok=True)
                # Rotate at handle-open time only — keeps the hot path free
                # of stat/rename calls.
                if desired.exists() and desired.stat().st_size > 10 * 1024 * 1024:
                    backup = desired.with_name(desired.name + '.1')
                    try:
                        if backup.exists():
                            backup.unlink()
                        desired.rename(backup)
                    except OSError:
                        pass
                # Line-buffered (`buffering=1`) — every `\n` flushes, so the
                # last write before a hang lands on disk.
                fh = desired.open('a', encoding='utf-8', buffering=1)
                _state = (desired, fh)
            ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            _state[1].write(f'{ts} {line}\n')
    except OSError:
        # Permission denied, full disk, etc. Cache the failure so the
        # remaining ~12 stages of this recall don't each try-and-fail.
        _failed = True


def _reset_for_tests() -> None:
    """Test-only: drop cached handle so a fresh `DAECORE_PROFILE_LOG_PATH`
    re-resolves cleanly between test cases. Also clears the permanent-failure
    flag so a one-off OSError in one test doesn't poison subsequent tests.
    """
    global _state, _failed
    with _lock:
        if _state is not None:
            try:
                _state[1].close()
            except OSError:
                pass
            _state = None
        _failed = False
