"""Shared primitives used by more than one doctor-check domain module."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.doctor.signals import DoctorFinding as DoctorFinding

_EVENT_HISTORY_ACTIONABLE_WINDOW = timedelta(minutes=30)


def _path_mtime_utc(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC)
    except OSError:
        return None


def _parse_event_datetime(value) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _is_current_actionable_event(
    row: dict,
    *,
    now: datetime | None = None,
    window: timedelta = _EVENT_HISTORY_ACTIONABLE_WINDOW,
) -> bool:
    """Return True when an event-log row is fresh enough for default doctor.

    Reindex events stamp ``ts`` rather than ``timestamp``; both are honored so a
    record ages by its own event time instead of the log file's mtime (which
    unrelated appends keep fresh). Missing or malformed timestamps fall back to
    the source file mtime — they stay visible when doctor cannot prove they are
    historical noise.
    """
    timestamp = _parse_event_datetime(row.get('timestamp') or row.get('ts'))
    current = now or datetime.now(UTC)
    if timestamp is None:
        fallback = row.get('_file_mtime')
        if isinstance(fallback, datetime):
            return fallback >= current - window
        fallback_timestamp = _parse_event_datetime(fallback)
        if fallback_timestamp is not None:
            return fallback_timestamp >= current - window
        return True
    return timestamp >= current - window


# Arg-kind constants. Each registry entry carries one so the orchestrator
# knows how to invoke its check without consulting a name-keyed if-else
# block (which used to drift from the registry when checks were added).
ARG_NONE: str = 'none'              # check takes no args
ARG_CONFIG: str = 'config'          # check takes (config,)
ARG_PROJECT_ROOT: str = 'project_root'  # check takes (project_root,)
ARG_MEMORY_STATS: str = 'memory_stats'  # check takes (memory_stats,) — precomputed by orchestrator

_VALID_ARG_KINDS: frozenset[str] = frozenset({
    ARG_NONE, ARG_CONFIG, ARG_PROJECT_ROOT, ARG_MEMORY_STATS,
})
