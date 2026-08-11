"""Shared primitives used by more than one doctor-check domain module."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.doctor.signals import DoctorFinding as DoctorFinding

_EVENT_HISTORY_ACTIONABLE_WINDOW = timedelta(minutes=30)

DOCTOR_STATUS_RANK: dict[str, int] = {
    'SKIP': 0,
    'OK': 1,
    'INFO': 2,
    'WARN': 3,
    'FAIL': 4,
    'ACTIVATION': 5,
}
"""One fail-closed severity order shared by every composite check."""


def doctor_status_rank(status: str) -> int:
    """Return the canonical rank, rejecting an unknown status loudly."""
    try:
        return DOCTOR_STATUS_RANK[status]
    except KeyError as exc:
        raise ValueError(f'unknown doctor status: {status!r}') from exc


def coarse_age(seconds: float) -> str:
    """Format an elapsed duration with one shared minute/hour/day policy."""
    if seconds < 0:
        return 'unknown'
    if seconds < 3600:
        return f'{int(seconds // 60)}m'
    if seconds < 86400:
        return f'{int(seconds // 3600)}h'
    return f'{int(seconds // 86400)}d'


@dataclass(frozen=True, slots=True)
class WorkspaceTarget:
    """One root a workspace-scoped doctor check runs against.

    Doctor resolves its targets from the workspace registry (one target per
    registered workspace, labeled by display name) so verdicts never depend on
    the process working directory. A single unlabeled target carries the
    explicit ``--project-root`` override or the empty-registry first-run
    fallback (cwd), where per-row labeling would be noise.

    ``label`` is for humans and ``workspace_id`` is for routing; the two must
    not be conflated. Display names come from directory basenames, so they are
    neither unique nor unforgeable — only the registry's ``workspace_id`` can
    decide which root a repair is applied to.
    """

    root: Path
    label: str | None = None
    workspace_id: str | None = None


def _store_presence(config) -> tuple[str, str | None]:
    """Tri-state store presence for doctor gate sites —
    ``('present' | 'absent' | 'error', detail)``.

    Thin delegate over the shared probe ``daecore.paths.store_presence`` (one
    truth-set for every read-only surface). Doctor must diagnose, not
    provision: constructing a ``MemoryStore`` on a home with none lazily
    creates the encrypted store and seals key material, so a zero-state home
    would leave a *health check* having written state. A probe ``error`` is
    NOT absence — a permissions failure on a real store needs diagnosis, so
    the memory-store check FAILs with the detail and every other store-gated
    check SKIPs naming it (one diagnosis, never a pile-on of findings for a
    single root cause).
    """
    from daecore.paths import store_presence

    return store_presence(config)


def _store_on_disk(config) -> bool:
    """Bool convenience over :func:`_store_presence`: True only on
    ``present``. Gate sites that must react to probe errors use
    ``_store_presence`` directly."""
    return _store_presence(config)[0] == 'present'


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
ARG_CONFIG_PROJECT_ROOT: str = 'config_project_root'  # check takes (config, project_root)
# Check takes (targets,) — the full WorkspaceTarget sequence in one call —
# and returns a LIST of findings, stamping workspace labels itself. For
# checks that partition one pass into install-global and per-workspace
# rows (a per-target dispatch would re-derive the same user-scope facts
# once per workspace).
ARG_TARGETS: str = 'targets'

_VALID_ARG_KINDS: frozenset[str] = frozenset({
    ARG_NONE, ARG_CONFIG, ARG_PROJECT_ROOT, ARG_MEMORY_STATS, ARG_CONFIG_PROJECT_ROOT,
    ARG_TARGETS,
})
