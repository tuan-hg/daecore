"""Daecore lifecycle: enable/disable sentinel + status reporting.

Phase 2a step 5 of `docs/daecore/2026-05-14-daecore-fresh-install-parity.md`.
Decision D8=A: durable, sentinel-file mechanism — survives shell reboot,
new sessions, and toolchain restarts.

Two scopes:

- `user` — sentinel at `$DAECORE_HOME/disabled` (or `~/.daecore/disabled` if
  the env var is unset). Silences every Daecore hook + the MCP stdio
  server across every project for this user.
- `project` — sentinel at `<project_root>/.daecore/disabled`. Silences
  only inside that project. Composed with user scope: hooks/MCP go
  quiet when EITHER sentinel exists.

The memory store at `$DAECORE_HOME/memory/` is never touched by these
operations — disable is a host-integration toggle, not a memory wipe.
That's `daecore uninstall --purge-memory` territory.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Literal

Scope = Literal['user', 'project']
ScopeOrAll = Literal['user', 'project', 'all']


_SENTINEL_FILENAME = 'disabled'


def user_daecore_home() -> Path:
    """Resolve the user-scope Daecore home dir.

    Honors `$DAECORE_HOME` so users that relocated their memory store
    (e.g. off a cloud-sync mount) keep a single source of truth. Falls
    back to `~/.daecore/` per Daecore convention.
    """
    override = os.environ.get('DAECORE_HOME')
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / '.daecore').resolve()


def project_daecore_dir(project_root: Path) -> Path:
    return (project_root / '.daecore').resolve()


def sentinel_path(scope: Scope, project_root: Path | None = None) -> Path:
    """Path to the disable sentinel for a single scope."""
    if scope == 'user':
        return user_daecore_home() / _SENTINEL_FILENAME
    if scope == 'project':
        if project_root is None:
            raise ValueError("project scope requires project_root")
        return project_daecore_dir(project_root) / _SENTINEL_FILENAME
    raise ValueError(f"unknown scope: {scope!r}")


def is_disabled(*, scope: Scope, project_root: Path | None = None) -> bool:
    """Return True if the named scope's sentinel is present."""
    try:
        return sentinel_path(scope, project_root).exists()
    except OSError:
        return False


def is_disabled_any(*, project_root: Path | None = None) -> bool:
    """Composition rule for hook + MCP gates.

    Daecore stays quiet when EITHER user-scope OR project-scope is
    disabled. The hook/server code path calls this once at the top.
    """
    if is_disabled(scope='user'):
        return True
    if project_root is not None and is_disabled(scope='project', project_root=project_root):
        return True
    return False


@dataclass
class SentinelResult:
    """Single-scope outcome of a disable/enable call."""

    scope: Scope
    target_path: Path
    status: Literal['created', 'removed', 'noop', 'dry-run-create', 'dry-run-remove', 'error']
    detail: str = ''


@dataclass
class StatusReport:
    """Output of `daecore status`."""

    user_disabled: bool
    user_sentinel: Path
    project_disabled: bool | None  # None when no project scope was queried
    project_sentinel: Path | None
    daecore_home: Path
    memory_store_present: bool
    notes: list[str] = field(default_factory=list)


def _resolve_scopes(scope: ScopeOrAll) -> list[Scope]:
    if scope == 'all':
        return ['user', 'project']
    if scope in ('user', 'project'):
        return [scope]  # type: ignore[list-item]
    raise ValueError(f"invalid scope: {scope!r}")


def _sentinel_body(reason: str | None) -> str:
    payload = {
        'disabled_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'reason': reason or '',
        '_daecore_owned': 'lifecycle.disable-sentinel@1',
    }
    return json.dumps(payload, indent=2) + '\n'


def disable(
    *,
    scope: ScopeOrAll,
    project_root: Path | None = None,
    reason: str | None = None,
    dry_run: bool = False,
) -> list[SentinelResult]:
    """Create the disable sentinel for the requested scope(s).

    Idempotent: a second disable on the same scope is a `noop`.
    project_root is required when scope includes `project` or `all`.
    """
    results: list[SentinelResult] = []
    scopes = _resolve_scopes(scope)

    for sc in scopes:
        if sc == 'project' and project_root is None:
            # Skip silently when scope='all' but the caller had no
            # project context to offer. `daecore disable --scope user`
            # is the normal path for non-repo invocations.
            continue
        target = sentinel_path(sc, project_root)
        if target.exists():
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='noop',
                    detail='sentinel already present',
                )
            )
            continue

        if dry_run:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='dry-run-create',
                    detail='would create sentinel',
                )
            )
            continue

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_sentinel_body(reason), encoding='utf-8')
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='created',
                    detail='sentinel written',
                )
            )
        except OSError as exc:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='error',
                    detail=f'OSError: {exc}',
                )
            )
    return results


def enable(
    *,
    scope: ScopeOrAll,
    project_root: Path | None = None,
    dry_run: bool = False,
) -> list[SentinelResult]:
    """Remove the disable sentinel for the requested scope(s).

    Idempotent: enabling an already-enabled scope is a `noop`.
    """
    results: list[SentinelResult] = []
    scopes = _resolve_scopes(scope)

    for sc in scopes:
        if sc == 'project' and project_root is None:
            continue
        target = sentinel_path(sc, project_root)
        if not target.exists():
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='noop',
                    detail='no sentinel present',
                )
            )
            continue

        if dry_run:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='dry-run-remove',
                    detail='would remove sentinel',
                )
            )
            continue

        try:
            target.unlink()
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='removed',
                    detail='sentinel removed',
                )
            )
        except OSError as exc:
            results.append(
                SentinelResult(
                    scope=sc,
                    target_path=target,
                    status='error',
                    detail=f'OSError: {exc}',
                )
            )
    return results


def status(
    *,
    project_root: Path | None = None,
) -> StatusReport:
    """Build a status snapshot for `daecore status`.

    When `project_root` is None, the project-scope fields are None and
    only user-scope state is reported.
    """
    home = user_daecore_home()
    user_sentinel = home / _SENTINEL_FILENAME
    user_off = user_sentinel.exists()

    project_off: bool | None = None
    project_sentinel: Path | None = None
    notes: list[str] = []
    if project_root is not None:
        project_sentinel = project_daecore_dir(project_root) / _SENTINEL_FILENAME
        project_off = project_sentinel.exists()

    memory_dir = home / 'memory'
    memory_present = memory_dir.is_dir() and any(memory_dir.glob('*.jsonl'))

    if user_off and project_off:
        notes.append('Daecore is disabled in BOTH user and project scope.')
    elif user_off:
        notes.append(
            'Daecore is disabled user-wide. Hooks + MCP server stay quiet '
            'in every project. Run `daecore enable --scope user` to restore.'
        )
    elif project_off:
        notes.append(
            'Daecore is disabled in this project only. Hooks + MCP server '
            'stay quiet here; other projects unaffected. Run '
            '`daecore enable --scope project` to restore.'
        )
    if not memory_present:
        notes.append(
            'No memory store at '
            f'{memory_dir}. First `daecore remember` will create it.'
        )

    return StatusReport(
        user_disabled=user_off,
        user_sentinel=user_sentinel,
        project_disabled=project_off,
        project_sentinel=project_sentinel,
        daecore_home=home,
        memory_store_present=memory_present,
        notes=notes,
    )


__all__ = [
    'Scope',
    'ScopeOrAll',
    'SentinelResult',
    'StatusReport',
    'user_daecore_home',
    'project_daecore_dir',
    'sentinel_path',
    'is_disabled',
    'is_disabled_any',
    'disable',
    'enable',
    'status',
]
