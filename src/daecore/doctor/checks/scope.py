"""Workspace-scope and audit-rate doctor checks."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from daecore.doctor.checks._common import (
    DoctorFinding,
    _is_current_actionable_event,
    _parse_event_datetime,
    _path_mtime_utc,
    _store_presence,
)


def _scope_state_path() -> Path:
    """Path to the scope-mode state file used for first-transition gating."""
    from daecore.paths import home
    return home() / 'scope_state.json'


def _load_scope_state() -> dict:
    p = _scope_state_path()
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return {}


def _save_scope_state(state: dict) -> None:
    p = _scope_state_path()
    payload = json.dumps(state).encode('utf-8')
    try:
        if p.read_bytes() == payload:
            return
    except FileNotFoundError:
        pass
    except OSError:
        return
    try:
        from daecore._atomic_file import atomic_write_bytes

        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(p, payload)
    except OSError:
        pass


def _check_scope_default(config) -> DoctorFinding:
    """Surface ``scope_default_auto_flipped_to_strict`` on first strict transition.

    Fires INFO exactly once: when the current mode is strict + auto-detected
    AND the prior persisted mode was relaxed (or absent). Subsequent runs in
    steady-state strict return OK without noise.
    """
    scope = getattr(config, 'scope', None)
    if scope is None:
        return DoctorFinding('scope-default', 'SKIP', 'no scope config')
    # No store yet: nothing to latch, and doctor must not write state into a
    # zero-state home. Latching starts with the store — the relaxed baseline
    # persists on the first run after it exists, so the one-shot transition
    # INFO still fires for real installs. A probe ERROR skips too, but names
    # the failure (the memory-store check owns the FAIL for it).
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'scope-default', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding('scope-default', 'SKIP', 'no memory store yet')
    mode = getattr(scope, 'mode', 'relaxed')
    auto = getattr(scope, '_auto_detected', False)

    state = _load_scope_state()
    prior_mode = state.get('mode')

    # Persist current mode for next run.
    _save_scope_state({'mode': mode})

    # Fire INFO only on the first relaxed → strict transition (an explicit
    # operator opt-in; auto-detect never chooses strict).
    if mode == 'strict' and prior_mode == 'relaxed':
        return DoctorFinding(
            'scope-default',
            'INFO',
            'scope mode flipped to strict: memory recall now contains to '
            'records attributed to the active workspace only. '
            'Override with [scope] mode = "relaxed" or "all" in daecore.toml.',
        )
    return DoctorFinding('scope-default', 'OK', f'scope.mode={mode} (auto_detected={auto})')


def _workspace_chunk_counts(workspace_ids: list[str]) -> dict[str, int] | None:
    """Per-workspace chunk counts from the global index, or None when unreadable.

    Read-only evidence probe: never creates or mutates the index. A missing
    index (fresh install, pre-refresh) reads as zero everywhere rather than
    an error.
    """
    from daecore.paths import home as _home

    try:
        from daecore import storage
        from daecore.storage.index_generations import resolve_index_path

        idx = resolve_index_path(_home() / 'index.db')
        if not idx.exists():
            return dict.fromkeys(workspace_ids, 0)
        conn = storage.open_db_readonly(idx)
        try:
            counts = dict.fromkeys(workspace_ids, 0)
            for ws_id, n in conn.execute(
                'SELECT workspace_id, COUNT(*) FROM chunks '
                'WHERE workspace_id IS NOT NULL GROUP BY workspace_id'
            ).fetchall():
                if ws_id in counts:
                    counts[ws_id] = int(n)
            return counts
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 — enrichment only; posture still reports
        return None


def _check_workspace_registry(config) -> DoctorFinding:
    """Registry-driven workspace posture: every registered root exists and
    is absorbed into the shared index.

    Doctor's workspace-scoped checks iterate the registry rather than the
    process cwd, so this check owns the registry's own health: a malformed
    registry, a registered root that no longer exists on disk, or a
    registered workspace with zero absorbed chunks each surface here. An
    unregistered cwd is a non-blocking orientation note only — it never
    changes the exit code.
    """
    from pathlib import Path as _Path

    from daecore.workspace import registry as _registry

    try:
        reg = _registry.load_registry()
    except ValueError as exc:
        return DoctorFinding(
            'workspace-registry', 'WARN',
            f'workspace registry is not loadable: {exc} — doctor fell back to '
            'the current directory for workspace-scoped checks. Repair '
            '~/.daecore/config.toml or re-run `daecore absorb`.',
        )

    # Orientation note when the process cwd is not a registered workspace.
    # Identity derivation can fail on exotic dirs; the note is best-effort.
    cwd_note = ''
    try:
        from daecore.workspace.identity import identify_workspace

        ident = identify_workspace(_Path(config.repo_root))
        if reg.get(ident.workspace_id) is None:
            cwd_note = (
                f' (note: the current directory {config.repo_root} is not a '
                'registered workspace; run `daecore absorb` there to register '
                'it — findings reflect the registered workspaces)'
            )
    except Exception:  # noqa: BLE001
        pass

    if not reg.workspaces:
        return DoctorFinding(
            'workspace-registry', 'INFO',
            'no workspaces registered — run `daecore absorb` from a repository '
            'to register it; workspace-scoped checks used the current '
            'directory' + cwd_note,
        )

    missing_roots: list[str] = []
    unabsorbed: list[str] = []
    healthy: list[str] = []
    counts = _workspace_chunk_counts([e.workspace_id for e in reg.workspaces])
    for entry in reg.workspaces:
        root = _Path(entry.root_path)
        if not root.is_dir():
            missing_roots.append(f'{entry.display_name} ({entry.root_path})')
            continue
        n = counts.get(entry.workspace_id) if counts is not None else None
        if n == 0:
            unabsorbed.append(entry.display_name)
        elif n is None:
            healthy.append(entry.display_name)
        else:
            healthy.append(f'{entry.display_name} ({n} chunks)')

    if missing_roots:
        return DoctorFinding(
            'workspace-registry', 'WARN',
            f'{len(missing_roots)} registered workspace root(s) missing on '
            f'disk: {", ".join(missing_roots)} — remove stale entries from '
            '~/.daecore/config.toml or restore the directories' + cwd_note,
        )
    if unabsorbed:
        return DoctorFinding(
            'workspace-registry', 'INFO',
            f'{len(unabsorbed)} registered workspace(s) with no absorbed '
            f'chunks: {", ".join(unabsorbed)} — run `daecore refresh --all` '
            'to index them' + cwd_note,
        )
    return DoctorFinding(
        'workspace-registry', 'OK',
        f'{len(reg.workspaces)} workspace(s) registered and absorbed: '
        + ', '.join(healthy) + cwd_note,
    )


def _check_read_audit_rate(n_lines: int = 1000) -> DoctorFinding:
    """Surface ``read_audit_rate_anomaly`` when any per-minute bucket exceeds 100 calls.

    Tails ``mcp_events.jsonl`` and counts ``read_audit`` events per minute over
    the current-actionable window. Any bucket with more than 100 events
    triggers INFO.
    """
    try:
        from daecore.observability.event_log import _MCP_EVENTS, _daecore_home
    except ImportError:
        return DoctorFinding('read-audit-rate', 'SKIP', 'observability module not available')

    path = _daecore_home() / _MCP_EVENTS
    if not path.exists():
        return DoctorFinding('read-audit-rate', 'OK', 'no mcp_events.jsonl')

    buckets: dict[str, int] = {}
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as exc:
        return DoctorFinding('read-audit-rate', 'SKIP', f'could not read mcp_events.jsonl: {exc}')

    file_mtime = _path_mtime_utc(path)
    now = datetime.now(UTC)
    for line in lines[-n_lines:]:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get('kind') != 'read_audit':
            continue
        if file_mtime is not None:
            obj['_file_mtime'] = file_mtime
        if not _is_current_actionable_event(obj, now=now):
            continue
        ts_str = obj.get('timestamp', '')
        if dt := _parse_event_datetime(ts_str):
            minute_key = dt.strftime('%Y-%m-%dT%H:%M')
        else:
            minute_key = 'unknown'
        buckets[minute_key] = buckets.get(minute_key, 0) + 1

    if not buckets:
        return DoctorFinding('read-audit-rate', 'OK', 'no current read_audit events')

    max_per_min = max(buckets.values())
    if max_per_min > 100:
        return DoctorFinding(
            'read-audit-rate',
            'INFO',
            f'read_audit_rate_anomaly: {max_per_min} read_audit calls in one minute '
            '(threshold=100). Possible agent loop or misconfigured recall.',
        )
    return DoctorFinding('read-audit-rate', 'OK', f'max read_audit rate: {max_per_min}/min')
