"""Doctor diagnostic checks.

Each ``_check_*`` function inspects one slice of install + workspace state
and returns a :class:`DoctorFinding` carrying ``(name, status, message,
payload)`` where ``status`` is one of ``OK``, ``WARN``, ``FAIL``, ``SKIP``,
or ``INFO``. The optional ``payload`` field carries structured data for
downstream reconciliation without regex-parsing the English message.
Checks are pure read-only inspectors
of disk + process state. Remediations live in
:mod:`daecore.doctor.remediation` and are keyed by the same ``name`` so
``daecore doctor --fix`` can route findings to fixers.

Public surface:
  - :func:`run_all_checks` — run every check in the registry; returns
    ``(checks, memory_stats)`` for the orchestrator to consume.
  - :func:`find_check` — look up a single check function by its
    registered name (used by ``--fix`` retry paths).
  - :data:`CHECK_REGISTRY` — ordered ``(name, callable, arg_kind)`` triples.
  - :func:`status_summary`, :func:`report`, :func:`safe_run_check`,
    :func:`run_fix` — rendering + dispatch helpers used by ``cmd_doctor``.

The ``_check_*`` functions stay underscored: callers go through
:func:`run_all_checks` or :data:`CHECK_REGISTRY` rather than naming the
individual checks. Test files that need to exercise one check in
isolation may import the underscored symbol directly; that is an
explicit test-only hook, not a public API.
"""
from __future__ import annotations

import dataclasses
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from daecore import envconf, term
from daecore.daemon.identity import runtime_fingerprint
from daecore.doctor.checks._common import (  # noqa: F401
    _EVENT_HISTORY_ACTIONABLE_WINDOW,
    _VALID_ARG_KINDS,
    ARG_CONFIG,
    ARG_CONFIG_PROJECT_ROOT,
    ARG_MEMORY_STATS,
    ARG_NONE,
    ARG_PROJECT_ROOT,
    WorkspaceTarget,
    _is_current_actionable_event,
    _parse_event_datetime,
    _path_mtime_utc,
)
from daecore.doctor.checks.encryption import (  # noqa: F401
    _check_keychain_unreachable_at_startup,
    _check_machine_derived_tier_refused,
    _check_page_checksum_mismatch,
    _check_plaintext_at_rest,
    _check_project_key_decrypt_fail,
    _check_projection_outbox_lag,
    _check_tpm_unavailable_after_opt_in,
)
from daecore.doctor.checks.generations import (  # noqa: F401
    _check_generation_artifacts,
    _check_generation_integrity,
    _check_generation_pointer,
    _check_generation_publication,
)
from daecore.doctor.checks.index import (  # noqa: F401
    _INGEST_PERF_WARN_FACTOR,
    _check_config,
    _check_discovery_cascade_notice,
    _check_embed_geometry,
    _check_env_shadow,
    _check_index,
    _check_ingest_perf,
    _check_overlapping_sources,
    _check_residency_decision,
    _check_residency_skip,
    _check_sample_query,
    _check_schema,
    _check_source_quality,
)
from daecore.doctor.checks.live_reindex import (  # noqa: F401
    _check_live_reindex_watcher,
)
from daecore.doctor.checks.maintenance import _check_maintenance_fence  # noqa: F401
from daecore.doctor.checks.mcp_surface import (  # noqa: F401
    _check_mcp_json_paths,
    _check_mcp_json_template_hash,
)
from daecore.doctor.checks.memory_store import (  # noqa: F401
    _check_memory_store,
    _check_memory_store_from_stats,
    _counter_field,
    _format_count_map,
    _memory_stats,
    _populate_memory_stats,
    _virtual_table_summary,
)
from daecore.doctor.checks.models import (  # noqa: F401
    _check_admission_prototypes,
    _check_classifier_cache,
    _check_embedder_cache,
    _check_reranker_cache,
    _model_cache_candidates,
)
from daecore.doctor.checks.runtime import (  # noqa: F401
    _check_python,
    _check_runtime_current,
    _check_runtime_install_isolation,
    _check_scanner_flagged,
    _check_sqlite_vec,
    _check_unknown_env_vars,
)
from daecore.doctor.checks.salience import (  # noqa: F401
    _check_reconciler_readback,
    _check_salience_fire_unverified,
    _check_salience_relay,
    _configured_claude_hosts,
    _salience_relay_installed,
)
from daecore.doctor.checks.scope import (  # noqa: F401
    _check_read_audit_rate,
    _check_workspace_registry,
)
from daecore.doctor.checks.setup_drift import (  # noqa: F401
    _check_bi_temporal_skew,
    _check_setup_context_binding,
    _check_setup_schema_version,
    _check_setup_sentinel_orphans,
    _check_setup_split_scope,
    _check_setup_template_drift,
    _ecs_schema_version_probe,
)
from daecore.doctor.signals import DoctorFinding
from daecore.inference.accelerator import (
    accelerator_notice,
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)
from daecore.paths import effective_home, home
from daecore.setup.fs_probe import read_virtualization_ack
from daecore.storage.fs_safety import probe_path_safety

try:
    import watchdog as _watchdog  # noqa: F401
    _WATCHDOG_AVAILABLE = True
except ImportError:
    _WATCHDOG_AVAILABLE = False


# Every ``_check_*`` function is defined in one of the domain submodules
# above and re-exported here so ``daecore.doctor.checks`` stays the single
# import surface. Introspection over this module (``inspect.getmembers``
# filtering by ``obj.__module__ == checks.__name__``) expects each function
# to read as defined here rather than in its actual submodule, so their
# ``__module__`` is stamped accordingly.
for _n in (
    '_check_admission_prototypes',
    '_check_bi_temporal_skew',
    '_check_classifier_cache',
    '_check_config',
    '_check_plaintext_at_rest',
    '_check_projection_outbox_lag',
    '_check_workspace_registry',
    '_check_discovery_cascade_notice',
    '_check_embed_geometry',
    '_check_embedder_cache',
    '_check_env_shadow',
    '_check_generation_artifacts',
    '_check_generation_integrity',
    '_check_generation_pointer',
    '_check_generation_publication',
    '_check_index',
    '_check_ingest_perf',
    '_check_keychain_unreachable_at_startup',
    '_check_machine_derived_tier_refused',
    '_check_live_reindex_watcher',
    '_check_maintenance_fence',
    '_check_mcp_json_paths',
    '_check_mcp_json_template_hash',
    '_check_memory_store',
    '_check_memory_store_from_stats',
    '_check_overlapping_sources',
    '_check_page_checksum_mismatch',
    '_check_project_key_decrypt_fail',
    '_check_python',
    '_check_read_audit_rate',
    '_check_reconciler_readback',
    '_check_residency_decision',
    '_check_residency_skip',
    '_check_reranker_cache',
    '_check_runtime_current',
    '_check_runtime_install_isolation',
    '_check_salience_fire_unverified',
    '_check_salience_relay',
    '_check_sample_query',
    '_check_scanner_flagged',
    '_check_schema',
    '_check_setup_schema_version',
    '_check_setup_context_binding',
    '_check_setup_sentinel_orphans',
    '_check_setup_split_scope',
    '_check_setup_template_drift',
    '_check_source_quality',
    '_check_sqlite_vec',
    '_check_tpm_unavailable_after_opt_in',
    '_check_unknown_env_vars',
    '_configured_claude_hosts',
    '_counter_field',
    '_ecs_schema_version_probe',
    '_format_count_map',
    '_is_current_actionable_event',
    '_memory_stats',
    '_model_cache_candidates',
    '_parse_event_datetime',
    '_path_mtime_utc',
    '_salience_relay_installed',
    '_populate_memory_stats',
    '_virtual_table_summary',
):
    globals()[_n].__module__ = __name__
del _n
# --- END __module__ compat fixup ---


def _check_gpu() -> DoctorFinding:
    """Heuristic GPU-provider detection — informational, never fails."""
    status = detect_accelerator_status()
    if status.import_error:
        return DoctorFinding('gpu', 'WARN', f'onnxruntime not importable ({status.import_error})')
    if status.accelerated_providers:
        return DoctorFinding('gpu', 'OK', f'available: {list(status.accelerated_providers)}')
    plan = choose_runtime_install(status)
    if plan is not None:
        return DoctorFinding(
            'gpu',
            'WARN',
            'GPU hardware detected but ONNX Runtime is CPU-only; '
            f'{format_runtime_install_hint(plan)}',
        )
    notice = accelerator_notice(status)
    if notice:
        return DoctorFinding('gpu', 'WARN', notice)
    return DoctorFinding(
        'gpu',
        'WARN',
        'CPU-only ONNX Runtime. Install onnxruntime-directml or onnxruntime-gpu '
        'for cold-refresh speedup when this machine has a compatible GPU.',
    )


def _check_fs_virtualization(config) -> DoctorFinding:
    """Render the active-store filesystem verdict and acknowledgement scope."""
    from daecore.paths import home

    acknowledgement = read_virtualization_ack()
    targets = [('system_home', home())]
    store_home = effective_home(config)
    if store_home != targets[0][1]:
        targets.append(('effective_store_home', store_home))
    verdicts = [
        (scope, probe_path_safety(path))
        for scope, path in targets
    ]

    def _priority(item) -> int:
        _scope, candidate = item
        if candidate.rule == 'retired-marker':
            return 5
        if candidate.status == 'indeterminate':
            return 4
        if candidate.status == 'unsafe' and not candidate.overridable:
            return 3
        if candidate.status == 'unsafe':
            return 2
        return 1

    scope, verdict = max(verdicts, key=_priority)
    scope_text = f'scope={scope}; ' if len(targets) > 1 else ''
    prefix = (
        f'Filesystem safety {scope_text}rule={verdict.rule}; '
        f'final_path={verdict.final_path}; '
    )

    if verdict.rule == 'retired-marker':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. '
            + verdict.detail
            + ' This is a retained backup copy; restore or adopt it explicitly '
            'instead of serving from it.',
        )

    if verdict.status == 'indeterminate':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. Could not verify filesystem safety: '
            + verdict.detail
            + ' Move it with `daecore store relocate --to <local path>`.',
        )

    if verdict.status == 'unsafe' and not verdict.overridable:
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. '
            + verdict.detail
            + ' Move it with `daecore store relocate --to <local path>`.',
        )

    if verdict.status == 'unsafe' and acknowledgement is not None:
        kind = str(acknowledgement.get('kind') or 'unknown')
        path = str(acknowledgement.get('path') or 'unknown path')
        action_hint = str(
            acknowledgement.get('action_hint')
            or 'Move DAECORE_HOME to a local-only path.'
        )
        return DoctorFinding(
            'fs-virtualization',
            'WARN',
            prefix
            + 'override_ack=applies and is present. '
            'fs_virtualization_acknowledged: install was forced under '
            f'{kind} at {path}. {action_hint}',
        )

    if verdict.status == 'unsafe':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=available but not present. '
            + verdict.detail
            + ' Re-run install after moving DAECORE_HOME, '
            'or pass --force-virtualized-fs to acknowledge data-integrity risk. '
            'Move DAECORE_HOME to a local-only path.',
        )

    if acknowledgement is not None:
        kind = str(acknowledgement.get('kind') or 'unknown')
        path = str(acknowledgement.get('path') or 'unknown path')
        return DoctorFinding(
            'fs-virtualization',
            'WARN',
            prefix
            + 'override_ack=present but not applicable to the current safe path. '
            f'fs_virtualization_acknowledged remains recorded for {kind} at {path}.',
        )

    return DoctorFinding(
        'fs-virtualization',
        'OK',
        prefix + 'override_ack=not applicable. ' + verdict.detail,
    )


def _check_live_reindex(config) -> DoctorFinding:
    """Live reindex needs the base ``watchdog`` runtime dependency.

    Without this, ``[live_reindex] enabled = true`` silently degrades to
    "no auto-refresh" with only a stderr line at daecore-mcp boot. The
    user might not see that line until they wonder why edits aren't
    picked up.
    """
    if not config.live_reindex.enabled:
        return DoctorFinding('live-reindex', 'OK', 'disabled in [live_reindex]')
    if not _WATCHDOG_AVAILABLE:
        return DoctorFinding(
            'live-reindex',
            'WARN',
            '[live_reindex].enabled=true but the active runtime is missing '
            'its `watchdog` dependency; live reindex is disabled. Repair the '
            'managed runtime with `daecore update --full`.',
        )
    quiet = getattr(config.live_reindex, 'quiet_window_ms', '?')
    max_wait = getattr(config.live_reindex, 'max_wait_ms', '?')
    return DoctorFinding(
        'live-reindex',
        'OK',
        f'watchdog ready (quiet {quiet}ms, max-wait {max_wait}ms)',
    )


# === Event-log + scope + audit-rate + scanner ===


# Error-event suppression policy for default ``daecore doctor`` output.
#
# Latching faults fire once and never re-emit on their own (the watcher thread
# dies and stays dead; an auto-update install fails and the daemon stays on the
# old version). An unresolved one therefore means "still broken" and must stay
# visible until a matching recovery event proves it resolved — with no age
# cutoff. Recovery is matched within the same log by append order: a recovery
# counts only when it follows the error, so a re-failure after a recovery
# (error -> recovery -> error) stays visible.
#
# Transient faults re-emit while the condition persists, so the most recent one
# always lands inside the recency window when the problem is ongoing; an old
# isolated one is genuinely past and ages out. Unrecognised error kinds stay
# visible (fail toward over-surfacing) so a newly added latching fault is never
# silently aged out before it is classified here.
_LATCHING_RECOVERY: dict[str, frozenset[str]] = {
    'watcher_failed': frozenset({'watcher_started'}),
    # Persisted logs may carry the retired `upgrade.` spelling; both map to
    # the same recovery set so an old failure still resolves on a new install.
    'update.install_failed': frozenset({'update.installed', 'upgrade.installed'}),
    'upgrade.install_failed': frozenset({'update.installed', 'upgrade.installed'}),
}
_RECOVERY_KINDS: frozenset[str] = frozenset(
    kind for kinds in _LATCHING_RECOVERY.values() for kind in kinds
)
# Substring pre-filter for the full-log latching scan: only JSON-parse lines
# that could carry a latching error or its recovery, so scanning a high-volume
# log in full stays cheap.
_LATCHING_SCAN_TOKENS: tuple[str, ...] = tuple(set(_LATCHING_RECOVERY) | _RECOVERY_KINDS)
_TRANSIENT_ERROR_KINDS: frozenset[str] = frozenset({
    'mcp_tool_timed_out',
    'mcp_tool_timeout_hard_exit',
    'mcp_tool_config_error',
    'mcp_tool_busy',
    'mcp_connection_failed',
    'error',  # per-file reindex failure: re-fires on the next edit of the file
})
_TELEMETRY_ONLY_KINDS: frozenset[str] = frozenset({
    # A relay records this while intentionally replacing an old MCP session.
    # The row may carry warn-level detail about the transport that ended, but
    # it does not prove the reconnect failed.  Connection continuity belongs
    # to live/status telemetry until a recovery-aware SLO owns that verdict.
    'mcp_connection_closed',
})


def _is_error_row(row: dict) -> bool:
    """True for an event-log row representing an error.

    Matches an explicit ``level == "error"`` or a bare ``error`` field — the
    reindex/watcher events carry the message there without a ``level``.
    """
    return str(row.get('level', '')).lower() == 'error' or 'error' in row


def _event_log_errors(n_lines: int = 500) -> list[dict]:
    """Return currently-actionable error records from the three event logs.

    Scans ``mcp_events.jsonl``, ``daemon_events.jsonl``, and
    ``reindex_events.jsonl``. Latching faults are resolved against the FULL log
    (they fire once and never re-emit, so an unresolved one must stay visible
    even when it sits beyond the tail window). Transient and unrecognised errors
    are taken from the last ``n_lines`` only — they re-fire while live, so recency
    captures them and the tail keeps high-volume logs cheap. See the
    suppression-policy note above. Raw logs retain full history for manual audit.
    """
    try:
        from daecore.observability.event_log import _DAEMON_EVENTS, _MCP_EVENTS, _REINDEX_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'
        _DAEMON_EVENTS = 'daemon_events.jsonl'
        _REINDEX_EVENTS = 'reindex_events.jsonl'
    root = home()
    now = datetime.now(UTC)
    results: list[dict] = []
    from daecore.observability.rotate import read_rotated_lines, rotated_log_paths

    for fname in (_MCP_EVENTS, _DAEMON_EVENTS, _REINDEX_EVENTS):
        path = root / fname
        if not rotated_log_paths(path):
            continue
        try:
            rows = read_rotated_lines(path, errors='replace')
        except OSError:
            continue
        lines = [raw for _segment, _line_number, raw in rows]
        file_mtime = max(
            (
                mtime
                for mtime in (_path_mtime_utc(segment) for segment, _n, _raw in rows)
                if mtime is not None
            ),
            default=None,
        )
        results.extend(_unresolved_latching(lines, fname, file_mtime))
        tail = [
            (raw, _path_mtime_utc(segment))
            for segment, _line_number, raw in rows[-n_lines:]
        ]
        results.extend(_unresolved_transient(tail, fname, now=now))
    return results


def _unresolved_latching(lines: list[str], fname: str, file_mtime: datetime | None) -> list[dict]:
    """Latching faults from the FULL log, kept until a later recovery clears them.

    A latching fault (watcher death, failed auto-update install) fires once and
    never re-emits, so its record can sit arbitrarily far back; truncating to the
    tail before resolving latch state would drop a still-unresolved fault and
    report a false OK. The substring pre-filter keeps the full scan from
    JSON-parsing every line of a high-volume log. Recovery is matched by append
    order, so a re-failure after a recovery stays visible. Only the latest error
    per kind is surfaced — one signal per ongoing condition.
    """
    last_error: dict[str, tuple[int, dict]] = {}
    last_recovery_index: dict[str, int] = {}
    for index, raw in enumerate(lines):
        if not any(token in raw for token in _LATCHING_SCAN_TOKENS):
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        kind = row.get('kind')
        if not isinstance(kind, str):
            continue
        if kind in _LATCHING_RECOVERY:
            row['_file'] = fname
            if file_mtime is not None:
                row['_file_mtime'] = file_mtime
            last_error[kind] = (index, row)
        elif kind in _RECOVERY_KINDS:
            last_recovery_index[kind] = index
    unresolved: list[dict] = []
    for kind, (err_index, row) in last_error.items():
        recovered = any(
            last_recovery_index.get(recovery, -1) > err_index
            for recovery in _LATCHING_RECOVERY[kind]
        )
        if not recovered:
            unresolved.append(row)
    return unresolved


def _unresolved_transient(
    lines: list[tuple[str, datetime | None]], fname: str, *, now: datetime,
) -> list[dict]:
    """Transient + unrecognised error rows from the tail window.

    Latching kinds are handled by :func:`_unresolved_latching` (full-log) and are
    skipped here to avoid double-reporting. Transient kinds are kept only inside
    the recency window; unrecognised error kinds always stay visible.
    """
    unresolved: list[dict] = []
    for raw, file_mtime in lines:
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict) or not _is_error_row(row):
            continue
        kind = row.get('kind') if isinstance(row.get('kind'), str) else None
        if kind in _TELEMETRY_ONLY_KINDS:
            continue
        if kind in _LATCHING_RECOVERY:
            continue
        row['_file'] = fname
        if file_mtime is not None:
            row['_file_mtime'] = file_mtime
        if kind in _TRANSIENT_ERROR_KINDS:
            if _is_current_actionable_event(row, now=now):
                unresolved.append(row)
        else:
            unresolved.append(row)
    return unresolved


def _check_event_log_errors() -> DoctorFinding:
    """Healthy-silent event-log error check.

    Tails the three Daecore event logs and surfaces only errors that are still
    actionable: unresolved latching faults (kept until a recovery event) and
    recent transient faults. When none remain, returns OK with a minimal
    message (healthy = silent). Surfaced errors include their ``action_hint``
    when present. See ``_event_log_errors`` for the suppression policy.
    """
    errors = _event_log_errors()
    if not errors:
        return DoctorFinding('event-log-errors', 'OK', 'no errors currently in event logs')
    # Compact summary: three samples inline; the remainder count reflects
    # exactly what is NOT shown, and the fuller list (capped at 10) rides on
    # `detail` for --verbose / --json.
    lines = []
    for rec in errors[:10]:
        kind = rec.get('kind', '?')
        ts = rec.get('timestamp') or rec.get('ts', '?')
        hint = rec.get('action_hint', '')
        msg = f"[{ts}] {kind}"
        if hint:
            msg += f" — {hint}"
        lines.append(msg)
    total = len(errors)
    inline = lines[:3]
    tail = f" (+{total - len(inline)} more)" if total > len(inline) else ""
    detail = None
    if total > len(inline):
        detail = '; '.join(lines)
        if total > len(lines):
            detail += f' (+{total - len(lines)} more)'
    return DoctorFinding(
        'event-log-errors',
        'WARN',
        f"{total} error event(s){tail}: {'; '.join(inline)}",
        detail=detail,
    )


def _check_mcp_rate_limit_anomaly(n_lines: int = 1000) -> DoctorFinding:
    """Warn when over-cap MCP events exceed 5% of current audited calls."""
    try:
        from daecore.observability.event_log import _MCP_EVENTS
    except ImportError:
        _MCP_EVENTS = 'mcp_events.jsonl'

    path = home() / _MCP_EVENTS
    from daecore.observability.rotate import read_rotated_lines, rotated_log_paths

    if not rotated_log_paths(path):
        return DoctorFinding('mcp-rate-limit', 'OK', 'no mcp_events.jsonl')

    try:
        lines = read_rotated_lines(path, tail=n_lines, errors='replace')
    except OSError as exc:
        return DoctorFinding('mcp-rate-limit', 'SKIP', f'could not read mcp_events.jsonl: {exc}')

    total = 0
    rate_limited = 0
    now = datetime.now(UTC)
    for segment, _line_number, line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        kind = obj.get('kind')
        if kind not in {'read_audit', 'rate_limited'}:
            continue
        file_mtime = _path_mtime_utc(segment)
        if file_mtime is not None:
            obj['_file_mtime'] = file_mtime
        if not _is_current_actionable_event(obj, now=now):
            continue
        total += 1
        if kind == 'rate_limited':
            rate_limited += 1

    if total == 0:
        return DoctorFinding('mcp-rate-limit', 'OK', 'no current MCP read/rate-limit events')
    ratio = rate_limited / total
    if ratio > 0.05:
        cap = envconf.get('DAECORE_MCP_RATE_LIMIT_PER_MIN')
        return DoctorFinding(
            'mcp-rate-limit',
            'WARN',
            f'mcp_rate_limit_rate_anomaly: {rate_limited}/{total} recent MCP '
            f'events were rate_limited ({ratio:.1%}; threshold=5%). '
            'Possible runaway agent loop or a cap that is too low for the '
            f'current workload. Current cap={cap}/min; inspect '
            'mcp_events.jsonl, stop the retrying client, or tune '
            'DAECORE_MCP_RATE_LIMIT_PER_MIN.',
        )
    return DoctorFinding(
        'mcp-rate-limit',
        'OK',
        f'rate_limited events: {rate_limited}/{total} ({ratio:.1%})',
    )


# === MCP-wiring health checks ===
#
# These three checks surface daemon pidfile consistency and .mcp.json
# path + template-hash drift — the exact failure modes that produce
# silent /mcp reconnect failures (-32000) without any clear operator
# signal.


def _check_daemon_pidfile() -> DoctorFinding:
    """Surface a bound-but-no-pidfile gap before it breaks MCP launchers.

    The launcher relies on ``daemon.pid`` to verify process ownership
    before proxying. A daemon that is TCP-bound but whose pidfile is
    missing or unparseable means the pidfile writer crashed or never ran.
    Launchers will refuse to proxy and ``/mcp`` reconnect will fail with
    -32000 until the daemon is restarted or ``DAECORE_DAEMON_URL`` is set
    explicitly to bypass the ownership check.
    """
    import socket

    try:
        from daecore import envconf as _envconf
        port = int(_envconf.get('DAECORE_DAEMON_PORT'))
    except Exception:
        port = 7424

    host = '127.0.0.1'
    try:
        with socket.create_connection((host, port), timeout=1.0):
            tcp_alive = True
    except OSError:
        tcp_alive = False

    pidfile = home() / 'daemon.pid'

    if not tcp_alive:
        return DoctorFinding('daemon-pidfile', 'OK', 'no daemon listening; pidfile state n/a')

    if not pidfile.exists():
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'daemon listening on {host}:{port} but {pidfile} is missing. '
            'MCP launchers cannot verify ownership and will refuse to proxy. '
            'Restart the daemon or set DAECORE_DAEMON_URL explicitly to bypass '
            'the ownership check.',
        )

    # Pidfile present — confirm it is parseable (both legacy int and JSON forms).
    try:
        raw = pidfile.read_text(encoding='utf-8').strip()
    except OSError as exc:
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'{pidfile} exists but cannot be read ({exc.__class__.__name__}: {exc}). '
            'Remove the file and restart the daemon.',
        )

    if not raw:
        return DoctorFinding(
            'daemon-pidfile', 'WARN',
            f'{pidfile} is empty. Remove the file and restart the daemon.',
        )

    # Try legacy bare-integer form first, then JSON form.
    recorded_pid: int | None = None
    try:
        recorded_pid = int(raw)
    except ValueError:
        pass

    if recorded_pid is None:
        try:
            data = json.loads(raw)
            recorded_pid = int(data.get('pid', 0))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            return DoctorFinding(
                'daemon-pidfile', 'WARN',
                f'{pidfile} exists but is unparseable ({exc.__class__.__name__}). '
                'Remove the file and restart the daemon.',
            )

    return DoctorFinding('daemon-pidfile', 'OK', f'daemon.pid present (pid={recorded_pid})')


_HOST_ALIGN_MARKER_TTL_SEC = 24 * 3600  # 24h — generous enough to survive
# a manually-paced operator workflow without permanently silencing the
# WARN.


def _host_align_marker_fresh(current_fingerprint: str) -> bool:
    """Return True when ``daecore runtime hosts --apply`` ran recently.

    Used by ``daemon-health`` to auto-clear the stale-fingerprint WARN
    once the operator has aligned host configs. Stays conservative:
    requires the marker's fingerprint to match the current runtime
    fingerprint AND the marker to be within the TTL window.
    """
    try:
        from daecore.operations.host_align import read_align_marker
    except Exception:  # noqa: BLE001 - import errors degrade to "stale"
        return False
    marker = read_align_marker()
    if not isinstance(marker, dict):
        return False
    if marker.get("fingerprint") != current_fingerprint:
        return False
    epoch = marker.get("epoch")
    if not isinstance(epoch, int):
        return False
    age = int(time.time()) - epoch
    return 0 <= age <= _HOST_ALIGN_MARKER_TTL_SEC


def _check_daemon_http_health() -> DoctorFinding:
    """Probe the daemon's localhost /health endpoint, not just TCP/pidfile."""
    import socket
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    try:
        from daecore import envconf as _envconf
        port = int(_envconf.get('DAECORE_DAEMON_PORT'))
    except Exception:
        port = 7424

    host = '127.0.0.1'
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError:
        return DoctorFinding('daemon-health', 'OK', 'no daemon listening; /health n/a')

    request = Request(f'http://{host}:{port}/health', method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        return DoctorFinding(
            'daemon-health',
            'WARN',
            f'daemon is listening on {host}:{port} but /health did not return '
            f'a Daecore health payload ({exc.__class__.__name__}: {exc}). '
            'The launcher will replace this daemon on the next MCP start; '
            'restart the MCP host if the current tool transport is already closed.',
        )
    if isinstance(payload, dict) and isinstance(payload.get('version'), str) and isinstance(payload.get('drain'), dict):
        current_fingerprint = runtime_fingerprint()
        daemon_fingerprint = payload.get('runtime_fingerprint')
        if daemon_fingerprint != current_fingerprint:
            marker_note = ''
            if _host_align_marker_fresh(current_fingerprint):
                marker_note = (
                    ' A current host-align marker is present, but the stale '
                    'daemon is still listening and must be stopped.'
                )
            # A running daemon serving the wrong runtime fingerprint is the
            # daemon's genuine APPLICABLE-but-DEGRADED case: the layer is live
            # but stale, so it must read loud (exit-1), not as a non-blocking
            # WARN. (A *cold* daemon stays OK above — it is lazily started by
            # the MCP launcher, so "not listening" during a standalone doctor
            # run is normal, not an inactive-applicable feature.)
            return DoctorFinding(
                'daemon-health',
                'ACTIVATION',
                'daemon /health responsive but stale runtime fingerprint detected. '
                'Run `daecore doctor --fix` or restart/reconnect the MCP host so '
                f'the launcher can replace the old daemon.{marker_note}',
            )
        return DoctorFinding('daemon-health', 'OK', f"/health responsive (version={payload.get('version')})")
    return DoctorFinding(
        'daemon-health',
        'WARN',
        f'daemon /health returned an unexpected payload shape: {type(payload).__name__}',
    )


def _check_codex_cli_config_home(project_root: Path) -> DoctorFinding:
    """Detect the Codex CLI home mismatch that hides a good Daecore config.

    Daecore setup can write the correct ``[mcp_servers.daecore]`` block,
    but Codex will still show no tools if the launching environment points
    Codex at a different home. This check compares ``codex mcp list`` in
    the current environment with the same command under the config home
    Daecore manages.
    """
    import os as _os

    codex_home_env = _os.environ.get('CODEX_HOME')
    codex_home = Path(codex_home_env).expanduser() if codex_home_env else Path.home() / '.codex'
    codex_config = codex_home / 'config.toml'
    project_config = project_root / '.codex' / 'config.toml'

    has_daecore_config = (
        _codex_config_mentions_daecore(codex_config)
        or _codex_config_mentions_daecore(project_config)
    )
    if not has_daecore_config:
        return DoctorFinding('codex-cli-config-home', 'SKIP', 'no Daecore Codex config found')

    # Static host-safety validation FIRST — no subprocess, and no CODEX_HOME
    # short-circuit. A Daecore MCP server with no transport, or an unparseable
    # config, makes Codex reject the WHOLE file ("invalid transport") so the CLI
    # will not launch at all. That is a hard FAIL an operator must heal, and it
    # must surface even when CODEX_HOME is set or the `codex` binary is absent.
    for _cfg_path in (codex_config, project_config):
        _verdict = _codex_config_transport_finding(_cfg_path)
        if _verdict is not None:
            return _verdict

    if codex_home_env:
        return DoctorFinding(
            'codex-cli-config-home',
            'OK',
            f'CODEX_HOME={codex_home}; Codex should read the Daecore config there',
        )

    rc, out, err = _run_codex_mcp_list()
    if rc is None:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but Codex CLI '
            f'could not be checked: {err}',
        )
    if rc == 0 and 'daecore' in out:
        return DoctorFinding('codex-cli-config-home', 'OK', 'Codex CLI lists Daecore without CODEX_HOME')

    override_env = dict(_os.environ)
    override_env['CODEX_HOME'] = str(codex_home)
    override_rc, override_out, override_err = _run_codex_mcp_list(env=override_env)
    if override_rc == 0 and 'daecore' in override_out:
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore config is present at {codex_config}, but current '
            f'`codex mcp list` does not see it. Set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )

    detail = (err or out or '').strip()
    if override_err:
        detail = f'{detail}; with CODEX_HOME: {override_err}'.strip('; ')
    # Detect the space-in-home-path EPERM failure machine-agnostically: a shim
    # that splits the home path on the first space sees only the prefix (e.g.
    # `C:\Users\First` of `C:\Users\First Last`) and hits EPERM. Match that
    # truncated prefix for whatever the current user's home actually is.
    home = str(Path.home())
    home_prefix_before_space = home.split(' ', 1)[0] if ' ' in home else ''
    if (
        'EPERM' in detail
        and home_prefix_before_space
        and home_prefix_before_space in detail
    ):
        return DoctorFinding(
            'codex-cli-config-home',
            'WARN',
            f'Daecore Codex config exists at {codex_config}, but the `codex` '
            f'executable on PATH fails before reading MCP config. This usually '
            f'means a stale Windows shim or path-with-space home mismatch. Put '
            f'the correct Codex shim earlier on PATH, set CODEX_HOME={codex_home} '
            f'in the environment that launches Codex, then restart Codex.',
        )
    return DoctorFinding(
        'codex-cli-config-home',
        'WARN',
        f'Daecore Codex config exists at {codex_config}, but Codex CLI did '
        f'not list Daecore. Run `daecore setup --host codex --refresh-templates --yes` '
        f'and restart Codex. Detail: {detail[:240]}',
    )


def _codex_config_mentions_daecore(path: Path) -> bool:
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return False
    return (
        '[mcp_servers.daecore' in text
        or '_daecore_owned: codex.mcp_servers.daecore' in text
    )


def _codex_config_transport_finding(path: Path) -> DoctorFinding | None:
    """Static host-safety verdict for the Daecore block in a Codex config.

    Returns a FAIL when the config is unparseable or the Daecore MCP server has
    no transport (no ``command``/``url``) — either state makes Codex reject the
    whole file and refuse to launch — a WARN when the relay script the block
    points at no longer exists (stale runtime after an update), or None when the
    file has no Daecore block or the block is healthy. Pure parse; runs no
    subprocess and never mutates.
    """
    import tomllib

    try:
        raw = path.read_text(encoding='utf-8')
    except OSError:
        return None
    if (
        'mcp_servers.daecore' not in raw
        and '_daecore_owned: codex.mcp_servers.daecore' not in raw
    ):
        return None
    heal = 'Run `daecore setup --host codex --yes` to heal.'
    try:
        doc = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        # `daecore setup` cannot repair unparseable TOML — its own parser rejects
        # the file before the heal path — so do NOT prescribe the heal here.
        return DoctorFinding(
            'codex-cli-config-home',
            'FAIL',
            f'Codex config at {path} is not valid TOML ({exc}); the Codex CLI '
            f'cannot load it and will not launch. Hand-fix the TOML syntax error '
            f'(or remove the file and re-run `daecore setup --host codex --yes`).',
        )
    servers = doc.get('mcp_servers')
    server = servers.get('daecore') if isinstance(servers, dict) else None
    if not isinstance(server, dict):
        return None  # mentioned but no resolvable server table — leave to live check
    cmd = server.get('command')
    url = server.get('url')
    if not (str(cmd or '').strip() or str(url or '').strip()):
        # Missing OR empty (e.g. a template var rendered to '') — no transport.
        return DoctorFinding(
            'codex-cli-config-home',
            'FAIL',
            f'Codex config at {path} has a Daecore MCP server with no transport '
            f'(no command / url); Codex rejects the whole config and will not '
            f'launch. {heal}',
        )
    args = server.get('args')
    if isinstance(args, list):
        for arg in args:
            if (
                isinstance(arg, str)
                and arg.lower().endswith('.py')
                and not Path(arg).exists()
            ):
                return DoctorFinding(
                    'codex-cli-config-home',
                    'WARN',
                    f'Codex config at {path} points at a Daecore relay script '
                    f'that no longer exists ({arg}) — likely a stale runtime '
                    f'after an update. {heal}',
                )
    return None


def _run_codex_mcp_list(env: dict[str, str] | None = None) -> tuple[int | None, str, str]:
    import shutil
    import subprocess

    codex = shutil.which('codex')
    if not codex:
        return (None, '', 'codex executable not found on PATH')
    try:
        proc = subprocess.run(
            [codex, 'mcp', 'list'],
            capture_output=True,
            text=True,
            encoding='utf-8', errors='replace',  # codex emits UTF-8; never cp1252-decode on Windows
            timeout=8,
            env=env,
            check=False,
        )
    except OSError as exc:
        return (None, '', f'{type(exc).__name__}: {exc}')
    except subprocess.TimeoutExpired:
        return (None, '', 'codex mcp list timed out after 8s')
    return (proc.returncode, proc.stdout, proc.stderr)


def _windows_path_remediation(bin_dir: str) -> str:
    """Registry-direct PATH persistence — deliberately NOT `pipx ensurepath`,
    which no-ops whenever the directory is already on the SESSION path."""
    return (
        f"Run in any current PowerShell, then open a NEW terminal: "
        f"$add = '{bin_dir}'; "
        f"$entries = ([Environment]::GetEnvironmentVariable('Path','User') "
        f"-split ';') | Where-Object {{ $_ }}; "
        f"if ($add -notin $entries) {{ "
        f"[Environment]::SetEnvironmentVariable('Path', "
        f"(($entries + $add) -join ';'), 'User') }}"
    )


def _persisted_windows_path_entries() -> set[str] | None:
    """User+machine PATH as PERSISTED in the registry (lowercased,
    %var%-expanded). None off-Windows or when the registry is unreadable.

    `shutil.which` consults only the SESSION PATH, which lies in exactly
    the failing case: an install script that prepends the bin dir
    in-session makes `pipx ensurepath` no-op ("already in PATH") without
    persisting anything — the running session works, and every FRESH
    shell reports "daecore is not recognized".
    """
    import os
    import sys

    if sys.platform != 'win32':
        return None
    try:
        import winreg
    except ImportError:
        return None
    entries: set[str] = set()
    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, 'Environment'),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment',
        ),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, 'Path')
        except OSError:
            continue
        for part in str(value).split(';'):
            part = os.path.expandvars(part).strip().rstrip('\\').lower()
            if part:
                entries.add(part)
    return entries or None


def _shim_predates_redirect_entry(shim: Path) -> bool | None:
    """Best-effort: does the on-PATH ``daecore`` still embed the pre-redirect entry?

    Console-script launchers carry their entry import as readable text — POSIX
    scripts are plain text and the pip Windows launcher appends its generated
    shim uncompressed — so a byte scan distinguishes the redirect stub
    (``_daecore_entry``) from the legacy direct entry (``daecore.cli``). On
    Windows the pipx bin dir holds COPIES refreshed only by pipx-level
    operations: a raw ``pip install`` into the venv regenerates
    ``Scripts/daecore.exe`` but leaves the PATH copy embedding the old entry,
    which then bypasses ``runtime/current`` forever. POSIX pipx typically
    symlinks the bin entry, so the scan reads the current script there and
    simply never fires. Returns True for a confirmed legacy shim,
    False for the stub, None when unreadable or neither marker is visible
    (an opaque launcher — stay silent rather than guess).
    """
    try:
        data = shim.read_bytes()[:4_000_000]
    except OSError:
        return None
    if b'_daecore_entry' in data:
        return False
    if b'daecore.cli' in data:
        return True
    return None


def _check_daecore_on_path() -> DoctorFinding:
    """Verify the `daecore` shim is invokable from a FRESH shell — and, when it
    is, that it still carries the runtime-redirect entry point (a stale pipx
    bin copy resolves and runs fine but silently pins the CLI to its install
    venv; see ``_shim_predates_redirect_entry``).

    Two distinct PATH failure shapes both end in "term 'daecore' is not
    recognized" for the operator:

    - Shim on disk but absent from the session PATH: the classic pipx
      ensurepath degradation (e.g. a space in the Windows profile path
      makes pipx warn and skip the PATH step).
    - Shim resolvable in THIS session but its directory never persisted
      to the user/machine PATH: an installer that prepends the dir
      in-session makes ``pipx ensurepath`` no-op as "already in PATH",
      so the current session works and only fresh shells break.

    Custom ``PIPX_BIN_DIR`` locations are honored when probing the disk.
    """
    import os
    import shutil
    import sys

    found = shutil.which('daecore')
    if found:
        bin_dir = str(Path(found).parent)
        persisted = _persisted_windows_path_entries()
        if persisted is not None and bin_dir.rstrip('\\').lower() not in persisted:
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore resolves at {found} in THIS session, but {bin_dir} '
                f'is not on the persisted user/machine PATH — a fresh shell '
                f'will report "daecore is not recognized". '
                f'{_windows_path_remediation(bin_dir)}',
            )
        if _shim_predates_redirect_entry(Path(found)):
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore at {found} predates the runtime-redirect entry — it always '
                f'runs its original install venv and never follows runtime/current, '
                f'so updates flip the pointer while this command keeps executing the '
                f'old code. Run `pipx install --force daecore` (or your original '
                f'install spec) once to refresh it.',
            )
        return DoctorFinding('daecore-on-path', 'OK', f'daecore shim on PATH at {found}')

    # Shim absent from session PATH. Where should it be?
    home = Path.home()
    exe_name = 'daecore.exe' if sys.platform == 'win32' else 'daecore'
    candidates = []
    pipx_bin = os.environ.get('PIPX_BIN_DIR')
    if pipx_bin:
        candidates.append(Path(pipx_bin) / exe_name)
    if sys.platform == 'win32':
        candidates += [
            home / '.local' / 'bin' / 'daecore.exe',
            home / 'AppData' / 'Roaming' / 'Python' / 'Scripts' / 'daecore.exe',
        ]
    else:
        candidates.append(home / '.local' / 'bin' / 'daecore')

    on_disk = next((p for p in candidates if p.exists()), None)
    if on_disk is None:
        return DoctorFinding(
            'daecore-on-path',
            'SKIP',
            'daecore shim not found in any expected pipx bin location; '
            'CLI may not have been installed via pipx.',
        )

    bin_dir = str(on_disk.parent)
    persisted = _persisted_windows_path_entries()
    if persisted is not None and bin_dir.rstrip('\\').lower() in persisted:
        return DoctorFinding(
            'daecore-on-path',
            'OK',
            f'daecore shim at {on_disk} is on the persisted PATH; this '
            f'session predates the PATH change — fresh shells resolve it.',
        )
    if sys.platform == 'win32':
        remediation = _windows_path_remediation(bin_dir)
    else:
        remediation = (
            f'Add {bin_dir} to your shell PATH (or run `pipx ensurepath` '
            f'and reopen the shell).'
        )

    return DoctorFinding(
        'daecore-on-path',
        'WARN',
        f'daecore shim exists at {on_disk} but is not on PATH for the '
        f'current process. A fresh shell would not find `daecore <verb>` — '
        f'invoke via `python -m daecore <verb>` until the PATH fix below '
        f'lands. {remediation}',
    )


# doctor runs foreground/interactively, so its PyPI poll uses a tighter timeout
# than the daemon-bootstrap default (auto_update.POLL_TIMEOUT_SEC): a slow or
# black-holed network must never stall a health run for the full bootstrap budget.
# (urlopen's timeout does not bound DNS resolution, so a DNS black-hole is a
# residual worst case — the check is fail-soft to SKIP regardless.)
_DOCTOR_UPDATE_POLL_TIMEOUT_SEC = 3.0


def _check_update_available(config) -> DoctorFinding:
    """INFO when a newer daecore release is published on PyPI.

    Gated on the same opt-in the daemon's background updater uses
    (``auto_update.auto_update_enabled``): a plain ``daecore doctor`` run must
    stay local by default, so with update polling disabled — the out-of-the-box
    state — this returns SKIP before touching the network at all. Enabling
    polling (``daecore update --auto on``, ``[update] auto = true`` in
    daecore.toml, or the ``DAECORE_AUTO_UPDATE`` operator override) restores
    the poll below.

    Pure version comparison — NEVER the currency/template-drift probe that
    ``update --check`` runs: that probe's host-template-drift arm reports
    "update available" forever once any host config drifts, independent of the
    published version. This check compares only the installed version against
    the PyPI latest, so it is quiet unless a genuinely newer package exists.

    One compatibility policy, shared with the updater: a newer COMPATIBLE
    release (same major, and same minor under 0.x) is "available" with the
    plain ``daecore update`` next-action (which installs it); a newer release
    that crosses a breaking boundary (cross-major, or cross-minor under 0.x) is
    reported with the explicit ``--source daecore==X`` next-action, because the
    bare verb refuses to cross that boundary on its own — never silently claimed
    "current", never a next-action that would not work. The network poll is fail-soft with a
    short timeout: offline, an unreachable index, or an unparseable version
    all resolve to SKIP. The status is only ever INFO / SKIP / OK, so this
    check can never move the doctor exit code either way.
    """
    from daecore.daemon import auto_update

    if not auto_update.auto_update_enabled(config=config):
        return DoctorFinding(
            'update-available', 'SKIP',
            'update polling disabled (enable with `daecore update --auto on`)',
        )

    installed = auto_update._current_package_version()
    try:
        poll = auto_update.poll_pypi_latest(timeout_sec=_DOCTOR_UPDATE_POLL_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001 — a network poll is best-effort
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not reach PyPI ({type(exc).__name__})',
        )
    if poll.error or not poll.latest_version:
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not resolve the latest version ({poll.error or "no version returned"})',
        )
    latest = poll.latest_version
    try:
        newer = (
            auto_update.parse_version_tuple(latest)
            > auto_update.parse_version_tuple(installed)
        )
        same_major = auto_update.is_same_major(latest, installed)
    except Exception:  # noqa: BLE001 — an unparseable version is not a failure
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not compare versions (installed {installed}, latest {latest})',
        )
    if newer and same_major:
        return DoctorFinding(
            'update-available', 'INFO',
            f'a newer daecore {latest} is published on PyPI (installed {installed}); '
            'run `daecore update`. This compares version numbers only — `daecore '
            'update` may report you are already current if your installed code '
            'already matches this release (a source-promoted runtime can leave '
            'the version string behind).',
        )
    if newer:
        return DoctorFinding(
            'update-available', 'INFO',
            f'daecore {latest} crosses a breaking version boundary '
            f'(installed {installed}; under 0.x a minor bump is breaking); '
            'review the changelog, then update explicitly with '
            f'`daecore update --source daecore=={latest}`',
        )
    return DoctorFinding(
        'update-available', 'OK', f'daecore {installed} is current',
    )


def _check_reconcile_drift(config) -> DoctorFinding:
    """WARN on unconverged fingerprint drift; FAIL when auto-reconcile gave up.

    Computes the same reconcile plan ``daecore reconcile --check`` would (schema
    / embedder / classifier anchors vs what the installed package expects), so
    an update that landed new code but has not reconciled the index/store
    surfaces here with a converge action. Escalates to FAIL when the daemon's
    auto-reconcile has failed a drifted rule ``RULE_FAILURE_ATTEMPTS_CAP`` times
    and stopped retrying it (recorded in ``reconcile-failures.json``): drift
    that auto-convergence can no longer clear needs an operator ``reconcile``,
    which also clears the backoff. SKIP on a fresh home — no eligible rule
    means nothing is installed to converge; the readers are get-only and never
    provision a store.
    """
    from daecore.cli.reconcile_commands import (
        _eligible_rules,
        _index_fingerprints,
        _package_fingerprints,
        _resolve_classifier_fingerprint,
        _store_classifier_version,
    )
    from daecore.cli.update_reconcile import plan_reconciliations
    from daecore.daemon.drift_state import RULE_FAILURE_ATTEMPTS_CAP, read_rule_failures

    eligible = _eligible_rules(config)
    if not eligible:
        return DoctorFinding(
            'reconcile-drift', 'SKIP', 'nothing installed to converge',
        )
    index_axes, index_classifier, has_index = _index_fingerprints(config)
    stored = dict(index_axes)
    stored['classifier_version'] = _resolve_classifier_fingerprint(
        index_classifier, _store_classifier_version(config), has_index,
    )
    drifted = plan_reconciliations(
        stored, _package_fingerprints(eligible, config), rules=eligible,
    )
    if not drifted:
        return DoctorFinding(
            'reconcile-drift', 'OK', 'stored fingerprints match the installed package',
        )
    names = ', '.join(rule.name for rule in drifted)
    failures = read_rule_failures()
    capped = [
        rule.name for rule in drifted
        if failures.get(rule.name, {}).get('attempts', 0) >= RULE_FAILURE_ATTEMPTS_CAP
    ]
    if capped:
        return DoctorFinding(
            'reconcile-drift', 'FAIL',
            f'auto-reconcile gave up on {", ".join(capped)} after '
            f'{RULE_FAILURE_ATTEMPTS_CAP} failed attempts — run `daecore reconcile` '
            '(it clears the backoff and retries)',
        )
    return DoctorFinding(
        'reconcile-drift', 'WARN',
        f'stored fingerprints drifted from the installed package ({names}) '
        '— run `daecore reconcile` to converge',
    )


def _check_corpus_classifier_stamps(config) -> DoctorFinding:
    """WARN when the corpus predates the classifier and could be re-stamped.

    A corpus indexed before the classifier bundle was staged keeps the
    deterministic facet stamps it was built with, and nothing else reports it:
    the reconcile registry's classifier rule converges the STORE, so the index
    anchor stays absent indefinitely. Advisory only — this suggests `refresh
    --all`, never runs it, and never changes an exit code, because a corpus
    re-stamp is a full rebuild and therefore an operator decision.

    SKIP whenever the suggestion does not apply: an already-stamped index, no
    index to stamp, or no staged bundle to stamp with (deterministic stamps
    are the correct state for that install). Pure reads — no network, and no
    staging triggered by asking.
    """
    from daecore.cli.reconcile_commands import corpus_restamp_advisory

    advisory = corpus_restamp_advisory(config)
    if advisory is None:
        return DoctorFinding(
            'corpus-classifier-stamps', 'SKIP',
            'no corpus re-stamp applies (no index, no staged classifier, or '
            'the index is already stamped)',
        )
    return DoctorFinding('corpus-classifier-stamps', 'WARN', advisory)


def _check_seed_drift() -> DoctorFinding:
    """WARN when the pipx seed that redirected this invocation carries a
    NEWER base version than the active runtime.

    The entry stub redirects every invocation to ``runtime/current`` and
    exports its own venv path; an external ``pipx upgrade``/reinstall changes
    the seed but not the pointer, so without this check the newly installed
    code never runs AND nothing reports it. ``daecore update`` converges
    (installs side-by-side and flips as usual). A seed that is the same
    release or OLDER is the designed steady state — the managed updater
    advances the runtime, never the seed — so it reads OK, not drift. SKIP
    when the process was not launched through the pipx entry — direct venv
    runs, ``python -m daecore``, tests — where no seed identity exists. Pure
    filesystem probe: the seed's version is read from its dist-info directory
    name, never by importing from the foreign venv, and no network is touched.
    """
    from daecore.daemon import auto_update

    seed_path = (os.environ.get(auto_update.SEED_ENV_VAR) or '').strip()
    if not seed_path:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            'not launched through the pipx entry; seed unknown',
        )
    drift = auto_update.detect_seed_drift()
    if drift is not None:
        return DoctorFinding(
            'seed-drift', 'WARN',
            f'the pipx-installed daecore {drift.seed_version} is newer than '
            f'the active runtime {drift.active_version} — an external install '
            'changed the seed; run `daecore update` to converge',
        )
    if auto_update._seed_dist_version(Path(seed_path)) is None:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            f'could not read the seed version at {seed_path}',
        )
    return DoctorFinding(
        'seed-drift', 'OK', 'the active runtime is current with the pipx seed',
    )


def _check_uninstall_recovery() -> DoctorFinding:
    """Inspect the external uninstall journal even when the home is absent."""
    from daecore.daemon.uninstall_transaction import (
        TransactionIntegrityError,
        read_uninstall_transaction,
    )

    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return DoctorFinding(
            'uninstall-recovery',
            'FAIL',
            f'uninstall recovery journal is invalid: {exc}; rerun the exact '
            '`daecore uninstall` or `daecore install` operation to recover; '
            'do not delete the journal as a stale lock',
        )
    if record is None:
        return DoctorFinding(
            'uninstall-recovery',
            'OK',
            'no uninstall transaction requires recovery',
        )
    if record.phase == 'complete':
        if record.disposition in {'uninstalled', 'purged'}:
            return DoctorFinding(
                'uninstall-recovery',
                'SKIP',
                f'Daecore is {record.disposition}; `daecore install` clears the '
                'startup fence only after rebuilding the home',
            )
        return DoctorFinding(
            'uninstall-recovery',
            'OK',
            f'uninstall transaction completed ({record.disposition})',
        )
    if record.phase == 'prepared':
        return DoctorFinding(
            'uninstall-recovery',
            'WARN',
            'an uninstall was prepared but not committed; the next guarded '
            'Daecore command will roll staging back automatically',
        )
    detail = f'; last error: {record.last_error}' if record.last_error else ''
    return DoctorFinding(
        'uninstall-recovery',
        'FAIL',
        f'a committed uninstall requires automatic roll-forward '
        f'(phase={record.phase}, scope={record.intent.get("scope")}){detail}; '
        'rerun `daecore uninstall` or `daecore install`; do not delete the '
        'journal as a stale lock',
    )


# === Reporting helpers ===


def status_summary(checks: list[DoctorFinding]) -> dict[str, int]:
    return {
        'ok': sum(1 for c in checks if c.status == 'OK'),
        'warn': sum(1 for c in checks if c.status == 'WARN'),
        'fail': sum(1 for c in checks if c.status == 'FAIL'),
        'skip': sum(1 for c in checks if c.status == 'SKIP'),
        'activation': sum(1 for c in checks if c.status == 'ACTIVATION'),
    }


def _serialize_finding(finding: DoctorFinding) -> dict:
    """Render a finding into the JSON-friendly dict shape used by ``report``.

    ``payload=None`` is omitted entirely (no ``"payload": null`` clutter in
    the doctor JSON output); a populated structured payload is serialized
    via :func:`dataclasses.asdict` so nested dataclasses such as
    :class:`EncStoreFailure` round-trip cleanly into JSON.
    """
    row: dict = {
        'name': finding.name,
        'status': finding.status,
        'message': finding.message,
    }
    if finding.detail is not None:
        row['detail'] = finding.detail
    if finding.workspace is not None:
        row['workspace'] = finding.workspace
    if finding.workspace_id is not None:
        # Additive: `workspace` is a display name and can repeat across rows,
        # so a machine consumer needs the id to attribute a finding to exactly
        # one workspace.
        row['workspace_id'] = finding.workspace_id
    if finding.payload is None:
        return row
    if dataclasses.is_dataclass(finding.payload) and not isinstance(finding.payload, type):
        row['payload'] = dataclasses.asdict(finding.payload)
    else:
        row['payload'] = finding.payload
    return row


def report(checks: list[DoctorFinding], memory_stats: dict) -> dict:
    summary = status_summary(checks)
    # ACTIVATION outranks FAIL in the report's top-line status: an
    # applicable-but-inactive feature is the loudest signal the surface can
    # carry, so the worklist leads with it.
    if summary.get('activation'):
        status = 'activation'
    elif summary['fail']:
        status = 'fail'
    elif summary['warn']:
        status = 'warn'
    else:
        status = 'ok'
    return {
        'status': status,
        'summary': summary,
        'checks': [_serialize_finding(finding) for finding in checks],
        'memory': memory_stats,
    }


def safe_run_check(check_fn, *args) -> DoctorFinding:
    """Run a doctor check, converting any unexpected exception into a FAIL.

    Without this wrapper a check that raises (typically a missing
    transitive dependency like ``sqlite_vec`` causing an ImportError on
    ``from daecore import storage``) would propagate up out of the
    ``checks`` list comprehension and crash the entire ``cmd_doctor``
    command — the exact opposite of what doctor is for. Surfacing
    the exception class + message keeps the rest of the report
    visible and actionable.
    """
    name = check_fn.__name__
    if name.startswith('_check_'):
        name = name[len('_check_'):]
    elif name.startswith('_doctor_check_'):
        name = name[len('_doctor_check_'):]
    from daecore.storage.fs_safety import StoreFsUnsafeError

    try:
        return check_fn(*args)
    except StoreFsUnsafeError as exc:
        return DoctorFinding(
            name=name,
            status='SKIP',
            message=(
                f'store filesystem refused this active probe: {exc}; '
                'see the fs-virtualization finding'
            ),
        )
    except Exception as exc:  # noqa: BLE001 — broad by design
        return DoctorFinding(
            name=name,
            status='FAIL',
            message=f'check crashed: {type(exc).__name__}: {exc}',
        )


# === Registry + orchestrator ===


# Ordered registry. Each entry pairs (name, callable, arg_kind). The
# arg_kind tells :func:`run_all_checks` how to invoke the callable; the
# order is preserved in the rendered report so output stays stable across
# releases.
CHECK_REGISTRY: tuple[tuple[str, Callable, str], ...] = (
    ('python', _check_python, ARG_NONE),
    ('runtime-install', _check_runtime_install_isolation, ARG_NONE),
    ('sqlite-vec', _check_sqlite_vec, ARG_NONE),
    ('uninstall-recovery', _check_uninstall_recovery, ARG_NONE),
    ('runtime-current', _check_runtime_current, ARG_NONE),
    ('maintenance-fence', _check_maintenance_fence, ARG_NONE),
    ('live-reindex-watcher', _check_live_reindex_watcher, ARG_CONFIG),
    ('fs-virtualization', _check_fs_virtualization, ARG_CONFIG),
    ('daemon-pidfile', _check_daemon_pidfile, ARG_NONE),
    ('daemon-health', _check_daemon_http_health, ARG_NONE),
    ('mcp-json-paths', _check_mcp_json_paths, ARG_PROJECT_ROOT),
    ('mcp-json-template-hash', _check_mcp_json_template_hash, ARG_PROJECT_ROOT),
    ('codex-cli-config-home', _check_codex_cli_config_home, ARG_PROJECT_ROOT),
    ('config', _check_config, ARG_CONFIG),
    ('env-shadow', _check_env_shadow, ARG_CONFIG),
    ('embedder', _check_embedder_cache, ARG_CONFIG),
    ('reranker', _check_reranker_cache, ARG_CONFIG),
    ('classifier', _check_classifier_cache, ARG_CONFIG),
    ('admission-prototypes', _check_admission_prototypes, ARG_CONFIG),
    ('gpu', _check_gpu, ARG_NONE),
    ('index', _check_index, ARG_CONFIG),
    # Generational index health — which generation is served, what residue is
    # reclaimable around it, whether it verifies, and whether its publication
    # completed. Grouped with `index` because they share the same snapshot.
    ('generation-pointer', _check_generation_pointer, ARG_CONFIG),
    ('generation-artifacts', _check_generation_artifacts, ARG_CONFIG),
    ('generation-integrity', _check_generation_integrity, ARG_CONFIG),
    ('generation-publication', _check_generation_publication, ARG_CONFIG),
    ('schema', _check_schema, ARG_CONFIG),
    ('embed-geometry', _check_embed_geometry, ARG_CONFIG),
    ('source-quality', _check_source_quality, ARG_CONFIG),
    ('live-reindex', _check_live_reindex, ARG_CONFIG),
    ('source-globs', _check_overlapping_sources, ARG_CONFIG),
    ('discovery-cascade-notice', _check_discovery_cascade_notice, ARG_CONFIG),
    ('ingest-perf', _check_ingest_perf, ARG_CONFIG),
    ('residency-decision', _check_residency_decision, ARG_CONFIG),
    ('residency-skip', _check_residency_skip, ARG_CONFIG),
    ('sample-query', _check_sample_query, ARG_CONFIG),
    ('memory-store', _check_memory_store_from_stats, ARG_MEMORY_STATS),
    ('setup-split-scope', _check_setup_split_scope, ARG_PROJECT_ROOT),
    ('setup-sentinel-orphans', _check_setup_sentinel_orphans, ARG_PROJECT_ROOT),
    ('setup-context-binding', _check_setup_context_binding, ARG_PROJECT_ROOT),
    ('setup-schema-version', _check_setup_schema_version, ARG_CONFIG),
    ('bi_temporal_skew_detected', _check_bi_temporal_skew, ARG_CONFIG),
    ('daecore-on-path', _check_daecore_on_path, ARG_NONE),
    ('event-log-errors', _check_event_log_errors, ARG_NONE),
    ('workspace-registry', _check_workspace_registry, ARG_CONFIG),
    ('scanner-flagged', _check_scanner_flagged, ARG_NONE),
    ('env-vars', _check_unknown_env_vars, ARG_NONE),
    ('mcp-rate-limit', _check_mcp_rate_limit_anomaly, ARG_NONE),
    # Encrypted Canonical Storage — surface F-encstore-* failure modes.
    # Slotted before read-audit-rate so the order pin in
    # test_doctor_checks_registry.py keeps holding.
    ('keychain-unreachable-at-startup', _check_keychain_unreachable_at_startup, ARG_CONFIG),
    ('project-key-decrypt-fail', _check_project_key_decrypt_fail, ARG_CONFIG),
    ('page-checksum-mismatch', _check_page_checksum_mismatch, ARG_NONE),
    ('tpm-unavailable-after-opt-in', _check_tpm_unavailable_after_opt_in, ARG_NONE),
    ('machine-derived-tier-refused', _check_machine_derived_tier_refused, ARG_CONFIG),
    ('salience-fire-unverified', _check_salience_fire_unverified, ARG_CONFIG),
    # ACTIVATION-tier checks: surface applicable-but-inactive features loud.
    # Slotted before read-audit-rate so the registry order pin (read-audit-rate
    # stays last) keeps holding.
    ('salience-relay', _check_salience_relay, ARG_CONFIG_PROJECT_ROOT),
    ('reconciler-readback', _check_reconciler_readback, ARG_CONFIG),
    ('plaintext-at-rest', _check_plaintext_at_rest, ARG_CONFIG),
    ('projection-outbox-lag', _check_projection_outbox_lag, ARG_CONFIG),
    # Slotted before read-audit-rate so the registry order pin keeps holding.
    ('setup-template-drift', _check_setup_template_drift, ARG_PROJECT_ROOT),
    ('update-available', _check_update_available, ARG_CONFIG),
    ('seed-drift', _check_seed_drift, ARG_NONE),
    ('reconcile-drift', _check_reconcile_drift, ARG_CONFIG),
    # Slotted before read-audit-rate so the registry order pin keeps holding.
    ('corpus-classifier-stamps', _check_corpus_classifier_stamps, ARG_CONFIG),
    ('read-audit-rate', _check_read_audit_rate, ARG_NONE),
)


def find_check(name: str) -> Callable | None:
    """Return the check callable registered under ``name``, or ``None``.

    Used by ``daecore doctor --fix`` per-check retry paths and by tests
    that want to invoke a single check without walking the whole
    registry.
    """
    for registered_name, fn, _arg_kind in CHECK_REGISTRY:
        if registered_name == name:
            return fn
    return None


# Checks whose body does perceptible-duration blocking work — a localhost
# socket/HTTP probe (daemon-pidfile / daemon-health), a `codex mcp list`
# subprocess (codex-cli-config-home), or a full open-and-integrity-check of
# every encrypted store (page-checksum-mismatch). When ``run_all_checks`` is
# asked for progress these run inside one live phase group so a slow probe
# never reads as a hang; the per-check OK/WARN/FAIL row is still rendered
# afterwards by the caller. Sub-perceptible disk-read checks stay plain.
_SLOW_CHECK_SPINNERS: dict[str, str] = {
    'daemon-pidfile': 'probing daemon pidfile',
    'daemon-health': 'probing daemon /health',
    'codex-cli-config-home': 'checking codex MCP config',
    'page-checksum-mismatch': 'verifying encrypted-store integrity',
    'update-available': 'checking for a newer release',
}


class _IndexSnapshotConfig:
    """Read-only config view whose index path is one pinned generation."""

    def __init__(
        self,
        config,
        *,
        index_base: Path,
        index_path: Path,
        generation: int | None,
        snapshot,
    ):
        self._config = config
        self._doctor_index_pinned = True
        self._doctor_index_base = index_base
        self._doctor_index_generation = generation
        self._doctor_index_snapshot = snapshot
        self.index_path = index_path

    def __getattr__(self, name):
        return getattr(self._config, name)


def run_all_checks(
    config, targets: Sequence[WorkspaceTarget], *, progress: bool = False,
) -> tuple[list[DoctorFinding], dict]:
    """Run every check in :data:`CHECK_REGISTRY` and gather memory stats.

    Returns ``(checks, memory_stats)``. ``memory_stats`` is computed once
    here so callers (renderer, ``--fix`` dispatcher) reuse the same
    snapshot. The ``memory-store`` row in ``checks`` is built from this
    snapshot rather than calling the store a second time.

    ``targets`` carries the workspace roots the workspace-scoped checks run
    against — one per registered workspace in the default global run, or a
    single unlabeled root under ``--project-root`` / an empty registry.
    Install-global checks run exactly once regardless; workspace-scoped
    checks (``ARG_PROJECT_ROOT`` / ``ARG_CONFIG_PROJECT_ROOT``) run once per
    target with the target's label stamped onto each finding, so the verdict
    never depends on the process working directory.

    Dispatch is driven by each registry entry's ``arg_kind`` so adding a
    new check is a single-line registry edit; no parallel update to a
    name-keyed if-else block.

    ``progress`` (set by the human-rendered ``daecore doctor`` path, never
    by ``--json``) runs the memory-store read and each network/subprocess/
    integrity probe inside ONE live phase group: on a capable terminal a
    single line morphs through the slow probes and settles nothing, while
    captured/piped streams keep the announce/settle record so logs still
    show what ran. Control flow and the returned findings are identical
    with or without it.
    """
    import contextlib
    import dataclasses

    if not targets:
        raise ValueError('run_all_checks requires at least one workspace target')

    index_config = config
    index_base: Path | None = None
    index_snapshot_token = None
    index_snapshot_error: str | None = None
    from daecore.storage import index_generations as gens

    try:
        index_base = Path(config.index_path)
        snapshot = gens.capture_generation_snapshot(index_base)
        index_snapshot_token = snapshot.token
        index_config = _IndexSnapshotConfig(
            config,
            index_base=index_base,
            index_path=snapshot.path,
            generation=snapshot.generation,
            snapshot=snapshot,
        )
    except gens.GenerationSnapshotChangedError:
        index_snapshot_error = 'active index changed repeatedly during doctor snapshot'
    except Exception:  # noqa: BLE001 — the registered index checks report it.
        pass

    def _stamped(finding: DoctorFinding, target: WorkspaceTarget) -> DoctorFinding:
        if target.label is None:
            return finding
        # The label renders; the id routes. Stamping both keeps `--fix` from
        # ever having to infer a root from presentation text.
        return dataclasses.replace(
            finding, workspace=target.label, workspace_id=target.workspace_id,
        )

    with (term.phases(stream=sys.stdout) if progress
          else contextlib.nullcontext()) as ph:
        def _probe(label: str | None):
            """The probe's live phase, or a no-op scope for fast/quiet checks."""
            if ph is None or label is None:
                return contextlib.nullcontext()
            return ph.phase(label)

        with _probe('reading memory store'):
            memory_stats = _memory_stats(config)

        ws_configs: dict = {}

        def _workspace_config(target: WorkspaceTarget):
            """The target root's OWN resolved config, cached per root.

            A per-workspace check runs under the config that governs THAT
            workspace — never the invocation directory's ``daecore.toml``,
            which would silently apply one repo's settings to every other. A
            root whose config fails to parse yields a FAIL finding for that
            workspace instead of aborting the global report.
            """
            cached = ws_configs.get(target.root)
            if cached is None:
                from daecore.config import load_config
                try:
                    cached = (load_config(None, repo_root=target.root), None)
                except Exception as exc:  # noqa: BLE001 — surfaced as the finding
                    cached = (None, DoctorFinding(
                        name='config',
                        status='FAIL',
                        message=f'workspace config failed to load: {exc}',
                    ))
                ws_configs[target.root] = cached
            return cached

        checks: list[DoctorFinding] = []
        for name, fn, arg_kind in CHECK_REGISTRY:
            label = _SLOW_CHECK_SPINNERS.get(name) if progress else None
            with _probe(label):
                if arg_kind == ARG_NONE:
                    checks.append(safe_run_check(fn))
                elif arg_kind == ARG_CONFIG:
                    # Every config-scoped check observes the same serving
                    # generation. The proxy changes only index_path; checks
                    # that need the logical base use _doctor_index_base.
                    checks.append(safe_run_check(fn, index_config))
                elif arg_kind == ARG_PROJECT_ROOT:
                    for target in targets:
                        checks.append(_stamped(safe_run_check(fn, target.root), target))
                elif arg_kind == ARG_CONFIG_PROJECT_ROOT:
                    for target in targets:
                        ws_config, ws_failure = _workspace_config(target)
                        if ws_failure is not None:
                            checks.append(_stamped(ws_failure, target))
                            continue
                        checks.append(
                            _stamped(safe_run_check(fn, ws_config, target.root), target)
                        )
                elif arg_kind == ARG_MEMORY_STATS:
                    # Reuse the precomputed snapshot rather than re-reading the store.
                    checks.append(fn(memory_stats))
                else:
                    raise ValueError(
                        f"check {name!r} has unknown arg_kind {arg_kind!r}; "
                        f"expected one of {sorted(_VALID_ARG_KINDS)}"
                    )

    if index_snapshot_error is None and index_snapshot_token is not None:
        try:
            if gens.generation_token(index_base) != index_snapshot_token:
                index_snapshot_error = 'active index changed during doctor; retry the report'
        except Exception as exc:  # noqa: BLE001 — identity loss invalidates the report.
            index_snapshot_error = (
                'active index identity became unreadable during doctor: '
                f'{type(exc).__name__}: {exc}'
            )
    if index_snapshot_error is not None:
        drift_finding = DoctorFinding('index', 'FAIL', index_snapshot_error)
        for i, finding in enumerate(checks):
            if finding.name == 'index' and finding.workspace_id is None:
                checks[i] = drift_finding
                break
        else:
            checks.append(drift_finding)

    return checks, memory_stats


def run_fix(
    *,
    checks: list[DoctorFinding],
    memory_stats: dict,
    config,
    targets: Sequence[WorkspaceTarget],
    yes: bool,
    dry_run: bool,
    flow=None,
) -> int:
    """Drive the safety-tier remediation pass over ``checks``.

    Returns 0 when every fixable finding is resolved (or there were no
    fixable findings); 1 when at least one remediation failed or
    required a prompt the operator didn't pass with --yes.

    A finding stamped with a workspace id is repaired against that workspace's
    registered root (the same root its check ran against); unstamped findings
    use the first target. Repairs for the same underlying plan deduplicate per
    root, never across roots.

    Routing keys on the registry's ``workspace_id``, never on the display
    label: labels come from directory basenames, so one workspace can be named
    exactly what another workspace's label renders as, and routing by text
    would silently apply a repair — including the approval-free AUTO tier — to
    the wrong repository.
    """
    from dataclasses import replace

    from daecore.cli.approval import ApprovalDecision, approve_binary
    from daecore.doctor.remediation import (
        RemediationContext,
        RemediationOutcome,
        SafetyTier,
        apply_resolved_remediation,
        resolve_remediation,
    )

    if not targets:
        raise ValueError('run_fix requires at least one workspace target')
    routed = [t for t in targets if t.workspace_id is not None]
    root_by_id = {t.workspace_id: t.root for t in routed}
    if len(root_by_id) != len(routed):
        # The registry mints unique ids, so this is unreachable from a healthy
        # registry — and precisely why it must abort rather than pick a winner:
        # a collapsed key means some repair would be applied to a root nothing
        # asked for.
        raise ValueError(
            'doctor workspace targets carry duplicate workspace ids; refusing '
            'to apply repairs that cannot be routed to exactly one root'
        )
    default_root = targets[0].root

    def _ctx_for(finding: DoctorFinding) -> RemediationContext:
        # An unstamped (install-global or single-target) finding has no id and
        # falls through to the default root; `None` is never a key above.
        return RemediationContext(
            project_root=root_by_id.get(finding.workspace_id, default_root),
            yes=yes,
            dry_run=dry_run,
            config=config,
        )

    # Resolve tier/applicability for the complete pass before applying any
    # repair. PROMPT approval then selects rows from this unchanged plan;
    # AUTO remains approval-free and INTERACTIVE/UNFIXABLE never gains an
    # apply path from --yes. Per-finding contexts carry the finding's own
    # workspace root so a multi-workspace pass plans each repair where its
    # check ran.
    resolution_cache: dict[str, object] = {}
    planned = [
        (
            finding,
            resolve_remediation(
                finding.name,
                finding.status,
                ctx=_ctx_for(finding),
                cache=resolution_cache,
            ),
        )
        for finding in checks
    ]
    if flow is not None:
        flow.stage(
            'resolved',
            'Resolved remediation plan',
            detail=f'{sum(1 for finding, _plan in planned if finding.status != "OK")} '
                   'applicable finding(s)',
        )
    prompt_approvals: dict[int, ApprovalDecision] = {}
    prompt_count = sum(
        1
        for finding, plan in planned
        if finding.status != 'OK' and plan.entry.tier is SafetyTier.PROMPT
    )
    if flow is not None:
        flow.stage(
            'approval' if prompt_count and not dry_run else 'preflight',
            'Repair approval',
            detail=(
                'dry-run; approval not required'
                if dry_run
                else f'{prompt_count} PROMPT repair(s) via '
                     f'{"--yes" if yes else "interactive confirmation"}'
                if prompt_count
                else 'AUTO repairs require no approval; manual repairs remain manual'
            ),
        )
    for index, (finding, plan) in enumerate(planned):
        if finding.status == 'OK' or plan.entry.tier is not SafetyTier.PROMPT:
            continue
        prompt_approvals[index] = approve_binary(
            prompt=f'{plan.entry.description} Apply this repair?',
            assume_yes=yes,
            dry_run=dry_run,
            stream=sys.stderr,
        )

    if flow is not None:
        flow.stage(
            'apply',
            'Preview remediation plan' if dry_run else 'Apply remediation plan',
            detail='dry-run' if dry_run else 'tier-gated unchanged plan',
        )
    fix_rows: list[dict] = []
    any_unresolved = False
    applied_outcomes: dict[str, RemediationOutcome] = {}
    for index, (finding, plan) in enumerate(planned):
        name = finding.name
        status = finding.status
        if status == 'OK':
            fix_rows.append({
                'name': name,
                'status': status,
                'tier': 'auto',
                'remediation': 'noop',
                'detail': '',
            })
            continue
        approval = prompt_approvals.get(index)
        if approval is not None and not approval.approved:
            outcome = RemediationOutcome(
                status='prompt-required',
                detail=(
                    f'{plan.entry.description} {approval.detail}'.strip()
                    if approval.detail
                    else f'{plan.entry.description} Repair was not approved.'
                ),
            )
        else:
            finding_ctx = _ctx_for(finding)
            row_ctx = replace(finding_ctx, yes=True) if approval is not None else finding_ctx
            if plan.execution_key and plan.execution_key in applied_outcomes:
                outcome = applied_outcomes[plan.execution_key]
            else:
                outcome = apply_resolved_remediation(plan, ctx=row_ctx)
                if plan.execution_key:
                    applied_outcomes[plan.execution_key] = outcome
        if outcome.status in ('error', 'prompt-required', 'skipped', 'sidecar'):
            any_unresolved = True
        fix_rows.append({
            'name': name,
            'status': status,
            'tier': plan.entry.tier.value,
            'remediation': outcome.status,
            'detail': outcome.detail,
        })

    # The step glyph reflects the REMEDIATION outcome, not the finding status:
    # a WARN that got fixed is a ✓, an OK left untouched is a ✓, an error or a
    # prompt the operator didn't pass with --yes is a ✗, a deferred/sidecar
    # remediation is a ‒. term has no 'warn' status, so unresolvable-by-design
    # rows ('skipped'/'sidecar') use 'skip'.
    _remediation_status = {
        'fixed': 'ok',
        'noop': 'ok',
        'error': 'fail',
        'prompt-required': 'fail',
        'skipped': 'skip',
        'sidecar': 'skip',
    }
    if flow is None:
        term.header('daecore doctor', 'fix (dry-run)' if dry_run else 'fix', stream=sys.stdout)
    for row in fix_rows:
        # Detail keeps the remediation + tier text the operator (and tests)
        # rely on: "(auto) fixed", "(prompt) prompt-required", etc., plus any
        # remediation note appended after a separator.
        displayed_remediation = (
            'would fix'
            if dry_run and row['remediation'] == 'fixed'
            else row['remediation']
        )
        detail = f"({row['tier']}) {displayed_remediation}"
        if row['detail']:
            detail += f" — {row['detail']}"
        term.step(
            'info'
            if dry_run and row['remediation'] == 'fixed'
            else _remediation_status.get(row['remediation'], 'info'),
            row['name'],
            detail=detail,
            stream=sys.stdout,
        )
    if any_unresolved:
        if flow is not None:
            flow.stage(
                'verify',
                'Verify remediation preview' if dry_run else 'Verify remediation',
                detail='unresolved findings remain',
            )
        if flow is not None:
            flow.finish(
                'failed',
                detail=(
                    'preview found actions that still require an operator'
                    if dry_run
                    else 'operator or manual action remains'
                ),
            )
        else:
            term.summary(
                'some findings need operator action; re-run with --yes for '
                'PROMPT-tier items, or address UNFIXABLE rows manually',
                ok=False,
                stream=sys.stdout,
            )
        return 1
    if flow is not None:
        flow.stage(
            'verify',
            'Verify remediation preview' if dry_run else 'Verify remediation',
            detail=(
                'all fixable findings have an applicable plan'
                if dry_run
                else 'all fixable findings resolved'
            ),
        )
        flow.finish(
            'ready',
            detail=(
                    'applicable repair plan verified; no changes applied'
                if dry_run
                else 'all fixable findings resolved'
            ),
        )
    else:
        term.summary('all fixable findings resolved', stream=sys.stdout)
    return 0
