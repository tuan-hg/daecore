"""Append-only NDJSON audit log for Salience firing decisions.

The daemon writes one line per real gate outcome — FIRE / NUDGE / SKIP — so the
firing engine's behavior is observable and the generic adoption-nudge cooldown
is tunable (observe how often NUDGE surfaces, then adjust
``[salience].nudge_cooldown_seconds``). The kill-switch (`disabled`) and cold
(`daemon_cold`) early returns are NOT logged here: they are not decisions, just
states where the engine never ran.

Default path: ``~/.daecore/salience_decisions.jsonl`` (auto-created on first
write). Override: ``DAECORE_SALIENCE_LOG_PATH=/some/path.jsonl``.
Disable:  ``DAECORE_SALIENCE_LOG=0`` (writes become no-ops).

Schema:
    {
      "ts":         "2026-06-21T14:32:18.443Z",
      "decision":   "fire" | "nudge" | "skip",
      "top_score":  <float?>,   // best candidate score this turn (null when none)
      "token_cost": <int>,      // tokens charged (0 on skip)
      "fired":      <int>,      // count of surfaced inferred memories (fire only)
      "fired_facets":  ["trap", "observation", ...],   // content_type per surfaced record (fire only)
      "fired_standings": ["provisional", ...],         // derived standing per surfaced record (fire only)
      "fired_record_ids": ["m1", ...],   // record ids of surfaced memories (fire only)
      "duration_ms": <int?>,   // wall time of the engine.evaluate() call, when measured
      "reasons":    ["below_relevance", ...],   // drop/skip reasons
      "session":    "<session-id?>",
      "zone":       "<zone?>",
      "channel":    "prompt" | "tool" | "code",  // firing lane (per-lane budget telemetry)
      "corpus_workspace_unresolved": true,  // present+true only when the corpus channel
                                             // this turn was fail-closed to empty because
                                             // no request/active workspace resolved (the
                                             // same condition the interactive recall tools
                                             // annotate) — omitted otherwise
      "monitor_candidates": [                // present only when generated-memory candidates
        {                                    // were computed this turn. MONITOR-ONLY: these
          "memory_id": "m1",                 // were never rendered, never budgeted, never
          "score": 0.83,                     // activated — recorded with their score identity
          "score_kind": "hybrid_fused",      // so the future relevance calibration reads
          "content_type": "decision",        // real-traffic distributions without any
          "standing": "provisional"            // attribution only.
        }
      ]
    }

``fired_facets`` / ``fired_standings`` make the observation-vs-actionable fire mix
and attribution standing measurable from the log (otherwise only the count is known).

Best-effort: any IO error is swallowed (an audit-write failure must never break a
firing decision); errors surface on stderr so real misconfiguration is visible.
"""
from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.observability.rotate import (
    read_rotated_lines,
    rotated_log_paths,
    truncate_rotated_log,
)
from daecore.observability.semconv import validate_event_record

DEFAULT_LOG_FILENAME: str = 'salience_decisions.jsonl'
_VALID_DECISIONS = frozenset({'fire', 'nudge', 'skip'})


def log_path() -> Path:
    """Resolve the active log path, honoring ``DAECORE_SALIENCE_LOG_PATH``."""
    override = envconf.get('DAECORE_SALIENCE_LOG_PATH')
    if override:
        return Path(override).expanduser()
    from daecore.paths import home
    return home() / DEFAULT_LOG_FILENAME


def is_enabled() -> bool:
    """``DAECORE_SALIENCE_LOG=0`` -> False, anything else -> True (default on)."""
    return bool(envconf.get('DAECORE_SALIENCE_LOG'))


def append_decision(
    *,
    decision: str,
    top_score: float | None = None,
    token_cost: int = 0,
    fired: int = 0,
    fired_facets: tuple[str | None, ...] | list[str | None] = (),
    fired_standings: tuple[str | None, ...] | list[str | None] = (),
    fired_record_ids: tuple[str, ...] | list[str] = (),
    duration_ms: int | None = None,
    reasons: tuple[str, ...] | list[str] = (),
    session_id: str | None = None,
    zone: str | None = None,
    channel: str | None = None,
    corpus_workspace_unresolved: bool = False,
    monitor_candidates: tuple[dict, ...] | list[dict] = (),
) -> bool:
    """Append one fire/nudge/skip audit entry. Returns True if written.

    Skips the write (returns False) when logging is disabled or ``decision`` is
    not one of fire/nudge/skip — kill-switch / cold states are not decisions and
    are never recorded here.
    """
    if not is_enabled():
        return False
    if decision not in _VALID_DECISIONS:
        return False
    try:
        now = datetime.now(UTC)
        iso_ts = now.strftime('%Y-%m-%dT%H:%M:%S.') + f'{now.microsecond // 1000:03d}Z'
        entry: dict[str, Any] = {
            'ts': iso_ts,
            'decision': decision,
            'top_score': round(float(top_score), 4) if top_score is not None else None,
            'token_cost': int(token_cost),
            'fired': int(fired),
            'reasons': list(reasons),
        }
        if fired_facets:
            entry['fired_facets'] = list(fired_facets)
        if fired_standings:
            entry['fired_standings'] = list(fired_standings)
        if fired_record_ids:
            entry['fired_record_ids'] = list(fired_record_ids)
        if duration_ms is not None:
            entry['duration_ms'] = int(duration_ms)
        if session_id is not None:
            entry['session'] = session_id
        if zone is not None:
            entry['zone'] = zone
        if channel is not None:
            entry['channel'] = channel
        if corpus_workspace_unresolved:
            entry['corpus_workspace_unresolved'] = True
        if monitor_candidates:
            entry['monitor_candidates'] = [dict(c) for c in monitor_candidates]
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        issues = validate_event_record(
            'salience_decisions',
            entry,
            file=path.name,
        )
        if issues:
            print(
                f'daecore salience_audit: dropped invalid decision '
                f'({issues[0].message})',
                file=sys.stderr,
            )
            return False
        line = json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n'
        _rotate_append(path, line)
        return True
    except OSError as e:
        print(
            f'daecore salience_audit: append failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return False


def read_entries(*, limit: int | None = None) -> list[dict[str, Any]]:
    """Read audit entries newest-first. Tolerant of malformed lines (skipped)."""
    path = log_path()
    if not rotated_log_paths(path):
        return []
    out: list[dict[str, Any]] = []
    try:
        rows = read_rotated_lines(path)
    except OSError:
        return []
    for _segment, _line_number, raw_line in rows:
        line = raw_line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict):
            out.append(entry)
    out.sort(key=lambda entry: str(entry.get('ts') or ''), reverse=True)
    return out[:limit] if limit is not None else out


def truncate() -> bool:
    """Empty the audit log. Returns True if cleared (or absent), False on error."""
    path = log_path()
    try:
        truncate_rotated_log(path)
        return True
    except OSError as e:
        print(
            f'daecore salience_audit: truncate failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return False


__all__ = [
    'DEFAULT_LOG_FILENAME',
    'append_decision',
    'is_enabled',
    'log_path',
    'read_entries',
    'truncate',
]
