"""Append-only NDJSON query log shared by MCP server + Console UI.

The MCP server appends one line per ``recall_*`` / ``brief``
call. The Daecore Console UI tails the file and emits SSE events to
subscribed clients. Schema lives here so both sides stay in sync.

Default path: ``~/.daecore/queries.jsonl`` (auto-created on first write).
Override: ``DAECORE_QUERY_LOG_PATH=/some/path.jsonl``.
Disable:  ``DAECORE_QUERY_LOG=0`` (writes become no-ops).

Weak-recall eval-candidate mining lives in
``daecore.observability.eval_candidates``; ``append_recall`` calls into
it on every successful append. ``read_eval_candidates`` is re-exported
here for back-compat with callers that read both surfaces through this
module.

Retention: 30 days, pruned on demand via ``prune_stale()``. The MCP
server calls it once at startup; the UI server calls it periodically.
Pruning is idempotent — concurrent prunes are safe because each one
rewrites the file in place (with a tmp + atomic rename on POSIX;
best-effort on Windows where the atomic rename can race with readers).

Schema:
    {
      "id":             "q-<ISO>-<micro>",   // sortable string
      "ts":             "2026-04-30T14:32:18.443Z",
      "tool":           "recall_risks" | "brief" | ...,
      "query":          "<raw query text>",
      "chunk_count":    <int>,
      "duration_ms":    <int>,
      "cache_hit":      <bool>,
      "max_results":    <int?>,
      "agent_runtime":  "<normalized name?>",
      "agent_session":  "<session-id?>",
      "chunks": [
        {
          "chunk_id":     "<sha256-prefix>",
          "source":       "<source name>",
          "source_path":  "<repo-relative posix>",
          "section_path": "## ...",
          "score":        <float 0-1>,
          "score_layers": { "final": <float> },
          // memory-channel rows additionally carry (all optional):
          //   memory_id, rank (1-based final rank), ranking_pipeline,
          //   score_kind, degradation_reason, drop_reason,
          //   shown ("delivered" | "computed_only"),
          //   pending_projection
        }
      ]
    }

``agent_runtime`` and ``agent_session`` are optional on writers and
readers for back-compat with older entries.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from daecore import envconf
from daecore.observability.eval_candidates import (
    eval_candidate_path as eval_candidate_path,
)
from daecore.observability.eval_candidates import (
    maybe_append_eval_candidate as _maybe_append_eval_candidate,
)
from daecore.observability.eval_candidates import (
    read_eval_candidates as read_eval_candidates,  # re-export for callers reading through query_log
)
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.observability.semconv import validate_event_record

# 30 days; matches the Console query-log retention contract.
RETENTION_DAYS: int = 30

# ``~/.daecore/`` is also where ``console.json`` (layout) and
# ``console_umap.json`` (UMAP cache) live.
DEFAULT_LOG_FILENAME: str = 'queries.jsonl'


def reindex_log_path() -> Path:
    """``~/.daecore/reindex_events.jsonl`` (override: ``DAECORE_REINDEX_LOG_PATH``).

    Append-only NDJSON, written by the MCP server's live-reindex
    pipeline. Console UI tails it for SSE event delivery — same shape
    as ``queries.jsonl`` but per-file events instead of per-recall.
    """
    override = envconf.get('DAECORE_REINDEX_LOG_PATH')
    if override:
        return Path(override).expanduser()
    from daecore.paths import home
    return home() / 'reindex_events.jsonl'


def log_path() -> Path:
    """Resolve the active queries.jsonl path, honoring DAECORE_QUERY_LOG_PATH."""
    override = envconf.get('DAECORE_QUERY_LOG_PATH')
    if override:
        return Path(override).expanduser()
    from daecore.paths import home
    return home() / DEFAULT_LOG_FILENAME


def is_enabled() -> bool:
    """``DAECORE_QUERY_LOG=0`` → False, anything else → True (default on)."""
    return bool(envconf.get('DAECORE_QUERY_LOG'))


def append_recall(
    *,
    tool: str,
    query: str,
    results: list[dict[str, Any]],
    duration_ms: float,
    cache_hit: bool = False,
    max_results: int | None = None,
    agent_runtime: str | None = None,
    agent_session: str | None = None,
    query_facet: str | None = None,
    expansion: dict[str, Any] | None = None,
) -> str | None:
    """Append one entry. Returns the entry id, or None if disabled / failed.

    ``expansion`` carries the adaptive top-k decision for this recall
    (triggers fired, original/expanded K) when an expansion ran — the
    instrumentation the per-trigger kill rules are adjudicated against.

    ``results`` is a list of searcher result dicts (see
    ``searcher._to_result``). ``max_results`` is the K parameter the
    caller requested — separate from ``chunk_count`` (results returned),
    needed to distinguish "agent asked for 5 hits" from "agent asked for
    20 but only 5 matched."

    ``agent_runtime`` and ``agent_session`` carry per-call producer
    attribution captured server-side from MCP ``client_info.name`` and
    the session id. Both are optional on the writer for back-compat;
    once attribution ships across the call surface they should always
    be populated.

    Best-effort: any IO error is swallowed silently — query logging must
    never break the recall response. Errors logged to stderr.
    """
    if not is_enabled():
        return None
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = _build_entry(
            tool=tool,
            query=query,
            results=results,
            duration_ms=duration_ms,
            cache_hit=cache_hit,
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            query_facet=query_facet,
        )
        if expansion:
            entry['expansion'] = expansion
        issues = validate_event_record('queries', entry, file=path.name)
        if issues:
            print(
                f'daecore query_log: dropped invalid event ({issues[0].message})',
                file=sys.stderr,
            )
            return None
        line = json.dumps(entry, ensure_ascii=False, separators=(',', ':')) + '\n'
        _rotate_append(path, line)
        _maybe_append_eval_candidate(entry)
        return entry['id']
    except OSError as e:
        # Don't surface to the caller — logging is best-effort. But
        # noisy stderr surfaces real misconfiguration (read-only home,
        # disk full) rather than letting failures pile up silently.
        print(
            f'daecore query_log: append failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return None


def _build_entry(
    *,
    tool: str,
    query: str,
    results: list[dict[str, Any]],
    duration_ms: float,
    cache_hit: bool,
    max_results: int | None = None,
    agent_runtime: str | None = None,
    agent_session: str | None = None,
    query_facet: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    iso_ts = now.strftime('%Y-%m-%dT%H:%M:%S.') + f'{now.microsecond // 1000:03d}Z'
    # Sortable id: ``q-{ISO_compact}-{microsecond_remainder}``.
    # Microsecond suffix prevents collisions when two recalls land in
    # the same millisecond (unlikely but happens under aggressive
    # parallel agents).
    compact = now.strftime('%Y-%m-%dT%H%M%S-%f')
    entry_id = f'q-{compact}'

    chunks = [_chunk_summary(r) for r in (results or [])]

    entry: dict[str, Any] = {
        'id': entry_id,
        'ts': iso_ts,
        'tool': tool,
        'query': query,
        'chunk_count': len(chunks),
        'duration_ms': int(round(duration_ms)),
        'cache_hit': bool(cache_hit),
        'chunks': chunks,
    }
    if max_results is not None:
        entry['max_results'] = int(max_results)
    if agent_runtime is not None:
        entry['agent_runtime'] = agent_runtime
    if agent_session is not None:
        entry['agent_session'] = agent_session
    if query_facet is not None:
        entry['query_facet'] = query_facet
    return entry


def _chunk_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Project a searcher result dict into the schema's chunk shape.

    Tolerant of missing fields. Older code paths might not include
    ``chunk_id``; falls back to derived synthetics rather than raising.
    """
    score = result.get('score')
    out: dict[str, Any] = {
        'chunk_id': result.get('chunk_id') or result.get('id') or '',
        'source': result.get('source', '?'),
        'source_path': result.get('source_path') or '',
        'section_path': result.get('section_path'),
        'score': round(float(score), 4) if score is not None else None,
    }
    # score_layers is the per-retrieval-layer breakdown the Debug panel
    # surfaces. MCP recalls only know the fused/reranked score, so the
    # final layer is recorded here; the UI Debug endpoint fills the
    # 4-way breakdown when running its own queries.
    if score is not None:
        out['score_layers'] = {'final': round(float(score), 4)}
    # Coordinate-conditioned ranking attaches its per-row feature layer
    # under 'oci' (shadow mode included) — recorded so logged queries carry
    # ranking-calibration training features alongside the final score.
    oci = result.get('oci')
    if isinstance(oci, dict):
        out.setdefault('score_layers', {})['oci'] = oci
    # Memory-channel rows carry their ranking identity and disposition so a
    # log read reconstructs rank, pipeline, score kind, degradation, and why
    # a memory did or did not surface — without re-running retrieval. All
    # optional: corpus rows and older writers simply omit them.
    for key in (
        'memory_id', 'rank', 'ranking_pipeline', 'score_kind',
        'degradation_reason', 'drop_reason', 'shown',
        'pending_projection',
    ):
        value = result.get(key)
        if value is not None:
            out[key] = value
    return out


def prune_stale(*, retention_days: int = RETENTION_DAYS) -> int:
    """Drop entries older than ``retention_days``. Returns count dropped.

    Idempotent: rewrites in place with a tmp + atomic rename on POSIX.
    On Windows the rename can race with active readers; the race is
    accepted because the alternative (file lock) blocks the MCP startup
    path. Worst case a reader misses one line on the cut boundary.
    """
    if not is_enabled():
        return 0
    path = log_path()
    if not path.exists():
        return 0

    cutoff = datetime.now(UTC) - timedelta(days=retention_days)

    survivors: list[str] = []
    dropped = 0
    try:
        with open(path, encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.rstrip('\n')
                if not line.strip():
                    continue
                ts = _parse_entry_ts(line)
                if ts is None or ts >= cutoff:
                    survivors.append(line)
                else:
                    dropped += 1
    except OSError as e:
        print(
            f'daecore query_log: prune read failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return 0

    if dropped == 0:
        return 0

    try:
        # tempfile in same dir → atomic rename across the same filesystem.
        fd, tmp_name = tempfile.mkstemp(
            prefix='.queries-',
            suffix='.jsonl',
            dir=str(path.parent),
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        with open(tmp_path, 'w', encoding='utf-8') as f:
            for line in survivors:
                f.write(line)
                f.write('\n')
        os.replace(tmp_path, path)
    except OSError as e:
        print(
            f'daecore query_log: prune rewrite failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return 0
    return dropped


def _parse_entry_ts(line: str) -> datetime | None:
    """Best-effort parse the ``ts`` field. Bad lines treated as recent (kept)."""
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    ts_str = obj.get('ts')
    if not isinstance(ts_str, str):
        return None
    # Schema uses RFC 3339 with 'Z' suffix; fromisoformat needs +00:00.
    try:
        return datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
    except ValueError:
        return None


def read_entries(
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    source: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Read entries with optional time/source filtering. UI server consumer.

    Returns ``(entries, total_matching)``. ``total_matching`` counts ALL
    entries that pass the filter, not just the paginated slice — needed
    for the Queries panel's pagination footer.

    Streams the file in one pass (no in-memory full buffer for huge logs).
    """
    path = log_path()
    if not path.exists():
        return [], 0

    matched: list[dict[str, Any]] = []
    total = 0
    try:
        with open(path, encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.rstrip('\n')
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not _entry_matches(entry, since=since, until=until, source=source):
                    continue
                total += 1
                matched.append(entry)
    except OSError:
        return [], 0

    # Newest-first ordering — the UI's Queries panel scrolls from now backward.
    matched.sort(key=lambda e: e.get('ts', ''), reverse=True)
    end = offset + limit if limit is not None else len(matched)
    return matched[offset:end], total


def _entry_matches(
    entry: dict[str, Any],
    *,
    since: datetime | None,
    until: datetime | None,
    source: str | None,
) -> bool:
    if source is not None:
        if not any(c.get('source') == source for c in entry.get('chunks') or []):
            return False
    if since is None and until is None:
        return True
    ts_str = entry.get('ts')
    if not isinstance(ts_str, str):
        return True  # malformed, but don't filter out
    try:
        ts = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
    except ValueError:
        return True
    if since is not None and ts < since:
        return False
    if until is not None and ts > until:
        return False
    return True


def truncate() -> bool:
    """Empty the query log. UI's Settings → Clear log maps here.

    Returns True if the file was cleared (or didn't exist), False on
    IO error.
    """
    path = log_path()
    try:
        if path.exists():
            # Truncate rather than delete — keeps perms / parent dir
            # consistent and avoids a TOCTOU window where the file is
            # gone and a writer races to recreate it with default umask.
            with open(path, 'w', encoding='utf-8'):
                pass
        return True
    except OSError as e:
        print(
            f'daecore query_log: truncate failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return False


def _now_monotonic_ms() -> float:
    """Coarse monotonic timestamp helper for callers that just want a
    "time recently active" check without parsing entries; callers measure
    the file mtime instead.
    """
    return time.monotonic() * 1000


__all__ = [
    'DEFAULT_LOG_FILENAME',
    'RETENTION_DAYS',
    'append_recall',
    'eval_candidate_path',
    'is_enabled',
    'log_path',
    'prune_stale',
    'read_entries',
    'read_eval_candidates',  # re-exported from eval_candidates
    'reindex_log_path',
    'truncate',
]
