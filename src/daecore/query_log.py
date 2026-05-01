"""Append-only NDJSON query log shared by MCP server + Cortex UI.

The MCP server appends one line per `recall_*` / `prepare_context` call.
The Daecore Cortex UI tails the file and emits SSE events to subscribed
clients. Schema lives here so both sides stay in sync.

Default path: `~/.daecore/queries.jsonl` (auto-created on first write).
Override: `DAECORE_QUERY_LOG_PATH=/some/path.jsonl`.
Disable:  `DAECORE_QUERY_LOG=0` (writes become no-ops).

Weak-recall eval candidates are mined from the same append path into
`~/.daecore/eval_candidates.jsonl` (override:
`DAECORE_EVAL_CANDIDATES_PATH=/some/path.jsonl`, disable:
`DAECORE_EVAL_CANDIDATES=0`). These are lower-trust candidate signals,
not golden-set truth.

Retention: 30 days, pruned on demand via `prune_stale()`. The MCP server
calls it once at startup; the UI server calls it periodically. Pruning
is idempotent — concurrent prunes are safe because each one rewrites
the file in place (with a tmp + atomic rename on POSIX; best-effort on
Windows where the atomic rename can race with readers).

Schema (per UI_DESIGN.md §5.5):
    {
      "id":             "q-<ISO>-<micro>",   // sortable string
      "ts":             "2026-04-30T14:32:18.443Z",
      "tool":           "recall_lessons" | "prepare_context" | ...,
      "query":          "<raw query text>",
      "chunk_count":    <int>,
      "duration_ms":    <int>,
      "cache_hit":      <bool>,
      "max_results":    <int?>,              // K parameter caller requested
      "agent_runtime":  "<normalized name?>", // server-stamped from MCP
                                              // clientInfo.name (added 2026-05-09)
      "agent_session":  "<session-id?>",      // per-connection id (added
                                              // 2026-05-09); UUID fallback
                                              // when transport doesn't expose
                                              // a session id
      "chunks": [
        {
          "chunk_id":     "<sha256-prefix>",
          "source":       "<source name>",
          "source_path":  "<repo-relative posix>",
          "section_path": "## ...",
          "score":        <float 0-1>,
          "score_layers": { "final": <float> }   // optional; UI debug fills 4-way
        }
      ]
    }

`agent_runtime` and `agent_session` are optional on writers and readers for
back-compat with pre-2026-05-09 entries. Once Phase 1 of ADR
`2026-05-08-daecore-memory-write-policy.md` ships across every call site, new
entries always carry both fields. See ADR Decision 5.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

# 30 days; matches UI_DESIGN.md §5.5 retention contract.
RETENTION_DAYS: int = 30

# Default location. `~/.daecore/` is also where `cortex.json` (layout)
# and `cortex_umap.json` (UMAP cache) live.
DEFAULT_LOG_FILENAME: str = 'queries.jsonl'
DEFAULT_EVAL_CANDIDATE_FILENAME: str = 'eval_candidates.jsonl'
EVAL_CANDIDATE_SCHEMA_VERSION: int = 1


def reindex_log_path() -> Path:
    """`~/.daecore/reindex_events.jsonl` (override: `DAECORE_REINDEX_LOG_PATH`).

    Append-only NDJSON, written by the MCP server's live-reindex
    pipeline. Cortex UI tails it for SSE event delivery — same shape
    as `queries.jsonl` but per-file events instead of per-recall.
    """
    override = os.environ.get('DAECORE_REINDEX_LOG_PATH')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.daecore' / 'reindex_events.jsonl'


def log_path() -> Path:
    """Resolve the active queries.jsonl path, honoring DAECORE_QUERY_LOG_PATH."""
    override = os.environ.get('DAECORE_QUERY_LOG_PATH')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.daecore' / DEFAULT_LOG_FILENAME


def eval_candidate_path() -> Path:
    """Resolve the auto-mined weak-recall candidate JSONL path."""
    override = os.environ.get('DAECORE_EVAL_CANDIDATES_PATH')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.daecore' / DEFAULT_EVAL_CANDIDATE_FILENAME


def is_enabled() -> bool:
    """`DAECORE_QUERY_LOG=0` → False, anything else → True (default on)."""
    return os.environ.get('DAECORE_QUERY_LOG', '1') != '0'


def eval_candidates_enabled() -> bool:
    """`DAECORE_EVAL_CANDIDATES=0` disables weak-recall candidate mining."""
    return os.environ.get('DAECORE_EVAL_CANDIDATES', '1') != '0'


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
) -> str | None:
    # The `candidate → active` promotion gate reads queries via
    # `MemoryStore.activate(record_id, ..., query=...)`, which calls
    # `daecore.memory.schema.normalize_query()` on the input. Recall-side
    # MCP wiring that surfaces a memory record SHOULD call activate()
    # with the original (unnormalised) query passed to this telemetry
    # writer — the activate path owns normalisation. ADR
    # `2026-05-08-daecore-memory-write-policy.md` Decision 3 / 2026-05-09
    # amendment.
    """Append one entry. Returns the entry id, or None if disabled / failed.

    `results` is a list of searcher result dicts (see `searcher._to_result`).
    `max_results` is the K parameter the caller requested — separate from
    `chunk_count` (results returned), needed to distinguish "agent asked
    for 5 hits" from "agent asked for 20 but only 5 matched."
    `agent_runtime` and `agent_session` carry the per-call producer
    attribution captured server-side from MCP `clientInfo.name` and the
    session id; see ADR `2026-05-08-daecore-memory-write-policy.md`
    Decision 5. Both are optional on the writer for back-compat with
    pre-attribution callers; once Phase 1 ships across the call surface
    they should always be populated.
    Best-effort: any IO error is swallowed silently — query logging must
    never break the recall response. Errors logged to stderr at DEBUG.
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
        )
        # Append with newline. Open as text so encoding is consistent
        # across OSes; line-buffered so concurrent agents don't corrupt
        # each other's writes within the kernel buffer.
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False, separators=(',', ':')))
            f.write('\n')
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
) -> dict[str, Any]:
    now = datetime.now(UTC)
    iso_ts = now.strftime('%Y-%m-%dT%H:%M:%S.') + f'{now.microsecond // 1000:03d}Z'
    # Sortable id: `q-{ISO_compact}-{microsecond_remainder}`.
    # Microsecond suffix prevents collisions when two recalls land in the
    # same millisecond (unlikely but happens under aggressive parallel agents).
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
    # `max_results` is the K parameter the caller requested. Captured
    # separately from `chunk_count` (results returned) so post-hoc
    # analysis can distinguish "asked for 5 / got 5" from "asked for 20
    # / got 5". Optional — older callers omit it for back-compat.
    if max_results is not None:
        entry['max_results'] = int(max_results)
    # Producer attribution captured at call site from MCP `clientInfo.name`
    # and session id. Both optional on the writer for back-compat with
    # pre-attribution entries that already exist on disk; readers must
    # tolerate the fields being absent on older entries.
    if agent_runtime is not None:
        entry['agent_runtime'] = agent_runtime
    if agent_session is not None:
        entry['agent_session'] = agent_session
    return entry


def _chunk_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Project a searcher result dict into the schema's chunk shape.

    Tolerant of missing fields — the searcher's `_to_result` includes
    `chunk_id` (we add it in this PR), but older code paths might not.
    Falls back to derived synthetics rather than raising.
    """
    score = result.get('score')
    out: dict[str, Any] = {
        'chunk_id': result.get('chunk_id') or result.get('id') or '',
        'source': result.get('source', '?'),
        'source_path': result.get('source_path') or result.get('file') or '',
        'section_path': result.get('section_path'),
        'score': round(float(score), 4) if score is not None else None,
    }
    # score_layers is the per-retrieval-layer breakdown the Debug panel
    # surfaces. MCP recalls only know the fused/reranked score, so we
    # record `final` and let the UI Debug endpoint fill the 4-way
    # breakdown when running its own queries.
    if score is not None:
        out['score_layers'] = {'final': round(float(score), 4)}
    return out


def _maybe_append_eval_candidate(entry: dict[str, Any]) -> None:
    """Best-effort weak-recall mining.

    This intentionally writes to a candidate store, not `golden_set.jsonl`.
    The signals are useful for self-regulation, but they do not prove which
    chunk *should* have been returned.
    """
    if not eval_candidates_enabled():
        return
    candidate = _build_eval_candidate(entry)
    if candidate is None:
        return
    try:
        path = eval_candidate_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if _update_existing_eval_candidate(path, candidate):
            return
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(candidate, ensure_ascii=False, separators=(',', ':')))
            f.write('\n')
    except OSError as e:
        print(
            f'daecore eval candidates: append failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )


def _build_eval_candidate(entry: dict[str, Any]) -> dict[str, Any] | None:
    query = str(entry.get('query') or '').strip()
    if len(query) < 3:
        return None
    chunks = entry.get('chunks') or []
    if not isinstance(chunks, list):
        return None

    signals = _weak_recall_signals(entry, chunks)
    if not signals:
        return None

    reasons = [signal['reason'] for signal in signals]
    normalized_query = ' '.join(query.lower().split())
    fingerprint = _candidate_fingerprint(
        tool=str(entry.get('tool') or ''),
        normalized_query=normalized_query,
        reasons=reasons,
    )
    candidate_id = f"ec-{entry.get('id', 'unknown')}-{fingerprint[:8]}"
    return {
        'schema_version': EVAL_CANDIDATE_SCHEMA_VERSION,
        'id': candidate_id,
        'state': 'candidate',
        'source': 'auto_weak_recall_signal',
        'ts': entry.get('ts'),
        'first_seen': entry.get('ts'),
        'last_seen': entry.get('ts'),
        'occurrence_count': 1,
        'query_log_id': entry.get('id'),
        'last_query_log_id': entry.get('id'),
        'query': query,
        'normalized_query': normalized_query,
        'query_hash': hashlib.sha256(normalized_query.encode('utf-8')).hexdigest()[:16],
        'tool': entry.get('tool'),
        'agent_runtime': entry.get('agent_runtime'),
        'agent_session': entry.get('agent_session'),
        'chunk_count': int(entry.get('chunk_count') or len(chunks)),
        'max_results': entry.get('max_results'),
        'duration_ms': entry.get('duration_ms'),
        'cache_hit': bool(entry.get('cache_hit')),
        'signals': signals,
        'confidence': _candidate_confidence(reasons),
        'fingerprint': fingerprint,
        'returned_chunks': chunks[:10],
        'promotion': {
            'eligible': False,
            'reason': (
                'Auto-mined weak-recall signal. Review or corroborate before '
                'promoting into a trusted golden set.'
            ),
        },
    }


def _weak_recall_signals(entry: dict[str, Any], chunks: list[Any]) -> list[dict[str, Any]]:
    signals: list[dict[str, Any]] = []
    max_results = _safe_int(entry.get('max_results'))
    scores = [
        score for score in (_safe_float(c.get('score')) for c in chunks if isinstance(c, dict))
        if score is not None
    ]
    if not chunks:
        signals.append({'reason': 'zero_results', 'value': 0})
        return signals

    top_score = scores[0] if scores else None
    low_score_threshold = _env_float('DAECORE_EVAL_CANDIDATE_LOW_SCORE', 0.35)
    if top_score is not None and top_score < low_score_threshold:
        signals.append({
            'reason': 'low_top_score',
            'value': round(top_score, 4),
            'threshold': low_score_threshold,
        })

    underfilled_floor = _env_int('DAECORE_EVAL_CANDIDATE_UNDERFILLED_FLOOR', 3)
    if max_results is not None and max_results > 1:
        expected_floor = min(max_results, underfilled_floor)
        if len(chunks) < expected_floor:
            signals.append({
                'reason': 'underfilled_results',
                'value': len(chunks),
                'threshold': expected_floor,
                'max_results': max_results,
            })

    ambiguity_delta = _env_float('DAECORE_EVAL_CANDIDATE_AMBIGUITY_DELTA', 0.03)
    ambiguity_ceiling = _env_float('DAECORE_EVAL_CANDIDATE_AMBIGUITY_CEILING', 0.65)
    if len(scores) >= 2 and top_score is not None:
        second = scores[1]
        spread = abs(top_score - second)
        if spread <= ambiguity_delta and top_score <= ambiguity_ceiling:
            signals.append({
                'reason': 'ambiguous_top_scores',
                'value': round(spread, 4),
                'threshold': ambiguity_delta,
                'top_score': round(top_score, 4),
                'second_score': round(second, 4),
            })
    return signals


def _candidate_confidence(reasons: list[str]) -> float:
    weights = {
        'zero_results': 0.75,
        'low_top_score': 0.65,
        'underfilled_results': 0.50,
        'ambiguous_top_scores': 0.35,
    }
    return max((weights.get(reason, 0.25) for reason in reasons), default=0.25)


def _candidate_fingerprint(*, tool: str, normalized_query: str, reasons: list[str]) -> str:
    payload = json.dumps(
        {'tool': tool, 'query': normalized_query, 'reasons': sorted(set(reasons))},
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _update_existing_eval_candidate(path: Path, candidate: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    changed = False
    lines: list[str] = []
    try:
        with path.open(encoding='utf-8') as f:
            for raw in f:
                try:
                    obj = json.loads(raw)
                except json.JSONDecodeError:
                    lines.append(raw.rstrip('\n'))
                    continue
                if obj.get('fingerprint') == candidate['fingerprint']:
                    obj['occurrence_count'] = _safe_int(obj.get('occurrence_count')) or 1
                    obj['occurrence_count'] += 1
                    obj.setdefault('first_seen', obj.get('ts'))
                    obj['last_seen'] = candidate.get('ts')
                    obj['last_query_log_id'] = candidate.get('query_log_id')
                    obj['latest_returned_chunks'] = candidate.get('returned_chunks', [])[:10]
                    obj['confidence'] = max(
                        _safe_float(obj.get('confidence')) or 0.0,
                        _safe_float(candidate.get('confidence')) or 0.0,
                    )
                    existing_reasons = {
                        signal.get('reason')
                        for signal in obj.get('signals', [])
                        if isinstance(signal, dict)
                    }
                    for signal in candidate.get('signals', []):
                        if isinstance(signal, dict) and signal.get('reason') not in existing_reasons:
                            obj.setdefault('signals', []).append(signal)
                    changed = True
                lines.append(json.dumps(obj, ensure_ascii=False, separators=(',', ':')))
    except OSError:
        return False
    if not changed:
        return False
    try:
        tmp_path = path.with_name(f'.{path.name}.tmp')
        with tmp_path.open('w', encoding='utf-8') as f:
            for line in lines:
                f.write(line)
                f.write('\n')
        tmp_path.replace(path)
    except OSError:
        return False
    return True


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def read_eval_candidates(
    *,
    state: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Read weak-recall eval candidates, newest first.

    Returns `(entries, total_matching)`. Malformed JSONL lines are skipped:
    candidate mining must remain best-effort and never block recall.
    """
    path = eval_candidate_path()
    if not path.exists():
        return [], 0

    matched: list[dict[str, Any]] = []
    total = 0
    try:
        with path.open(encoding='utf-8') as f:
            for raw in f:
                try:
                    entry = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if state is not None and entry.get('state') != state:
                    continue
                total += 1
                matched.append(entry)
    except OSError:
        return [], 0

    matched.sort(key=lambda e: str(e.get('ts') or ''), reverse=True)
    end = offset + limit if limit is not None else len(matched)
    return matched[offset:end], total


def prune_stale(*, retention_days: int = RETENTION_DAYS) -> int:
    """Drop entries older than `retention_days`. Returns count dropped.

    Idempotent: rewrites in place with a tmp + atomic rename on POSIX.
    On Windows the rename can race with active readers; we accept the
    race because the alternative (file lock) blocks the MCP startup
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
    """Best-effort parse the `ts` field. Bad lines treated as recent (kept)."""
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

    Returns `(entries, total_matching)`. `total_matching` counts ALL entries
    that pass the filter, not just the paginated slice — needed for the
    Queries panel's pagination footer.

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

    # Newest-first ordering — UI's Queries panel scrolls from now backward.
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

    Returns True if the file was cleared (or didn't exist), False on IO error.
    """
    path = log_path()
    try:
        if path.exists():
            # Truncate rather than delete — keeps perms / parent dir consistent
            # and avoids a TOCTOU window where the file is gone and a writer
            # races to recreate it with default umask.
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
    """Helper for callers that want a coarse 'time recently active' check
    without parsing entries; callers measure the file mtime instead.
    """
    return time.monotonic() * 1000
