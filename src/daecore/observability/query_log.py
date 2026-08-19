"""Append-only sealed query log for local retrieval observability.

The MCP server appends one line per recall call (``recall``,
``recall_timeline``, ``recall_history``). CLI reports, local maintenance,
and evaluation consume the same schema.

Default path: ``~/.daecore/queries.jsonl`` (auto-created on first write).
Override: ``DAECORE_QUERY_LOG_PATH=/some/path.jsonl``.
Disable:  ``DAECORE_QUERY_LOG=0`` (writes become no-ops).

Query telemetry carries raw query text, so it never rests in plaintext:
every line in the active file and its rotation rolls is sealed under the
installation telemetry key (``dtl1:`` envelope — see
``daecore.observability.telemetry_seal``). When the rotation ring is
full, the oldest already-sealed roll moves unchanged into the
content-addressed ``queries.jsonl.archive/`` instead of being deleted.

Retention: indefinite. Nothing age-prunes query telemetry, rotation
never discards a roll (archival failure keeps the roll and skips the
rotation), and generated-memory forget never touches this log. The only
deletion path is the operator's deliberate telemetry reset
(``truncate()``), which clears the ring and the archive together.

Durability: appends are best-effort and not fsynced — an OS crash may
lose the unsynced tail, and a torn tail line is skipped on read.
Archive segments publish through a same-filesystem atomic move. Writers
are fail-soft throughout: a missing key, crypto failure, or IO error drops
telemetry and never breaks the recall response.

Weak-recall eval-candidate mining lives in
``daecore.observability.eval_candidates``; ``append_recall`` calls into
it on every successful append. ``read_eval_candidates`` is re-exported
here for back-compat with callers that read both surfaces through this
module.

Schema (of each sealed record):
    {
      "id":             "q-<ISO>-<micro>",   // sortable string
      "ts":             "2026-04-30T14:32:18.443Z",
      "result_schema_version": 2,
      "tool":           "recall" | "recall_timeline" | "recall_history",
      "query":          "<raw query text>",
      "recall_focus":   "general" | "rationale" | ... ,   // resolved focus
      "focus_explicit": <bool>,                           // caller stated it
      "strict_role_inventory": {"constraint": 2, ...},    // delivered cues
      "inspection_hint_reasons": ["<reason>", ...],
      "chunk_count":    <int>,
      "duration_ms":    <int>,
      "max_results":    <int?>,
      "agent_runtime":  "<normalized name?>",
      "agent_session":  "<session-id?>",
      "channel_status": {
        "corpus": {"attempted": true, "delivered_rows": 5},
        "memory": {
          "attempted": true,
          "delivered_rows": 2,
          "computed_only_rows": 1,
          "degraded": false
        }
      },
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
import sys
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
from daecore.observability.rotate import (
    read_rotated_lines,
    rotated_log_paths,
    serialized_path,
    truncate_rotated_log,
)
from daecore.observability.semconv import validate_event_record
from daecore.observability.telemetry_seal import (
    TelemetrySealError,
    archive_sealed_segment,
    archive_segment_paths,
    clear_archive,
    is_sealed_line,
    open_line,
    read_archive_segment_lines,
    seal_line,
    telemetry_key,
)

# Default report window (a view, not retention — telemetry is kept forever).
ACTIVITY_WINDOW_DAYS: int = 30

# Version 2 means ``chunk_count`` is delivery-only, all delivered channels are
# represented, and ``chunks`` may contain explicit ``shown="computed_only"``
# rows. Older records cannot prove complete federated-memory delivery because
# the facet tools logged corpus rows only.
QUERY_RESULT_SCHEMA_VERSION: int = 2

DEFAULT_LOG_FILENAME: str = 'queries.jsonl'


def reindex_log_path() -> Path:
    """``~/.daecore/reindex_events.jsonl`` (override: ``DAECORE_REINDEX_LOG_PATH``).

    Append-only NDJSON written by the automatic synchronization pipeline.
    It records per-file and rebuild events rather than per-recall events.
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
    max_results: int | None = None,
    agent_runtime: str | None = None,
    agent_session: str | None = None,
    recall_focus: str | None = None,
    focus_explicit: bool | None = None,
    strict_role_inventory: dict[str, Any] | None = None,
    inspection_hint_reasons: list[str] | None = None,
    expansion: dict[str, Any] | None = None,
    channel_status: dict[str, Any] | None = None,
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

    ``recall_focus`` is the focus the packet resolved to and
    ``focus_explicit`` whether the caller actually stated one — the two
    must stay separate, because a defaulted focus is not a declared
    intent. ``strict_role_inventory`` and ``inspection_hint_reasons``
    record what the delivered packet actually surfaced, so presentation
    behavior can be adjudicated without replaying the query.

    Best-effort: every telemetry failure is contained — query logging must
    never break the recall response. Errors are reported to stderr without
    including query content.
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
            max_results=max_results,
            agent_runtime=agent_runtime,
            agent_session=agent_session,
            recall_focus=recall_focus,
            focus_explicit=focus_explicit,
            strict_role_inventory=strict_role_inventory,
            inspection_hint_reasons=inspection_hint_reasons,
            channel_status=channel_status,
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
        key = telemetry_key()
        if key is None:
            print(
                'daecore query_log: dropped event (telemetry key unavailable; '
                'content-bearing telemetry is never written in plaintext)',
                file=sys.stderr,
            )
            return None
        plaintext = json.dumps(entry, ensure_ascii=False, separators=(',', ':'))
        _rotate_append(
            path,
            seal_line(plaintext, key) + '\n',
            on_evict=lambda oldest: archive_sealed_segment(oldest, base_path=path),
        )
    except Exception as e:  # noqa: BLE001 - telemetry cannot break recall
        print(
            f'daecore query_log: append failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return None
    try:
        _maybe_append_eval_candidate(entry)
    except Exception as e:  # noqa: BLE001 - optional mining is fail-soft
        print(
            f'daecore query_log: candidate mining failed '
            f'({type(e).__name__}: {e})',
            file=sys.stderr,
        )
    return entry['id']


def _build_entry(
    *,
    tool: str,
    query: str,
    results: list[dict[str, Any]],
    duration_ms: float,
    max_results: int | None = None,
    agent_runtime: str | None = None,
    agent_session: str | None = None,
    recall_focus: str | None = None,
    focus_explicit: bool | None = None,
    strict_role_inventory: dict[str, Any] | None = None,
    inspection_hint_reasons: list[str] | None = None,
    channel_status: dict[str, Any] | None = None,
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
    delivered_count = sum(
        chunk.get('shown') != 'computed_only'
        for chunk in chunks
    )

    entry: dict[str, Any] = {
        'id': entry_id,
        'ts': iso_ts,
        'tool': tool,
        'query': query,
        # Keep computed candidates for forensic disposition accounting, but
        # do not report them as results the caller actually received.
        'chunk_count': delivered_count,
        'duration_ms': int(round(duration_ms)),
        'chunks': chunks,
    }
    if max_results is not None:
        entry['max_results'] = int(max_results)
    if agent_runtime is not None:
        entry['agent_runtime'] = agent_runtime
    if agent_session is not None:
        entry['agent_session'] = agent_session
    if recall_focus is not None:
        entry['recall_focus'] = str(recall_focus)
    if focus_explicit is not None:
        entry['focus_explicit'] = bool(focus_explicit)
    if strict_role_inventory:
        entry['strict_role_inventory'] = {
            str(role): int(count)
            for role, count in sorted(strict_role_inventory.items())
        }
    if inspection_hint_reasons:
        entry['inspection_hint_reasons'] = [
            str(reason) for reason in inspection_hint_reasons
        ]
    if channel_status is not None:
        # Version 2 is a completeness claim, not merely a writer version:
        # callers that do not describe both channel attempts must remain
        # legacy/incomplete in downstream coverage reports.
        entry['result_schema_version'] = QUERY_RESULT_SCHEMA_VERSION
        entry['channel_status'] = channel_status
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
        # Current records are explicit. Missing ``shown`` remains readable on
        # historical rows, but a new writer never leaves delivery ambiguous.
        'shown': result.get('shown') or 'delivered',
    }
    # MCP recalls expose the final fused/reranked score here. Additional
    # ranking features are attached below when their producer supplied them.
    if score is not None:
        out['score_layers'] = {'final': round(float(score), 4)}
    # Memory-channel rows carry their ranking identity and disposition so a
    # log read reconstructs rank, pipeline, score kind, degradation, and why
    # a memory did or did not surface — without re-running retrieval. All
    # optional: corpus rows and older writers simply omit them.
    for key in (
        'memory_id', 'rank', 'ranking_pipeline', 'score_kind',
        'degradation_reason', 'drop_reason',
        'pending_projection',
    ):
        value = result.get(key)
        if value is not None:
            out[key] = value
    return out


def _open_entry(line: str, key: bytes | None) -> dict[str, Any] | None:
    """Open one sealed log line into its entry dict; None when unreadable."""
    if not is_sealed_line(line):
        return None
    plaintext = open_line(line, key)
    if plaintext is None:
        return None
    try:
        entry = json.loads(plaintext)
    except json.JSONDecodeError:
        return None
    return entry if isinstance(entry, dict) else None


def _iter_archive_lines(path: Path):
    """Yield physical identity plus sealed lines from retained segments."""
    for segment in archive_segment_paths(path):
        for line_number, line in enumerate(
            read_archive_segment_lines(segment),
            start=1,
        ):
            yield segment, line_number, line


def read_entries(
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    source: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    include_archive: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Read entries with optional time/source filtering.

    Returns ``(entries, total_matching)``. ``total_matching`` counts ALL
    entries that pass the filter, not just the paginated slice.

    Reads one coherent bounded active-plus-roll snapshot — the live
    window. ``include_archive=True`` additionally decrypts graduated
    archive segments so history older than the ring is visible.
    """
    path = log_path()
    key = telemetry_key()
    matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total = 0

    def _consume(
        raw_line: str,
        *,
        archive_segment: Path | None = None,
        line_number: int | None = None,
    ) -> None:
        nonlocal total
        line = raw_line.strip()
        if not line:
            return
        if is_sealed_line(line):
            entry = _open_entry(line, key)
        else:
            entry = None
        if entry is None:
            if archive_segment is not None:
                location = archive_segment.name
                if line_number is not None:
                    location += f' line {line_number}'
                raise TelemetrySealError(
                    f'archive segment {location} could not be opened'
                )
            return
        if not _entry_matches(entry, since=since, until=until, source=source):
            return
        entry_id = entry.get('id')
        if isinstance(entry_id, str):
            if entry_id in seen_ids:
                return
            seen_ids.add(entry_id)
        total += 1
        matched.append(entry)

    if include_archive:
        # Rotation and archival use this same lock. Holding it across both
        # collections prevents a roll from moving between the archive pass
        # and the ring pass, which would otherwise omit or duplicate history.
        if archive_segment_paths(path) or rotated_log_paths(path):
            try:
                with serialized_path(path):
                    for segment, line_number, line in _iter_archive_lines(path):
                        _consume(
                            line,
                            archive_segment=segment,
                            line_number=line_number,
                        )
                    for segment in rotated_log_paths(path):
                        with segment.open('r', encoding='utf-8') as handle:
                            for line in handle:
                                _consume(line)
            except TelemetrySealError:
                raise
            except (OSError, UnicodeError) as exc:
                raise TelemetrySealError(
                    f'telemetry history could not be read ({type(exc).__name__}: {exc})'
                ) from exc
    elif rotated_log_paths(path):
        try:
            rows = read_rotated_lines(path)
        except OSError:
            rows = []
        for _segment, _line_number, line in rows:
            _consume(line)

    # Newest-first ordering gives reports a stable recency-first view.
    matched.sort(key=lambda entry: str(entry.get('ts') or ''), reverse=True)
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
        chunks = entry.get('chunks')
        if not isinstance(chunks, list) or not any(
            isinstance(chunk, dict)
            and chunk.get('shown') != 'computed_only'
            and chunk.get('source') == source
            for chunk in chunks
        ):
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
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    else:
        ts = ts.astimezone(UTC)
    normalized_since = _as_utc(since)
    normalized_until = _as_utc(until)
    if normalized_since is not None and ts < normalized_since:
        return False
    if normalized_until is not None and ts > normalized_until:
        return False
    return True


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def summarize_retrieval_activity(
    entries: list[dict[str, Any]] | None = None,
    *,
    window_days: int = ACTIVITY_WINDOW_DAYS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Summarize content-free retrieval delivery telemetry.

    This is deliberately separate from generated-memory record counters:
    query telemetry counts calls and delivered rows, while record counters
    describe historical reinforcement on retained memory records.

    ``result_schema_version >= 2`` marks calls with complete delivered-channel
    coverage and delivery-only ``chunk_count`` semantics. Older facet-call
    records may omit the federated memory channel, so they remain visible as
    legacy/incomplete rather than being presented as evidence that no memory
    rows were delivered.
    """
    if window_days < 1:
        raise ValueError('window_days must be at least 1')

    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    else:
        now = now.astimezone(UTC)
    cutoff = now - timedelta(days=window_days)
    available = entries is not None
    invalid_rows = 0
    undated_calls = 0

    if entries is None:
        path = log_path()
        available = bool(rotated_log_paths(path))
        try:
            raw_rows = read_rotated_lines(path) if available else []
        except OSError:
            raw_rows = []
            available = False
        key = telemetry_key()

        def _parsed_rows():
            nonlocal invalid_rows
            for _segment, _line_number, line in raw_rows:
                if not line.strip():
                    continue
                candidate = _open_entry(line.strip(), key)
                if candidate is None:
                    invalid_rows += 1
                    continue
                yield candidate

        entries_to_scan = _parsed_rows()
    else:
        entries_to_scan = entries

    calls = 0
    complete_calls = 0
    legacy_calls = 0
    oldest_ts: datetime | None = None
    newest_ts: datetime | None = None
    delivered_memory_rows = 0
    computed_memory_rows = 0
    legacy_unlabeled_memory_rows = 0
    calls_with_delivered_memory = 0
    delivered_memory_ids: set[str] = set()
    delivered_corpus_rows = 0
    memory_attempted_calls = 0
    memory_degraded_calls = 0
    corpus_attempted_calls = 0
    corpus_degraded_calls = 0

    for entry in entries_to_scan:
        if not isinstance(entry, dict):
            invalid_rows += 1
            continue
        ts = _entry_datetime(entry)
        if ts is None:
            undated_calls += 1
            continue
        if ts < cutoff or ts > now:
            continue

        calls += 1
        oldest_ts = ts if oldest_ts is None or ts < oldest_ts else oldest_ts
        newest_ts = ts if newest_ts is None or ts > newest_ts else newest_ts
        schema_version = entry.get('result_schema_version')
        complete = (
            isinstance(schema_version, int)
            and not isinstance(schema_version, bool)
            and schema_version >= QUERY_RESULT_SCHEMA_VERSION
        )
        if complete:
            complete_calls += 1
        else:
            legacy_calls += 1

        channel_status = entry.get('channel_status')
        if isinstance(channel_status, dict):
            corpus_status = channel_status.get('corpus')
            if (
                isinstance(corpus_status, dict)
                and corpus_status.get('attempted') is True
            ):
                corpus_attempted_calls += 1
                if corpus_status.get('degraded') is True:
                    corpus_degraded_calls += 1
            memory_status = channel_status.get('memory')
            if (
                isinstance(memory_status, dict)
                and memory_status.get('attempted') is True
            ):
                memory_attempted_calls += 1
                if memory_status.get('degraded') is True:
                    memory_degraded_calls += 1

        call_delivered_memory = False
        chunks = entry.get('chunks')
        if not isinstance(chunks, list):
            chunks = []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            is_memory = (
                isinstance(chunk.get('memory_id'), str)
                or chunk.get('source') == 'generated_memory'
            )
            computed_only = chunk.get('shown') == 'computed_only'
            if is_memory:
                if computed_only:
                    computed_memory_rows += 1
                    continue
                delivered_memory_rows += 1
                call_delivered_memory = True
                if not complete and chunk.get('shown') is None:
                    legacy_unlabeled_memory_rows += 1
                memory_id = chunk.get('memory_id') or chunk.get('chunk_id')
                if isinstance(memory_id, str) and memory_id:
                    delivered_memory_ids.add(memory_id)
            elif not computed_only:
                delivered_corpus_rows += 1
        if call_delivered_memory:
            calls_with_delivered_memory += 1

    return {
        'available': available,
        'collection_enabled': is_enabled(),
        'window_days': window_days,
        'calls': calls,
        'oldest_ts': _format_summary_ts(oldest_ts),
        'newest_ts': _format_summary_ts(newest_ts),
        'complete_disposition_calls': complete_calls,
        'legacy_incomplete_calls': legacy_calls,
        'invalid_rows': invalid_rows,
        'undated_calls': undated_calls,
        'generated_memory': {
            'delivered_rows': delivered_memory_rows,
            'computed_only_rows': computed_memory_rows,
            'legacy_unlabeled_rows': legacy_unlabeled_memory_rows,
            'distinct_delivered_records': len(delivered_memory_ids),
            'calls_with_delivered_rows': calls_with_delivered_memory,
        },
        'corpus': {'delivered_rows': delivered_corpus_rows},
        'channel_health': {
            'memory_attempted_calls': memory_attempted_calls,
            'memory_degraded_calls': memory_degraded_calls,
            'corpus_attempted_calls': corpus_attempted_calls,
            'corpus_degraded_calls': corpus_degraded_calls,
        },
    }


def _entry_datetime(entry: dict[str, Any]) -> datetime | None:
    ts_value = entry.get('ts')
    if not isinstance(ts_value, str):
        return None
    try:
        parsed = datetime.fromisoformat(ts_value.replace('Z', '+00:00'))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _format_summary_ts(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def truncate() -> bool:
    """Empty the query log (deliberate telemetry reset).

    Returns True if the file was cleared (or didn't exist), False on
    IO error. This is the ONLY deletion path for query telemetry: it
    clears the active file, every numbered roll, and every graduated
    archive segment in one locked reset.
    """
    path = log_path()
    try:
        # Truncate rather than delete the active file — keeps permissions /
        # parent directory stable. Numbered generations and the sealed
        # archive must be removed too, otherwise "clear log" leaves most
        # history readable.
        with serialized_path(path):
            truncate_rotated_log(path)
            clear_archive(path)
        return True
    except OSError as e:
        print(
            f'daecore query_log: truncate failed ({type(e).__name__}: {e})',
            file=sys.stderr,
        )
        return False


__all__ = [
    'ACTIVITY_WINDOW_DAYS',
    'DEFAULT_LOG_FILENAME',
    'QUERY_RESULT_SCHEMA_VERSION',
    'append_recall',
    'eval_candidate_path',
    'is_enabled',
    'log_path',
    'read_entries',
    'read_eval_candidates',  # re-exported from eval_candidates
    'reindex_log_path',
    'summarize_retrieval_activity',
    'truncate',
]
