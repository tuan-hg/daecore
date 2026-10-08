"""One read-only owner for stats, sources, memory, and telemetry reports."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

STATS_REPORT_SCHEMA_VERSION = 1
SOURCES_REPORT_SCHEMA_VERSION = 1
MEMORY_REPORT_SCHEMA_VERSION = 1
TELEMETRY_REPORT_SCHEMA_VERSION = 1

_SOURCE_ATTENTION_LIMIT = 50


class ReportError(RuntimeError):
    """A report could not produce a truthful snapshot."""

    def __init__(self, message: str, *, code: str = 'report_unavailable') -> None:
        super().__init__(message)
        self.code = code


def _report_source_path(value: str) -> str:
    """Return one canonical repository-relative stored source path."""
    text = str(value).strip().replace('\\', '/')
    posix = PurePosixPath(text)
    windows = PureWindowsPath(text)
    if (
        not text
        or text == '.'
        or posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or '..' in posix.parts
    ):
        raise ReportError(
            'source path must be a repository-relative path without `..`',
            code='source_path_invalid',
        )
    return posix.as_posix()


@contextmanager
def _generation_connection(index_path: str | Path) -> Iterator[tuple[object, Any]]:
    """Open the currently published generation without creating or mutating it."""
    from daecore.storage.index import connections
    from daecore.storage.index.generations import (
        capture_generation_snapshot,
        index_exists,
    )

    if not index_exists(index_path):
        raise ReportError(
            'no verified corpus generation is available; run `daecore sync`',
            code='generation_missing',
        )
    try:
        snapshot = capture_generation_snapshot(Path(index_path))
    except Exception as exc:
        raise ReportError(
            f'the published corpus generation could not be resolved: {exc}',
            code='generation_unreadable',
        ) from exc
    resolved = Path(snapshot.path)
    if not resolved.exists():
        raise ReportError(
            'no verified corpus generation is available; run `daecore sync`',
            code='generation_missing',
        )
    try:
        connection = connections.open_db_readonly(resolved, allow_wal=True)
    except Exception as exc:
        raise ReportError(
            f'the published corpus generation could not be read: {exc}',
            code='generation_unreadable',
        ) from exc
    try:
        yield snapshot, connection
    finally:
        connection.close()


def _meta(connection, key: str) -> str | None:
    row = connection.execute(
        'SELECT value FROM daecore_meta WHERE key = ?',
        (key,),
    ).fetchone()
    return str(row[0]) if row is not None and row[0] is not None else None


def build_stats_snapshot(
    index_path: str | Path,
    *,
    workspace_ids: tuple[str, ...],
    workspace_labels: dict[str, str],
    scope: str,
) -> dict[str, Any]:
    """Report installation totals with a scoped workspace breakdown."""
    if scope not in {'workspace', 'all'}:
        raise ValueError("scope must be 'workspace' or 'all'")
    if scope == 'workspace' and len(workspace_ids) != 1:
        raise ValueError('workspace stats require exactly one workspace id')

    with _generation_connection(index_path) as (snapshot, connection):
        # Totals and source details must describe the same committed read, even
        # when the watcher changes the serving generation during this report.
        connection.execute('BEGIN')
        where = 'WHERE memory_id IS NULL'
        params: tuple[object, ...] = ()
        if scope == 'workspace':
            where += ' AND workspace_id = ?'
            params = (workspace_ids[0],)
        rows = connection.execute(
            '''SELECT workspace_id,
                       COUNT(*) AS chunks,
                       COUNT(DISTINCT source) AS sources,
                       SUM(CASE WHEN corpus_state = 'sealed' THEN 1 ELSE 0 END)
                           AS sealed_chunks,
                       SUM(CASE WHEN corpus_state = 'live' THEN 1 ELSE 0 END)
                           AS live_chunks
                FROM chunks
                WHERE memory_id IS NULL
                GROUP BY workspace_id
                ORDER BY workspace_id''',
        ).fetchall()
        source_rows = connection.execute(
            f'''SELECT workspace_id, source, COUNT(*) AS chunks
                FROM chunks
                {where}
                GROUP BY workspace_id, source
                ORDER BY workspace_id, chunks DESC, source''',
            params,
        ).fetchall()

        by_workspace: dict[str | None, dict[str, Any]] = {}
        for row in rows:
            workspace_id = row['workspace_id']
            by_workspace[workspace_id] = {
                'workspace_id': workspace_id,
                'workspace': workspace_labels.get(
                    workspace_id,
                    workspace_id or '(installation-global)',
                ),
                'chunks': int(row['chunks'] or 0),
                'sources': int(row['sources'] or 0),
                'live_chunks': int(row['live_chunks'] or 0),
                'sealed_chunks': int(row['sealed_chunks'] or 0),
                'by_source': [],
            }
        for workspace_id in dict.fromkeys((*workspace_labels, *workspace_ids)):
            by_workspace.setdefault(workspace_id, {
                'workspace_id': workspace_id,
                'workspace': workspace_labels.get(workspace_id, workspace_id),
                'chunks': 0,
                'sources': 0,
                'live_chunks': 0,
                'sealed_chunks': 0,
                'by_source': [],
            })
        for row in source_rows:
            workspace_id = row['workspace_id']
            bucket = by_workspace.get(workspace_id)
            if bucket is None:
                continue
            bucket['by_source'].append({
                'source': str(row['source']),
                'chunks': int(row['chunks']),
            })

        workspaces = list(by_workspace.values())
        workspaces.sort(key=lambda item: (str(item['workspace']).casefold(), str(item['workspace_id'])))
        total_chunks = sum(item['chunks'] for item in workspaces)
        return {
            'scope': scope,
            'generation': {
                'id': snapshot.generation,
                'schema': _meta(connection, 'schema_version'),
                'indexed_at': _meta(connection, 'indexed_at'),
                'index_config_hash': _meta(connection, 'config_hash'),
                'embedder': _meta(connection, 'embedder_model'),
                'embedder_dim': _meta(connection, 'embedder_dim'),
            },
            'totals': {
                'workspaces': len(workspaces),
                'chunks': total_chunks,
                'sources': sum(item['sources'] for item in workspaces),
                'live_chunks': sum(item['live_chunks'] for item in workspaces),
                'sealed_chunks': sum(item['sealed_chunks'] for item in workspaces),
            },
            'workspaces': [
                item for item in workspaces
                if scope == 'all' or item['workspace_id'] == workspace_ids[0]
            ],
        }


def build_sources_snapshot(
    index_path: str | Path,
    *,
    workspace_id: str,
    workspace_label: str,
    source_path: str | None = None,
    include_all: bool = False,
) -> dict[str, Any]:
    """Verify one workspace's stored discovery, admission, and parser decisions."""
    if not workspace_id:
        raise ValueError('workspace_id is required')
    if source_path is not None and include_all:
        raise ValueError('source_path and include_all are mutually exclusive')
    source_path = _report_source_path(source_path) if source_path is not None else None
    from daecore.storage.index import ingestion_reports

    with _generation_connection(index_path) as (snapshot, connection):
        try:
            summaries = ingestion_reports.read_ingestion_report_summaries(
                connection,
                workspace_id=workspace_id,
                verify=True,
            )
        except Exception as exc:
            raise ReportError(
                f'source decisions for {workspace_label!r} could not be verified: {exc}',
                code='sources_unreadable',
            ) from exc
        if not summaries:
            raise ReportError(
                f'workspace {workspace_label!r} has no stored source decisions',
                code='sources_missing',
            )
        if source_path is not None:
            entries = ingestion_reports.read_ingestion_report_entries(
                connection,
                workspace_id=workspace_id,
                source_path=source_path,
            )
            if not entries:
                raise ReportError(
                    f'no stored source decision exists for {source_path!r}',
                    code='source_not_recorded',
                )
            entry_scope = 'path'
            truncated = False
        elif include_all:
            entries = ingestion_reports.read_ingestion_report_entries(
                connection,
                workspace_id=workspace_id,
            )
            entry_scope = 'all'
            truncated = False
        else:
            entries, truncated = ingestion_reports.read_ingestion_report_anomalies(
                connection,
                workspace_id=workspace_id,
                limit=_SOURCE_ATTENTION_LIMIT,
            )
            entry_scope = 'attention'
        return {
            'workspace_id': workspace_id,
            'workspace': workspace_label,
            'generation': snapshot.generation,
            'entry_scope': entry_scope,
            'entry_limit': (
                _SOURCE_ATTENTION_LIMIT if entry_scope == 'attention' else None
            ),
            'entries_truncated': bool(truncated),
            'summaries': [asdict(summary) for summary in summaries],
            'entries': [asdict(entry) for entry in entries],
        }


def _store_size(path_value: str | Path | None) -> dict[str, Any]:
    if path_value is None:
        return {'name': None, 'bytes': None}
    try:
        path = Path(path_value)
        if path.is_file():
            return {'name': path.name, 'bytes': path.stat().st_size}
    except OSError:
        pass
    return {'name': None, 'bytes': None}


def _memory_record_facts(
    records: list[Any],
    *,
    visible_ids: set[str],
    now,
    store_path: str | Path | None,
) -> dict[str, Any]:
    """Count only the content-free facts the public report publishes."""
    from daecore.evidence_identity import EvidenceKind, parse_canonical
    from daecore.memory.correction import SAC_CORRECTION_PROVENANCE_KEY
    from daecore.memory.records.contracts import ANNOTATIONS_KEY
    from daecore.memory.records.coordinates import has_complete_facet_stamp

    owned = {
        'records': 0,
        'current': 0,
        'retired': 0,
        'active': 0,
        'dormant': 0,
    }
    imported = {
        'records': 0,
        'current': 0,
        'retired': 0,
        'eligible_current': 0,
        'withheld_current': 0,
    }
    history = {
        'retired_revisions': 0,
        'retired_with_successor': 0,
        'current_correction_results': 0,
        'annotated_records': 0,
    }
    safety = {
        'classification_pending': 0,
        'legacy_content_truncated': 0,
    }
    projectable_ids: set[str] = set()

    for record in records:
        kind = parse_canonical(record.id).kind
        current = bool(record.is_current)
        if kind is EvidenceKind.MEMORY:
            owned['records'] += 1
            owned['current' if current else 'retired'] += 1
            if current:
                attention = getattr(record.attention_state(now), 'value', None)
                owned['active' if attention == 'active' else 'dormant'] += 1
        elif kind is EvidenceKind.IMPORTED:
            imported['records'] += 1
            imported['current' if current else 'retired'] += 1
            if current:
                imported[
                    'eligible_current'
                    if record.id in visible_ids
                    else 'withheld_current'
                ] += 1
        else:
            raise ReportError(
                f'memory store contains unsupported evidence kind {kind.value!r}',
                code='memory_identity_invalid',
            )

        if record.id not in visible_ids:
            continue
        if current:
            projectable_ids.add(record.id)
            if (record.metadata or {}).get(SAC_CORRECTION_PROVENANCE_KEY):
                history['current_correction_results'] += 1
        else:
            history['retired_revisions'] += 1
            if record.superseded_by:
                history['retired_with_successor'] += 1
        if (record.metadata or {}).get(ANNOTATIONS_KEY):
            history['annotated_records'] += 1
        if not has_complete_facet_stamp(
            record.content_types,
            record.facet_posteriors,
            record.classifier_version,
            record.tau_version,
        ):
            safety['classification_pending'] += 1
        content_budget = (record.metadata or {}).get('content_budget')
        if (
            isinstance(content_budget, dict)
            and content_budget.get('truncated') is True
        ):
            safety['legacy_content_truncated'] += 1

    return {
        'owned': owned,
        'imported': imported,
        'history': history,
        'safety': safety,
        'storage': _store_size(store_path),
        'projectable_ids': projectable_ids,
    }


def _index_memory_facts(
    index_path: str | Path,
    *,
    projectable_ids: set[str],
) -> dict[str, Any]:
    """Read corpus and memory-projection arithmetic from one generation open."""
    from daecore.storage.index.generations import index_exists

    projection = {
        'projectable_records': len(projectable_ids),
        'indexed_rows': None,
        'missing_from_index': None,
        'extra_in_index': None,
    }
    corpus = {
        'generation': None,
        'workspaces': 0,
        'sources': 0,
        'chunks': 0,
        'live_chunks': 0,
        'sealed_chunks': 0,
    }
    if not index_exists(index_path):
        return {'corpus': corpus, 'projection': projection}
    with _generation_connection(index_path) as (snapshot, connection):
        row = connection.execute(
            """SELECT COUNT(*) AS chunks,
                      COUNT(DISTINCT workspace_id) AS workspaces,
                      COUNT(DISTINCT source) AS sources,
                      SUM(CASE WHEN corpus_state = 'live' THEN 1 ELSE 0 END)
                          AS live_chunks,
                      SUM(CASE WHEN corpus_state = 'sealed' THEN 1 ELSE 0 END)
                          AS sealed_chunks
               FROM chunks WHERE memory_id IS NULL"""
        ).fetchone()
        indexed_ids = {
            str(item['memory_id'])
            for item in connection.execute(
                'SELECT DISTINCT memory_id FROM chunks WHERE memory_id IS NOT NULL'
            ).fetchall()
        }
        corpus = {
            'generation': snapshot.generation,
            'workspaces': int(row['workspaces'] or 0),
            'sources': int(row['sources'] or 0),
            'chunks': int(row['chunks'] or 0),
            'live_chunks': int(row['live_chunks'] or 0),
            'sealed_chunks': int(row['sealed_chunks'] or 0),
        }
        projection = {
            'projectable_records': len(projectable_ids),
            'indexed_rows': len(indexed_ids),
            'missing_from_index': len(projectable_ids - indexed_ids),
            'extra_in_index': len(indexed_ids - projectable_ids),
        }
        return {'corpus': corpus, 'projection': projection}


def build_memory_snapshot(
    store,
    *,
    index_path: str | Path,
    store_path: str | Path | None,
    activity_days: int = 30,
) -> dict[str, Any]:
    """Build content-free continuity arithmetic in one store snapshot."""
    from daecore.memory.consent import filter_consent_eligible_records
    from daecore.observability.query_log import summarize_retrieval_activity
    from daecore.time_utils import utc_now

    now = utc_now()
    if store is None:
        records = []
        held_count = 0
        records_requiring_hold = 0
        event_count = 0
    else:
        preview = store.backend.preview_record_population()
        records = list(preview.records)
        held_count = int(preview.held_count)
        records_requiring_hold = int(preview.records_requiring_hold)
        event_count = store.backend.event_count()
    visible = filter_consent_eligible_records(records)
    visible_ids = {record.id for record in visible}
    facts = _memory_record_facts(
        records,
        visible_ids=visible_ids,
        now=now,
        store_path=store_path,
    )
    index_facts = _index_memory_facts(
        index_path,
        projectable_ids=facts['projectable_ids'],
    )
    return {
        'owned': facts['owned'],
        'imported': facts['imported'],
        'corpus': index_facts['corpus'],
        'projection': index_facts['projection'],
        'history': {
            'events': event_count,
            **facts['history'],
        },
        'activity': summarize_retrieval_activity(window_days=activity_days),
        'storage': facts['storage'],
        'safety': {
            **facts['safety'],
            'held_records': held_count,
            'records_requiring_hold': records_requiring_hold,
        },
        'generated_at': now.isoformat().replace('+00:00', 'Z'),
    }


def build_telemetry_snapshot(
    *,
    days: int | None = 30,
) -> dict[str, Any]:
    """Aggregate retrieval telemetry without changing or rotating it."""
    if days is not None and days < 1:
        raise ValueError('days must be at least 1')
    from daecore.observability import query_log
    from daecore.observability.routing_report import build_routing_report

    now = datetime.now(UTC)
    since = None if days is None else now - timedelta(days=days)
    entries, total = query_log.read_entries(
        since=since,
        # A time window is a property of logical history, not of the current
        # ring layout. Recent rows may already be in a graduated segment.
        include_archive=True,
    )
    activity = query_log.summarize_retrieval_activity(
        entries,
        window_days=days,
        now=now,
    )
    return {
        'window': {'days': days, 'all': days is None},
        'matching_calls': total,
        'activity': activity,
        'routing': build_routing_report(entries),
    }
