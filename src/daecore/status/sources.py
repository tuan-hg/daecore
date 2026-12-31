"""Combined connection and stored file-decision observations."""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

from daecore.file_status import FIXABLE_REFUSAL_REASONS, warning_parameters
from daecore.status.inventory import corpus_counts
from daecore.status.snapshot import LIVE_UPDATE_TIMES
from daecore.sync.snapshot import load_source_snapshot
from daecore.time_utils import utc_now

# The instants ``sources --json`` shows in local time.
SOURCES_TIMES = (
    ('generated_at',), ('sources', '[]', 'last_reconciled_at'),
    ('sources', '[]', 'missing_folders', '[]', 'leaves_at'),
    ('sources', '[]', 'decisions', 'summary', 'last_sweep_at'),
    ('sources', '[]', 'decisions', 'summary', 'last_full_check_at'),
    ('sources', '[]', 'decisions', 'entries', '[]', 'queued_at'),
    ('sources', '[]', 'decisions', 'entries', '[]', 'since'),
    *(('watcher', *path) for path in LIVE_UPDATE_TIMES),
)
SOURCES_SCHEMA_VERSION = 7
ATTENTION_LIMIT = 10


class SourceSelectionError(ValueError):
    """The requested source scope cannot be identified without guessing."""


def selected_workspace(workspace, option: str, cwd=None):
    """The workspace a command names, or the one that holds the current folder, and where its relative paths start."""
    from daecore.filesystem_walk import resolved_logical_path
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import resolve_selector

    registry = load_registry()
    if workspace:
        entry = resolve_selector(registry, workspace)
        return entry, Path(entry.root_path)
    here = resolved_logical_path(cwd or Path.cwd())
    entry = registry.workspace_for_path(here)
    if entry is None:
        raise SourceSelectionError(f'outside a registered workspace; use -w WORKSPACE with {option}')
    return entry, here


def path_in_workspace(entry, base: Path, source_path: str, option: str) -> str:
    """``source_path`` from the workspace's root; it need not exist."""
    from daecore.filesystem_walk import logical_relative_path

    path = Path(source_path)
    try:
        relative = logical_relative_path(path if path.is_absolute() else base / path, Path(entry.root_path))
    except (OSError, ValueError) as exc:
        raise SourceSelectionError(f'{option} must be inside the selected workspace') from exc
    if relative == '.':
        raise SourceSelectionError(f'{option} must name a file or folder below the workspace root')
    return relative


def _selection(workspace, source_path, include_all, cwd):
    if include_all and not workspace:
        raise SourceSelectionError('--all requires -w WORKSPACE')
    if include_all and source_path is not None:
        raise SourceSelectionError('--all and --path cannot be combined')
    if workspace is None and source_path is None:
        return None, None
    entry, base = selected_workspace(workspace, '--path', cwd)
    return entry, None if source_path is None else path_in_workspace(entry, base, source_path, '--path')


def _file_entry(item):
    item.pop('listing_size', None)
    notes = json.loads(item['notes']) if item['notes'] else {}
    read_notes = [kind for kind in ('partial', 'recovered') if item.pop(kind)]
    cause = item['attempt_cause'] or item['detail'] or item['reason']
    if item['pending'] and not item['attempt_cause'] and item['state'] != 'left_out':
        cause = {'read': 'queued', 'withdraw': 'queued for removal', 'confirm': 'queued for a deletion check',
                 'held': 'removal on hold: run daecore sync to continue'}[item['pending']]
    if not cause and item['state'] == 'not_indexed_yet':
        cause = 'queued'
    fix = None
    if item['state'] == 'left_out':
        if item['reason'] == 'unreadable_tokens':
            from daecore.storage.index.hygiene_review import literal_ignore_line

            literal = literal_ignore_line(item['source_path'])
            instruction = 'To include this file, add this workspace ignore pattern'
            if '\n' in literal or '\r' in literal:
                # The matcher reads one pattern per line. An inclusion can match the break with one wildcard.
                literal = literal.replace('\n', '?').replace('\r', '?')
                instruction += ' (each line break in the name matches any single character)'
            fix = f'{instruction}: !{literal}'
        else:
            fix = FIXABLE_REFUSAL_REASONS.get(item['reason'])
    return dict(item, kind='file', cause=cause, notes=notes, read_notes=read_notes, fix=fix)


def _decisions(rows, *, source_path, include_all, review, daemon_alive):
    from daecore.retrieval.workspace_resolution import serving_workspace_ids
    from daecore.storage.index import connections, file_ledger
    from daecore.storage.index.pointer import capture_generation_snapshot, observed_index_base

    corpus = [row for row in rows if row['kind'] == 'corpus']
    selection = None
    if not corpus:
        return selection
    conn = None
    try:
        serving = serving_workspace_ids()
        snapshot = capture_generation_snapshot(observed_index_base())
        deadline = time.monotonic() + 2.0
        conn = connections.open_db_readonly(snapshot.path, allow_wal=True, require_current_schema=True, metadata_only=True, deadline=deadline)
        conn.execute('BEGIN')
        from daecore.document_extraction.binding import paused_reader_suffixes

        warnings = warning_parameters(utc_now(), paused_suffixes=paused_reader_suffixes())
        for row in corpus:
            try:
                workspace_id = row['workspace_id']
                scope = 'path' if source_path is not None else 'all' if include_all else 'attention'
                visible = workspace_id in serving
                if not visible:
                    row.update(indexed_count=0, searchable_files=0)
                summary = file_ledger.read_workspace(conn, workspace_id)
                if summary is None:
                    if visible:
                        row['decisions_error'] = 'no file scan has been recorded for this workspace'
                    continue
                limit = None if source_path or include_all else ATTENTION_LIMIT
                files = file_ledger.file_decisions(conn, workspace_id, source_path=source_path, attention_limit=limit,
                                                   **warnings) if visible else []
                if source_path and files:
                    old = file_ledger.read_file(conn, workspace_id, source_path)
                    selection = file_ledger.RecordedMembership({source_path: old}, summary)
                listed = files[0]['listing_size'] if limit is not None and files else len(files)
                entries = [_file_entry(item) for item in files]
                folders = []
                if source_path is None and visible:
                    folders = file_ledger.folder_decisions(conn, (workspace_id,), overdue_before=warnings['overdue_before'])
                    entries.extend(folders)
                    entries.sort(key=lambda item: (limit is not None and not item['needs_attention'], item['source_path']))
                remaining = max(0, listed + len(folders) - limit) if limit is not None else 0
                row['decisions'] = {
                    'generation': snapshot.generation,
                    'summary': {'walk_complete': summary.walk_complete, 'last_sweep_at': summary.last_sweep_at,
                                'last_full_check_at': summary.last_full_check_at, 'policy_owed': summary.policy_owed},
                    'state_counts': None, 'entries': entries[:limit], 'remaining': remaining,
                    'empty_files': file_ledger.empty_file_count(conn, workspace_id) if visible else 0,
                    'entries_truncated': bool(remaining),
                    'entry_scope': scope,
                }
                row['last_reconciled_at'] = summary.last_sweep_at
            except Exception as exc:  # noqa: BLE001 - another workspace may still be readable
                row['decisions_error'] = str(exc)
        # The searchable numbers status reports, not the last scan's tally. A
        # whole-index count runs last, so a slow one cannot cost the decisions.
        try:
            searchable = {counts['workspace_id']: counts for counts in corpus_counts(conn, serving=serving)}
        except Exception:  # noqa: BLE001 - the decisions stand without their counts
            return selection
        for row in corpus:
            if row['decisions'] is not None:
                counts = searchable.get(row['workspace_id'], {})
                row['decisions']['state_counts'] = counts.get('state_counts')
                row['indexed_count'] = counts.get('chunks') or 0
                row['searchable_files'] = counts.get('files') or 0
        if source_path is None and not include_all:
            from daecore.status.inventory import offline_review_counts

            requested = [row['workspace_id'] for row in corpus if row['workspace_id'] in serving]
            offline = {} if daemon_alive else offline_review_counts(conn, serving, requested)
            for row in corpus:
                ws = row['workspace_id']
                if ws not in serving:
                    continue
                if daemon_alive:
                    row['suggestions'] = ((review or {}).get('signal_counts') or {}).get(ws)
                    error = ((review or {}).get('workspace_errors') or {}).get(ws)
                else:
                    _, row['suggestions'], error = offline[ws]
                if error:
                    row['suggestions_error'] = error
    except Exception as exc:  # noqa: BLE001 - source connections survive an unavailable index
        for row in corpus:
            row['decisions_error'] = str(exc)
    finally:
        if conn is not None:
            conn.close()
    return selection


def _eligibility(entry, relative: str, selection) -> dict:
    """Which lane takes one path now, read from the workspace's policy and the file's name and metadata."""
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.eligibility.path_verdict import decide_path
    from daecore.ignore_policy import WorkspaceIgnore

    root = Path(entry.root_path)
    policy = resolve_workspace_policy(load_authority_document(), entry.workspace_id)
    verdict = decide_path(
        root, root / relative, declarations=policy.sources, discovers=policy.discovery.enabled,
        ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns), previous=selection,
    )
    result = {'path': verdict.rel_path, 'lane': verdict.lane, 'declared_by': verdict.owner,
              'also_declared_by': list(verdict.also), 'reason': verdict.reason}
    if verdict.ignored:
        result['state'] = 'ignored'
        if verdict.ignore_rule:
            result['ignore_rule'] = verdict.ignore_rule
    return result


def build_sources_snapshot(*, workspace=None, source_path=None, include_all=False, cwd=None) -> dict:
    """Observe independently owned sections; never repair or scan a source."""
    entry, relative = _selection(workspace, source_path, include_all, cwd)
    snapshot = load_source_snapshot()
    snapshot = replace(snapshot, sources=tuple(
        record for record in snapshot.sources
        if (entry is None or record.workspace_id == entry.workspace_id)
        and (source_path is None and not include_all or record.kind == 'corpus')
    ))
    rows = [record.as_dict() for record in snapshot.sources]
    if entry is not None and not any(
        row['source_id'] == entry.workspace_id and row['paths'] == (entry.root_path,)
        for row in rows
    ):
        raise RuntimeError('workspace registration changed or is unreadable; retry sources')
    for row in rows:
        row['decisions'] = None
        row['decisions_error'] = None
        row['searchable_files'] = None
        if relative is None and not include_all and row['kind'] == 'corpus':
            row['suggestions'] = None
    selection = _decisions(rows, source_path=relative, include_all=include_all,
                           review=snapshot.document_review, daemon_alive=snapshot.daemon_alive)
    eligibility_error = None
    if relative is not None:
        eligibility = None
        if not entry.disabled and entry.availability in {'available', 'catchup'}:
            try:
                eligibility = _eligibility(entry, relative, selection)
            except Exception as exc:  # noqa: BLE001 - the stored decisions stand without it
                eligibility_error = str(exc)
        for row in rows:
            row['eligibility'] = eligibility
            if eligibility is None and eligibility_error is None:
                row['path_unavailable'] = relative
    sections = {name: {'complete': error is None, 'error': error}
                for name, error in snapshot.sections.items()}
    if relative is not None:
        sections['eligibility'] = {'complete': eligibility_error is None, 'error': eligibility_error}
    if snapshot.error and not any(not section['complete'] for section in sections.values()):
        sections['connections'] = {'complete': False, 'error': snapshot.error}
    decision_errors = [row['decisions_error'] for row in rows if row['decisions_error']]
    sections['file_decisions'] = {'complete': not decision_errors,
                                 'error': '; '.join(dict.fromkeys(decision_errors)) or None}
    complete = all(section['complete'] for section in sections.values())
    return {
        'scope': {'workspace_id': entry.workspace_id if entry else None, 'path': relative,
                  'all_files': include_all},
        'generated_at': snapshot.generated_at,
        'complete': complete,
        'sections': sections,
        'policy': {'automatic': snapshot.policy.automatic if snapshot.policy_readable else None,
                   'source': snapshot.policy.source},
        'daemon_alive': snapshot.daemon_alive,
        'watcher': snapshot.watcher,
        'watcher_scope': 'installation',
        'pending_unknown': snapshot.pending_unknown,
        'needs_action': snapshot.needs_action or any(
            item['needs_attention'] for row in rows if row['decisions']
            for item in row['decisions']['entries']
        ),
        'sources': rows,
    }
