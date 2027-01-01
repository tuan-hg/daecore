"""Whether memory and the document index can serve, what they hold and the problems that shows."""
from __future__ import annotations

import logging

from daecore import exception_text, read_posture
from daecore.server._utils import _memory_health_block
from daecore.server.health_report.models import read_models
from daecore.server.health_report.report import Report, nonzero
from daecore.server.lifecycle import get_context
from daecore.server.notices import tool_notice

logger = logging.getLogger(__name__)
_FILE_STATES = ('out_of_date', 'not_indexed_yet', 'left_out')
# How long counting passages and file states may take before the report goes on without them.
_CONTENT_SECONDS = 15.0


def read_service(report: Report, refusals, *, offer_cleanup: bool) -> None:
    """Memory and index readiness, content counts and models; a locked store leaves everything else unread."""
    refused = {refusal.code: refusal for refusal in refusals}
    if 'store_locked' in refused:
        report.readiness['memory'] = 'locked'
        report.refused(refused['store_locked'])
        return
    config, index_fault = get_context().config(), refused.get('index_fault')
    _read_memory(report)
    if _workspace_list_usable(report):
        _read_index(report, config, faulted=index_fault is not None)
    if index_fault is not None:
        # Every content call refuses, memory included, until a valid generation is published.
        report.readiness.update(memory='unavailable', index='unavailable')
        report.refused(index_fault)
    # A failed warm-up refuses recall while exact reads still serve.
    for refusal in refusals:
        if refusal.refuses == 'search':
            report.refused(refusal)
    read_models(report)
    if report.index_path is not None:
        _read_content(report, offer_cleanup=offer_cleanup)


def _read_memory(report: Report) -> None:
    if failures := get_context().native_sync_failure_count:
        report.problem('native_memory_sync_failed', count=failures)
    memory = _memory_health_block()
    report.readiness['memory'], counts = memory.posture, memory.counts
    if memory.error:
        report.problem('memory_store_unavailable', reason=memory.error)
    report.packet['content']['current_memories'] = counts.get('current_memories')
    search = _search_updates(report, counts)
    # With nothing pending, failed or held the block is left out.
    if search:
        report.packet['memory_search'] = search
    else:
        del report.packet['memory_search']


def _search_updates(report: Report, counts: dict) -> dict:
    """The memory changes search has not caught up with, and the memories it leaves out as unreadable."""
    updates = {key: counts.get(key) for key in ('pending_updates', 'failed_updates')}
    shown = nonzero(updates, updates)
    if updates['pending_updates'] and (oldest := counts.get('oldest_pending_ms')):
        shown['oldest_pending_ms'] = oldest
    if updates['failed_updates']:
        report.problem('projection_failed')
    if counts.get('held_records'):
        shown['held_records'] = counts['held_records']
        report.problem('memory_record_unreadable')
    return shown


def _read_index(report: Report, config, *, faulted: bool) -> None:
    from daecore.storage.index import profiles

    try:
        report.profile = profiles.read_index_profile(config.index_path)
        _judge_index(report, faulted=faulted)
    except Exception as exc:  # noqa: BLE001 - index failure must not hide memory readiness
        report.problem('corpus_index_unavailable', reason=exception_text.reason(exc))


def _judge_index(report: Report, *, faulted: bool) -> None:
    """Whether the index read can serve; ``faulted`` says the read gate already names what is wrong with it."""
    from daecore.server.scoping import memory_only_home
    from daecore.storage.index import schema

    profile, readiness = report.profile, report.readiness
    building = get_context().index_build_in_progress()
    readiness['index'] = 'building' if building else 'ready' if profile.exists else 'missing'
    if profile.exists:
        current = profile.schema_version == str(schema.SCHEMA_VERSION) and profile.corpus_columns
        if not current and not faulted:
            readiness['index'] = 'unavailable'
            report.problem('index_schema_mismatch')
    elif not building and not memory_only_home():
        report.problem('index_missing')


def _workspace_list_usable(report: Report) -> bool:
    """Without the list no index can serve a document, because nothing says which workspace it belongs to."""
    from daecore.workspace.registry import load_registry_cached

    try:
        load_registry_cached()
    except (OSError, ValueError):
        report.problem('workspace_registry_unavailable')
        return False
    return True


def _read_content(report: Report, *, offer_cleanup: bool) -> None:
    """Count returnable passages and file states under one serving selection and database snapshot."""
    from contextlib import closing

    from daecore.request_deadline import ReadBudgetExceeded, read_budget
    from daecore.retrieval.selection import ChunkSelection
    from daecore.storage.database import sql_read_budget
    from daecore.storage.index import connections, file_ledger
    from daecore.workspace.registry import load_registry_cached
    from daecore.workspace.scope import display_label

    content = report.packet['content']
    try:
        registry = load_registry_cached()
        labels = {entry.workspace_id: display_label(entry, registry) for entry in registry.serving_workspaces()}
        selection = ChunkSelection.corpus() & ChunkSelection.workspaces(labels)
        with (read_budget(within=_CONTENT_SECONDS),
              closing(connections.open_db_readonly(report.index_path, allow_wal=True, require_current_schema=True,
                                                   metadata_only=True)) as conn, sql_read_budget((conn,))):
            conn.execute('BEGIN')
            content['corpus_chunks'] = selection.count(conn)
            states = file_ledger.file_state_counts(conn, labels)
            building = file_ledger.initial_indexing(conn, labels)
    except (ReadBudgetExceeded, Exception):  # noqa: BLE001 - one passive count never hides the rest of health
        if not read_posture.active():
            logger.warning('workspace content could not be counted', exc_info=True)
        return
    if rows := _workspace_rows(labels, states, offer_cleanup=offer_cleanup):
        content['workspace_files'] = rows
    if building:
        report.readiness['index'] = 'building'
        report.notices.append(tool_notice('source_index_building'))


def _workspace_rows(labels: dict, states: dict, *, offer_cleanup: bool) -> list[dict]:
    """Each workspace with files to catch up on, or whose flagged files are worth offering to clean up."""
    from daecore.server.review_health import document_review

    review = document_review.observe(get_context()) if labels and not read_posture.active() else None
    flagged = (review or {}).get('flagged_files') or {}
    offers = document_review.cleanup_offers(review, labels) if review and offer_cleanup else set()
    rows = []
    for ws, label in sorted(labels.items(), key=lambda item: item[1]):
        counts = {state: (states[ws] or {}).get(state) for state in _FILE_STATES}
        row = {'workspace': label, **nonzero(counts, _FILE_STATES)}
        if ws in offers:
            # The flagged count matters only beside the offer it supports.
            row.update(flagged_files=flagged[ws], offer_cleanup=True)
        if len(row) > 1:
            rows.append(row)
    return rows


__all__ = ['read_service']
