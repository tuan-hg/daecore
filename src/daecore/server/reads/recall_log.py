"""What one recall writes to the query log: a content-free row for every item it delivered, computed and left out,
or dropped, and how each retrieval channel fared."""
from __future__ import annotations

from typing import Any


def _memory_row(
    item: dict,
    *,
    pipeline: str | None,
    degradation_reason: str | None,
    shown: str,
    drop_reason: str | None = None,
) -> dict:
    """Content-free query-log projection for one memory-channel disposition."""
    row = {
        'chunk_id': item.get('memory_id') or '',
        'memory_id': item.get('memory_id') or '',
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'section_path': None,
        'score': item.get('score'),
        # A delivered row gets its returned position here; a row computed only keeps none.
        'rank': None,
        'ranking_pipeline': item.get('ranking_pipeline') or pipeline,
        'score_kind': item.get('score_kind'),
        'degradation_reason': degradation_reason,
        'pending_projection': item.get('pending_projection'),
        'shown': shown,
    }
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


def _corpus_row(item: dict, *, shown: str, drop_reason: str | None = None) -> dict:
    """A corpus occurrence has no canonical-memory ID in the query log."""
    row = {**item, 'shown': shown, 'memory_id': None}
    if drop_reason is not None:
        row['drop_reason'] = drop_reason
    return row


def result_rows(delivered: list[dict], corpus_results: list[dict], memory_context: dict) -> list[dict]:
    """One row per delivered item in its returned position, then one per item computed but left out of the reply,
    then one per memory the memory channel dropped; each identity once."""
    from daecore.retrieval.presentation import evidence_reference

    pipeline = memory_context.get('ranking_pipeline')
    degradation_reason = memory_context.get('degradation_reason')
    rows = []
    for rank, item in enumerate(delivered, start=1):
        row = (_corpus_row(item, shown='delivered') if item.get('channel') == 'corpus' else _memory_row(
            item, pipeline=pipeline, degradation_reason=degradation_reason, shown='delivered'))
        # The returned position, restamped here rather than carried from the
        # over-fetch pool: a rank the caller never saw is not a rank, and the
        # same restamping is what keeps lifecycle credit honest.
        row['rank'] = rank
        rows.append(row)
    accounted = {evidence_reference(item) for item in delivered}
    for channel, candidates in (('corpus', corpus_results), ('memory', memory_context.get('items') or [])):
        for item in candidates:
            identity = str(item.get('memory_id') or item.get('chunk_id') or '')
            if not identity or identity in accounted:
                continue
            accounted.add(identity)
            if channel == 'corpus':
                row = _corpus_row(item, shown='computed_only', drop_reason='outside_returned_prefix')
            else:
                row = _memory_row(item, pipeline=pipeline, degradation_reason=degradation_reason,
                                  shown='computed_only', drop_reason='outside_returned_prefix')
            row.pop('rank', None)
            rows.append(row)
    for drop in memory_context.get('dropped') or []:
        if not isinstance(drop, dict):
            continue
        identity = str(drop.get('memory_id') or '')
        if not identity or identity in accounted:
            continue
        accounted.add(identity)
        rows.append(_memory_row(drop, pipeline=pipeline, degradation_reason=degradation_reason,
                                shown='computed_only', drop_reason=str(drop.get('drop_reason') or 'not_delivered')))
    return rows


def channel_status(rows: list[dict], channels: dict, delivered: list[dict]) -> dict[str, Any]:
    """How each channel fared: whether it ran, what it delivered and computed, and why it was degraded."""
    memory_delivered = sum(1 for item in delivered if item.get('channel') == 'generated_memory')
    status = {}
    for name, delivered_rows, is_memory in (('corpus', len(delivered) - memory_delivered, False),
                                            ('memory', memory_delivered, True)):
        state = channels.get(name) or {}
        status[name] = {
            'attempted': bool(state.get('attempted', True)),
            'delivered_rows': delivered_rows,
            'computed_only_rows': sum(1 for row in rows
                                      if row.get('shown') == 'computed_only' and bool(row.get('memory_id')) == is_memory),
            'degraded': bool(state.get('degraded')),
            **({'degradation_reason': str(state['reason'])} if state.get('reason') else {}),
        }
    return status


__all__ = ['channel_status', 'result_rows']
