"""Normalize evidence and faithfully package the selector's unchanged prefix.

Composition performs no retrieval, deduplication, stitching, ranking or item
selection. Mandatory evidence and optional presentation use separate budgets.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from daecore.memory.annotations import annotation_previews
from daecore.memory.coordinates import governance
from daecore.memory.correction import correction_summary
from daecore.memory.policy import memory_context_filter_reason
from daecore.memory.search import MemorySearchHit, score_memory
from daecore.memory.store import MemoryStore
from daecore.retrieval.presentation import (
    DEFAULT_FOCUS,
    FOCUS_PROFILES,
    FOCUS_VALUES,
    focus_coverage,
    focus_map,
    present_evidence,
)

CONTEXT_SCHEMA_VERSION = 6
# Measured on the finalized selector's 970 candidate packets (complete
# passages plus the former text framing): 63,000 characters is the smallest
# thousand-rounded budget that keeps at least 99% of healthy recalls whole
# (p50 9,035; p99 62,866; maximum 73,750). Overflow beyond it shortens every
# selected passage deterministically and never drops an identity. The same
# ceiling now charges JSON-encoded evidence; packet metadata has its own budget.
CONTEXT_BUDGET_POLICY_ID = 'whole-passage-equal-overflow'
CONTEXT_BUDGET_CHARS = 63_000
PENDING_BUDGET_CHARS = 800
INSPECTION_HINT = 'Use inspect(id) for full text, metadata, and available history.'


class CompositionBudgetExceeded(ValueError):
    """The selected evidence cannot be framed within the packet budget."""

def _memory_filter_reason(
    hit: MemorySearchHit,
    *,
    include_dormant: bool,
    consent: dict | None = None,
    now=None,
) -> str | None:
    return memory_context_filter_reason(
        hit.record,
        include_dormant=include_dormant,
        consent=consent,
        now=now,
    )


def _hit_score_kind(hit: MemorySearchHit) -> str:
    """Score identity of one hit. Hybrid-path hits carry a ``hybrid=`` reason;
    the pending-write sidecar uses the lexical overlap scorer — a different quantity that
    must never be compared or thresholded against the hybrid score."""
    if any(str(reason).startswith('hybrid=') for reason in hit.reasons):
        return 'hybrid_fused'
    return 'lexical_overlap'


def _lifecycle_payload(record, *, now) -> dict[str, Any] | None:
    """Canonical lifecycle labels for operator results, without an events read.

    Current recall includes dormant records and does not use lifecycle to rank.
    Inspection owns the detailed event-derived history and usage counts.
    """
    if record.tier_mode is None:
        return None
    tier = record.effective_tier(now)
    attention = record.attention_state(now)
    payload = {
        'tier_mode': record.tier_mode.value,
        'effective_tier': tier.value if tier else None,
        'attention': attention.value if attention else None,
        'dormant_at': (
            record.dormant_at.isoformat() if record.dormant_at else None
        ),
        'auto_long_until': (
            record.auto_long_until.isoformat()
            if record.auto_long_until
            else None
        ),
        'basis_event_type': record.dormancy_basis_event_type,
        'basis_event_at': (
            record.dormancy_basis_event_at.isoformat()
            if record.dormancy_basis_event_at
            else None
        ),
        'policy_id': record.lifecycle_policy_id,
    }
    return payload


def _memory_item(
    hit: MemorySearchHit,
    *,
    pipeline: str,
    now,
) -> dict[str, Any]:
    record = hit.record
    score_kind = _hit_score_kind(hit)
    lifecycle = _lifecycle_payload(record, now=now)
    return {
        'channel': 'generated_memory',
        'kind': 'owned_memory' if record.is_owned else 'source_projection',
        'memory_id': record.id,
        'revision_identity': record.correction_revision_identity,
        'incarnation_id': record.incarnation_id,
        'created_at': (
            record.created_at.isoformat() if record.created_at else None
        ),
        'text': record.content,
        'source': 'generated_memory',
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'governance': governance(record.origin).value,
        'corroboration_count': record.corroboration_count,
        'score': hit.score,
        'score_kind': score_kind,
        'linked_memory_ids': list(record.linked_memory_ids),
        'content_types': list(record.content_types or []),
        'facet_posteriors': (
            dict(record.facet_posteriors) if record.facet_posteriors else None
        ),
        'classifier_version': record.classifier_version,
        'tau_version': record.tau_version,
        'lifecycle': lifecycle,
        'annotations_summary': annotation_previews(record),
        # Winner-side correction provenance ("corrected mem_X: <reason>"), O(1)
        # from denormalized metadata; None unless this record superseded another.
        'correction': correction_summary(record),
        'evidence': {
            'retrieval_pipeline': pipeline,
            'score_kind': score_kind,
            'memory_id': record.id,
            'reasons': list(hit.reasons),
        },
    }


def prepare_memory_context(
    store: MemoryStore, query: str, *, hits: list[MemorySearchHit] | None, now=None,
) -> dict[str, Any]:
    """Label the fused memory candidates and one bounded pending-write sidecar.

    None means projection coverage is unavailable; an empty list is a real
    empty ranking. This stage never retrieves, expands or limits the ranked
    set. Historical substitution belongs to the temporal resolver.
    """
    from daecore.retrieval.channel_fusion import RERANK_MAX
    from daecore.time_utils import utc_now

    at = now or utc_now()
    raw_hits = list(hits) if hits is not None else []
    if len(raw_hits) > RERANK_MAX:
        raise ValueError('memory context exceeds the fused candidate bound')
    consent: dict | None = None

    def consent_for(record) -> dict | None:
        nonlocal consent
        from daecore.memory.coordinates import Origin

        if record.origin is Origin.IMPORTED and consent is None:
            from daecore.memory.native_import import consent_state

            consent = consent_state()
        return consent

    ranking_pipeline = 'memory_hybrid' if hits is not None else 'memory_unavailable'
    pending_ids: set[str] = set()
    pending_reader = getattr(store, 'pending_projection_records', None)
    if callable(pending_reader):
        seen_ids = {hit.record.id for hit in raw_hits}
        for record in pending_reader(limit=1):
            if record.id in seen_ids:
                continue
            hit = score_memory(record, query, consent=consent_for(record))
            if hit is not None:
                raw_hits.append(hit)
                pending_ids.add(record.id)

    filtered_reasons: Counter[str] = Counter()
    dropped: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for hit in raw_hits:
        reason = _memory_filter_reason(hit, include_dormant=True,
                                       consent=consent_for(hit.record), now=at)
        if reason:
            filtered_reasons[reason] += 1
            dropped.append({'memory_id': hit.record.id, 'drop_reason': reason})
            continue
        item = _memory_item(hit, pipeline=ranking_pipeline, now=at)
        if hit.record.id in pending_ids:
            item['pending_projection'] = True
            pending.append(item)
        else:
            item['rank'] = len(items) + 1
            items.append(item)
    return {
        'channel': 'generated_memory', 'items': items, 'pending': pending,
        'ranking_pipeline': ranking_pipeline,
        'score_kind': 'hybrid_fused' if hits is not None else None,
        'degraded': hits is None,
        'degradation_reason': 'no_memory_index_rows' if hits is None else None,
        'dropped': dropped, 'filtered_total': sum(filtered_reasons.values()),
        'filtered_reasons': dict(sorted(filtered_reasons.items())),
    }


# --------------------------------------------------------------------------
# Composition
# --------------------------------------------------------------------------


def _corpus_item(result: dict[str, Any]) -> dict[str, Any]:
    exact_text = str(
        result.get('text')
        or result.get('content')
        or ''
    )
    item = {
        'channel': 'corpus',
        'kind': 'source_projection',
        'chunk_id': result.get('chunk_id'),
        'content_type': result.get('content_type'),
        'content_types': list(result.get('content_types') or []),
        'facet_posteriors': result.get('facet_posteriors'),
        'classifier_version': result.get('classifier_version'),
        'tau_version': result.get('tau_version'),
        'origin': result.get('origin'),
        'origin_subtype': result.get('origin_subtype'),
        'governance': result.get('governance'),
        'corpus_state': result.get('corpus_state'),
        'corpus_date': result.get('corpus_date'),
        'text': exact_text,
        'source': result.get('source'),
        'source_path': result.get('source_path'),
        'section_path': result.get('section_path'),
        'score': result.get('score'),
        'lifecycle': None,
        # A source passage is not an assertion anyone can corroborate.
        'corroboration_count': None,
        'evidence': result.get('evidence') or {
            'retrieval_pipeline': 'corpus_hybrid',
            'chunk_id': result.get('chunk_id'),
            'source_path': result.get('source_path'),
        },
    }
    # Carried shared-order identity: lets the budget cut and the flat packet
    # order stay the upstream retrieval order rather than channel order.
    for key in ('fused_rank', 'hybrid_rank', 'score_kind', 'rerank_score',
                'search_text_id', 'provenance', 'provenance_count', 'created_at',
                'revised_at', 'usefulness_probability', 'selection_confident', 'served_from', 'served_to',
                'corroboration_count'):
        if result.get(key) is not None:
            item[key] = result[key]
    return item


def context_items(corpus_results: list[dict], memory_context: dict) -> list[dict]:
    """Normalize channels before selection, carrying their shared rank metadata."""
    from daecore.retrieval.channel_fusion import shared_order

    return shared_order({
        'corpus': [_corpus_item(result) for result in corpus_results],
        'memory': [{**item, 'channel': 'generated_memory'}
                   for item in memory_context.get('items', ())],
    })


def _content_size(text: str) -> int:
    """Characters occupied by evidence inside the actual JSON string value."""
    return len(json.dumps(text, ensure_ascii=False)) - 2


def _bounded_prefix(text: str, allowance: int) -> str:
    """A JSON-size-bounded prefix, preferring complete whitespace-delimited words."""
    if _content_size(text) <= allowance:
        return text
    low, high = 0, min(len(text), max(0, allowance))
    while low < high:
        middle = (low + high + 1) // 2
        if _content_size(text[:middle]) <= allowance:
            low = middle
        else:
            high = middle - 1
    end = low
    if end < len(text) and not text[end].isspace():
        while end > 0 and not text[end - 1].isspace():
            end -= 1
    # URLs, identifiers and writing without spaces may have no earlier word
    # boundary. Preserve a marked exact prefix instead of empty evidence.
    return text[:end].rstrip() or text[:low]


def _evidence_size(items: list[dict]) -> int:
    return sum(_content_size(passage['excerpt']) for item in items
               for passage in (item, *(item.get('historical_versions') or ())))


def _pack_passages(items: list[dict], budget: int) -> list[dict]:
    prepared = []
    for item in items:
        text = item.get('text')
        if not isinstance(text, str):
            raise ValueError('selected evidence requires its exact text')
        atom = {**item, 'excerpt': text, 'original_length': len(text),
                'excerpt_exact': True}
        if atom.get('historical_versions'):
            atom['historical_versions'] = [
                {**version, 'excerpt': version['text'], 'original_length': len(version['text']),
                 'excerpt_exact': True}
                for version in atom['historical_versions']
            ]
        prepared.append(atom)
    if _evidence_size(prepared) <= budget:
        return prepared
    # Evidence and serialized metadata have separate budgets. Divide overflow
    # equally across selected slots, then across the versions inside each slot.
    allowance = budget // max(1, len(prepared))
    for item in prepared:
        passages = [p for p in (item, *(item.get('historical_versions') or ())) if p['text']]
        part_allowance = allowance // max(1, len(passages))
        for passage in passages:
            excerpt = _bounded_prefix(passage['text'], part_allowance)
            if passage['text'].strip() and not excerpt.strip():
                raise CompositionBudgetExceeded('selected evidence text cannot fit the context budget')
            passage.update(excerpt=excerpt, excerpt_exact=excerpt == passage['text'])
    return prepared


def compose_context_bundle(
    query: str, selected: list[dict] | tuple[dict, ...], *,
    selection: dict, memory_context: dict | None = None,
    focus: str = DEFAULT_FOCUS, candidates: list[dict] | None = None,
) -> dict[str, Any]:
    """Render all selected identities in input order, without choosing evidence."""
    from daecore.retrieval.prefix_selection import MAX_SELECTED

    if focus not in FOCUS_PROFILES:
        raise ValueError(f'focus must be one of {", ".join(FOCUS_VALUES)}')
    if len(selected) > MAX_SELECTED or selection.get('depth') != len(selected):
        raise ValueError('composition requires the selector\'s bounded complete prefix')
    identities = [item.get('ranked_text_id') or item.get('search_text_id') or item.get('memory_id') or item.get('chunk_id') for item in selected]
    if any(not identity for identity in identities) or len(set(identities)) != len(identities):
        raise ValueError('selected evidence identities must be present and unique')
    delivered = _pack_passages(list(selected), CONTEXT_BUDGET_CHARS)
    if identities != [item.get('ranked_text_id') or item.get('search_text_id') or item.get('memory_id')
                      or item.get('chunk_id') for item in delivered]:
        raise RuntimeError('composition changed selected evidence identities or order')
    for rank, atom in enumerate(delivered, 1):
        atom['rank'] = atom.get('rank', rank) if atom.get('rank_inherited') else rank
        atom.pop('text', None)
        atom.pop('content', None)
        atom['presentation'] = present_evidence(atom, atom['rank'], focus)
        for index, version in enumerate(atom.get('historical_versions') or (), 1):
            version.pop('text', None)
            version.pop('content', None)
            version['presentation'] = present_evidence(version, f'{atom["rank"]}.{index}', focus)
    reading_map = focus_map(delivered, focus)
    coverage = focus_coverage(delivered, candidates, focus) if focus != DEFAULT_FOCUS else None
    context = memory_context or {}
    pending = []
    for item in list(context.get('pending') or ())[-1:]:
        sidecar = {**item, 'rank': None, 'usefulness_probability': None, 'selection_confident': False}
        sidecar['excerpt'] = _bounded_prefix(str(sidecar.pop('text', '')), PENDING_BUDGET_CHARS)
        pending.append(sidecar)
    return {
        'schema_version': CONTEXT_SCHEMA_VERSION, 'query': query,
        'focus': focus,
        'items': delivered, 'selection': dict(selection), 'pending': pending,
        'focus_map': reading_map,
        'focus_coverage': coverage,
        'budget': {
            'policy_id': CONTEXT_BUDGET_POLICY_ID, 'context_chars': CONTEXT_BUDGET_CHARS,
            'evidence_chars_used': _evidence_size(delivered),
            'shortened_atoms': sum(not item['excerpt_exact'] for item in delivered),
        },
        'guardrails': {
            'conserved': True,
            'atoms_handed_in': len(selected),
            'memory_filtered_total': int(context.get('filtered_total', 0)),
            'memory_filtered_reasons': dict(context.get('filtered_reasons') or {}),
            'memory_ranking_pipeline': context.get('ranking_pipeline'),
            'memory_score_kind': context.get('score_kind'),
            'memory_degradation_reason': context.get('degradation_reason'),
        },
    }
