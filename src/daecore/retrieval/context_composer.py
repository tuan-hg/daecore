"""Normalize evidence and faithfully package the selector's unchanged prefix.

Composition performs no retrieval, deduplication, stitching, ranking or item
selection. Evidence is packed into the whole response bound; the packet caps
its presentation metadata inside that bound and gives evidence the rest.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from typing import Any

from daecore.memory.correction import correction_summary, first_recorded_at
from daecore.memory.policy import memory_context_filter_reason
from daecore.memory.records.annotations import annotation_previews
from daecore.memory.records.coordinates import Origin, governance
from daecore.memory.records.origin_rights import (
    PARSER_SECTION_PATH_KEY,
    mirrored_file,
    mirrored_header_length,
    recorded_time,
)
from daecore.memory.records.schema import workspace_origins
from daecore.memory.search import MemorySearchHit, score_memory
from daecore.memory.store import MemoryStore
from daecore.retrieval.presentation import (
    DEFAULT_FOCUS,
    FOCUS_PROFILES,
    FOCUS_VALUES,
    focus_map,
    present_evidence,
)

CONTEXT_SCHEMA_VERSION = 8
# The MCP adapter owns the final 40,000-byte delivery bound, including the
# escaped JSON text inside the tool-result envelope used by code-mode hosts.
# The composer first caps evidence alone; the adapter accounts for metadata
# and the wrapper using the same prefix fitter. Hosts still require separate
# qualification. The CLI requests whole passages. Overflow uses a fair share;
# no selected identity is dropped.
CONTEXT_BUDGET_POLICY_ID = 'whole-passage-fair-overflow'
RESPONSE_BUDGET_BYTES = 40_000
PENDING_BUDGET_BYTES = 800
INSPECTION_HINT = 'inspect(id) returns a shortened passage whole, with its metadata and any retained history.'
# The newest unprojected writes the pending sidecar considers; it shows at most one.
PENDING_SCAN = 32


class CompositionBudgetExceeded(ValueError):
    """The selected evidence cannot be framed within the packet budget."""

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


def _origin_workspace_ids(record) -> list[str] | None:
    """The workspaces that saved the memory's exact text, when more than one did."""
    origins = sorted(origin for origin in workspace_origins(
        record.workspace_id, record.metadata.get('corroboration_origins')) if origin is not None)
    return origins if len(origins) > 1 else None


def _memory_item(
    hit: MemorySearchHit,
    *,
    pipeline: str,
    now,
) -> dict[str, Any]:
    record = hit.record
    score_kind = _hit_score_kind(hit)
    lifecycle = _lifecycle_payload(record, now=now)
    recorded_at, time_basis = recorded_time(record.origin, record.created_at, record.metadata)
    item = {
        'channel': 'generated_memory',
        'kind': 'owned_memory' if record.is_owned else 'source_projection',
        'memory_id': record.id,
        'workspace_id': record.workspace_id,
        'revision_identity': record.correction_revision_identity,
        'incarnation_id': record.incarnation_id,
        'created_at': (
            record.created_at.isoformat() if record.created_at else None
        ),
        'recorded_at': recorded_at,
        'time_basis': time_basis,
        # The earliest date corrections carried from the memories it replaced.
        'first_recorded_at': (
            first_recorded_at(record).isoformat() if record.is_owned and record.created_at else None
        ),
        'text': record.content,
        'header_length': mirrored_header_length(record),
        'source': 'generated_memory',
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'governance': governance(record.origin).value,
        'origin_workspace_ids': _origin_workspace_ids(record),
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
    # A mirrored passage names its file and section here, as a source passage
    # does, because its excerpt no longer repeats the parser's frame.
    mirrored = mirrored_file(record.metadata) if record.origin is Origin.IMPORTED else None
    if mirrored is not None:
        item['source_path'] = mirrored[1]
        section = record.metadata.get(PARSER_SECTION_PATH_KEY)
        if isinstance(section, str) and section:
            item['section_path'] = section
    return item


def prepare_memory_context(
    store: MemoryStore, query: str, *, hits: list[MemorySearchHit] | None, now=None,
    pending_admits: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """Label the fused memory candidates and one bounded pending-write sidecar.

    None means projection coverage is unavailable; an empty list is a real
    empty ranking. This stage never retrieves, expands or limits the ranked
    set. Historical substitution belongs to the temporal resolver.
    ``pending_admits`` says which unprojected writes the request could return;
    the sidecar considers the newest of them only.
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
        from daecore.memory.records.coordinates import Origin

        if record.origin is Origin.IMPORTED and consent is None:
            from daecore.memory.consent import consent_state

            consent = consent_state()
        return consent

    ranking_pipeline = 'memory_hybrid' if hits is not None else 'memory_unavailable'
    pending_ids: set[str] = set()
    pending_reader = getattr(store, 'pending_projection_records', None)
    if callable(pending_reader):
        seen_ids = {hit.record.id for hit in raw_hits}
        # Newest first, so the request's eligibility applies before the one-item choice;
        # a chosen write the ranking already holds leaves the sidecar empty.
        for record in reversed(pending_reader(limit=PENDING_SCAN)):
            if pending_admits is not None and not pending_admits(record):
                continue
            hit = None if record.id in seen_ids else score_memory(record, query, consent=consent_for(record))
            if hit is not None:
                raw_hits.append(hit)
                pending_ids.add(record.id)
            break

    filtered_reasons: Counter[str] = Counter()
    dropped: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    for hit in raw_hits:
        reason = memory_context_filter_reason(hit.record, include_dormant=True,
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
        'header_length': result.get('header_length') or 0,
        'source': result.get('source'),
        'workspace_id': result.get('workspace_id'),
        'source_path': result.get('source_path'),
        'section_path': result.get('section_path'),
        'score': result.get('score'),
        'lifecycle': None,
        # A source passage is not a memory any workspace saved.
        'origin_workspace_ids': None,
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
                'usefulness_probability', 'selection_confident', 'origin_workspace_ids'):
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
    """UTF-8 bytes evidence occupies inside the actual JSON string value."""
    return len(json.dumps(text, ensure_ascii=False).encode('utf-8')) - 2


def _bounded_prefix(text: str, allowance: int, *, content_size: Callable[[str], int] = _content_size) -> str:
    """A JSON-size-bounded prefix, preferring complete whitespace-delimited words."""
    if content_size(text) <= allowance:
        return text
    low, high = 0, min(len(text), max(0, allowance))
    while low < high:
        middle = (low + high + 1) // 2
        if content_size(text[:middle]) <= allowance:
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


def evidence_size(items: list[dict], *, content_size: Callable[[str], int] = _content_size) -> int:
    return sum(content_size(item['excerpt']) for item in items)


def _fair_share(sizes: list[int], budget: int) -> int | None:
    """The largest equal cap under which ``sizes`` fit ``budget``; None when all fit whole.

    Passages smaller than the cap stay whole and leave their unused share to
    the longer ones, so no allowance is wasted on evidence that already fits.
    """
    if sum(sizes) <= budget:
        return None
    remaining, count = max(0, budget), len(sizes)
    for size in sorted(sizes):
        share = remaining // count
        if size > share:
            return share
        remaining -= size
        count -= 1
    raise AssertionError('sizes over budget always leave one share')


# Over the budget, the lowest ranks are shortened first. Every item keeps
# MIN_EXCERPT_BYTES; items then regain text in rank order up to
# RANK_EXCERPT_BYTES each, so the top ranks are protected up to that cap; only
# when every item has its cap does any regain more, again in rank order. A
# lower rank never keeps more of its passage than the cap while a higher one
# is cut. Bytes are counted by the caller's content measure.
MIN_EXCERPT_BYTES = 600
RANK_EXCERPT_BYTES = 6_000


def _rank_allowances(sizes: list[int], budget: int) -> list[int] | None:
    """Per-slot byte allowances in rank order; None when everything fits whole.

    When even the minimum excerpts cannot all fit, every slot gets an equal
    share instead: no identity is dropped to make room.
    """
    if sum(sizes) <= budget:
        return None
    allowances = [min(size, MIN_EXCERPT_BYTES) for size in sizes]
    if sum(allowances) > budget:
        cap = _fair_share(sizes, budget)
        return [min(size, cap) for size in sizes]
    remaining = budget - sum(allowances)
    for limit in (RANK_EXCERPT_BYTES, None):
        for index, size in enumerate(sizes):
            grant = min(remaining, max(0, (size if limit is None else min(size, limit)) - allowances[index]))
            allowances[index] += grant
            remaining -= grant
    return allowances


def fit_excerpts(items: list[dict], budget: int, *, content_size: Callable[[str], int] = _content_size) -> None:
    """Shorten excerpts in place to ``budget``, in rank order.

    Every excerpt stays an exact prefix of its passage; ``excerpt_exact`` and
    the passage's original length remain the disclosure of any shortening.
    """
    allowances = _rank_allowances([content_size(item['excerpt']) for item in items], budget)
    if allowances is None:
        return
    for item, cap in zip(items, allowances, strict=True):
        if content_size(item['excerpt']) <= cap:
            continue
        excerpt = _bounded_prefix(item['excerpt'], cap, content_size=content_size)
        if item['excerpt'].strip() and not excerpt.strip():
            raise CompositionBudgetExceeded('selected evidence text cannot fit the context budget')
        item.update(excerpt=excerpt, excerpt_exact=False)


def passage_body(passage: dict) -> str:
    """The passage without the title and heading frame its parser prepended.

    Recall and browse name the file and section once in each item's metadata
    instead of repeating the frame inside every excerpt. Inspection keeps the
    full text.
    """
    text = passage.get('text')
    if not isinstance(text, str):
        raise ValueError('selected evidence requires its exact text')
    from daecore.chunking.structural import validate_header_length

    return text[validate_header_length(text, passage.get('header_length') or 0):]


def _pack_passages(items: list[dict], budget: int | None) -> list[dict]:
    prepared = []
    for item in items:
        body = passage_body(item)
        prepared.append({**item, 'excerpt': body, 'original_length': len(body), 'excerpt_exact': True})
    if budget is not None:
        fit_excerpts(prepared, budget)
    return prepared


def compose_context_bundle(
    query: str, selected: list[dict] | tuple[dict, ...], *,
    selection: dict, memory_context: dict | None = None,
    focus: str = DEFAULT_FOCUS, bounded: bool = True,
) -> dict[str, Any]:
    """Render all selected identities in input order, without choosing evidence.

    MCP bounds excerpts to its response allowance. The CLI requests complete
    passages, with the same identities, order and presentation metadata.
    """
    from daecore.retrieval.prefix_selection import MAX_SELECTED

    if focus not in FOCUS_PROFILES:
        raise ValueError(f'focus must be one of {", ".join(FOCUS_VALUES)}')
    if len(selected) > MAX_SELECTED or selection.get('depth') != len(selected):
        raise ValueError('composition requires the selector\'s bounded complete prefix')
    identities = [item.get('ranked_text_id') or item.get('search_text_id') or item.get('memory_id') or item.get('chunk_id') for item in selected]
    if any(not identity for identity in identities) or len(set(identities)) != len(identities):
        raise ValueError('selected evidence identities must be present and unique')
    budget = RESPONSE_BUDGET_BYTES if bounded else None
    delivered = _pack_passages(list(selected), budget)
    if identities != [item.get('ranked_text_id') or item.get('search_text_id') or item.get('memory_id')
                      or item.get('chunk_id') for item in delivered]:
        raise RuntimeError('composition changed selected evidence identities or order')
    for rank, atom in enumerate(delivered, 1):
        atom['rank'] = rank
        for key in ('text', 'content', 'header_length'):
            atom.pop(key, None)
        atom['presentation'] = present_evidence(atom, rank, focus)
    reading_map = focus_map(delivered, focus)
    context = memory_context or {}
    pending = []
    for item in list(context.get('pending') or ())[-1:]:
        sidecar = {**item, 'rank': None, 'usefulness_probability': None, 'selection_confident': False}
        body = passage_body(sidecar)
        sidecar['excerpt'] = _bounded_prefix(body, PENDING_BUDGET_BYTES) if bounded else body
        sidecar['original_length'] = len(body)
        sidecar['excerpt_exact'] = sidecar['excerpt'] == body
        for key in ('text', 'content', 'header_length'):
            sidecar.pop(key, None)
        pending.append(sidecar)
    return {
        'schema_version': CONTEXT_SCHEMA_VERSION, 'query': query,
        'focus': focus,
        'items': delivered, 'selection': dict(selection), 'pending': pending,
        'focus_map': reading_map,
        'budget': {
            'policy_id': CONTEXT_BUDGET_POLICY_ID if bounded else 'whole-passages', 'response_bytes': budget,
            'evidence_bytes_used': evidence_size(delivered),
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
