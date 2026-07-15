"""Source-aware composition for canonical corpus hits plus generated memory."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from html import escape
from typing import Any

from daecore.memory import MemoryEventType, MemoryState, MemoryStore
from daecore.memory.correction import annotation_summary, correction_summary
from daecore.memory.policy import TERMINAL_STATES, is_scanner_flagged
from daecore.memory.schema import admits
from daecore.memory.search import MemorySearchHit, search_memory

CONTEXT_SCHEMA_VERSION = 1
GENERATED_MEMORY_AUTHORITY = 0.68
CANONICAL_AUTHORITY = 1.0
# Local/imported-root corpus ranks below canonical (a canonical ADR
# outranks a local RFC at equal retrieval score) but above generated memory.
LOCAL_AUTHORITY = 0.9
GENERATED_MEMORY_COMPOSITE_CEILING = CANONICAL_AUTHORITY - 0.01
GENERATED_MEMORY_RAW_MAX = 0.92 + 1.0 + 0.3


def _corpus_authority_score(authority: str | None) -> float:
    """Authority weight for corpus ranking. An unstamped chunk (None) stays
    canonical — the prior behavior where every corpus hit was canonical. A
    discovery-admitted chunk with no authority signal ('unknown', the discovery
    floor) is NOT canonical: it was never vouched at that level and must not
    outrank operator-declared content, so it scores at the low corpus tier.
    (Interim fix; a planned coordinate-system redesign replaces this whole
    function with standing(), where origin=discovered.cascade -> provisional.)"""
    if authority == "unknown":
        return GENERATED_MEMORY_AUTHORITY
    if authority in ("local", "imported"):
        return LOCAL_AUTHORITY
    return CANONICAL_AUTHORITY


def _memory_filter_reason(hit: MemorySearchHit, *, include_candidates: bool) -> str | None:
    record = hit.record
    if record.state in TERMINAL_STATES:
        # A terminal record (superseded/expired/archived/quarantined) must never
        # surface, even if a stale index embedding lingers — an active-reaper miss
        # before the next reindex, or a hybrid index row whose live record has since
        # gone terminal. The lexical scorer filters terminal at source; gating on the
        # live state here too makes recall correctness independent of index freshness
        # (and keeps a SAC-superseded loser out of recall — it surfaces only as the
        # winner's `correction.original` under include_superseded).
        return 'inactive_state'
    if record.metadata.get('scanner_flagged') is True:
        # Content-safety: a scanner-flagged body is withheld from agent context at
        # every recall surface (canonical predicate: memory.policy.is_scanner_flagged).
        # It surfaces only through the operator review path; clearing the flag and
        # reprojecting restores it.
        return 'scanner_flagged'
    if record.metadata.get('overload') and not (record.validated_use_count or record.successful_use_count):
        return 'overload'
    if (
        record.state == MemoryState.CANDIDATE
        and not include_candidates
        and not (record.validated_use_count or record.successful_use_count)
    ):
        return 'unvalidated_candidate'
    return None


def _memory_lifecycle_score(hit: MemorySearchHit) -> float:
    record = hit.record
    tier_boost = {
        'short': 0.16,
        'long': 0.28,
    }.get(record.tier.value, 0.0)
    state_penalty = {
        MemoryState.CANDIDATE: -0.14,
        MemoryState.DECAYED: -0.10,
    }.get(record.state, 0.0)
    score = (
        tier_boost
        + (0.08 * min(record.recall_count, 5))
        + (0.14 * min(record.successful_use_count, 5))
        + (0.20 * min(record.validated_use_count, 5))
        - (0.18 * min(record.conflict_count, 5))
        + state_penalty
    )
    return round(max(0.0, min(1.0, score)), 6)


def _generated_memory_composite_score(
    authority_score: float,
    lifecycle_score: float,
    retrieval_score: float,
) -> float:
    raw = authority_score + lifecycle_score + min(max(retrieval_score, 0.0), 3.0) / 10.0
    scaled = (raw / GENERATED_MEMORY_RAW_MAX) * GENERATED_MEMORY_COMPOSITE_CEILING
    return round(max(0.0, min(GENERATED_MEMORY_COMPOSITE_CEILING, scaled)), 6)


def _memory_item(hit: MemorySearchHit) -> dict[str, Any]:
    record = hit.record
    lifecycle_score = _memory_lifecycle_score(hit)
    authority_score = min(0.92, GENERATED_MEMORY_AUTHORITY + (0.08 if record.validated_use_count else 0.0))
    return {
        'channel': 'generated_memory',
        'authority': 'generated_memory',
        'authority_score': round(authority_score, 6),
        'composite_score': _generated_memory_composite_score(
            authority_score,
            lifecycle_score,
            float(hit.score or 0.0),
        ),
        'memory_id': record.id,
        'text': record.content,
        'source': 'generated_memory',
        'tier': record.tier.value,
        'state': record.state.value,
        'zone': record.zone,
        'epistemic_class': record.epistemic_class,
        'validation_status': record.validation_status,
        'score': hit.score,
        'lifecycle_score': lifecycle_score,
        'tags': list(record.tags),
        'linked_memory_ids': list(record.linked_memory_ids),
        'content_types': list(record.types or []),
        'annotations_summary': annotation_summary(record),
        # Winner-side correction provenance ("corrected mem_X: <reason>"), O(1)
        # from denormalized metadata; None unless this record superseded another.
        'correction': correction_summary(record),
        'evidence': {
            'retrieval_pipeline': 'generated_memory_lifecycle',
            'memory_id': record.id,
            'tier': record.tier.value,
            'state': record.state.value,
            'validated_use_count': record.validated_use_count,
            'successful_use_count': record.successful_use_count,
            'recall_count': record.recall_count,
            'reasons': list(hit.reasons),
        },
    }


def retrieve_memory_context(
    store: MemoryStore,
    query: str,
    *,
    now: datetime | None = None,
    limit: int = 5,
    include_candidates: bool = False,
    record_activation: bool = True,
    searcher=None,
    query_embedding=None,
    local_workspace_ids: tuple[str, ...] | None = None,
    foreign_floor: float | None = None,
    workspace_filter: frozenset | None = None,
    include_superseded: bool = False,
) -> dict[str, Any]:
    """Retrieve generated-memory candidates and apply context-injection gates.

    ``include_superseded`` is the opt-in heavy read: for each surfaced winner
    (a record that corrected another), it attaches the retired loser's content
    under ``item['correction']['original']``. Reaping removed the loser from the
    index, so it is fetched from the store by id — O(1) via the PK get — never
    re-surfaced through retrieval. Default off; the cheap winner-side provenance
    (``item['correction']``: corrected id + reason) is always present.

    Generated memory is federated across workspaces: there is no per-call
    membership filter here. Workspace attribution enters as the soft
    local-preference ranking prior (``local_workspace_ids`` +
    ``foreign_floor``) on the hybrid path, and — ONLY under the install-wide
    ``[scope].mode`` containment policy — as ``workspace_filter``: an
    admit-set of origin workspace ids (a ``None`` member admits unattributed
    records; an empty set admits nothing, the strict-mode fail-closed case).
    ``workspace_filter=None`` (default) applies no containment.

    When `searcher` + `query_embedding` are supplied, retrieval runs through
    the hybrid index over the written/imported memory rows — a semantic
    match phrased with disjoint vocabulary can surface, which the lexical
    token-overlap scorer structurally cannot return. The lexical scorer is
    the fallback when the index carries no memory rows (fresh install,
    isolated store) or no searcher is available. Lifecycle gating and
    activation are identical on both paths.
    """
    raw_hits = None
    if searcher is not None and query_embedding is not None:
        try:
            from daecore.memory.index_projection import hybrid_memory_hits
            raw_hits = hybrid_memory_hits(
                searcher, store, query, query_embedding,
                limit=limit,
                local_workspace_ids=local_workspace_ids,
                foreign_floor=foreign_floor,
            )
        except Exception:  # noqa: BLE001 — recall must degrade, not break
            raw_hits = None
    if raw_hits is None:
        raw_hits = search_memory(
            store, query, now=now, limit=max(limit * 4, limit),
        )
    # Admit on origin-set INTERSECTION, not primary workspace_id alone: the
    # content-only id folds the same insight written from several workspaces
    # onto one record, so a record workspace B corroborated can carry A as its
    # primary attribution — strict-mode B must still recall it. An
    # unattributed record's origin set is {None}, which is exactly the member
    # a relaxed-mode admit-set carries. This gates the initial hits only; each
    # expansion below re-checks, because none of them inherit this decision.
    raw_hits = [h for h in raw_hits if admits(h.record, workspace_filter)]
    filtered_reasons: Counter[str] = Counter()
    items: list[dict[str, Any]] = []
    activated_ids: list[str] = []
    for hit in raw_hits:
        reason = _memory_filter_reason(hit, include_candidates=include_candidates)
        if reason:
            filtered_reasons[reason] += 1
            continue
        item = _memory_item(hit)
        if include_superseded and item.get('correction'):
            # Opt-in heavy read: attach the retired loser's content. Reaping
            # removed it from the index, so fetch from the store by id — O(1) via
            # the PK get regardless of tombstone count — never via retrieval.
            original = store.get(item['correction']['corrected_memory_id'])
            if original is not None:
                if not admits(original, workspace_filter):
                    # Containment: the winner is admitted, but a correction
                    # content-addresses onto whatever record already holds its
                    # content, so the retired predecessor can belong to a
                    # workspace this reader may not see. Redact the body and
                    # keep the link — the id is the winner's own metadata and
                    # is already on the item; only the foreign body is withheld.
                    item['correction']['original'] = {
                        'memory_id': original.id,
                        'content': None,
                        'redacted': 'workspace_containment',
                        'state': original.state.value,
                    }
                elif is_scanner_flagged(original):
                    # Content-safety: the retired predecessor's body is
                    # scanner-flagged. The winner passed the recall gate, but its
                    # predecessor did not — attach a redaction marker so the
                    # provenance link survives while the flagged body never does.
                    item['correction']['original'] = {
                        'memory_id': original.id,
                        'content': None,
                        'redacted': 'scanner_flagged',
                        'state': original.state.value,
                    }
                else:
                    item['correction']['original'] = {
                        'memory_id': original.id,
                        'content': original.content,
                        'state': original.state.value,
                    }
        items.append(item)
        activated_ids.append(hit.record.id)
        if len(items) >= limit:
            break
    if record_activation:
        from daecore.memory.schema import LegacyScopeUnmigratedError
        for memory_id in activated_ids:
            # Threading `query=` here is what feeds the candidate→active
            # promotion gate (ADR `2026-05-08-daecore-memory-write-policy.md`
            # Decision 3 / 2026-05-09 amendment). Normalisation lives in
            # `MemoryStore.activate`; pass the original query unchanged.
            try:
                store.activate(memory_id, MemoryEventType.RECALLED, now=now, query=query)
            except LegacyScopeUnmigratedError:
                # The store is read-only until the one-time attribution
                # backfill runs. Activation is an auxiliary signal write
                # piggybacked on a read — recall must stay up, so skip the
                # bump rather than fail the read. Every other surface of the
                # write freeze still fails loud.
                break
    try:
        from daecore.retrieval.spreading_activation import spread_memory_results
        items = spread_memory_results(
            store, items, max_results=limit, workspace_filter=workspace_filter,
        )
    except Exception:
        pass
    items.sort(key=lambda item: (item['composite_score'], item['memory_id']), reverse=True)
    return {
        'channel': 'generated_memory',
        'items': items,
        'filtered_total': sum(filtered_reasons.values()),
        'filtered_reasons': dict(sorted(filtered_reasons.items())),
    }


def _corpus_item(result: dict[str, Any], rank: int = 0, total: int = 1) -> dict[str, Any]:
    raw_score = result.get('score')
    authority = result.get('authority') or 'canonical'
    authority_score = _corpus_authority_score(result.get('authority'))
    # The retrieval signal is the searcher's fused/rerank ORDER, carried as a
    # rank-based score in (0,1]. Recomputing from the raw dense cosine both
    # discarded that order and zeroed BM25-only hits (score=None -> 0.0,
    # sorting every lexical-lane hit below every dense hit). The authority
    # term stays: a canonical ADR outranks a local RFC at equal retrieval
    # rank, and corpus composites must clear the generated-memory
    # ceiling for cross-channel precedence.
    rank_score = (total - rank) / total if total > 0 else 0.0
    return {
        'channel': 'canonical_corpus',
        'authority': authority,
        'authority_score': authority_score,
        'composite_score': round(authority_score + rank_score, 6),
        'chunk_id': result.get('chunk_id'),
        'content_type': result.get('content_type'),
        'action_vector': result.get('action_vector'),
        'lifecycle_state': result.get('lifecycle_state'),
        'corpus_date': result.get('corpus_date'),
        'text': result.get('text') or result.get('content') or '',
        'source': result.get('source'),
        'source_path': result.get('source_path'),
        'section_path': result.get('section_path'),
        'score': raw_score,
        'evidence': result.get('evidence') or {
            'retrieval_pipeline': 'canonical_corpus_hybrid',
            'chunk_id': result.get('chunk_id'),
            'source_path': result.get('source_path'),
        },
    }


def _memory_sort_score(item: dict[str, Any]) -> float:
    if item.get('composite_score') is not None:
        return min(float(item['composite_score']), GENERATED_MEMORY_COMPOSITE_CEILING)
    score = float(item.get('score') or 0.0)
    return _generated_memory_composite_score(
        float(item.get('authority_score') or GENERATED_MEMORY_AUTHORITY),
        float(item.get('lifecycle_score') or 0.0),
        score,
    )


def _normalise_memory_item(item: dict[str, Any]) -> dict[str, Any]:
    normalised = dict(item)
    normalised['composite_score'] = _memory_sort_score(normalised)
    return normalised


def compose_context_bundle(
    query: str,
    corpus_results: list[dict[str, Any]],
    memory_context: dict[str, Any],
    *,
    max_corpus: int = 12,
    max_memory: int = 6,
) -> dict[str, Any]:
    """Compose canonical corpus and generated memory without flattening authority."""
    # corpus_results arrive in the searcher's fused/rerank order; that order
    # is the retrieval signal (rank-based composite), re-sorted only by the
    # authority tiering inside _corpus_item.
    total = len(corpus_results)
    corpus_items = sorted(
        (_corpus_item(result, rank, total) for rank, result in enumerate(corpus_results)),
        key=lambda item: (item['composite_score'], item.get('chunk_id') or ''),
        reverse=True,
    )[:max_corpus]
    memory_items = sorted(
        (_normalise_memory_item(item) for item in memory_context.get('items', [])),
        key=lambda item: (_memory_sort_score(item), item.get('memory_id') or ''),
        reverse=True,
    )[:max_memory]
    sections = [
        {
            'channel': 'canonical_corpus',
            'authority': 'canonical',
            'description': 'Indexed source documents and durable corpus entries.',
            'items': corpus_items,
        },
        {
            'channel': 'generated_memory',
            'authority': 'generated_memory',
            'description': 'Generated adaptive memories; lower authority than canonical corpus.',
            'items': memory_items,
        },
    ]
    bundle = {
        'schema_version': CONTEXT_SCHEMA_VERSION,
        'query': query,
        'sections': sections,
        'items': [*corpus_items, *memory_items],
        'guardrails': {
            'canonical_precedence': False,
            'generated_memory_lower_authority': True,
            'memory_filtered_total': int(memory_context.get('filtered_total', 0)),
            'memory_filtered_reasons': dict(memory_context.get('filtered_reasons') or {}),
        },
    }
    bundle['guardrails']['canonical_precedence'] = _canonical_precedence_holds(bundle)
    return bundle


def _truncate(text: str, limit: int = 500) -> str:
    text = ' '.join((text or '').split())
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(' ', 1)[0].rstrip() + ' ...'


def render_context_bundle(bundle: dict[str, Any]) -> str:
    """Render a source-aware context bundle for agent consumption."""
    parts = [
        f"# Agent context for: {bundle['query']}",
        '',
        'Guardrail: canonical corpus evidence outranks generated memory when they conflict.',
        '',
    ]
    corpus_items = bundle['sections'][0]['items']
    memory_items = bundle['sections'][1]['items']
    parts.append(f"## Canonical corpus ({len(corpus_items)})")
    if not corpus_items:
        parts.append('No canonical corpus hits.')
    for index, item in enumerate(corpus_items, start=1):
        source_path = escape(str(item.get('source_path') or ''), quote=True)
        chunk_id = escape(str(item.get('chunk_id') or ''), quote=True)
        parts.append(
            f"{index}. score={item.get('score')} source={item.get('source')} path={item.get('source_path')}"
        )
        parts.append(f'<corpus-excerpt source_path="{source_path}" chunk_id="{chunk_id}">')
        parts.append(escape(_truncate(item.get('text') or ''), quote=False))
        parts.append('</corpus-excerpt>')
    parts.append('')
    parts.append(f"## Generated memory ({len(memory_items)})")
    parts.append('Generated memory is useful personalization/process context, but lower authority than canonical corpus.')
    if not memory_items:
        parts.append('No generated memory admitted after lifecycle gates.')
    for index, item in enumerate(memory_items, start=1):
        memory_id = escape(str(item.get('memory_id') or ''), quote=True)
        tier = escape(str(item.get('tier') or ''), quote=True)
        state = escape(str(item.get('state') or ''), quote=True)
        parts.append(
            f"{index}. score={item.get('score')} lifecycle={item.get('lifecycle_score')} "
            f"tier={item.get('tier')} state={item.get('state')} id={item.get('memory_id')}"
        )
        parts.append(f'<memory-excerpt memory_id="{memory_id}" tier="{tier}" state="{state}">')
        parts.append(escape(_truncate(item.get('text') or ''), quote=False))
        parts.append('</memory-excerpt>')
    filtered_total = bundle['guardrails']['memory_filtered_total']
    if filtered_total:
        parts.append('')
        parts.append(
            f"Memory lifecycle gates filtered {filtered_total} candidate(s): "
            f"{bundle['guardrails']['memory_filtered_reasons']}"
        )
    return '\n'.join(parts)


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _contains_all(texts: list[str], needles: list[str]) -> bool:
    if not needles:
        return True
    lowered = '\n'.join(texts).lower()
    return all(needle.lower() in lowered for needle in needles)


def _contains_any(texts: list[str], needles: list[str]) -> bool:
    if not needles:
        return False
    lowered = '\n'.join(texts).lower()
    return any(needle.lower() in lowered for needle in needles)


def _section_index(bundle: dict[str, Any], channel: str) -> int | None:
    for index, section in enumerate(bundle.get('sections') or []):
        if section.get('channel') == channel:
            return index
    return None


def _section_items(bundle: dict[str, Any], channel: str) -> list[dict[str, Any]]:
    for section in bundle.get('sections') or []:
        if section.get('channel') == channel:
            return list(section.get('items') or [])
    return []


def _canonical_precedence_holds(bundle: dict[str, Any]) -> bool:
    corpus_index = _section_index(bundle, 'canonical_corpus')
    memory_index = _section_index(bundle, 'generated_memory')
    if corpus_index is None:
        return False
    if memory_index is None:
        return True
    corpus_items = _section_items(bundle, 'canonical_corpus')
    memory_items = _section_items(bundle, 'generated_memory')
    corpus_authority = max((float(item.get('authority_score') or 0.0) for item in corpus_items), default=0.0)
    memory_authority = max((float(item.get('authority_score') or 0.0) for item in memory_items), default=0.0)
    corpus_composite = min((float(item.get('composite_score') or 0.0) for item in corpus_items), default=0.0)
    memory_composite = max((float(item.get('composite_score') or 0.0) for item in memory_items), default=0.0)
    return (
        corpus_index < memory_index
        and corpus_authority > memory_authority
        and corpus_composite > memory_composite
    )


