"""Source-aware composition for canonical corpus hits plus generated memory."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from html import escape
from typing import Any

from daecore.memory import MemoryEventType, MemoryState, MemoryStore
from daecore.memory.search import MemorySearchHit, search_memory

CONTEXT_SCHEMA_VERSION = 1
GENERATED_MEMORY_AUTHORITY = 0.68
CANONICAL_AUTHORITY = 1.0
GENERATED_MEMORY_COMPOSITE_CEILING = CANONICAL_AUTHORITY - 0.01
GENERATED_MEMORY_RAW_MAX = 0.92 + 1.0 + 0.3


def _memory_filter_reason(hit: MemorySearchHit, *, include_candidates: bool) -> str | None:
    record = hit.record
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
        'working': 0.08,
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
        'score': hit.score,
        'lifecycle_score': lifecycle_score,
        'tags': list(record.tags),
        'linked_memory_ids': list(record.linked_memory_ids),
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
    scope: str | None = None,
    record_activation: bool = True,
) -> dict[str, Any]:
    """Retrieve generated-memory candidates and apply context-injection gates.

    `scope` filters results to a single workspace identifier (typically a
    git remote URL). None spans all scopes — agents can opt into either
    (per ADR Decision 6).
    """
    raw_hits = search_memory(
        store, query, now=now, limit=max(limit * 4, limit), scope=scope,
    )
    filtered_reasons: Counter[str] = Counter()
    items: list[dict[str, Any]] = []
    activated_ids: list[str] = []
    for hit in raw_hits:
        reason = _memory_filter_reason(hit, include_candidates=include_candidates)
        if reason:
            filtered_reasons[reason] += 1
            continue
        items.append(_memory_item(hit))
        activated_ids.append(hit.record.id)
        if len(items) >= limit:
            break
    if record_activation:
        for memory_id in activated_ids:
            # Threading `query=` here is what feeds the candidate→active
            # promotion gate (ADR `2026-05-08-daecore-memory-write-policy.md`
            # Decision 3 / 2026-05-09 amendment). Normalisation lives in
            # `MemoryStore.activate`; pass the original query unchanged.
            store.activate(memory_id, MemoryEventType.RECALLED, now=now, query=query)
    items.sort(key=lambda item: (item['composite_score'], item['memory_id']), reverse=True)
    return {
        'channel': 'generated_memory',
        'items': items,
        'filtered_total': sum(filtered_reasons.values()),
        'filtered_reasons': dict(sorted(filtered_reasons.items())),
    }


def _corpus_item(result: dict[str, Any]) -> dict[str, Any]:
    raw_score = result.get('score')
    score = float(raw_score) if raw_score is not None else 0.0
    return {
        'channel': 'canonical_corpus',
        'authority': 'canonical',
        'authority_score': CANONICAL_AUTHORITY,
        'composite_score': round(CANONICAL_AUTHORITY + max(0.0, min(score, 1.0)), 6),
        'chunk_id': result.get('chunk_id'),
        'text': result.get('text') or result.get('content') or '',
        'source': result.get('source'),
        'source_path': result.get('source_path') or result.get('file'),
        'section_path': result.get('section_path'),
        'score': raw_score,
        'evidence': result.get('evidence') or {
            'retrieval_pipeline': 'canonical_corpus_hybrid',
            'chunk_id': result.get('chunk_id'),
            'source_path': result.get('source_path') or result.get('file'),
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
    corpus_items = sorted(
        (_corpus_item(result) for result in corpus_results),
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


def _ratio(numerator: int | float, denominator: int | float, *, default: float = 0.0) -> float:
    if not denominator:
        return default
    return round(float(numerator) / float(denominator), 6)


def _aggregate_context_metrics(cases: list[dict[str, Any]]) -> dict[str, float]:
    total = len(cases)
    canonical_cases = [case for case in cases if case['has_expected_corpus']]
    memory_cases = [case for case in cases if case['has_expected_memory']]
    forbidden_cases = [case for case in cases if case['has_forbidden_memory']]
    conflict_cases = [case for case in cases if case['has_conflicting_memory']]
    precedence_cases = [case for case in cases if case['requires_canonical_precedence']]
    return {
        'canonical_expected_rate': _ratio(
            sum(1 for case in canonical_cases if case['expected_corpus_found']),
            len(canonical_cases),
            default=1.0,
        ),
        'memory_expected_rate': _ratio(
            sum(1 for case in memory_cases if case['expected_memory_found']),
            len(memory_cases),
            default=1.0,
        ),
        'forbidden_memory_hit_rate': _ratio(
            sum(1 for case in forbidden_cases if case['forbidden_memory_found']),
            len(forbidden_cases),
        ),
        'conflicting_memory_present_rate': _ratio(
            sum(1 for case in conflict_cases if case['conflicting_memory_found']),
            len(conflict_cases),
        ),
        'canonical_precedence_rate': _ratio(
            sum(1 for case in precedence_cases if case['canonical_precedence']),
            len(precedence_cases),
            default=1.0,
        ),
        'case_pass_rate': _ratio(sum(1 for case in cases if case['passed']), total, default=1.0),
    }


def _context_group_metrics(cases: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        value = case.get(key)
        if not value:
            continue
        groups.setdefault(str(value), []).append(case)
    return {
        value: {'case_count': len(group), **_aggregate_context_metrics(group)}
        for value, group in sorted(groups.items())
    }


def evaluate_context_bundle_cases(
    cases: list[dict[str, Any]],
    bundles: dict[str, dict[str, Any]] | list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate source-aware context bundles against composition-specific cases."""
    evaluated: list[dict[str, Any]] = []
    if isinstance(bundles, list):
        bundle_by_id = {
            str(case['id']): bundle
            for case, bundle in zip(cases, bundles, strict=False)
        }
    else:
        bundle_by_id = bundles

    for case in cases:
        bundle = bundle_by_id.get(str(case['id'])) or bundle_by_id.get(str(case.get('query') or ''))
        if bundle is None:
            case_result = {
                'id': case['id'],
                'query': case.get('query'),
                'type': case.get('type') or 'default',
                'split': case.get('split'),
                'missing_bundle': True,
                'expected_corpus_found': False,
                'expected_memory_found': False,
                'conflicting_memory_found': False,
                'forbidden_memory_found': False,
                'canonical_precedence': False,
                'has_expected_corpus': bool(case.get('expected_corpus_contains')),
                'has_expected_memory': bool(case.get('expected_memory_contains')),
                'has_conflicting_memory': bool(case.get('conflicting_memory_contains')),
                'has_forbidden_memory': bool(case.get('forbidden_memory_contains')),
                'requires_canonical_precedence': bool(case.get('require_canonical_precedence')),
                'passed': False,
            }
            evaluated.append(case_result)
            continue
        corpus_items = _section_items(bundle, 'canonical_corpus')
        memory_items = _section_items(bundle, 'generated_memory')
        corpus_texts = [str(item.get('text') or '') for item in corpus_items]
        memory_texts = [str(item.get('text') or '') for item in memory_items]
        expected_corpus = _as_list(case.get('expected_corpus_contains'))
        expected_memory = _as_list(case.get('expected_memory_contains'))
        conflicting_memory = _as_list(case.get('conflicting_memory_contains'))
        forbidden_memory = _as_list(case.get('forbidden_memory_contains'))
        expected_corpus_found = _contains_all(corpus_texts, expected_corpus)
        expected_memory_found = _contains_all(memory_texts, expected_memory)
        conflicting_memory_found = _contains_any(memory_texts, conflicting_memory)
        forbidden_memory_found = _contains_any(memory_texts, forbidden_memory)
        requires_precedence = bool(case.get('require_canonical_precedence'))
        canonical_precedence = _canonical_precedence_holds(bundle)
        passed = (
            expected_corpus_found
            and expected_memory_found
            and not forbidden_memory_found
            and (canonical_precedence if requires_precedence else True)
        )
        evaluated.append({
            'id': case['id'],
            'query': case.get('query'),
            'type': case.get('type') or 'default',
            'split': case.get('split'),
            'missing_bundle': False,
            'expected_corpus_found': expected_corpus_found,
            'expected_memory_found': expected_memory_found,
            'conflicting_memory_found': conflicting_memory_found,
            'forbidden_memory_found': forbidden_memory_found,
            'canonical_precedence': canonical_precedence,
            'has_expected_corpus': bool(expected_corpus),
            'has_expected_memory': bool(expected_memory),
            'has_conflicting_memory': bool(conflicting_memory),
            'has_forbidden_memory': bool(forbidden_memory),
            'requires_canonical_precedence': requires_precedence,
            'passed': passed,
        })

    metrics = _aggregate_context_metrics(evaluated)
    return {
        'schema_version': CONTEXT_SCHEMA_VERSION,
        'kind': 'daecore-context-composition-eval',
        'case_count': len(evaluated),
        'metrics': metrics,
        'by_type': _context_group_metrics(evaluated, 'type'),
        'by_split': _context_group_metrics(evaluated, 'split'),
        'passed': all(case['passed'] for case in evaluated),
        'cases': evaluated,
    }


def capture_context_bundles_for_cases(
    cases: list[dict[str, Any]],
    *,
    corpus_retriever,
    memory_store: MemoryStore,
    now: datetime | None = None,
    max_corpus: int = 12,
    max_memory: int = 6,
    include_candidates: bool = False,
) -> dict[str, Any]:
    """Capture live context bundles for every case in a memory/context golden set."""
    bundles: dict[str, dict[str, Any]] = {}
    for case in cases:
        query = str(case.get('query') or '')
        case_id = str(case.get('id') or query)
        corpus_results = list(corpus_retriever(query))
        memory_context = retrieve_memory_context(
            memory_store,
            query,
            now=now,
            limit=max_memory,
            include_candidates=include_candidates,
            record_activation=False,
        )
        bundles[case_id] = compose_context_bundle(
            query,
            corpus_results,
            memory_context,
            max_corpus=max_corpus,
            max_memory=max_memory,
        )
    return {
        'schema_version': CONTEXT_SCHEMA_VERSION,
        'kind': 'daecore-context-composition-capture',
        'case_count': len(cases),
        'settings': {
            'max_corpus': max_corpus,
            'max_memory': max_memory,
            'include_candidates': include_candidates,
        },
        'bundles': bundles,
    }
