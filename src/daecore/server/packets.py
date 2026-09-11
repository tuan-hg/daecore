"""Typed MCP packets: the structured content that travels beside readable text.

Every public tool returns one ``CallToolResult`` with one text block and one
packet as structured content. The text is what a person or a text-only host
reads and is unchanged by this contract. The packet is the machine surface:
its shape is the tool's published ``outputSchema`` (derived from the return
annotation), and the SDK validates every result against it before it leaves
the daemon, error results included.

One envelope opens every packet. ``ok`` says whether the call completed its
work; a refusal or failure sets ``ok`` false, ``isError`` on the result, and
names its ``code``. ``outcome`` is the tool's own vocabulary for what happened
(``served``, ``created``, ``retired``, ``degraded``, ...), so a health report
that ran and found the index missing is ``ok`` with outcome ``unavailable``.
Evidence text appears once, in the text block; packets carry references,
counts, codes, identities and timings. Inspection bodies use the same text
block and reference rule, with complete text instead of bounded excerpts.

Runtime refusals raised by the tool guard (deadline, saturation, fences,
locked store) stay protocol errors (``McpError``) and never reach a packet.
"""
from __future__ import annotations

import json
from copy import deepcopy
from html import escape
from typing import Any, NotRequired, TypedDict

CHRONOLOGY_EXCERPT_CHARS = 800


# --------------------------------------------------------------------------- #
# Envelope
# --------------------------------------------------------------------------- #


class ToolPacket(TypedDict):
    """The envelope every tool packet opens with."""

    tool: str
    ok: bool
    outcome: str
    code: str | None
    error: str | None
    retryable: bool
    duration_ms: float


def envelope(tool: str, *, outcome: str, duration_ms: float, ok: bool = True, code: str | None = None,
             error: str | None = None, retryable: bool = False) -> dict[str, Any]:
    return {
        'tool': tool, 'ok': bool(ok), 'outcome': outcome,
        'code': code, 'error': error, 'retryable': bool(retryable), 'duration_ms': round(float(duration_ms), 1),
    }


def tool_result(text: str, packet: dict, *, meta: dict | None = None):
    """One text block, one typed packet; ``isError`` follows the packet's ``ok``."""
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(content=[TextContent(type='text', text=text)], structured_content=packet,
                          is_error=not packet['ok'], meta=meta)


def chronology_result(packet: dict, rows=()):
    """Readable dated evidence once, with references and paging in the packet."""
    if not packet['ok']:
        return tool_result(f"ERROR: {packet['code']}: {packet['error']}", packet)
    title = 'Topic timeline' if packet['tool'] == 'recall_timeline' else 'Recent context'
    lines = [f"{title}: {packet['count']} item(s)."]
    if packet.get('matching'):
        lines.append(f"Matching: {packet['matching']}; order: {packet['direction']}.")
    if not rows:
        lines.append('No matching evidence in this page.')
    for row, item in zip(rows, packet['items'], strict=True):
        reference = escape(str(item['reference']), quote=True)
        stamp = item.get('timeline_at') or item.get('activity_at')
        lines.extend(['', f"{escape(str(stamp))} · {escape(str(item['kind']))}", f'Reference: {reference}'])
        if item.get('source_path'):
            # Source labels cannot forge a new evidence block or framing line.
            source = str(item['source_path']).replace('\r', '\\r').replace('\n', '\\n')
            lines.append('Source: ' + escape(source))
        text = str(row.get('text', row.get('excerpt', '')))
        lines.append(f'<evidence id="{reference}">\n{escape(text[:CHRONOLOGY_EXCERPT_CHARS], quote=False)}\n</evidence>')
        if item['truncated']:
            lines.append('Excerpt shortened; inspect_memory(reference) returns the full evidence.')
    for code in packet['degradations']:
        lines.append('\nNotice: ' + escape(code))
    if packet.get('cursor'):
        lines.append('\nContinue with cursor: ' + str(packet['cursor']))
    return tool_result('\n'.join(lines), packet)


# --------------------------------------------------------------------------- #
# recall
# --------------------------------------------------------------------------- #


class Notice(TypedDict):
    code: str
    message: str
    reason: NotRequired[str | None]
    count: NotRequired[int]


class CorpusScope(TypedDict):
    state: str | None
    workspace_ids: list[str]


class RecallRequest(TypedDict):
    query_chars: int
    focus: str
    workspaces: str | list[str]
    corpus_scope: CorpusScope
    as_of: dict[str, Any] | None


class RecallPopulation(TypedDict):
    examined_codes: int | None
    dense_eligible_texts: int | None
    sealed_excluded: int
    candidates: int | None
    memory_filtered: int
    memory_filtered_reasons: dict[str, int]


class DenseStage(TypedDict):
    strategy: str | None
    head: int | None
    ms: float | None


class LexicalStage(TypedDict):
    ms: float | None


class RerankStage(TypedDict):
    state: str | None
    count: int | None
    ms: float | None
    cached_pairs: int | None


class SelectorStage(TypedDict):
    policy: str | None
    status: str | None
    depth: int | None
    calibration_id: str | None
    estimated_precision: float | None


class ComposerStage(TypedDict):
    policy_id: str | None
    context_chars: int | None
    evidence_chars_used: int | None
    shortened_atoms: int | None
    presentation_omitted: dict[str, Any]


class RecallStages(TypedDict):
    query_forms: int | None
    first_stage_cached: bool | None
    dense: DenseStage
    lexical: LexicalStage
    rerank: RerankStage
    selector: SelectorStage
    composer: ComposerStage
    total_ms: float


class ClassifierStamp(TypedDict):
    version: str
    tau_version: str
    posteriors: dict[str, float]


class LifecycleLabel(TypedDict):
    tier: str | None
    attention: str | None
    credited_deliveries: int | None


class ProvenanceRef(TypedDict):
    id: str | None
    memory_id: str | None
    workspace_id: str | None
    source_path: str | None
    section_path: str | None


class RecallItem(TypedDict):
    rank: int
    reference: str
    evidence_id: str
    kind: str
    channel: str
    usefulness_probability: float | None
    selection_confident: bool
    credit_eligible: bool
    source_path: str | None
    section_path: str | None
    origin: str | None
    created_at: str | None
    revised_at: str | None
    provenance_count: int
    provenance: list[ProvenanceRef]
    search_text_id: str | None
    original_chars: int | None
    shortened: bool
    focus_match: bool
    strict_roles: list[str]
    classifier: ClassifierStamp | None
    lifecycle: LifecycleLabel | None
    correction: bool
    rank_inherited: bool
    historical_versions: list[str]


class InspectionHint(TypedDict):
    reference: str | None
    reason: str | None


class RecallSidecars(TypedDict):
    pending_write: list[str]
    low_confidence: bool
    out_of_period: list[str]
    degradations: list[str]
    inspection: list[InspectionHint]
    strict_role_inventory: dict[str, int]


class RecallIdentity(TypedDict):
    ranking: str | None
    pipeline: str | None
    generation: int | None
    index_signature: str | None
    embedder: str | None
    reranker: str | None
    calibration_id: str | None


class RecallPacket(ToolPacket):
    request: RecallRequest
    population: RecallPopulation
    stages: RecallStages
    items: list[RecallItem]
    sidecars: RecallSidecars
    identity: RecallIdentity
    notices: list[Notice]


def _empty_stages() -> RecallStages:
    return {
        'query_forms': None, 'first_stage_cached': None,
        'dense': {'strategy': None, 'head': None, 'ms': None}, 'lexical': {'ms': None},
        'rerank': {'state': None, 'count': None, 'ms': None, 'cached_pairs': None},
        'selector': {'policy': None, 'status': None, 'depth': None, 'calibration_id': None,
                     'estimated_precision': None},
        'composer': {'policy_id': None, 'context_chars': None, 'evidence_chars_used': None,
                     'shortened_atoms': None, 'presentation_omitted': {}},
        'total_ms': 0.0,
    }


def recall_error_packet(code: str, error: str, *, retryable: bool = False, duration_ms: float = 0.0) -> RecallPacket:
    return {
        **envelope('recall', outcome='error', ok=False, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'request': {'query_chars': 0, 'focus': 'general', 'workspaces': 'current',
                    'corpus_scope': {'state': None, 'workspace_ids': []}, 'as_of': None},
        'population': {'examined_codes': None, 'dense_eligible_texts': None,
                       'sealed_excluded': 0, 'candidates': None, 'memory_filtered': 0,
                       'memory_filtered_reasons': {}},
        'stages': _empty_stages(), 'items': [],
        'sidecars': {'pending_write': [], 'low_confidence': False, 'out_of_period': [], 'degradations': [],
                     'inspection': [], 'strict_role_inventory': {}},
        'identity': {'ranking': None, 'pipeline': None, 'generation': None, 'index_signature': None,
                     'embedder': None, 'reranker': None, 'calibration_id': None},
        'notices': [],
    }


def _filtered_counts(memory_context: dict) -> dict[str, int]:
    """Filtered memory rows by reason, as counts.

    The composer counts rows per reason; an unavailable store reports one
    reason with its detail message instead, and that single filtered channel
    counts as its ``filtered_total``.
    """
    total = int(memory_context.get('filtered_total') or 0)
    return {str(reason): (int(value) if isinstance(value, int) else total)
            for reason, value in (memory_context.get('filtered_reasons') or {}).items()}


def _optional_int(value) -> int | None:
    return None if value is None else int(value)


def _optional_float(value, digits: int = 1) -> float | None:
    return None if value is None else round(float(value), digits)


def _recall_item(atom: dict, rank: int, *, credit_allowed: bool) -> RecallItem:
    from daecore.server.return_credit import credit_eligible

    reference = str(atom.get('memory_id') or atom.get('chunk_id') or '')
    lifecycle = atom.get('lifecycle') if isinstance(atom.get('lifecycle'), dict) else None
    classifier = None
    if atom.get('classifier_version') and atom.get('tau_version') and isinstance(atom.get('facet_posteriors'), dict):
        classifier = {'version': str(atom['classifier_version']), 'tau_version': str(atom['tau_version']),
                      'posteriors': {k: round(float(v), 4) for k, v in atom['facet_posteriors'].items()}}
    return {
        'rank': rank, 'reference': reference, 'evidence_id': reference,
        'kind': str(atom.get('kind') or 'source_projection'),
        'channel': 'memory' if atom.get('channel') == 'generated_memory' else 'corpus',
        # Rounding a value just below the cutoff to 0.75 contradicts the
        # confidence flag. Machine metadata retains the actual probability.
        'usefulness_probability': (None if atom.get('usefulness_probability') is None
                                   else float(atom['usefulness_probability'])),
        'selection_confident': atom.get('selection_confident') is True,
        'credit_eligible': credit_allowed and credit_eligible(atom, rank),
        'source_path': atom.get('source_path'), 'section_path': atom.get('section_path'),
        'origin': atom.get('origin'), 'created_at': atom.get('created_at'), 'revised_at': atom.get('revised_at'),
        'provenance_count': int(atom.get('provenance_count') or 1),
        'provenance': [{'id': ref.get('id'), 'memory_id': ref.get('memory_id'), 'workspace_id': ref.get('workspace_id'),
                        'source_path': ref.get('source_path'), 'section_path': ref.get('section_path')}
                       for ref in (atom.get('provenance') or ())[:8] if isinstance(ref, dict)],
        'search_text_id': atom.get('search_text_id'),
        'original_chars': _optional_int(atom.get('original_length')), 'shortened': not atom.get('excerpt_exact', True),
        'focus_match': bool(atom.get('focus_match')), 'strict_roles': [str(r) for r in atom.get('strict_roles') or ()],
        'classifier': classifier,
        'lifecycle': ({'tier': lifecycle.get('effective_tier'), 'attention': lifecycle.get('attention'),
                       'credited_deliveries': _optional_int(lifecycle.get('credited_deliveries'))}
                      if lifecycle else None),
        'correction': bool(atom.get('correction')), 'rank_inherited': bool(atom.get('rank_inherited')),
        'historical_versions': [str(v.get('memory_id') or '') for v in (atom.get('historical_versions') or ())
                                if isinstance(v, dict)],
    }


def recall_packet(*, execution, bundle: dict, focus: str, workspaces, as_of_status: dict | None,
                  duration_ms: float, stages: dict | None) -> RecallPacket:
    """Project the execution and the composed bundle into one closed packet."""
    response = execution.response
    selection = dict(bundle.get('selection') or {})
    credit_allowed = as_of_status is None and selection.get('status') == 'confident'
    items = [_recall_item(atom, rank, credit_allowed=credit_allowed)
             for rank, atom in enumerate(bundle.get('items') or (), start=1)]
    corpus_selection = execution.corpus_selection
    notices = [dict(notice) for notice in response.notices]
    degradations = [str(notice['code']) for notice in notices
                    if notice.get('code') not in {'sealed_corpus_excluded', 'corpus_workspace_unresolved'}]
    if degradations:
        outcome = 'degraded'
    elif not items:
        outcome = 'empty'
    else:
        outcome = 'served'
    timings = dict(stages or {})
    ranking = dict(response.ranking or {})
    budget = dict(bundle.get('budget') or {})
    memory_context = dict(execution.memory_context or {})
    return {
        **envelope('recall', outcome=outcome, duration_ms=duration_ms),
        'request': {
            'query_chars': len(str(execution.query or '')), 'focus': focus,
            'workspaces': list(workspaces) if isinstance(workspaces, list | tuple) else str(workspaces),
            'corpus_scope': {'state': getattr(corpus_selection, 'state', None),
                             'workspace_ids': [str(w) for w in getattr(corpus_selection, 'workspace_ids', ()) or ()]},
            'as_of': as_of_status,
        },
        'population': {
            'examined_codes': _optional_int(timings.get('population')),
            'dense_eligible_texts': _optional_int(timings.get('eligible_texts')),
            'sealed_excluded': int(execution.sealed_excluded_count or 0),
            'candidates': _optional_int(timings.get('candidates')),
            'memory_filtered': int(memory_context.get('filtered_total') or 0),
            'memory_filtered_reasons': _filtered_counts(memory_context),
        },
        'stages': {
            'query_forms': _optional_int(timings.get('query_forms')),
            'first_stage_cached': (None if timings.get('first_stage_cached') is None
                                   else bool(timings.get('first_stage_cached'))),
            'dense': {'strategy': timings.get('dense_strategy'), 'head': _optional_int(timings.get('head')),
                      'ms': _optional_float(timings.get('dense_ms'))},
            'lexical': {'ms': _optional_float(timings.get('lexical_ms'))},
            'rerank': {'state': ranking.get('reranker_state'), 'count': _optional_int(timings.get('reranked')),
                       'ms': _optional_float(timings.get('rerank_ms')),
                       'cached_pairs': _optional_int(timings.get('cached_pairs'))},
            'selector': {'policy': selection.get('policy'), 'status': selection.get('status'),
                         'depth': _optional_int(selection.get('depth')), 'calibration_id': selection.get('calibration_id'),
                         'estimated_precision': _optional_float(selection.get('estimated_precision'), 4)},
            'composer': {'policy_id': budget.get('policy_id'), 'context_chars': _optional_int(budget.get('context_chars')),
                         'evidence_chars_used': _optional_int(budget.get('evidence_chars_used')),
                         'shortened_atoms': _optional_int(budget.get('shortened_atoms')),
                         'presentation_omitted': dict(budget.get('presentation_omitted') or {})},
            'total_ms': round(float(duration_ms), 1),
        },
        'items': items,
        'sidecars': {
            'pending_write': [str(p.get('memory_id') or '') for p in bundle.get('pending') or ()],
            'low_confidence': selection.get('status') == 'low_confidence_best_available',
            'out_of_period': [str(g.get('reference')) for g in (bundle.get('historical_gaps') or ())],
            'degradations': degradations,
            'inspection': [{'reference': h.get('memory_id'), 'reason': h.get('reason')}
                           for h in bundle.get('inspection_hints') or ()],
            'strict_role_inventory': {str(k): int(v) for k, v in (bundle.get('strict_role_inventory') or {}).items()},
        },
        'identity': {
            'ranking': ranking.get('identity'), 'pipeline': ranking.get('pipeline'),
            'generation': _optional_int(ranking.get('generation')), 'index_signature': ranking.get('index_signature'),
            'embedder': ranking.get('embedder'), 'reranker': ranking.get('reranker'),
            'calibration_id': selection.get('calibration_id'),
        },
        'notices': notices,
    }


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #


class Readiness(TypedDict):
    memory: str
    index: str
    chunk_count: int


class IndexComponent(TypedDict):
    state: str
    path: str | None
    generation: int | None
    schema_version: int | None
    indexed_at: float | None
    chunk_count: int


class CorpusComponent(TypedDict):
    state: str
    chunk_count: int
    sources: int


class MemoryComponent(TypedDict):
    state: str


class ModelComponent(TypedDict):
    state: str
    model: str | None
    dimension: int | None


class RerankerComponent(TypedDict):
    state: str
    model: str | None
    attempts: int
    degraded: int


class ClassifierComponent(TypedDict):
    state: str
    bundle: str | None


class SelectorComponent(TypedDict):
    state: str
    mappings: int | None
    reason: str | None


class StorageComponent(TypedDict):
    state: str
    index_path: str | None
    free_bytes: int | None
    total_bytes: int | None
    reason: str | None


class FreshnessComponent(TypedDict):
    state: str
    indexed_at: float | None
    last_index_duration_ms: float | None


class ScaleComponent(TypedDict):
    state: str
    strategy: str | None
    verified_max_chunks: int | None
    design_max_chunks: int | None


class HealthComponents(TypedDict):
    index: IndexComponent
    memory: MemoryComponent
    storage: StorageComponent
    corpus: NotRequired[CorpusComponent]
    embedder: NotRequired[ModelComponent]
    reranker: NotRequired[RerankerComponent]
    classifier: NotRequired[ClassifierComponent]
    selector: NotRequired[SelectorComponent]
    freshness: NotRequired[FreshnessComponent]
    scale: NotRequired[ScaleComponent]


class HealthIdentity(TypedDict):
    generation: int | None
    schema_version: int | None
    index_config_hash: str | None
    embedder: str | None
    reranker: str | None
    dense_strategy: str | None
    calibration: str | None


class HealthPopulation(TypedDict):
    chunk_count: int
    sources: dict[str, int]


class CacheSnapshot(TypedDict):
    hits: int
    misses: int
    evictions: int
    bytes: int
    capacity_bytes: int
    entries: int
    coalesced: NotRequired[int]
    invalidations: NotRequired[int]
    bypasses: NotRequired[int]
    in_flight: NotRequired[int]


class HealthCaches(TypedDict):
    query_vectors: CacheSnapshot
    dense: CacheSnapshot
    first_stage: CacheSnapshot
    rerank_scores: CacheSnapshot
    activity_bodies: CacheSnapshot


class SearchCacheBudget(TypedDict):
    limit_bytes: int
    configured_bytes: int
    headroom_bytes: int
    components: dict[str, int]


class Capacity(TypedDict):
    state: str
    strategy: str
    chunk_count: int
    verified_max_chunks: int | None
    design_max_chunks: int | None
    working_set_bytes: int | None
    capacity_bytes: int | None
    notice: str | None
    peak_working_set_bytes: int | None
    budget_misses: int | None
    search_cache_budget: SearchCacheBudget


class StagePercentiles(TypedDict):
    p50_ms: float | None
    p95_ms: float | None


class CallWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_tool: dict[str, int]
    by_outcome: dict[str, int]


class RecallWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_state: dict[str, int]
    by_selection: dict[str, int]
    stages: dict[str, StagePercentiles]


class RerankObjective(TypedDict):
    max_degraded_per_window: int
    breached: bool


class RerankWindow(TypedDict):
    window: int
    count: int
    p50_ms: float | None
    p95_ms: float | None
    by_outcome: dict[str, int]
    degraded: int
    objective: RerankObjective


class HealthWindows(TypedDict):
    mcp_calls: CallWindow
    recalls: RecallWindow
    rerank_attempts: RerankWindow


class FaultWindowSnapshot(TypedDict):
    window_seconds: int
    count: int
    by_kind: dict[str, int]
    last_at: float | None
    capacity: int
    complete: bool


class Insight(TypedDict):
    code: str
    severity: str
    action: str
    evidence: NotRequired[Any]


class HealthPacket(ToolPacket):
    readiness: Readiness
    components: HealthComponents
    identity: HealthIdentity
    population: HealthPopulation
    caches: HealthCaches | None
    capacity: Capacity | None
    windows: HealthWindows
    faults: FaultWindowSnapshot
    insights: list[Insight]


# --------------------------------------------------------------------------- #
# memory writes
# --------------------------------------------------------------------------- #


class LifecycleSummary(TypedDict):
    mirrored: bool
    tier: str | None
    tier_mode: str | None
    attention: str | None
    dormant_at: str | None
    auto_long_until: str | None


class ClassificationState(TypedDict):
    stamped: bool
    classifier_version: str | None
    tau_version: str | None
    recovery: str | None


class RememberPacket(ToolPacket):
    memory_id: str | None
    disposition: str | None
    committed: bool
    workspace_id: str | None
    workspace_attributed: bool
    origin_subtype: str | None
    facets: list[str]
    lifecycle: LifecycleSummary | None
    classification: ClassificationState | None
    content_chars: int
    warnings: list[str]


class CorrectionPacket(ToolPacket):
    action: str
    mode: str | None
    correction_id: str | None
    target_ids: list[str]
    winner_id: str | None
    restored_ids: list[str]
    restored_attention: str | None
    replacement_retired: bool | None
    reason: str | None
    evidence_refs: list[str]
    warnings: list[str]


class AnnotationPacket(ToolPacket):
    target_id: str | None
    annotation_count: int | None
    note_chars: int
    evidence_refs: list[str]
    warnings: list[str]


def remember_packet(*, outcome: str, duration_ms: float, ok: bool = True, code: str | None = None,
                    error: str | None = None, retryable: bool = False, memory_id: str | None = None,
                    disposition: str | None = None, committed: bool = False, workspace_id: str | None = None,
                    origin_subtype: str | None = None, facets=(), lifecycle: LifecycleSummary | None = None,
                    classification: ClassificationState | None = None, content_chars: int = 0,
                    warnings=()) -> RememberPacket:
    return {
        **envelope('remember', outcome=outcome, ok=ok, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'memory_id': memory_id, 'disposition': disposition, 'committed': bool(committed),
        'workspace_id': workspace_id, 'workspace_attributed': workspace_id is not None,
        'origin_subtype': origin_subtype, 'facets': [str(f) for f in facets], 'lifecycle': lifecycle,
        'classification': classification, 'content_chars': int(content_chars),
        'warnings': [str(w) for w in warnings],
    }


def correction_packet(tool: str, *, action: str, outcome: str, duration_ms: float, ok: bool = True,
                      code: str | None = None, error: str | None = None, retryable: bool = False,
                      mode: str | None = None, correction_id: str | None = None, target_ids=(),
                      winner_id: str | None = None, restored_ids=(), restored_attention: str | None = None,
                      replacement_retired: bool | None = None, reason: str | None = None, evidence_refs=(),
                      warnings=()) -> CorrectionPacket:
    return {
        **envelope(tool, outcome=outcome, ok=ok, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'action': action, 'mode': mode, 'correction_id': correction_id,
        'target_ids': [str(t) for t in target_ids], 'winner_id': winner_id,
        'restored_ids': [str(t) for t in restored_ids], 'restored_attention': restored_attention,
        'replacement_retired': replacement_retired, 'reason': reason,
        'evidence_refs': [str(r) for r in evidence_refs], 'warnings': [str(w) for w in warnings],
    }


def annotation_packet(*, outcome: str, duration_ms: float, ok: bool = True, code: str | None = None,
                      error: str | None = None, retryable: bool = False, target_id: str | None = None,
                      annotation_count: int | None = None, note_chars: int = 0, evidence_refs=(),
                      warnings=()) -> AnnotationPacket:
    return {
        **envelope('annotate_memory', outcome=outcome, ok=ok, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'target_id': target_id, 'annotation_count': None if annotation_count is None else int(annotation_count),
        'note_chars': int(note_chars), 'evidence_refs': [str(r) for r in evidence_refs],
        'warnings': [str(w) for w in warnings],
    }


# --------------------------------------------------------------------------- #
# exact inspection
# --------------------------------------------------------------------------- #


class InspectionPayload(TypedDict, total=False):
    """Metadata from the exact read; body anchors refer to the readable text block."""

    schema_version: int
    kind: str
    reference: str
    lane: str
    record: dict[str, Any]
    occurrence: dict[str, Any]
    events: dict[str, Any]
    edges: list[dict[str, Any]]
    lifecycle: dict[str, Any] | None
    delivered_queries: dict[str, Any] | None
    lineage: dict[str, Any] | None
    lineage_note: str
    expanded_evidence: dict[str, dict[str, Any]]
    context: dict[str, Any]


class InspectionPacket(ToolPacket):
    reference: str
    kind: str | None
    stale_reference: bool
    invalid_reference: bool
    invalid_continuation: bool
    action: str | None
    inspection: InspectionPayload | None


def inspection_result(*, reference: str, outcome: str, duration_ms: float, ok: bool = True,
                      code: str | None = None, error: str | None = None, action: str | None = None,
                      inspection: dict | None = None):
    """Render full inspection bodies once and preserve their structured metadata."""
    packet: InspectionPacket = {
        **envelope('inspect_memory', outcome=outcome, ok=ok, code=code, error=error, duration_ms=duration_ms),
        'reference': str(reference), 'kind': (inspection or {}).get('kind'),
        'stale_reference': outcome == 'stale', 'invalid_reference': outcome == 'invalid',
        'invalid_continuation': outcome == 'invalid_continuation', 'action': action,
        'inspection': deepcopy(inspection),
    }
    if not ok:
        return tool_result(f'ERROR: {code}: {error}\nAction: {action}', packet)
    details = packet['inspection']
    blocks = [f'Evidence inspection: {escape(reference)}']

    def extract(owner, field, anchor, label, *, excerpt=False):
        body = owner.pop(field, None)
        if body is None:
            return
        owner.update(evidence_id=anchor, **{'excerpt_chars' if excerpt else 'content_chars': len(body)})
        blocks.extend(['', label, f'<evidence id="{escape(anchor, quote=True)}">\n{escape(body, quote=False)}\n</evidence>'])

    if details is not None:
        for field in ('record', 'occurrence'):
            if field in details:
                extract(details[field], 'content', reference, 'Full referenced evidence')
        expanded = details.pop('expanded_bodies', None)
        if expanded is not None:
            details['expanded_evidence'] = {}
            for identity, body in expanded.items():
                item = {'content': body}
                extract(item, 'content', identity, 'Related revision: ' + escape(identity))
                details['expanded_evidence'][identity] = item
        context = details.get('context')
        if context is not None:
            parent = context.pop('parent_excerpt', None)
            if parent is not None:
                item = {'excerpt': parent}
                extract(item, 'excerpt', reference + '#parent-context', 'Parent context excerpt', excerpt=True)
                context['parent_evidence'] = item
            for item in context.get('siblings') or ():
                extract(item, 'excerpt', str(item['chunk_id']), 'Surrounding source excerpt', excerpt=True)
        # Text-only clients retain access to all inspection details, while
        # bodies stay readable and are not embedded again in JSON strings.
        blocks.extend(['', 'Inspection metadata:', json.dumps(details, indent=2, ensure_ascii=False)])
    return tool_result('\n'.join(blocks), packet)


# --------------------------------------------------------------------------- #
# chronological reads
# --------------------------------------------------------------------------- #


class TimelineItem(TypedDict):
    reference: str
    kind: str
    evidence_id: str
    excerpt_chars: int
    truncated: bool
    timeline_at: str
    time_basis: str
    time_precision: str
    memory_id: NotRequired[str]
    source_path: NotRequired[str | None]
    section_path: NotRequired[str | None]
    workspace_id: NotRequired[str | None]
    valid_at: NotRequired[str | None]
    invalid_at: NotRequired[str | None]
    superseded_by: NotRequired[str | None]


class TimelinePacket(ToolPacket):
    items: list[TimelineItem]
    count: int
    cursor: str | None
    direction: str | None
    matching: str | None
    from_date: str | None
    to_date: str | None
    degradations: list[str]


class ActivityItem(TypedDict):
    reference: str
    kind: str
    activity_at: str
    activity_kind: str
    time_precision: str
    evidence_id: str
    excerpt_chars: int
    truncated: bool
    inspect_ref: str
    memory_id: NotRequired[str]
    origin: NotRequired[str | None]
    origin_subtype: NotRequired[str | None]
    source_uid: NotRequired[str | None]
    source_path: NotRequired[str | None]
    workspace_id: NotRequired[str | None]


class ActivityPacket(ToolPacket):
    items: list[ActivityItem]
    count: int
    activity_snapshot_id: str | None
    degradations: list[str]


def _chronology_metadata(row: dict) -> dict:
    item = dict(row)
    text = str(item.pop('text', item.pop('excerpt', '')))
    item.update(evidence_id=str(item['reference']), excerpt_chars=min(len(text), CHRONOLOGY_EXCERPT_CHARS),
                truncated=bool(item.get('truncated')) or len(text) > CHRONOLOGY_EXCERPT_CHARS)
    return item


def timeline_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                    retryable: bool = False) -> TimelinePacket:
    page = dict(page or {})
    items = [_chronology_metadata(row) for row in page.get('items') or ()]
    if code is not None:
        outcome = 'error'
    else:
        outcome = 'served' if items else 'empty'
    return {
        **envelope('recall_timeline', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'items': items, 'count': len(items), 'cursor': page.get('cursor'), 'direction': page.get('direction'),
        'matching': page.get('matching'), 'from_date': page.get('from_date'), 'to_date': page.get('to_date'),
        'degradations': [str(d) for d in page.get('degradations') or ()],
    }


def activity_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                    retryable: bool = False) -> ActivityPacket:
    page = dict(page or {})
    items = [_chronology_metadata(row) for row in page.get('items') or ()]
    if code is not None:
        outcome = 'error'
    else:
        outcome = 'served' if items else 'empty'
    return {
        **envelope('recent_context', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'items': items, 'count': len(items), 'activity_snapshot_id': page.get('activity_snapshot_id'),
        'degradations': [str(d) for d in page.get('degradations') or ()],
    }


__all__ = [
    'ActivityPacket', 'AnnotationPacket', 'CorrectionPacket', 'HealthPacket',
    'InspectionPacket', 'RecallPacket', 'RememberPacket', 'TimelinePacket', 'ToolPacket', 'activity_packet',
    'annotation_packet', 'chronology_result', 'correction_packet', 'envelope', 'inspection_result',
    'recall_error_packet', 'recall_packet', 'remember_packet', 'timeline_packet', 'tool_result',
]
