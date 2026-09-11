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
import json
from copy import deepcopy
from html import escape
from typing import Any, NotRequired, TypedDict

from daecore.retrieval.presentation import OPTIONAL_METADATA, FocusCoverage, PresentedEvidence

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
            lines.append('Excerpt shortened.')
    if rows:
        from daecore.retrieval.context_composer import INSPECTION_HINT

        lines.extend(['', INSPECTION_HINT])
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


class RecallPacket(ToolPacket):
    focus: str
    selection: str
    items: list[PresentedEvidence]
    notices: list[Notice]
    focus_map: NotRequired[dict[str, list[int]]]
    focus_coverage: NotRequired[FocusCoverage]
    as_of: NotRequired[dict[str, Any]]
    pending: NotRequired[list[str]]
    historical_gaps: NotRequired[list[dict[str, str]]]
    metadata_omitted: NotRequired[bool]


# Counts the actual serialized structured packet, not a sum of field lengths.
# Evidence has its own independent budget and is never removed to fit metadata.
RECALL_PACKET_BUDGET_CHARS = 8_000


def recall_error_packet(code: str, error: str, *, retryable: bool = False, duration_ms: float = 0.0) -> RecallPacket:
    return {
        **envelope('recall', outcome='error', ok=False, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'focus': 'general', 'selection': 'unavailable', 'items': [], 'notices': [],
    }


def recall_packet(*, response, bundle: dict, as_of_status: dict | None,
                  duration_ms: float) -> RecallPacket:
    """Only agent-useful facts; diagnostics remain with the execution/health owners."""
    notices = [dict(notice) for notice in response.notices]
    degraded = any(notice['code'] not in {'sealed_corpus_excluded', 'corpus_workspace_unresolved'}
                   for notice in notices)
    items = [dict(atom['presentation']) for atom in bundle['items']]
    packet: RecallPacket = {
        **envelope('recall', outcome='degraded' if degraded else 'served' if items else 'empty',
                   duration_ms=duration_ms),
        'focus': bundle['focus'], 'selection': bundle['selection']['status'],
        'items': items, 'notices': notices,
    }
    if as_of_status is not None:
        packet['as_of'] = dict(as_of_status)
    if bundle.get('focus_map'):
        packet['focus_map'] = bundle['focus_map']
    if bundle.get('focus_coverage'):
        packet['focus_coverage'] = bundle['focus_coverage']
    if bundle.get('pending'):
        packet['pending'] = [item['memory_id'] for item in bundle['pending']]
    if bundle.get('historical_gaps'):
        packet['historical_gaps'] = [{'reference': gap['reference'], 'reason': gap['reason']}
                                     for gap in bundle['historical_gaps']]

    def size():
        # MCP's serializer may insert spaces; charge the normal JSON form.
        return len(json.dumps(packet, ensure_ascii=False))

    used = size()
    for field in OPTIONAL_METADATA:
        for item in reversed(items):
            if used <= RECALL_PACKET_BUDGET_CHARS:
                break
            if field in item:
                item.pop(field)
                packet['metadata_omitted'] = True
                used = size()
    if used > RECALL_PACKET_BUDGET_CHARS:
        from daecore.retrieval.context_composer import CompositionBudgetExceeded

        raise CompositionBudgetExceeded('required recall notices exceed the structured packet budget')
    return packet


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
        owner.pop('memory_id', None)
        owner.pop('chunk_id', None)
        owner.update(reference=anchor, **{'excerpt_chars' if excerpt else 'content_chars': len(body)})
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
    excerpt_chars: int
    truncated: bool
    timeline_at: str
    time_basis: str
    time_precision: str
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
    excerpt_chars: int
    truncated: bool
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
    item.update(excerpt_chars=min(len(text), CHRONOLOGY_EXCERPT_CHARS),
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
