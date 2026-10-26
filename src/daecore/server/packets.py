"""Self-contained MCP JSON packages, validated before serialization.

Each tool sends one text block containing its complete JSON response. Evidence
and its metadata travel together; there is no competing structuredContent copy.
Return annotations remain the internal schema authority. The execution guard
supplies the schema and admission clock, including on answered failures.

A failed packet is ``refused`` (the agent must change its request) or
``error`` (Daecore failed), with flat ``code``, ``error``, ``retryable``,
``by`` and optional ``action`` fields; the reply renders them as one ``error``
object. Runtime refusals before tool execution remain typed MCP protocol
errors.
"""
import json
import time
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, NotRequired, TypedDict, get_type_hints

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.citation_upkeep import CitationBacklog
from daecore.memory.read_facts import MemoryDecisionFacts
from daecore.retrieval.presentation import (
    NOTE_PREVIEWS_CHARS_MAX,
    NOTE_TEXT_PER_MEMORY_MAX,
    NOTES_PER_MEMORY_MAX,
    OPTIONAL_METADATA,
    PresentedEvidence,
)
from daecore.server.notices import tool_notices
from daecore.server.rendering import ReplyView, capture_view, render
from daecore.server.reply_contracts import validate_result
from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time

CHRONOLOGY_EXCERPT_CHARS = 800


# --------------------------------------------------------------------------- #
# Envelope
# --------------------------------------------------------------------------- #


class ToolPacket(TypedDict):
    """The envelope every tool packet opens with."""

    tool: str
    duration_ms: float
    ok: bool
    outcome: str
    code: NotRequired[str]
    error: NotRequired[str]
    retryable: NotRequired[bool]
    # Who acts on a failure: the agent (change the request or retry) or the operator.
    by: NotRequired[Literal['agent', 'operator']]
    action: NotRequired[str]


FAILURE_OUTCOMES = ('refused', 'error')
# Codes of a read the agent must change, even where trying again can then
# succeed (a cursor to restart): the reply refuses the request rather than
# reporting a failure of Daecore.
REQUEST_CODES = frozenset({
    'invalid_request', 'invalid_cursor', 'cursor_stale', 'invalid_filter', 'invalid_group',
    'group_cardinality', 'walk_expired', 'query_too_long', 'response_limit',
    # A walk's starting item that cannot be walked as asked.
    'retired', 'archived', 'ambiguous_root', 'root_too_large', 'not_available',
})


def failure_outcome(code: str) -> str:
    """``refused`` for a request the agent must change, else ``error``."""
    return 'refused' if code in REQUEST_CODES else 'error'


def exception_outcome(exc: BaseException) -> str:
    """``error`` for a fault the agent did not cause and cannot fix by changing
    the request (a retryable fault, or a clock behind retained state), else ``refused``."""
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    return 'error' if getattr(exc, 'retryable', False) or isinstance(exc, MemoryWriteTimeError) else 'refused'


def failure_text(exc: BaseException, calendar: Calendar | None = None) -> str:
    """A domain exception's message as a reply shows it, the times it carries shown by ``calendar``."""
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    if isinstance(exc, MemoryWriteTimeError):
        shown = calendar or UTC_CALENDAR
        return exc.describe(shown.show)
    return str(exc)


def envelope(tool: str, *, outcome: str, duration_ms: float, ok: bool = True, code: str | None = None,
             error: str | None = None, retryable: bool = False, action: str | None = None,
             by: str | None = None) -> dict[str, Any]:
    packet = {'tool': tool, 'duration_ms': round(float(duration_ms), 1),
              'outcome': outcome, 'ok': bool(ok)}
    if not ok:
        if outcome not in FAILURE_OUTCOMES:
            raise ValueError(f'a failed {tool} reply is refused or error, not {outcome!r}')
        packet.update(code=code or 'operation_failed', error=error or 'The operation failed.',
                      retryable=bool(retryable),
                      by=by or ('agent' if outcome == 'refused' or retryable else 'operator'))
        if action:
            packet['action'] = action
    return packet


@dataclass
class PendingToolResult:
    """Worker result awaiting final timing and serialization by the tool guard.

    The optional callback binds recall credit to the exact serialized response;
    only successful transport delivery can subsequently grant that credit.
    ``audit`` holds the content-free facts only the tool body knows, such as
    how many records it read; the request middleware writes them into the
    call's one audit row. ``view`` is what the reply depends on beyond the
    packet: the sections asked for and the workspace a request resolved to.
    """

    packet: dict
    meta: dict | None = None
    on_serialized: Callable[[str], None] | None = None
    audit: dict | None = None
    view: ReplyView | None = None
    publication_stamp: object | None = None

    def __post_init__(self) -> None:
        self.view = capture_view(self.view)

    def validate(self, function) -> None:
        validate_result(self.packet, get_type_hints(function)['return'], label='Tool response')

    def serialize(self, started: float):
        """Stamp processing time immediately before producing the single JSON body."""
        self.packet['duration_ms'] = round((time.perf_counter() - started) * 1000, 1)
        body = reply_body(self.packet, self.view)
        from daecore.server.publication import PUBLICATION_META_KEY, issue_ticket
        from daecore.server.tool_inventory import write_audit_tools

        if self.packet.get('code') == 'correction_recovery_pending':
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='correction_recovery_pending',
                                retryable=True, error='The cancellation was accepted and requires forward recovery.',
                                action='Retry the identical cancellation; if recovery fails again, run `daecore doctor`.',
                                duration_ms=self.packet['duration_ms'])
        elif self.packet.get('outcome') == 'refused' and self.packet['tool'] in write_audit_tools():
            fallback = envelope(self.packet['tool'], outcome='refused', ok=False,
                                code=self.packet.get('code'), retryable=self.packet.get('retryable', False),
                                error='The request was refused. Its details are no longer available for publication.',
                                action='Inspect current state before changing the request.',
                                by=self.packet.get('by'), duration_ms=self.packet['duration_ms'])
            if 'retry' in self.packet:
                fallback['retry'] = {'replayed': self.packet['retry']['replayed'], 'result_availability': 'unavailable'}
        elif self.packet.get('ok') and 'retry' in self.packet:
            fallback = envelope(self.packet['tool'], outcome=self.packet['outcome'], duration_ms=self.packet['duration_ms'])
            fallback['retry'] = {'replayed': self.packet['retry']['replayed'], 'result_availability': 'unavailable'}
        elif self.packet['tool'] in write_audit_tools():
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='mutation_outcome_unconfirmed',
                                retryable=True, error='The prepared response cannot be disclosed. A write may have committed.',
                                action='Retry the identical call within its one-hour retry window; afterward, inspect current state first.',
                                duration_ms=self.packet['duration_ms'])
        else:
            fallback = envelope(self.packet['tool'], outcome='error', ok=False, code='content_publication_changed',
                                retryable=True, error='The prepared evidence is no longer available for publication.',
                                action='Repeat the read to obtain current evidence.', duration_ms=self.packet['duration_ms'])
        ticket = issue_ticket(body, reply_body(fallback), stamp=self.publication_stamp,
                              replacement_is_error=not fallback['ok'])
        meta = {**(self.meta or {}), PUBLICATION_META_KEY: ticket} if ticket is not None else self.meta
        result = _text_tool_result(body, ok=self.packet['ok'], meta=meta)
        if self.on_serialized is not None:
            self.on_serialized(body)
        return result


# Only fields that name Daecore items opt into shorter IDs. A path, heading,
# excerpt or other string that looks like an ID is still the exact source data.
_REFERENCE_FIELDS = frozenset({
    'id', 'reference', 'memory_id', 'record_id', 'event_id', 'edge_id',
    'annotation_event_id', 'basis_event_id', 'correction_id', 'target_id', 'target_ids', 'parent_id',
    'adoption_event_id', 'current_id', 'replacement',
    'linked_memory_ids', 'superseded_by', 'replaced_by', 'replaces',
    'retired', 'restored', 'citations_removed', 'citations_carried', 'citations_dropped', 'added', 'removed',
    'reasserted',
    'root', 'via', 'from', 'to', 'item', 'owner', 'passage',
})
# Maps keyed by the ids of the records they describe.
_REFERENCE_KEYED_FIELDS = frozenset({'expanded_bodies', 'bodies', 'notes_left', 'memory_revisions'})
# These are retained data, including arbitrary user metadata. Their keys and
# values stay exact even when they reuse a navigation field's name.
_RETAINED_FIELDS = frozenset({'metadata', 'provenance', 'target_binding', 'revision_identity'})


@lru_cache(maxsize=1)
def _canonical_reference():
    import re

    from daecore.evidence_identity import CANONICAL_BODY_LENGTH, EvidenceKind

    kinds = '|'.join(kind.value for kind in EvidenceKind)
    return re.compile(rf'(?:{kinds})_[0-9a-f]{{{CANONICAL_BODY_LENGTH}}}')


def shortened_references(packet: dict) -> dict:
    """``packet`` with its navigation references shortened for the caller.

    References are 16 hexadecimal characters after the namespace, lengthened
    where two in the same response would otherwise read alike; any unique
    prefix resolves on input. Storage, cursors and replayed outcomes keep the
    canonical references. Evidence, provenance and revision tokens stay whole.
    """
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many

    pattern = _canonical_reference()
    found: set[str] = set()

    def collect(value, field=None):
        if field in _RETAINED_FIELDS:
            return
        if isinstance(value, str):
            if field in _REFERENCE_FIELDS and pattern.fullmatch(value):
                found.add(value)
        elif isinstance(value, dict):
            for key, child in value.items():
                if field in _REFERENCE_KEYED_FIELDS and isinstance(key, str) and pattern.fullmatch(key):
                    found.add(key)
                collect(child, key)
        elif isinstance(value, list | tuple):
            for child in value:
                collect(child, field)

    collect(packet)
    if not found:
        return packet
    ordered = sorted(found)
    short = dict(zip(ordered, abbreviate_many(ordered, minimum=DISPLAY_BODY_LENGTH), strict=True))

    def rewrite(value, field=None):
        if field in _RETAINED_FIELDS:
            return value
        if isinstance(value, str):
            return short.get(value, value) if field in _REFERENCE_FIELDS else value
        if isinstance(value, dict):
            return {short.get(key, key) if field in _REFERENCE_KEYED_FIELDS else key: rewrite(child, key)
                    for key, child in value.items()}
        if isinstance(value, list | tuple):
            return [rewrite(child, field) for child in value]
        return value

    return rewrite(packet)


# --------------------------------------------------------------------------- #
# recall
# --------------------------------------------------------------------------- #


class Notice(TypedDict):
    code: str
    message: str
    memory_id: NotRequired[str]
    reason: NotRequired[str | None]
    count: NotRequired[int]
    action: NotRequired[str]


class EvidenceItem(PresentedEvidence):
    content: str


class PendingEvidence(MemoryDecisionFacts):
    id: str
    memory_revision: str
    content: str
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]
    workspace_id: NotRequired[str | None]
    origin_workspace_ids: NotRequired[list[str]]


class RecallPacket(ToolPacket):
    returned: int
    selection: NotRequired[str]
    items: list[EvidenceItem]
    notices: list[Notice]
    pending: NotRequired[list[PendingEvidence]]
    metadata_omitted: NotRequired[bool]
    next: NotRequired[str]
    inspection_hint: NotRequired[str]


# Optional context yields at this target. Required facts use the complete
# delivery bound; they are never removed to satisfy a smaller metadata quota.
RECALL_METADATA_TARGET_BYTES = 8_000
# What the agent reads about ranking: whether relevance was confirmed and, for
# an installation without a reranker, that this is its normal state. A
# confident or empty selection carries no label.
_SELECTION_LABELS = {
    'low_confidence_best_available': 'low_confidence',
    'reranker_not_configured': 'unconfirmed_no_reranker',
    'ranking_degraded': 'unconfirmed',
    'calibration_unavailable': 'unconfirmed',
    'calibration_rejected': 'unconfirmed',
    'ranking_invalid': 'unconfirmed',
}
# Fitting uses zero for ``duration_ms``; reserve room for the final clock stamp.
_DURATION_RESERVE_BYTES = 16


def reply_body(packet: dict, view: ReplyView | None = None, *, fields: tuple[str, ...] | None = None) -> str:
    """The exact JSON text the agent receives: the rendering, references shortened."""
    body = shortened_references(render(packet, capture_view(view)))
    if fields is not None:
        body = {key: body[key] for key in fields if key in body}
    return json.dumps(body, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _text_tool_result(body: str, *, ok: bool, meta: dict | None = None):
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(content=[TextContent(type='text', text=body)], is_error=not ok, meta=meta)


def serialized_size(packet: dict, view: ReplyView | None = None, *, fields: tuple[str, ...] | None = None) -> int:
    """UTF-8 bytes of the reply, or selected fields when only a section is bounded."""
    return len(reply_body(packet, view, fields=fields).encode('utf-8'))


@lru_cache(maxsize=2)
def _text_result_overhead(ok: bool) -> int:
    # Derive fixed framing from the real SDK once per outcome; the two quotes
    # around its empty text value are charged with the body below instead.
    result = _text_tool_result('', ok=ok)
    return len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8')) - 2


def recall_delivery_size(packet: dict, view: ReplyView | None = None) -> int:
    """Charge the single-text MCP envelope, including its escaping of the JSON body.

    Code-mode hosts stringify this result before applying their output limit.
    Charge the complete SDK result, including fields a host may omit. Recall
    has no transport metadata. The retrieval text fitter stays SDK-independent.
    """
    escaped_body = json.dumps(reply_body(packet, view), ensure_ascii=False).encode('utf-8')
    return _text_result_overhead(packet['ok']) + len(escaped_body)


def _delivery_content_size(text: str) -> int:
    # A passage is a JSON string within a JSON string. Subtract the six bytes
    # occupied by the empty inner string's escaped quotes and outer quotes.
    inner = json.dumps(text, ensure_ascii=False)
    return len(json.dumps(inner, ensure_ascii=False).encode('utf-8')) - 6


def _recall_metadata_size(packet: dict, view: ReplyView | None) -> int:
    """Charge the final disclosures and note previews, excluding passage text."""
    def metadata(item):
        return {**item, 'content': ''}

    measured = {**packet, 'items': [metadata(item) for item in packet['items']]}
    if packet.get('pending'):
        measured['pending'] = [metadata(item) for item in packet['pending']]
    return serialized_size(measured, view)


def recall_error_packet(code: str, error: str, *, retryable: bool = False, duration_ms: float = 0.0) -> RecallPacket:
    return {
        **envelope('recall', outcome=failure_outcome(code), ok=False, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'returned': 0, 'items': [], 'notices': [],
    }


def recall_packet(*, response, bundle: dict, duration_ms: float, index_building: bool = False, notices=(),
                  next_step: str | None = None, view: ReplyView | None = None,
                  calendar: Calendar | None = None) -> RecallPacket:
    """Only agent-useful facts; diagnostics remain with the execution/health owners.

    ``next_step`` is the reply's ``next`` line, required metadata like a
    notice. Both bounds are fitted to the reply ``view`` renders, since that
    is what the agent receives, with note dates shown by ``calendar``.
    """
    from daecore.retrieval.context_composer import INSPECTION_HINT
    from daecore.server.notices import tool_notice

    notices = [dict(notice) for notice in (*response.notices, *notices)]
    if index_building and not bundle['items']:
        notices.append(tool_notice('source_index_building'))
    all_items = []

    annotated: list[tuple[dict, list[dict]]] = []

    def metadata(atom):
        item = {**atom['presentation'], 'content': ''}
        all_items.append(item)
        if item.get('annotations'):
            from daecore.memory.records.annotations import latest_change_order

            # Detach this mutable preview from the composer's presentation.
            # The count is reused, not independently derived by the packet.
            item['annotations'] = {'total': item['annotations']['total'], 'items': []}
            annotated.append((item, latest_change_order(atom.get('annotations_summary') or [])))
        return item

    items = [metadata(atom) for atom in bundle['items']]
    notes_omitted = _admit_notes(annotated, calendar or UTC_CALENDAR)
    selection = _SELECTION_LABELS.get(bundle['selection']['status'])
    # Ranking confidence lives in `selection` and reduced coverage in the
    # notices, so the outcome says only whether evidence came back.
    outcome = 'served' if items else 'empty'
    packet: RecallPacket = {
        **envelope('recall', outcome=outcome, duration_ms=duration_ms),
        'returned': len(items),
        **({'selection': selection} if selection else {}),
        'items': items, 'notices': notices,
    }
    if notes_omitted:
        # Notes left out by the disclosure bounds are omitted metadata too; each
        # affected item also carries its exact total and the inspection hint.
        packet['metadata_omitted'] = True
    if bundle.get('pending'):
        packet['pending'] = [
            {'id': item['memory_id'], 'content': item['excerpt'], 'memory_revision': item['memory_revision'],
             **{key: item[key] for key in (*MemoryDecisionFacts.__annotations__, 'workspace_id', 'origin_workspace_ids')
                if item.get(key) is not None},
             **({'shortened': True, 'original_chars': item['original_length']}
                if not item.get('excerpt_exact', True) else {})}
            for item in bundle['pending']
        ]
    if next_step is not None:
        packet['next'] = next_step
    corrected = bool((bundle.get('focus_map') or {}).get('corrected'))

    def point_to_inspection() -> None:
        # Only where something was replaced or left out: when every passage
        # and its metadata arrive whole, a pointer to inspection would only
        # suggest a call the evidence does not need.
        packet.setdefault('inspection_hint', (
            'Some results replace earlier memories; inspect(id) shows their retained correction history.'
            if corrected else INSPECTION_HINT
        ))

    if corrected or notes_omitted or any(item.get('shortened') or item.get('metadata_omitted')
                                         for item in (*all_items, *packet.get('pending', ()))):
        point_to_inspection()

    # Timing must not change excerpt boundaries or which metadata survives.
    # Size both budgets with a fixed clock value and the final-stamp reserve.
    duration = packet['duration_ms']
    packet['duration_ms'] = 0.0

    def fit_metadata() -> bool:
        changed = False
        used = _recall_metadata_size(packet, view) + _DURATION_RESERVE_BYTES
        # Note text goes first, one note at a time from the last item back;
        # its exact total and the inspection hint are required.
        while used > RECALL_METADATA_TARGET_BYTES and _drop_one_note(annotated):
            changed = packet['metadata_omitted'] = True
            point_to_inspection()
            used = _recall_metadata_size(packet, view) + _DURATION_RESERVE_BYTES
        for field in OPTIONAL_METADATA:
            for item in reversed(all_items):
                if used <= RECALL_METADATA_TARGET_BYTES:
                    break
                if field in item:
                    item.pop(field)
                    if field == 'recorded_at':
                        item.pop('time_basis', None)
                    changed = packet['metadata_omitted'] = True
                    point_to_inspection()
                    used = _recall_metadata_size(packet, view) + _DURATION_RESERVE_BYTES
        from daecore.retrieval.context_composer import (
            RESPONSE_BUDGET_BYTES,
            CompositionBudgetExceeded,
        )

        if used > RESPONSE_BUDGET_BYTES:
            raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
        return changed

    fit_metadata()
    delivered = list(zip(bundle['items'], items, strict=True))
    while True:
        _fit_evidence(packet, delivered, view)
        if 'inspection_hint' not in packet and any(item.get('shortened') for item in all_items):
            point_to_inspection()
            continue
        # Shortening adds metadata. Bound those disclosures too, then reclaim
        # any room metadata removal freed for the original excerpts. Each
        # repeat adds the one hint or removes optional metadata.
        if not fit_metadata():
            packet['duration_ms'] = duration
            return packet


def _fit_evidence(packet: dict, delivered: list[tuple[dict, dict]], view: ReplyView | None) -> None:
    """Give the evidence what the metadata leaves of the whole response bound.

    The composer packed the evidence to the full bound. Whatever the metadata
    takes is taken back from the lowest ranks first, as the composer packs;
    each shortened passage says so with its original length, and no identity
    is dropped. The composed bundle itself is left as it was.
    """
    from daecore.retrieval.context_composer import (
        RESPONSE_BUDGET_BYTES,
        CompositionBudgetExceeded,
        evidence_size,
        fit_excerpts,
    )

    def excerpt(atom):
        # An excerpt the composer did not shorten is the passage itself.
        return {'excerpt': atom['excerpt'], 'excerpt_exact': atom.get('excerpt_exact', True),
                'original_length': atom.get('original_length', len(atom['excerpt']))}

    def with_content(passage, item):
        item.pop('content', None)
        item.pop('shortened', None)
        item.pop('original_chars', None)
        if not passage['excerpt_exact']:
            item['shortened'] = True
            item['original_chars'] = passage['original_length']
        item['content'] = passage['excerpt']

    passages = [excerpt(atom) for atom, _item in delivered]
    while True:
        for passage, (_atom, item) in zip(passages, delivered, strict=True):
            with_content(passage, item)
        excess = recall_delivery_size(packet, view) + _DURATION_RESERVE_BYTES - RESPONSE_BUDGET_BYTES
        if excess <= 0:
            return
        evidence = evidence_size(passages, content_size=_delivery_content_size)
        if evidence <= 0:
            raise CompositionBudgetExceeded('required recall metadata exceeds the response budget')
        # Each pass strictly shrinks the evidence, so the loop ends.
        fit_excerpts(passages, evidence - excess, content_size=_delivery_content_size)


def _note_preview_chars(item: dict) -> int:
    notes = item['annotations']['items']
    return len(json.dumps(notes, ensure_ascii=False)) if notes else 0


def _disclose(item: dict) -> None:
    from daecore.memory.records.annotations import MORE_NOTES_HINT

    block = item['annotations']
    if block['total'] > len(block['items']):
        block['hint'] = MORE_NOTES_HINT
    else:
        block.pop('hint', None)


def _admit_notes(annotated, calendar: Calendar) -> bool:
    """Fill each memory's note preview round-robin under every bound at once.

    Candidates arrive in latest-change order per memory; admission walks the
    memories in result order, one note each per pass, so no memory's notes
    crowd out another's. A note is shown whole or not at all: at most two
    per memory, 512 characters of note text per memory, and 2,048
    serialized characters for all preview lists in the response. Required
    totals and inspection hints use the overall metadata budget. What one
    memory shows is the newest run of its notes, never a later note reached
    past a longer one it could not fit, so the preview cannot read as though
    nothing stood between the notes it shows. Note dates are measured as
    ``calendar`` shows them. Returns whether any memory's notes were left out.
    """
    from daecore.time_utils import parse_time

    for item, _notes in annotated:
        _disclose(item)
    # Only the memory that just took a note changes size, so the response-wide
    # bound is carried as a running total instead of re-serializing every
    # block on each admission.
    sizes = [0] * len(annotated)
    used = 0
    progress = True
    while progress:
        progress = False
        for index, (item, notes) in enumerate(annotated):
            block = item['annotations']
            shown = block['items']
            if len(shown) >= NOTES_PER_MEMORY_MAX or len(shown) >= len(notes):
                continue
            note = notes[len(shown)]
            # The date tells a later note from the memory's own recorded date.
            candidate = {'content': str(note.get('content') or ''), 'at': calendar.show(parse_time(note['at']))}
            if sum(len(note['content']) for note in shown) + len(candidate['content']) > NOTE_TEXT_PER_MEMORY_MAX:
                continue
            shown.append(candidate)
            _disclose(item)
            grown = _note_preview_chars(item)
            if used - sizes[index] + grown > NOTE_PREVIEWS_CHARS_MAX:
                shown.pop()
                _disclose(item)
                continue
            used, sizes[index] = used - sizes[index] + grown, grown
            progress = True
    return any(item['annotations']['total'] > len(item['annotations']['items']) for item, _notes in annotated)


def _drop_one_note(annotated) -> bool:
    """Remove the last shown note of the last item that still shows one."""
    for item, _notes in reversed(annotated):
        block = item['annotations']
        if block['items']:
            block['items'].pop()
            _disclose(item)
            return True
    return False


# --------------------------------------------------------------------------- #
# exact metadata reads
# --------------------------------------------------------------------------- #


class BrowseItem(MemoryDecisionFacts, total=False):
    id: str
    memory_revision: str
    roles: list[str] | None
    recorded_at: str | None
    time_basis: str
    time_precision: str
    invalid_at: str | None
    replaced_by: str | None
    content_types: list[str] | None
    content: str
    shortened: bool
    workspace_id: str | None
    origin_workspace_ids: list[str]
    source_path: str | None
    section_path: str | None
    source_provider: str | None
    archived: bool
    created_by: dict[str, Any]
    classification: str | None
    citations: int
    lifecycle: str
    tier: str


class BrowseFullText(TypedDict):
    id: str
    content: str
    shortened: NotRequired[bool]
    original_chars: NotRequired[int]


class BrowsePacket(ToolPacket):
    items: list[BrowseItem]
    count: int
    cursor: str | None
    order: str | None
    population: NotRequired[dict[str, Any]]
    full_text: NotRequired[list[BrowseFullText]]
    totals: NotRequired[dict[str, Any]]
    next: NotRequired[str]
    notices: NotRequired[list[Notice]]


class StatsPacket(ToolPacket):
    population: NotRequired[dict[str, Any]]
    unit: NotRequired[str]
    snapshot: NotRequired[dict[str, Any]]
    complete: NotRequired[bool]
    reason: NotRequired[str]
    totals: NotRequired[dict[str, int]]
    attribution: NotRequired[dict[str, Any]]
    classification: NotRequired[dict[str, Any]]
    citations: NotRequired[dict[str, Any]]
    facets: NotRequired[dict[str, Any]]
    links: NotRequired[dict[str, Any]]
    groups: NotRequired[dict[str, Any]]
    notices: NotRequired[list[Notice]]


def _metadata_packet_fits(packet: dict, budget: int, view: ReplyView | None) -> bool:
    # UTF-8 bytes of the rendered body, as browse measures: characters would
    # understate multibyte text. Reserve timing digits for the final
    # serializer; all other fields are exact.
    return serialized_size({**packet, 'duration_ms': 0}, view) + 32 <= budget


# Bytes of the rendered browse reply, full text included; full text can be
# multibyte, so characters would understate it.
BROWSE_BUDGET_BYTES = 24_000


def _browse_excess(packet: dict, view: ReplyView | None) -> int:
    # Reserve timing digits for the final serializer; all other fields are exact.
    return len(reply_body({**packet, 'duration_ms': 0}, view).encode('utf-8')) + 32 - BROWSE_BUDGET_BYTES


def _browse_reply(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                  retryable: bool = False) -> BrowsePacket:
    page = dict(page or {})
    items = list(page.get('items') or ())
    if code is not None:
        outcome = failure_outcome(code)
    else:
        outcome = 'degraded' if page.get('degradations') else 'served' if items else 'empty'
    packet: BrowsePacket = {
        **envelope('browse', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'items': items, 'count': len(items), 'cursor': page.get('cursor'), 'order': page.get('order'),
    }
    if page.get('population') is not None:
        packet['population'] = page['population']
    if page.get('full_text') is not None:
        packet['full_text'] = [dict(entry) for entry in page['full_text']]
    if page.get('totals') is not None:
        packet['totals'] = dict(page['totals'])
    if page.get('next'):
        packet['next'] = page['next']
    if page.get('degradations'):
        packet['notices'] = tool_notices(page['degradations'])
    return packet


def _within_browse_bound(packet: BrowsePacket, view: ReplyView | None) -> BrowsePacket:
    if _browse_excess(packet, view) <= 0:
        return packet
    return {
        **envelope('browse', outcome='refused', ok=False, code='response_limit',
                   error='The metadata page exceeds its response budget; narrow the filters.',
                   duration_ms=packet['duration_ms']),
        'items': [], 'count': 0, 'cursor': None, 'order': packet['order'],
    }


def browse_packet(page: dict | None, *, duration_ms: float, code: str | None = None,
                  error: str | None = None, retryable: bool = False, view: ReplyView | None = None) -> BrowsePacket:
    return _within_browse_bound(
        _browse_reply(page, duration_ms=duration_ms, code=code, error=error, retryable=retryable), view)


def fitted_browse_packet(project: Callable[[int], dict], matches: int, *, duration_ms: float,
                         view: ReplyView | None = None) -> BrowsePacket:
    """Serve the longest prefix of a page's ``matches`` whose reply fits the bound.

    ``project(count)`` reads out the page's first ``count`` matches, its cursor
    continuing after the last one delivered, so a match left off opens the
    next page. Only a full text too large for a page of its own is shortened,
    with its original length; the reply bound never drops an identity.
    """
    count = matches
    packet = _browse_reply(project(count), duration_ms=duration_ms)
    while count > 1 and _browse_excess(packet, view) > 0:
        count -= 1
        packet = _browse_reply(project(count), duration_ms=duration_ms)
    if count == 1 and view is not None and 'full_text' in view.include:
        _shorten_full_text(packet, view)
    return _within_browse_bound(packet, view)


def _rendered_text_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode('utf-8')) - 2


def _rendered_prefix(text: str, limit: int) -> str:
    """A word-aligned prefix whose rendering takes at most ``limit`` bytes."""
    return bounded_prefix(text, limit, size=_rendered_text_bytes)


def _shorten_full_text(packet: BrowsePacket, view: ReplyView) -> None:
    (entry,) = packet['full_text']
    if _browse_excess(packet, view) <= 0:
        return
    entry.update(shortened=True, original_chars=len(entry['content']))
    # Escapes and multibyte characters render larger than one byte each, so
    # the text is cut by its rendered size, which the excess measures.
    while (excess := _browse_excess(packet, view)) > 0 and entry['content']:
        entry['content'] = _rendered_prefix(entry['content'], _rendered_text_bytes(entry['content']) - excess)


def stats_packet(result: dict | None, *, duration_ms: float, code: str | None = None,
                 error: str | None = None, retryable: bool = False, view: ReplyView | None = None) -> StatsPacket:
    result = dict(result or {})
    if code is not None:
        outcome = failure_outcome(code)
    elif result.get('degradations') or not result.get('complete', True):
        outcome = 'degraded'
    else:
        outcome = 'served'
    packet: StatsPacket = envelope('fetch_stats', outcome=outcome, ok=code is None, code=code, error=error,
                                   retryable=retryable, duration_ms=duration_ms)
    for key in ('population', 'unit', 'snapshot', 'complete', 'reason', 'totals', 'attribution',
                'classification', 'citations', 'facets', 'links', 'groups'):
        if key in result:
            packet[key] = result[key]
    if result.get('degradations'):
        packet['notices'] = tool_notices(result['degradations'])
    if not _metadata_packet_fits(packet, 16_000, view):
        return {
            **envelope('fetch_stats', outcome='refused', ok=False, code='response_limit',
                       error='The aggregate exceeds its response budget; narrow the filters or grouping.',
                       duration_ms=duration_ms),
            'complete': False,
        }
    return packet


# --------------------------------------------------------------------------- #
# explore_link
# --------------------------------------------------------------------------- #


class ExploreOutlineEntry(TypedDict):
    id: str
    title: str


class ExploreOutline(TypedDict):
    entries: list[ExploreOutlineEntry]
    total: int


# ``from`` is a keyword, so the link names its fields in the functional form.
ExploreLink = TypedDict('ExploreLink', {
    'kind': str,
    'from': str,
    'to': str,
    'owner': NotRequired[str],
    'status': NotRequired[str],
    'moved_to': NotRequired[str],
    'archived': NotRequired[bool],
    'form': NotRequired[str],
    'written': NotRequired[str],
    'match': NotRequired[str],
    'path_case_fallback': NotRequired[bool],
    'shared': NotRequired[str],
    'correction': NotRequired[str],
})


class ExploreItem(MemoryDecisionFacts):
    id: str
    memory_revision: NotRequired[str]
    kind: str
    depth: int
    via: list[str]
    content: NotRequired[str]
    links: NotRequired[list[ExploreLink]]
    shortened: NotRequired[bool]
    workspace_id: NotRequired[str | None]
    origin_workspace_ids: NotRequired[list[str]]
    file: NotRequired[str]
    heading: NotRequired[list[str]]
    outline: NotRequired[ExploreOutline]
    retired: NotRequired[bool]
    archived: NotRequired[bool]
    passage: NotRequired[str]
    source_document: NotRequired[dict[str, Any]]


class ExplorePacket(ToolPacket):
    root: NotRequired[str]
    items: NotRequired[list[ExploreItem]]
    skipped: NotRequired[dict[str, int]]
    status: NotRequired[str]
    cursor: NotRequired[str | None]
    links_changed: NotRequired[bool]
    notices: NotRequired[list[Notice]]
    note: NotRequired[str]


# A page's items fit their own 24,000-byte bound; the rest is the envelope.
EXPLORE_PACKET_BUDGET_BYTES = 28_000


def explore_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                   retryable: bool = False, action: str | None = None, notices=(),
                   first_page: bool = False, view: ReplyView | None = None) -> ExplorePacket:
    """One walk page, or the refusal that replaced it.

    A complete first page that reached nothing beyond its root says so in
    words, with outcome ``empty``, instead of looking like a served walk.
    """
    if page is None:
        return envelope('explore_link', outcome=failure_outcome(code), ok=False, code=code, error=error,
                        retryable=retryable, action=action, duration_ms=duration_ms)
    packet = {
        **envelope('explore_link', outcome='served', duration_ms=duration_ms),
        'root': page['root'], 'items': list(page['items']),
        **({'skipped': dict(page['skipped'])} if page['skipped'] else {}),
        'status': page['status'],
        **({'cursor': page['cursor']} if page['cursor'] is not None else {}),
        'links_changed': page['links_changed'],
    }
    if (first_page and page['status'] == 'complete'
            and not any(item.get('depth', 0) > 0 for item in page['items'])):
        packet['outcome'] = 'empty'
        packet['note'] = ('No links were followed from this item'
                          + ('; `skipped` counts the links left out.' if page['skipped'] else '.'))
    if notices:
        packet['notices'] = [dict(notice) for notice in notices]
    if not _metadata_packet_fits(packet, EXPLORE_PACKET_BUDGET_BYTES, view):
        return {
            **envelope('explore_link', outcome='refused', ok=False, code='response_limit',
                       error='The walk page exceeds its response budget.', duration_ms=duration_ms),
        }
    return packet


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #


class Readiness(TypedDict):
    memory: str
    index: str


class ContentCounts(TypedDict):
    corpus_chunks: int | None
    current_memories: int | None


class MemorySearchHealth(TypedDict):
    pending_updates: int | None
    failed_updates: int | None
    consistency: str
    oldest_pending_seconds: NotRequired[float | None]
    held_records: NotRequired[int]


class IndexHealth(TypedDict):
    generation: int | None
    schema_version: int | None
    # When the index last finished, as the request's calendar shows it.
    indexed_at: str | None
    last_index_duration_ms: float | None


class ModelHealth(TypedDict):
    model: str | None
    state: str
    configured_routes: dict[str, str | None]


class SelectorHealth(TypedDict):
    state: str
    reason: NotRequired[str]


class StorageHealth(TypedDict):
    free_bytes: int | None
    total_bytes: int | None


class Capacity(TypedDict):
    state: str
    strategy: str
    verified_max_chunks: int | None
    design_max_chunks: int | None
    working_set_bytes: int | None
    capacity_bytes: int
    peak_working_set_bytes: int | None
    budget_misses: int | None
    notice: str | None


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


class AttributionWindow(TypedDict):
    window: int
    count: int
    # Host runtime -> where each recent write's model came from -> count.
    by_client: dict[str, dict[str, int]]


class HealthWindows(TypedDict):
    mcp_calls: CallWindow
    recalls: RecallWindow
    rerank_attempts: RerankWindow
    write_attribution: AttributionWindow


class FaultWindowSnapshot(TypedDict):
    window_seconds: int
    count: int
    by_kind: dict[str, int]
    # The latest fault in the window, as the request's calendar shows it.
    last_at: str | None
    capacity: int
    complete: bool


class ArchiveCounts(TypedDict):
    # One workspace's archived (sealed) source: what current recall leaves out.
    workspace: str
    documents: int
    passages: int


class HealthPacket(ToolPacket):
    readiness: Readiness
    content: ContentCounts
    memory_search: MemorySearchHealth
    models: dict[str, ModelHealth]
    selector: SelectorHealth
    # The operator's figures, present only when the request asked for telemetry.
    storage: NotRequired[StorageHealth]
    performance: NotRequired[HealthWindows]
    faults: NotRequired[FaultWindowSnapshot]
    index: NotRequired[IndexHealth]
    capacity: NotRequired[Capacity]
    citations: NotRequired[CitationBacklog]
    archive: NotRequired[list[ArchiveCounts]]
    notices: NotRequired[list[Notice]]


class CurrentMemoryState(TypedDict):
    memory_revision: str
    id: str
    state: Literal['current', 'retired', 'pending']
    replaced_by: NotRequired[str]
    correction_id: NotRequired[str]
    reason: NotRequired[str | None]
    correction_action: NotRequired[Literal['applied', 'reverted']]


class MutationRetry(TypedDict):
    replayed: bool
    result_availability: Literal['unchanged', 'changed', 'unavailable']
    message: NotRequired[str]
    current: NotRequired[list[CurrentMemoryState]]


class MutationPacket(ToolPacket):
    retry: NotRequired[MutationRetry]
    notices: NotRequired[list[Notice]]
    memory_revision: NotRequired[str]
    memory_revisions: NotRequired[dict[str, str]]


class MemoryNeighbor(TypedDict):
    # A current memory close to a new one: a candidate to compare, not a duplicate.
    id: str
    memory_revision: str
    closeness: NotRequired[float]
    recorded_at: str
    content: str
    shortened: NotRequired[bool]


class LinkSummaryItem(TypedDict):
    type: Literal['cites', 'links_to']
    target_id: str
    owner: str
    memory_id: NotRequired[str]
    edge_id: NotRequired[str]
    form: NotRequired[str]


class LinkSummary(TypedDict):
    items: list[LinkSummaryItem]
    more: bool
    pending: NotRequired[bool]
    hint: str


class RememberPacket(MutationPacket):
    id: NotRequired[str]
    citations_revision: NotRequired[str]
    neighbors: NotRequired[list[MemoryNeighbor]]
    outgoing: NotRequired[LinkSummary]
    adoption_event_id: NotRequired[str]
    retirement: NotRequired[dict[str, Any]]


class CitationsPacket(MutationPacket):
    id: NotRequired[str]
    citations_revision: NotRequired[str]
    added: NotRequired[list[str]]
    removed: NotRequired[list[str]]
    reasserted: NotRequired[list[str]]


class CorrectionPacket(MutationPacket):
    id: NotRequired[str]
    citations_revision: NotRequired[str]
    correction_id: NotRequired[str]
    retired: NotRequired[list[str]]
    notes_left: NotRequired[dict[str, int]]
    restored: NotRequired[list[str]]
    removed_count: NotRequired[int]
    citations_removed: NotRequired[list[str]]
    citations_carried: NotRequired[list[str]]
    citations_dropped: NotRequired[list[str]]
    referrers: NotRequired[LinkSummary]


class NoteHandle(TypedDict):
    annotation_event_id: str
    annotation_revision: str


class AnnotationPacket(MutationPacket):
    id: NotRequired[str]
    annotation_event_id: NotRequired[str]
    annotation_revision: NotRequired[str]
    active_notes: NotRequired[int]
    # A full memory's active notes, on the refusal that names them.
    notes: NotRequired[list[NoteHandle]]


def remember_packet(*, memory_id: str | None = None, memory_revision: str | None = None,
                    citations_revision: str | None = None,
                    adoption_event_id: str | None = None, retirement: dict | None = None,
                    notices=(), neighbors=(), **status) -> RememberPacket:
    packet = envelope('remember', **status)
    if memory_id is not None:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if adoption_event_id is not None:
        packet['adoption_event_id'] = adoption_event_id
    if retirement is not None:
        packet['retirement'] = retirement
    if neighbors:
        packet['neighbors'] = list(neighbors)
    if notices:
        packet['notices'] = list(notices)
    return packet


# Enough opening words to tell whether a neighbor states the same claim,
# counted in the bytes the reply renders, escapes included, so three neighbors
# stay within about 500 bytes in any script; inspect reads one in full.
NEIGHBOR_EXCERPT_BYTES = 64


def memory_neighbors(records, closeness=(), *, calendar: Calendar | None = None) -> list[MemoryNeighbor]:
    """Candidates to compare with a new memory: id, closeness, save time and opening words.

    ``closeness`` is each record's cosine similarity to the new memory, in
    order. A replayed save lists its neighbors as they read now, without it.
    ``calendar`` shows the save times.
    """
    calendar = calendar or UTC_CALENDAR
    records = list(records)
    shown = []
    for observation, value in zip(records, closeness or (None,) * len(records), strict=True):
        record = observation.record
        text = ' '.join(record.content.split())
        opening = text
        if _rendered_text_bytes(text) > NEIGHBOR_EXCERPT_BYTES:
            opening = _rendered_prefix(text, NEIGHBOR_EXCERPT_BYTES)
        item: MemoryNeighbor = {'id': record.id, 'memory_revision': observation.memory_revision}
        if value is not None:
            item['closeness'] = round(float(value), 2)
        item.update(recorded_at=calendar.show(record.created_at), content=opening)
        if opening != text:
            item['shortened'] = True
        shown.append(item)
    return shown


def correction_packet(tool: str, *, correction_id: str | None = None, target_ids=(),
                      memory_id: str | None = None, citations_revision: str | None = None, restored=(),
                      retired=(), citations_removed=(), notes_left=None, notices=(), carried=None,
                      memory_revisions=None, removed_count=None, **status) -> CorrectionPacket:
    packet = envelope(tool, **status)
    if correction_id is not None:
        packet['correction_id'] = correction_id
    if memory_id is not None:
        packet['id'] = memory_id
    if memory_revisions:
        revisions = dict(memory_revisions)
        if memory_id in revisions:
            packet['memory_revision'] = revisions.pop(memory_id)
        if revisions:
            packet['memory_revisions'] = revisions
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if packet['ok'] and packet['outcome'] in {'retired', 'replaced', 'merged'}:
        packet['retired'] = list(target_ids)
        if notes_left:
            packet['notes_left'] = dict(notes_left)
    if restored:
        packet['restored'] = list(restored)
    if removed_count is not None:
        packet['removed_count'] = removed_count
    if retired:
        packet['retired'] = list(retired)
    if citations_removed:
        packet['citations_removed'] = list(citations_removed)
    if carried is not None and packet['ok']:
        # What a correction that named no citations carried, and what it let go.
        packet['citations_carried'], packet['citations_dropped'] = (list(ids) for ids in carried)
    if notices:
        packet['notices'] = list(notices)
    return packet


def citations_packet(*, memory_id: str | None = None, memory_revision: str | None = None,
                     citations_revision: str | None = None,
                     added=(), removed=(), reasserted=(), notices=(), **status) -> CitationsPacket:
    packet = envelope('update_citations', **status)
    if memory_id is not None and packet['ok']:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if citations_revision is not None:
        packet['citations_revision'] = citations_revision
    if packet['ok']:
        packet['added'] = list(added)
        packet['removed'] = list(removed)
        packet['reasserted'] = list(reasserted)
    if notices:
        packet['notices'] = list(notices)
    return packet


def annotation_packet(*, memory_id: str | None = None, annotation_event_id: str | None = None,
                      annotation_revision: str | None = None, active_notes: int | None = None,
                      memory_revision: str | None = None, notes=(), **status) -> AnnotationPacket:
    packet = envelope('annotate_memory', **status)
    if memory_id is not None and packet['ok']:
        packet['id'] = memory_id
    if memory_revision is not None:
        packet['memory_revision'] = memory_revision
    if annotation_event_id is not None:
        packet['annotation_event_id'] = annotation_event_id
    if annotation_revision is not None:
        packet['annotation_revision'] = annotation_revision
    if active_notes is not None:
        packet['active_notes'] = active_notes
    if notes:
        packet['notes'] = [dict(note) for note in notes]
    return packet


# --------------------------------------------------------------------------- #
# exact inspection
# --------------------------------------------------------------------------- #


class InspectionPayload(TypedDict, total=False):
    """Complete exact-read details, including primary and expanded evidence."""

    retirement: dict[str, Any]
    adoption: dict[str, Any]
    schema_version: int
    memory_revisions: dict[str, str]
    read_facts: dict[str, Any]
    read_state: list[Any]
    related_bodies_total: int
    kind: str
    lane: str
    record: dict[str, Any]
    occurrence: dict[str, Any]
    document: dict[str, Any]
    events: dict[str, Any]
    annotations: dict[str, Any]
    lifecycle: dict[str, Any] | None
    delivered_queries: dict[str, Any] | None
    lineage: dict[str, Any] | None
    lineage_note: str
    source_note: str
    expanded_bodies: dict[str, str]
    continuation: str
    context: dict[str, Any]
    links: dict[str, Any]


class InspectionPacket(ToolPacket):
    inspection: NotRequired[InspectionPayload]
    notices: NotRequired[list[Notice]]


def inspection_result(*, outcome: str, duration_ms: float, ok: bool = True,
                      code: str | None = None, error: str | None = None, action: str | None = None,
                      inspection: dict | None = None, notices=(), retryable: bool = False):
    """One inspection package.

    A served record object carries its own ``id``; the envelope does not
    repeat it, and a failure never echoes what was asked.
    """
    packet = envelope('inspect', outcome=outcome, ok=ok, code=code, error=error,
                      retryable=retryable, action=action, duration_ms=duration_ms)
    if notices:
        packet['notices'] = list(notices)
    if ok:
        details = deepcopy(inspection or {})
        details.pop('id', None)
        record = details.get('record')
        if record and record.get('metadata') == {}:
            record.pop('metadata')
        packet['inspection'] = details
    return PendingToolResult(packet)


# --------------------------------------------------------------------------- #
# recent activity
# --------------------------------------------------------------------------- #


class ActivityItem(MemoryDecisionFacts):
    """One recent change. A memory change carries its words in ``content`` (a
    note's activity, the note); a changed document carries its ``title`` and
    heading ``outline`` instead; a withdrawn note carries no text."""

    id: str
    memory_revision: NotRequired[str]
    activity_at: str
    activity_kind: str
    reason: NotRequired[str]
    content: NotRequired[str]
    shortened: NotRequired[bool]
    title: NotRequired[str]
    outline: NotRequired[list[str]]
    outline_omitted: NotRequired[int]
    origin: NotRequired[str | None]
    origin_subtype: NotRequired[str | None]
    source_path: NotRequired[str | None]
    workspace_id: NotRequired[str | None]
    origin_workspace_ids: NotRequired[list[str]]


class ActivityPacket(ToolPacket):
    items: list[ActivityItem]
    count: int
    cursor: NotRequired[str]
    notices: NotRequired[list[Notice]]


def _activity_item(row: dict, calendar: Calendar) -> dict:
    # Internal activity rows can grow without expanding or breaking the MCP
    # contract. Copy only declared facts; content and shortening are computed.
    identity = row.get('reference')
    if not isinstance(identity, str) or not identity:
        raise ValueError('chronology evidence requires its record id')
    item = {'id': identity, **{key: row[key] for key in ActivityItem.__annotations__
                               if key not in {'id', 'content', 'shortened'} and row.get(key) is not None}}
    at = parse_time(item.get('activity_at'))
    if at is None:
        raise ValueError('chronology evidence requires its activity time')
    item['activity_at'] = calendar.show(at)
    text = row.get('excerpt')
    if row.get('truncated'):
        item['shortened'] = True
    if text is None:
        return item
    if not isinstance(text, str):
        raise ValueError('chronology evidence must be text')
    item['content'] = bounded_prefix(text, CHRONOLOGY_EXCERPT_CHARS)
    if item['content'] != text:
        item['shortened'] = True
    return item


def activity_packet(page: dict | None, *, duration_ms: float, code: str | None = None, error: str | None = None,
                    retryable: bool = False, calendar: Calendar = UTC_CALENDAR) -> ActivityPacket:
    """The recent_context reply, its activity times shown by ``calendar``."""
    page = dict(page or {})
    items = [_activity_item(row, calendar) for row in page.get('items') or ()]
    if code is not None:
        outcome = failure_outcome(code)
    else:
        outcome = 'degraded' if page.get('degradations') else 'served' if items else 'empty'
    return {
        **envelope('recent_context', outcome=outcome, ok=code is None, code=code, error=error, retryable=retryable,
                   duration_ms=duration_ms),
        'items': items, 'count': len(items),
        **({'cursor': page['cursor']} if page.get('cursor') else {}),
        **({'notices': tool_notices(page['degradations'])} if page.get('degradations') else {}),
    }


__all__ = [
    'ActivityPacket', 'AnnotationPacket', 'BrowseItem', 'BrowsePacket', 'CitationsPacket', 'CorrectionPacket',
    'ExploreItem', 'ExploreLink', 'ExplorePacket', 'HealthPacket', 'InspectionPacket', 'RecallPacket',
    'RememberPacket', 'StatsPacket',
    'ToolPacket', 'activity_packet', 'annotation_packet', 'browse_packet', 'citations_packet',
    'correction_packet', 'envelope', 'exception_outcome', 'explore_packet', 'failure_text', 'inspection_result',
    'memory_neighbors', 'recall_error_packet',
    'recall_packet', 'remember_packet', 'reply_body', 'stats_packet', 'PendingToolResult',
]
