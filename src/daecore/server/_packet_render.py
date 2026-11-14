"""Render one JSON reply and account for its exact delivery bytes."""
import json
from functools import lru_cache

from daecore.documents.excerpts import bounded_prefix
from daecore.server.rendering import ReplyView, capture_view, render
from daecore.server.reply_contracts import RETAINED_FIELDS

from . import packet_contracts as limits

# Only fields that name Daecore items opt into shorter IDs. A path, heading,
# excerpt or other string that looks like an ID is still the exact source data.
_REFERENCE_FIELDS = frozenset({
    'id', 'reference', 'memory_id', 'record_id', 'event_id', 'edge_id',
    'basis_event_id', 'correction_id', 'target_id', 'target_ids',
    'adoption_event_id', 'current_id', 'replacement',
    'linked_memory_ids', 'superseded_by', 'replaced_by', 'replaces',
    'retired', 'restored', 'citations_removed', 'citations_carried', 'citations_dropped', 'citations_added',
    'added', 'removed',
    'reasserted',
    'root', 'via', 'from', 'to', 'item', 'passage',
    # An imported piece's neighbours in its file.
    'previous_id', 'next_id',
    # A count's bucket of the item its records link to.
    'link_target',
})


# Maps keyed by the ids of the records they describe.
_REFERENCE_KEYED_FIELDS = frozenset({'expanded_bodies', 'bodies', 'body_dates', 'notes_left', 'memory_revisions',
                                     'root_parts'})


@lru_cache(maxsize=1)
def _canonical_reference():
    import re

    from daecore.evidence_identity import CANONICAL_BODY_LENGTH, EvidenceKind

    kinds = '|'.join(kind.value for kind in EvidenceKind)
    return re.compile(rf'(?:{kinds})_[0-9a-f]{{{CANONICAL_BODY_LENGTH}}}')


def shortened_references(packet: dict, aliases: dict[str, str] | None = None) -> dict:
    """``packet`` with its navigation references shortened for the caller.

    References are 16 hexadecimal characters after the namespace, lengthened
    where two in the same response would otherwise read alike; any unique
    prefix resolves on input. Storage, cursors and replayed outcomes keep the
    canonical references. Evidence, provenance and revision tokens stay whole.
    """
    from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate_many

    pattern = _canonical_reference()
    found: set[str] = set()

    def link_tuple(value, field):
        return (field == 'links' and len(value) in (3, 4)
                and isinstance(value[0], str) and isinstance(value[2], str)
                and pattern.fullmatch(value[0]) and pattern.fullmatch(value[2]))

    def collect(value, field=None):
        if field in RETAINED_FIELDS:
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
            if link_tuple(value, field):
                collect(value[0], 'from')
                collect(value[2], 'to')
                if len(value) == 4:
                    collect(value[3])
                return
            for child in value:
                collect(child, field)

    collect(packet)
    if not found:
        return packet
    ordered = sorted(found | set(aliases or ()))
    proposed = dict(zip(ordered, abbreviate_many(ordered, minimum=DISPLAY_BODY_LENGTH), strict=True))
    if aliases is None:
        short = proposed
    else:
        for identity in found - aliases.keys():
            aliases[identity] = proposed[identity]
        short = aliases

    def rewrite(value, field=None):
        if field in RETAINED_FIELDS:
            return value
        if isinstance(value, str):
            return short.get(value, value) if field in _REFERENCE_FIELDS else value
        if isinstance(value, dict):
            return {short.get(key, key) if field in _REFERENCE_KEYED_FIELDS else key: rewrite(child, key)
                    for key, child in value.items()}
        if isinstance(value, list | tuple):
            if link_tuple(value, field):
                rewritten = [rewrite(value[0], 'from'), value[1], rewrite(value[2], 'to'),
                             *([rewrite(value[3])] if len(value) == 4 else [])]
            else:
                rewritten = [rewrite(child, field) for child in value]
            return tuple(rewritten) if isinstance(value, tuple) else rewritten
        return value

    return rewrite(packet)


def reply_body(packet: dict, view: ReplyView | None = None, *, fields: tuple[str, ...] | None = None,
               automatic: bool = True) -> str:
    """The exact JSON text the agent receives: the rendering, references shortened."""
    from daecore.server.rendering import detail_units, final_disclosure
    from daecore.server.reply_contracts import admit_details, public_names

    view = capture_view(view)
    body = final_disclosure(render(packet, view), packet)
    units = detail_units(packet, view, body) if automatic else []
    if units:
        # Recall ranks its results, so a note one result was refused is not followed by a lower result's.
        body = admit_details(body, units, fits=_DetailBudget(packet, view).fits,
                             in_order=_NOTE_UNITS if packet['tool'] == 'recall' else ())
    body = shortened_references(body, view.reference_aliases)
    if fields is not None:
        body = {key: body[key] for key in fields if key in body}
    return json.dumps(public_names(body, packet['tool']), ensure_ascii=False, separators=(',', ':'), allow_nan=False)


# The priority `detail_units` gives a note.
_NOTE_UNITS = (0,)


def recall_details(body: dict) -> dict:
    """What recall's detail cap measures: each item without its passage text or the notes it shows.

    Passage text and shown notes are evidence, which the whole reply budget bounds;
    the cap bounds everything else an item says about itself, the count of its notes included.
    """
    def details(item):
        shown = {**item, 'content': ''}
        if item.get('annotations'):
            shown['annotations'] = {key: value for key, value in item['annotations'].items() if key != 'items'}
        return shown

    return {**body, **{field: [details(item) for item in body[field]] for field in ('items', 'pending')
                       if field in body}}


class _DetailBudget:
    """Admit automatic detail against the rendered body and its transport envelope."""

    def __init__(self, packet, view):
        self.packet = packet
        self.view = view
        from daecore.retrieval.context_composer import RESPONSE_BUDGET_BYTES

        self.budget = {'recall': RESPONSE_BUDGET_BYTES, 'browse': limits.BROWSE_BUDGET_BYTES,
                       'recent_context': limits.ACTIVITY_BUDGET_BYTES,
                       'explore_link': limits.EXPLORE_PACKET_BUDGET_BYTES}.get(packet['tool'], 24_000)

    def fits(self, candidate):
        from daecore.server.rendering import final_disclosure
        from daecore.server.reply_contracts import public_names

        final_disclosure(candidate, self.packet)
        measured = public_names(shortened_references({**candidate, 'duration_ms': 0}, self.view.reference_aliases), self.packet['tool'])
        text = json.dumps(measured, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        size = (_text_result_overhead(self.packet['ok'], publication=bool(self.view.publication_ticket)) +
                len(json.dumps(text, ensure_ascii=False).encode('utf-8'))
                if self.packet['tool'] == 'recall' else len(text.encode('utf-8')))
        if size + 32 > self.budget:
            return False
        if self.packet['tool'] == 'recall':
            details = json.dumps(recall_details(measured), ensure_ascii=False, separators=(',', ':'))
            return len(details.encode('utf-8')) + 32 <= limits.RECALL_METADATA_TARGET_BYTES
        return True


def _text_tool_result(body: str, *, ok: bool, meta: dict | None = None):
    from mcp.types import CallToolResult, TextContent

    return CallToolResult(content=[TextContent(type='text', text=body)], is_error=not ok, meta=meta)


def serialized_size(packet: dict, view: ReplyView | None = None, *, fields: tuple[str, ...] | None = None,
                    automatic: bool = True) -> int:
    """UTF-8 bytes; fit primary/requested data with automatic additions disabled."""
    return len(reply_body(packet, view, fields=fields, automatic=automatic).encode('utf-8'))


@lru_cache(maxsize=4)
def _text_result_overhead(ok: bool, *, publication: bool) -> int:
    # Derive fixed framing from the real SDK once per outcome; the two quotes
    # around its empty text value are charged with the body below instead.
    from daecore.server.publication import PUBLICATION_META_KEY, PUBLICATION_TOKEN_BYTES

    metadata = {PUBLICATION_META_KEY: '0' * (2 * PUBLICATION_TOKEN_BYTES)} if publication else None
    result = _text_tool_result('', ok=ok, meta=metadata)
    return len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8')) - 2


def recall_delivery_size(packet: dict, view: ReplyView | None = None, *, automatic: bool = True) -> int:
    """Charge the single-text MCP envelope, including its escaping of the JSON body.

    Code-mode hosts stringify this result before applying their output limit.
    Charge the complete SDK result, including its publication metadata and
    fields a host may omit. The retrieval text fitter stays SDK-independent.
    """
    view = capture_view(view)
    escaped_body = json.dumps(reply_body(packet, view, automatic=automatic), ensure_ascii=False).encode('utf-8')
    return _text_result_overhead(packet['ok'], publication=bool(view.publication_ticket)) + len(escaped_body)


def _delivery_content_size(text: str) -> int:
    # A passage is a JSON string within a JSON string. Subtract the six bytes
    # occupied by the empty inner string's escaped quotes and outer quotes.
    inner = json.dumps(text, ensure_ascii=False)
    return len(json.dumps(inner, ensure_ascii=False).encode('utf-8')) - 6


def _delivery_note_size(note: dict) -> int:
    """The most bytes a delivered reply can lose with ``note``: its entry and what frames it."""
    entry = json.dumps(note, ensure_ascii=False, separators=(',', ':'))
    # Its separating comma, or the escaped `,"items":[]` a memory's only shown note leaves with.
    return len(json.dumps(entry, ensure_ascii=False).encode('utf-8')) - 2 + 13


def _rendered_text_bytes(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode('utf-8')) - 2


def _rendered_prefix(text: str, limit: int) -> str:
    """A word-aligned prefix whose rendering takes at most ``limit`` bytes."""
    return bounded_prefix(text, limit, size=_rendered_text_bytes)
