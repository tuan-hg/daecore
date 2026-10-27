"""MCP inspection pages over the shared, unbounded exact-read payload.

Bodies are whole records, with one oversized body allowed alone. Documents
are exact character slices fitted to the complete rendered reply. A single
continuation advances only the sections that still have something to read.
"""
from __future__ import annotations

from daecore.server.packets import serialized_size
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

INSPECTION_BUDGET_BYTES = 24_000
INSPECTION_BODY_LIMIT = 32
_MEMORY = 'inspection'
_DOCUMENT = 'inspection_document'


def _decode(cursor, kind):
    try:
        return decode_cursor(cursor, kind=kind, opaque_position=True)
    except PageError as exc:
        code = 'invalid_continuation' if exc.code == 'invalid_cursor' else exc.code
        raise PageError(code, str(exc)) from exc


class InspectionPager:
    """The requested sections and their positions, before and after one read."""

    def __init__(self, reference: str, sections: frozenset[str], cursor: str | None):
        self.sections = sections
        self.document = isinstance(reference, str) and reference.strip().startswith('doc_')
        self.page = _decode(cursor, _DOCUMENT if self.document else _MEMORY)
        self.active = sections & {'events', 'bodies', 'lineage'}
        if self.page is None:
            return
        request = self.page['request']
        if not isinstance(request, dict) or request.get('include') != sorted(sections):
            raise PageError('invalid_continuation', 'continue with the same include sections')
        after = self.page['after']
        if self.document:
            valid = type(after) is int and after > 0
        else:
            valid = (isinstance(after, dict) and bool(after) and set(after) <= self.active
                     and all(isinstance(value, str) and value for value in after.values()))
        if not valid:
            raise PageError('invalid_continuation', 'invalid inspection position; restart without a cursor')
        if not self.document:
            self.active = frozenset(after)

    @property
    def events_cursor(self) -> str | None:
        return self.page['after'].get('events') if self.page is not None and not self.document else None

    @property
    def include_bodies(self) -> bool:
        return 'bodies' in self.active

    @property
    def lineage_after(self) -> int | None:
        if 'lineage' not in self.active:
            return None
        value = self.page['after'].get('lineage', '0') if self.page is not None else '0'
        if not value.isascii() or not value.lstrip('-').isdecimal() or value.count('-') > 1:
            raise PageError('invalid_continuation', 'invalid relationship position; restart without a cursor')
        return int(value)

    def pack(self, result) -> None:
        """Fit the packet in place; the original shared read stays untouched."""
        payload = result.packet['inspection']
        if self.document:
            self._document_page(result, payload)
        elif self.active or self.page is not None:
            self._memory_page(result, payload)

    def _bound(self, reference, state):
        request = {'reference': reference, 'include': sorted(self.sections), 'policy': 'adaptive-detail-1'}
        if self.page is not None:
            if self.page['request'] != request:
                raise PageError('invalid_continuation', 'the continuation belongs to another reference or include selection')
            if self.page['state'] != state:
                raise PageError('cursor_stale', 'the inspected text or memory incarnation changed; restart without a cursor')
        return request

    def _document_page(self, result, payload):
        document = payload['document']
        content = document['content']
        # The file revision and selected subtree both bind the offset. A
        # rebuild with the same text and geometry keeps a continuation valid.
        state = digest([document['text_revision'], content])
        request = self._bound(document['id'], state)
        offset = self.page['after'] if self.page is not None else 0
        if offset >= len(content) and offset != 0:
            raise PageError('invalid_continuation', 'the document offset is outside its text')
        document.update(offset_chars=offset, original_chars=len(content))

        def take(end):
            document.update(content=content[offset:end], shortened=offset != 0 or end != len(content))
            if end < len(content):
                payload['continuation'] = encode_cursor(request, state, end, kind=_DOCUMENT)
            else:
                payload.pop('continuation', None)
            # Serialization stamps the final duration; leave room for its digits.
            return serialized_size(result.packet, result.view, automatic=False) + 16 <= INSPECTION_BUDGET_BYTES

        # Every character takes at least one rendered byte, so no page holds more
        # characters than its byte budget; nothing longer is worth rendering.
        end = min(len(content), offset + INSPECTION_BUDGET_BYTES)
        if end == len(content) and take(end):
            return
        low, high = offset, end - 1
        while low < high:
            middle = (low + high + 1) // 2
            if take(middle):
                low = middle
            else:
                high = middle - 1
        if low == offset or not take(low):
            raise PageError('document_text_unavailable', 'the document metadata leaves no room for text; inspect a returned passage')

    def _memory_page(self, result, payload):
        record = payload['record']
        # Relationship membership is snapshot-bound. Existing body keysets
        # still skip erased/unavailable entries after rechecking every body.
        state = digest(payload['read_state']) if 'lineage' in self.sections else record['incarnation_id']
        request = self._bound(record['id'], state)
        pending = {}
        if 'lineage' in self.active and payload.get('lineage') is not None:
            after = payload['lineage'].pop('after', None)
            if after is not None:
                pending['lineage'] = str(after)
        elif 'lineage' in self.sections:
            payload.pop('lineage', None)
        if 'events' in self.active:
            following = payload['events'].pop('continuation', None)
            if following:
                pending['events'] = following
        elif 'events' in self.sections:
            payload.pop('events', None)

        def continuation():
            if pending:
                payload['continuation'] = encode_cursor(request, state, pending, kind=_MEMORY)
            else:
                payload.pop('continuation', None)

        if 'bodies' not in self.active or 'expanded_bodies' not in payload:
            continuation()
            return
        # The signed outer cursor already binds this memory, its incarnation and the
        # sections, so the bodies position is just the last body id it delivered.
        after = self.page['after']['bodies'] if self.page is not None else ''
        bodies = [(key, text) for key, text in sorted(payload.pop('expanded_bodies').items()) if key > after]
        # The root body and other requested sections retain their existing
        # contract. Measure the bodies and continuation after the same rendering
        # and reference shortening as the complete compact reply.
        selected = {}
        payload['expanded_bodies'] = selected
        for index, (key, text) in enumerate(bodies):
            selected[key] = text
            if index + 1 < len(bodies):
                pending['bodies'] = key
            else:
                pending.pop('bodies', None)
            continuation()
            too_large = serialized_size(result.packet, result.view,
                                        fields=('bodies', 'memory_revisions', 'continuation'),
                                        automatic=False) > INSPECTION_BUDGET_BYTES
            if too_large and len(selected) > 1:
                del selected[key]
                pending['bodies'] = next(reversed(selected))
                break
            if too_large or len(selected) == INSPECTION_BODY_LIMIT:
                break
        continuation()


__all__ = ['InspectionPager', 'INSPECTION_BUDGET_BYTES', 'INSPECTION_BODY_LIMIT']
