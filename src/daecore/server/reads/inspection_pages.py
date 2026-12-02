"""MCP inspection pages over the shared, unbounded exact-read payload.

Bodies are whole records, with one oversized body allowed alone. Documents
are exact character slices fitted to the complete rendered reply. A single
cursor advances only the sections that still have something to read. A
memory's own text comes on its first page only, and on none when the caller
leaves it out; a document without its text has no next page.
"""
from __future__ import annotations

from daecore.server.packets import serialized_size
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

INSPECTION_BUDGET_BYTES = 24_000
INSPECTION_BODY_LIMIT = 32
_MEMORY = 'inspection'
_DOCUMENT = 'inspection_document'
_NO_ROOM = 'the document metadata leaves no room for text; inspect a returned passage'


class InspectionPager:
    """The requested sections and their positions, before and after one read."""

    def __init__(self, reference: str, sections: frozenset[str], cursor: str | None, *, body: bool = True):
        self.sections = sections
        self.body = body
        self.document = isinstance(reference, str) and reference.strip().startswith('doc_')
        self.page = decode_cursor(cursor, kind=_DOCUMENT if self.document else _MEMORY, opaque_position=True)
        self.active = sections & {'events', 'bodies', 'lineage', 'code_references', 'delivered_queries'}
        if self.page is None:
            return
        request = self.page['request']
        if not isinstance(request, dict) or request.get('include') != sorted(sections):
            raise PageError('invalid_cursor', 'continue with the same include sections')
        after = self.page['after']
        if self.document:
            valid = type(after) is int and after > 0
        else:
            valid = (isinstance(after, dict) and bool(after) and set(after) <= self.active
                     and all(isinstance(value, str) and value for value in after.values()))
        if not valid:
            raise PageError('invalid_cursor', 'invalid inspection position; restart without a cursor')
        if not self.document:
            self.active = frozenset(after)

    @property
    def events_cursor(self) -> str | None:
        return self.page['after'].get('events') if self.page is not None and not self.document else None

    @property
    def delivery_cursor(self) -> str | None:
        return self.page['after'].get('delivered_queries') if self.page is not None and not self.document else None

    @property
    def include_bodies(self) -> bool:
        return 'bodies' in self.active

    @property
    def shows_body(self) -> bool:
        """Whether the reply shows the item's own text: a document page is its text."""
        return self.body if self.document else self.body and self.page is None

    @property
    def bodies_after(self) -> str:
        """The last related body an earlier page delivered."""
        return self.page['after'].get('bodies', '') if self.page is not None and not self.document else ''

    @property
    def bodies_limit(self) -> int | None:
        """A page reads one body more than it can hold, to know whether more remain."""
        return INSPECTION_BODY_LIMIT + 1 if self.include_bodies else None

    @property
    def lineage_after(self) -> int | str | None:
        if 'lineage' not in self.active:
            return None
        value = self.page['after'].get('lineage', '0') if self.page is not None else '0'
        if value.startswith('corr_'):
            from daecore.evidence_identity import (
                EvidenceIdentityError,
                EvidenceKind,
                require_canonical_kind,
            )

            try:
                require_canonical_kind(value, EvidenceKind.CORRECTION, operation='correction history page')
            except EvidenceIdentityError as exc:
                raise PageError('invalid_cursor', 'invalid correction id; restart without a cursor') from exc
            return value
        if not value.isascii() or not value.lstrip('-').isdecimal() or value.count('-') > 1:
            raise PageError('invalid_cursor', 'invalid relationship position; restart without a cursor')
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
                raise PageError('invalid_cursor', 'the cursor belongs to another reference or include selection')
            if self.page['state'] != state:
                raise PageError('cursor_stale', 'the inspected text, memory or its relationships changed; '
                                'restart without a cursor')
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
            raise PageError('invalid_cursor', 'the document offset is outside its text')
        document.update(offset_chars=offset, original_chars=len(content))

        def fits():
            # Serialization stamps the final duration; leave room for its digits.
            return serialized_size(result.packet, result.view, automatic=False) + 16 <= INSPECTION_BUDGET_BYTES

        if not self.body:
            # Without its text a reply is the document's facts alone, and those must fit too.
            if not fits():
                raise PageError('document_too_large', _NO_ROOM)
            return

        def take(end):
            document.update(content=content[offset:end], shortened=offset != 0 or end != len(content))
            if end < len(content):
                payload['continuation'] = encode_cursor(request, state, end, kind=_DOCUMENT)
            else:
                payload.pop('continuation', None)
            return fits()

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
            raise PageError('document_too_large', _NO_ROOM)

    def _memory_page(self, result, payload):
        record = payload['record']
        names = payload.get('code_references') or {'items': [], 'total': 0}

        def state(sections):
            # While lineage pages remain, the cursor also binds this memory's
            # revision and relationships, so unrelated writes leave it valid.
            # A page after lineage finished reads no relationships, so the
            # cursor then binds the revision alone. Body keysets still skip
            # erased/unavailable entries after rechecking every body.
            bound = payload['read_state'] if 'lineage' in sections else payload['read_state'][:1]
            if 'code_references' in sections:
                return digest([bound, names, payload.get('names_binding')])
            return digest(bound) if 'lineage' in sections else record['incarnation_id']

        request = self._bound(record['id'], state(self.active))
        pending = {}
        if 'delivered_queries' in self.active:
            following = (payload.get('delivered_queries') or {}).pop('continuation', None)
            if following:
                pending['delivered_queries'] = following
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
                payload['continuation'] = encode_cursor(request, state(pending), pending, kind=_MEMORY)
            else:
                payload.pop('continuation', None)

        if 'code_references' in self.active and 'code_references' in payload:
            self._names_page(result, payload, names, pending, continuation)
        elif 'code_references' in self.sections:
            # An imported memory has no tracked names, so the section is absent, not empty.
            payload.pop('code_references', None)

        if 'bodies' not in self.active or 'expanded_bodies' not in payload:
            continuation()
            return
        # The signed outer cursor already binds this memory, its incarnation and the
        # sections, so the bodies position is just the last body id it delivered;
        # the read returned only the bodies after it.
        bodies = sorted(payload.pop('expanded_bodies').items())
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
                                        fields=('bodies', 'body_dates', 'memory_revisions', 'continuation'),
                                        automatic=False) > INSPECTION_BUDGET_BYTES
            if too_large and len(selected) > 1:
                del selected[key]
                pending['bodies'] = next(reversed(selected))
                break
            if too_large or len(selected) == INSPECTION_BODY_LIMIT:
                break
        continuation()

    def _names_page(self, result, payload, names, pending, continuation):
        # A page can split a name's workspace group. Its spelling stays exact;
        # offsets and totals make the split explicit without counting it twice.
        # Acknowledged names follow the missing ones, one position each.
        after = self.page['after'].get('code_references', '0:0') if self.page is not None else '0:0'
        parts = after.split(':')
        if len(parts) != 2 or not all(part.isascii() and part.isdecimal() for part in parts):
            raise PageError('invalid_cursor', 'invalid code references position; restart without a cursor')
        name_at, workspace_at = map(int, parts)
        items, acknowledged = names['items'], names.get('acknowledged', [])
        positions = len(items) + len(acknowledged)
        if (name_at >= positions and (name_at or workspace_at or positions)
                or name_at < len(items) and workspace_at >= max(1, len(items[name_at]['workspaces']))
                or name_at >= len(items) and workspace_at):
            raise PageError('invalid_cursor', 'the code references position is outside the current details')
        selected = []
        payload['code_references'] = {'items': selected, 'total': names['total']}
        if 'published_at' in names:
            payload['code_references']['published_at'] = names['published_at']
        if acknowledged:
            payload['code_references']['acknowledged_total'] = len(acknowledged)
        rows = 0

        def admit(following):
            """Keep the row just added and continue, keep it and stop, or drop it and stop."""
            nonlocal rows
            previous = pending.pop('code_references', None)
            if following is not None:
                pending['code_references'] = following
            continuation()
            oversized = serialized_size(result.packet, result.view, fields=('code_references', 'continuation'),
                                        automatic=False) > INSPECTION_BUDGET_BYTES
            if oversized and rows:
                pending['code_references'] = previous
                return 'drop'
            rows += 1
            # Like exact bodies, one oversized exact row is allowed alone;
            # truncating it would lose the evidence.
            return 'stop' if oversized or rows == INSPECTION_BODY_LIMIT else 'keep'

        for number in range(name_at, len(items)):
            name = items[number]
            first = workspace_at if number == name_at else 0
            group = {**name, 'workspaces': [], 'workspace_offset': first,
                     'workspaces_total': len(name['workspaces'])}
            selected.append(group)
            if not name['workspaces']:
                # A name no project reports its own missing interval for still takes one row, so the flag it
                # raises can be read and acknowledged.
                verdict = admit(f'{number + 1}:0' if number + 1 < positions else None)
                if verdict == 'drop':
                    selected.pop()
                if verdict != 'keep':
                    continuation()
                    return
                continue
            for position in range(first, len(name['workspaces'])):
                group['workspaces'].append(name['workspaces'][position])
                verdict = admit(f'{number}:{position + 1}' if position + 1 < len(name['workspaces']) else
                                f'{number + 1}:0' if number + 1 < positions else None)
                if verdict == 'drop':
                    group['workspaces'].pop()
                    if not group['workspaces']:
                        selected.pop()
                if verdict != 'keep':
                    continuation()
                    return
        shown = []
        for number in range(max(name_at, len(items)), positions):
            if not shown:
                payload['code_references']['acknowledged'] = shown
            shown.append(acknowledged[number - len(items)])
            verdict = admit(f'{number + 1}:0' if number + 1 < positions else None)
            if verdict == 'drop':
                shown.pop()
                if not shown:
                    del payload['code_references']['acknowledged']
            if verdict != 'keep':
                continuation()
                return


__all__ = ['InspectionPager', 'INSPECTION_BUDGET_BYTES', 'INSPECTION_BODY_LIMIT']
