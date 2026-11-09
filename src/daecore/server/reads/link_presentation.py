"""Compact map items and links, and actionable citation repairs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from daecore.link_contract import SUPPORT_PRIORITY
from daecore.memory.records.origin_rights import memory_date
from daecore.server.reads.link_items import WalkDocument, WalkItems
from daecore.server.reads.link_walks import Link, Reached

EXCERPT_MIN = 256
EXCERPT_MAX = 512
MAP_EXCERPT_MIN = 100
MAP_EXCERPT_MAX = 128
_LEADING_NEWLINES = re.compile(b'\n*')


def excerpt(text: str, *, minimum: int = EXCERPT_MIN, maximum: int = EXCERPT_MAX) -> tuple[str, bool]:
    """A bounded opening, ending on a word whenever one fits."""
    from daecore.documents.excerpts import bounded_prefix, whole_cut

    shown = bounded_prefix(text, maximum)
    if len(text) > maximum and len(shown) < minimum:
        # No whole word ends inside the required coverage window: cut at the bound, never
        # between a character and a mark belonging to it.
        shown = text[:whole_cut(text, maximum)]
    return shown, shown != text


class ItemPresentation:
    """One page's showing of its items, reading through what that page may see."""

    def __init__(self, items: WalkItems) -> None:
        self._items = items
        self._texts: dict[str, bytes | None] = {}
        self._minimum, self._maximum = ((EXCERPT_MIN, EXCERPT_MAX) if 'excerpts' in items.request.include
                                       else (MAP_EXCERPT_MIN, MAP_EXCERPT_MAX))

    def _excerpt(self, text: str) -> tuple[str, bool]:
        return excerpt(text, minimum=self._minimum, maximum=self._maximum)

    def link(self, link: Link) -> tuple:
        """A fixed-direction relationship, with only facts useful in the map."""
        detail = {key: link.detail[key] for key in ('moved_to', 'route') if link.detail.get(key)}
        status = link.detail.get('status')
        if status and status != 'current':
            detail['status'] = status
        if quote := link.detail.get('quote'):
            detail['quote'] = self._excerpt(quote)[0]
        row = (link.source, link.kind, link.target)
        return (*row, detail) if detail else row

    def attention(self, link: Link) -> dict | None:
        """One observed problem; a missing repair never implies an editable citation."""
        status = link.detail.get('status')
        if status not in SUPPORT_PRIORITY:
            return None
        shown = {'from': link.source, 'kind': link.kind, 'status': status}
        if link.target:
            shown['to'] = link.target
        if moved := link.detail.get('moved_to'):
            shown['moved_to'] = moved
        if repair := self.repair_for(link):
            shown['repair'] = repair
        return shown

    def repair_for(self, link: Link) -> dict | None:
        """An inspection row's actionable body citation repair, whichever direction it faces."""
        from daecore.memory.citation_upkeep import citation_repair, support_state

        if link.kind != 'cites' or link.detail.get('owner') == 'correction':
            return None
        status = support_state(link.detail.get('status'), moved=bool(link.detail.get('moved_to')))
        record = self._items.visible(link.source)
        if status not in SUPPORT_PRIORITY or record is None or not record.is_current:
            return None
        found = next((entry for entry in record.citations if entry['edge_id'] == link.detail.get('edge')), None)
        return citation_repair(self._items.observations[record.id], found, status) if found is not None else None

    def describe(self, item: str, kind: str) -> dict[str, Any]:
        """One item as the inspection view names it: its id and kind, for a
        document its file and heading, and for a current owned memory the
        ``citations_revision`` its citation repair needs."""
        shown: dict[str, Any] = {'id': item, 'kind': kind}
        if kind == 'memory' and self._items.visible(item) is not None:
            shown['memory_revision'] = self._items.observations[item].memory_revision
            record = self._items.visible(item)
            shown.update(memory_date(record.origin, record.created_at, record.metadata))
        if kind == 'memory' and item.startswith('mem_'):
            from daecore.memory.records.citations import citations_revision_for

            record = self._items.visible(item)
            if record is not None and record.is_current:
                shown['citations_revision'] = citations_revision_for(record)
        document = self._items.document(item) if kind == 'document' else None
        if document is not None:
            shown.update(document.dates)
            shown['file'] = document.visible.path
            if document.entry is not None:
                shown['heading'] = list(document.entry.path)
        return shown

    def present(self, reached: Reached) -> Mapping[str, Any]:
        from daecore.memory.records.annotations import annotation_count

        shown: dict[str, Any] = {'id': reached.item, 'depth': reached.depth}
        if reached.kind == 'memory':
            record = self._items.record(reached.item)
            if record is not None:
                shown.update(memory_date(record.origin, record.created_at, record.metadata))
                if record.workspace_id is not None:
                    shown['workspace_id'] = record.workspace_id
                if not record.is_current:
                    shown['state'] = 'retired'
                    successor = self._items.memory_read.successor(record)
                    if successor.state == 'current' and successor.last_available.id != record.id:
                        shown['current_id'] = successor.last_available.id
                if record.is_owned:
                    members = self._items.memory_read.lineage_members(record.id)
                    if members > 1:
                        shown['lineage_members'] = members
                if total := annotation_count(record):
                    shown['annotations'] = {'total': total}
            text, cut = self._excerpt(record.content if record is not None else '')
        else:
            text, cut = self._document_excerpt(reached, shown)
        shown['content'] = text
        if cut:
            shown['shortened'] = True
        return shown

    def _document_excerpt(self, reached: Reached, shown: dict[str, Any]) -> tuple[str, bool]:
        document = self._items.document(reached.item)
        if document is None:
            return '', False
        shown.update(document.dates)
        shown['workspace_id'] = document.visible.workspace_id
        shown['source_path'] = document.visible.path
        if document.entry is not None:
            shown['section_path'] = list(document.entry.path)
        if reached.item.startswith('corp_'):
            passage = self._items.passage(reached.item)
            return self._excerpt(passage[1])
        if document.visible.format == 'records':
            from daecore.storage.index.document_reads import read_record_opening

            return self._excerpt(read_record_opening(self._items.conn, document.visible.id, maximum=self._maximum + 1))
        raw = self._file_bytes(document.visible.id)
        if raw is None:
            return '', False
        return self._excerpt(_section_opening(raw, document, maximum=self._maximum))

    def _file_bytes(self, file_id: str) -> bytes | None:
        if file_id not in self._texts:
            text = self._items.file_text(file_id)
            self._texts[file_id] = text.encode('utf-8') if text is not None else None
        return self._texts[file_id]

def _section_opening(raw: bytes, document: WalkDocument, *, maximum: int) -> str:
    """The first words of a file or heading, without decoding the whole of it."""
    start, end = (
        (document.entry.heading_end, document.entry.subtree_end) if document.entry is not None else (0, len(raw))
    )
    start = _LEADING_NEWLINES.match(raw, start, end).end()
    # At most four UTF-8 bytes per character: this prefix contains enough
    # characters to decide truncation without decoding the whole section.
    stop = min(end, start + 4 * (maximum + 1))
    while stop < end and raw[stop] & 0xC0 == 0x80:
        stop -= 1
    return raw[start:stop].decode('utf-8')


__all__ = ['EXCERPT_MAX', 'EXCERPT_MIN', 'ItemPresentation', 'excerpt']
