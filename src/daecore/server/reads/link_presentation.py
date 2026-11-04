"""How one walk page shows what it reached: excerpts, dates, and repairs for inspection."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from daecore.memory.records.origin_rights import memory_date
from daecore.server.reads.link_items import WalkDocument, WalkItems
from daecore.server.reads.link_walks import Link, Reached

EXCERPT_MIN = 256
EXCERPT_MAX = 512
OUTLINE_ENTRIES = 32
_LEADING_NEWLINES = re.compile(b'\n*')


def excerpt(text: str) -> tuple[str, bool]:
    """A bounded opening, ending on a word whenever one fits."""
    from daecore.documents.excerpts import bounded_prefix, whole_cut

    shown = bounded_prefix(text, EXCERPT_MAX)
    if len(text) > EXCERPT_MAX and len(shown) < EXCERPT_MIN:
        # No whole word ends inside the required coverage window: cut at the bound, never
        # between a character and a mark belonging to it.
        shown = text[:whole_cut(text, EXCERPT_MAX)]
    return shown, shown != text


class ItemPresentation:
    """One page's showing of its items, reading through what that page may see."""

    def __init__(self, items: WalkItems) -> None:
        self._items = items
        self._texts: dict[str, bytes | None] = {}

    def repair_for(self, link: Link) -> dict | None:
        """An inspection row's actionable body citation repair, whichever direction it faces."""
        from daecore.memory.citation_upkeep import SUPPORT_PRIORITY, citation_repair, support_state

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
        # ``via``: the ids from its root to it, one shortest way it was found.
        shown: dict[str, Any] = {
            'id': reached.item, 'kind': reached.kind, 'depth': reached.depth, 'via': list(reached.path),
        }
        if reached.links:
            shown['links'] = [_shown_link(link) for link in reached.links]
        if reached.kind == 'memory':
            record = self._items.record(reached.item)
            if record is not None:
                shown['memory_revision'] = self._items.observations[reached.item].memory_revision
                shown.update(memory_date(record.origin, record.created_at, record.metadata))
                shown.update(self._items.memory_read.facts(self._items.observations[reached.item]))
            text, cut = excerpt(record.content if record is not None else '')
            if record is not None and not record.is_current:
                shown['retired'] = True
            if record is not None and reached.item.startswith('imp_'):
                shown['workspace_id'] = record.workspace_id
        else:
            text, cut = self._document_excerpt(reached, shown)
        if text is not None:
            shown['content'] = text
        if cut:
            shown['shortened'] = True
        return shown

    def _document_excerpt(self, reached: Reached, shown: dict[str, Any]) -> tuple[str | None, bool]:
        document = self._items.document(reached.item)
        if document is None:
            return '', False
        shown.update(document.dates)
        shown['workspace_id'] = document.visible.workspace_id
        shown['file'] = document.visible.path
        if document.entry is not None:
            shown['heading'] = list(document.entry.path)
        if reached.item.startswith('corp_'):
            passage = self._items.passage(reached.item)
            shown['passage'] = passage[0]
            return excerpt(passage[1])
        if document.visible.format == 'records':
            return None, False
        self._show_source_document(document, shown)
        raw = self._file_bytes(document.visible.id)
        if raw is None:
            return '', False
        cited = next((
            link.detail['span'] for link in reached.links
            if link.kind == 'cites' and link.target == reached.item and link.detail.get('span')
        ), None)
        if cited is not None:
            return raw[cited[0]:cited[1]].decode('utf-8'), False
        if self._items.request.structure:
            shown['outline'] = self._outline(document)
        return excerpt(_section_opening(raw, document))

    def _show_source_document(self, document: WalkDocument, shown: dict[str, Any]) -> None:
        """What an extracted file came from, and where a heading's words stood in it."""
        from pathlib import PurePosixPath

        from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES

        if PurePosixPath(document.visible.path).suffix.lower() not in DOCUMENT_EXTRACTION_SUFFIXES:
            return
        stored = self._items.text(document.visible.id)
        if stored is None or stored.extraction is None:
            return
        shown['source_document'] = {
            key: value for key, value in stored.extraction.items() if key != 'sections'
        }
        if document.entry is not None:
            shown['source_document']['locations'] = [
                section['location'] for section in stored.extraction['sections']
                if section['heading'] == document.entry.title
            ]

    def _file_bytes(self, file_id: str) -> bytes | None:
        if file_id not in self._texts:
            text = self._items.file_text(file_id)
            self._texts[file_id] = text.encode('utf-8') if text is not None else None
        return self._texts[file_id]

    def _outline(self, document: WalkDocument) -> dict[str, Any]:
        view = self._items.view
        parent = document.entry.ordinal if document.entry is not None else 0
        children = [
            {'id': entry_id, 'title': entry.title}
            for entry, entry_id in view.children(document.visible, parent, after=0, limit=OUTLINE_ENTRIES)
        ]
        return {'entries': children, 'total': view.child_count(document.visible, parent)}


def _section_opening(raw: bytes, document: WalkDocument) -> str:
    """The first words of a file or heading, without decoding the whole of it."""
    start, end = (
        (document.entry.heading_end, document.entry.subtree_end) if document.entry is not None else (0, len(raw))
    )
    start = _LEADING_NEWLINES.match(raw, start, end).end()
    # At most four UTF-8 bytes per character: this prefix contains enough
    # characters to decide truncation without decoding the whole section.
    stop = min(end, start + 4 * (EXCERPT_MAX + 1))
    while stop < end and raw[stop] & 0xC0 == 0x80:
        stop -= 1
    return raw[start:stop].decode('utf-8')


def _shown_link(link: Link) -> dict[str, Any]:
    return {
        'kind': link.kind, 'from': link.source, 'to': link.target,
        **{key: value for key, value in link.detail.items() if key not in ('span', 'edge') and value is not None},
    }


__all__ = ['EXCERPT_MAX', 'EXCERPT_MIN', 'ItemPresentation', 'excerpt']
