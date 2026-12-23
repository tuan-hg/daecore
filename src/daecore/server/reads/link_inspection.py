"""The links around one item, as inspect lists them: both directions, whether a walk follows them or not."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from daecore.request_deadline import ReadBudgetExceeded, read_budget
from daecore.server.notices import tool_notice
from daecore.server.reads.link_graph import IndexGraph, restore_position
from daecore.server.reads.link_walks import (
    Expanded,
    Link,
    SnapshotRetired,
    Step,
    WalkRequest,
    read_instant,
)
from daecore.server.reads.links import (
    LinkAccess,
    LinkReadError,
    index_generation,
    link_snapshot,
    reader_graph,
)
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor

INSPECTION_LINKS = 32
INSPECTION_CHARS = 8_000
INSPECTION_EXAMINED = 512
INSPECTION_CURSOR = 'inspect_links'
# An item's own links both ways. The co-citation shortcut, structure and correction history are walks' business.
_LISTED = ('cites_out', 'links_out', 'passage_links_out', 'cites_in', 'links_in')
_ROW_DETAIL = ('owner', 'note_id', 'status', 'moved_to', 'path', 'form', 'written', 'match', 'path_case_fallback', 'reason',
               'outside', 'names_pending')


@read_budget()
def inspect_links(reference: str, *, cursor: str | None, searcher, store, access: LinkAccess) -> dict[str, Any]:
    """One page of every link around one item: outgoing ones in text order, then incoming ones in source order.

    A cursor binds the item, the reader's access and the index generation. An id that names nothing raises the
    evidence identity error inspection raises."""
    try:
        page = decode_cursor(cursor, kind=INSPECTION_CURSOR, frozen_time=True)
    except PageError as exc:
        raise LinkReadError(exc.code, str(exc), field=exc.field) from exc
    view = _LinkView(reference, page, searcher, store, access)
    try:
        try:
            return view.read()
        except SnapshotRetired:
            return view.read()  # A second change in a row is the caller's to wait out.
    except SnapshotRetired:
        raise LinkReadError(
            'retrieval_changed', 'the index kept changing while the links were read; retry', retryable=True,
        ) from None
    except ReadBudgetExceeded:
        raise LinkReadError('read_incomplete', 'the read deadline was reached; retry this page', retryable=True) from None


@dataclass(frozen=True, slots=True)
class _LinkView:
    """One request for the links around an item: the item as asked, its decoded cursor and what its reader sees."""

    reference: str
    page: dict[str, Any] | None
    searcher: Any
    store: Any
    access: LinkAccess

    def read(self) -> dict[str, Any]:
        """The page, read in its own pair of snapshots."""
        with link_snapshot(self.searcher, self.store, self.access) as (conn, snapshot):
            observed = self.access.at_snapshot(snapshot)
            state = digest([observed.epoch, index_generation(self.searcher)])
            self._require('state', state, 'cursor_stale',
                          'workspace access, consent or the index changed; restart without a cursor')
            graph = reader_graph(conn, snapshot, WalkRequest(self.reference, workspaces=self.access.workspaces), observed)
            # Retired memory is a visible root as well.
            exact = graph.resolve_reference(self.reference, memory_available=self.store is not None, current=False)
            request = digest(['inspect_links', exact, list(self.access.workspaces)])
            self._require('request', request, 'invalid_cursor',
                          'the cursor belongs to another item or workspaces; restart without it')
            item, kind = graph.root(exact)
            page = _LinkPage(graph, item, kind)
            after = page.fill(self._start())
            shown = graph.describe(item, kind)
        unchecked = any(row.get('names_pending') for row in page.rows)
        return {'of': shown, 'items': page.rows, 'continuation': self._continuation(request, state, after),
                **({'notices': [tool_notice('files_unchecked')]} if unchecked else {})}

    def _require(self, part: str, value: str, code: str, message: str) -> None:
        """Refuse a cursor whose ``part`` no longer matches this read."""
        if self.page is not None and self.page[part] != value:
            raise LinkReadError(code, message)

    def _start(self) -> tuple[int, Any]:
        """The phase this page begins in, and how far into it."""
        if self.page is None:
            return 0, None
        index, resume = self.page['after']
        return int(index), json.loads(resume)

    def _continuation(self, request: str, state: str, after: tuple[int, Any] | None) -> str | None:
        if after is None:
            return None
        return encode_cursor(request, state, [str(after[0]), json.dumps(after[1])], kind=INSPECTION_CURSOR,
                             now=self.page['now'] if self.page is not None else read_instant())


class _LinkPage:
    """The rows one page lists around an item, in the graph's order. The first always fits, whatever its size."""

    def __init__(self, graph: IndexGraph, item: str, kind: str) -> None:
        self._graph, self._item, self._kind = graph, item, kind
        self.rows: list[dict[str, Any]] = []
        self._examined = 0
        self._chars = 2  # The items array's brackets count too.

    def fill(self, start: tuple[int, Any]) -> tuple[int, Any] | None:
        """List links from ``start`` until the page is full: where the next page starts, or None when none is left."""
        first, resume = start
        phases = [phase for phase in self._graph.phases(self._item, self._kind) if phase in _LISTED]
        resume = restore_position(resume) if first < len(phases) else None
        for index in range(first, len(phases)):
            finished, resume = self._list(phases[index], resume)
            if not finished:
                return index, resume
        return None

    def _list(self, phase: str, resume: Any) -> tuple[bool, Any]:
        """Whether the page took every link of ``phase`` after ``resume``, and where in it the page stopped."""
        while (room := min(INSPECTION_EXAMINED - self._examined, INSPECTION_LINKS - len(self.rows))) > 0:
            expanded = self._graph.expand(self._item, self._kind, phase, resume, examine=room)
            if resume is not None and expanded == Expanded((), 0, resume):
                raise RuntimeError(f'the link view made no progress listing {self._item}')
            self._examined += expanded.examined
            for step in expanded.steps:
                if step.link is not None and not self._add(_row(self._graph, self._item, step)):
                    return False, resume
                resume = step.position
            resume = expanded.resume
            if resume is None:
                return True, None
        return False, resume

    def _add(self, row: dict[str, Any]) -> bool:
        """Hold ``row``, or say that it opens the next page."""
        size = len(json.dumps(row, ensure_ascii=False)) + (2 if self.rows else 0)
        full = len(self.rows) >= INSPECTION_LINKS or self._chars + size > INSPECTION_CHARS
        if self.rows and full:
            return False
        self.rows.append(row)
        self._chars += size
        return True


def _row(graph: IndexGraph, item: str, step: Step) -> dict[str, Any]:
    link, direction = step.link, step.side_from(item)
    row = {'kind': link.kind, 'direction': direction, 'item': step.followed_item(item) or None,
           **{key: link.detail[key] for key in _ROW_DETAIL if link.detail.get(key) is not None}}
    if link.kind == 'cites':
        _add_citation_facts(row, link, direction)
    if step.skipped == 'pending':
        row['pending'] = True
    if (repair := graph.repair_for(link)) is not None:
        row['repair'] = repair
    return _bounded_row(row)


def _add_citation_facts(row: dict[str, Any], link: Link, direction: str) -> None:
    if direction == 'out' and link.detail.get('edge'):
        # The citation's own id, so one read prepares its repair.
        row['edge_id'] = link.detail['edge']
    if 'status' not in row:
        # A citation of what the reader may not see reads as nothing more.
        row.update(status='unresolved', reason='not available here')


def _bounded_row(row: dict[str, Any]) -> dict[str, Any]:
    """Keep a link's identity and verdict; only its written preview may shrink."""
    budget = INSPECTION_CHARS - 2
    if len(json.dumps(row, ensure_ascii=False)) <= budget:
        return row
    written = row.get('written')
    if written is not None:
        row.update(written='', written_truncated=True, written_length=len(written))
    remaining = budget - len(json.dumps(row, ensure_ascii=False))
    if written is None or remaining < 0:
        raise LinkReadError('link_too_large', 'link metadata exceeds the inspection page budget')
    row['written'] = _json_prefix(written, remaining)
    return row


def _json_prefix(text: str, limit: int) -> str:
    """The longest start of ``text`` that takes at most ``limit`` characters in JSON, where one can take several."""
    low, high = 0, min(len(text), limit)
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(text[:middle], ensure_ascii=False)) - 2 <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low]


__all__ = ['INSPECTION_CHARS', 'INSPECTION_LINKS', 'inspect_links']
