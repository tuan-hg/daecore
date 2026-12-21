"""Continue a recall from a held ranking, rechecking visibility on every read."""
from __future__ import annotations

import math
import secrets
from dataclasses import dataclass, field, replace
from typing import Any

from daecore.retrieval.prefix_selection import MAX_SELECTED
from daecore.server.lifecycle import get_context
from daecore.server.reads.continuations import ContinuationCache, CursorRestart, retained_size
from daecore.server.reads.pagination import PageError, decode_cursor, digest, encode_cursor
from daecore.time_utils import DateSelection

CURSOR_KIND = 'recall'
# What a memory read again keeps from the search that ranked it.
_RANKED_FACTS = ('score', 'score_kind', 'fused_rank', 'hybrid_rank', 'rerank_score', 'search_text_id',
                 'provenance', 'provenance_count', 'usefulness_probability', 'selection_confident')


@dataclass(slots=True)
class RankedTail:
    """The qualifying remainder or the optional close matches, never both."""

    id: str
    request: str
    candidates: list[dict[str, Any]]
    # The selector's and the ranking's own account of the search that ranked them.
    selection: dict[str, Any]
    ranking: dict[str, Any] | None
    dates: DateSelection | None = None
    # What the first reply said about how they were found and ranked, which each later page says again.
    notices: tuple[dict[str, Any], ...] = ()
    used: float = 0.0

    def copy(self) -> RankedTail:
        return replace(self, candidates=list(self.candidates))


@dataclass(slots=True)
class TailPage:
    """Fit the cursor before publishing it. Replaying it never consumes the held results."""

    cursor: str | None
    selected: list[dict[str, Any]] = field(default_factory=list)
    first_rank: int = MAX_SELECTED + 1
    left_out: int = 0
    selection: dict[str, Any] = field(default_factory=dict)
    ranking: dict[str, Any] | None = None
    notices: tuple[dict[str, Any], ...] = ()
    expansion_count: int = 0
    _tail: RankedTail | None = None
    _size: int = 0
    _cache: ContinuationCache | None = None

    def keep(self) -> None:
        if self._tail is not None:
            self._cache.publish(self._tail, previous_page=None, retained_bytes=self._size)


def request_digest(request) -> str:
    """What a cursor is bound to: the question and every argument that shaped its ranking."""
    workspaces = request.workspaces if isinstance(request.workspaces, str) else list(request.workspaces)
    return digest([request.query, request.focus, workspaces,
                   list(request.id_prefix) if request.id_prefix is not None else None,
                   request.recorded_from, request.recorded_to])


def _cursor(tail: RankedTail, position: int, rank: int, now: str) -> str:
    """Name the kept tail, the position in it where the next page starts, and the rank that page shows first."""
    return encode_cursor(tail.request, tail.id, [str(position), str(rank)], kind=CURSOR_KIND, now=now)


def first_page(request, tail: list[dict[str, Any]], *, selection: dict[str, Any], ranking: dict[str, Any] | None,
               cache: ContinuationCache, dates: DateSelection | None = None,
               notices: list[dict[str, Any]] = ()) -> TailPage:
    """Offer a page only when its candidates fit the continuation cache."""
    from daecore.server.reads.link_walks import read_instant

    if not tail:
        return TailPage(None)
    kept = RankedTail(id=secrets.token_hex(16), request=request_digest(request), candidates=list(tail),
                      selection=dict(selection), ranking=ranking, dates=dates,
                      notices=tuple(dict(notice) for notice in notices))
    expansion = len(tail) if tail[0].get('selection_confident') is False else 0
    if expansion:
        kept.selection['status'] = 'low_confidence_best_available'
    size = retained_size(kept)
    if not cache.can_retain(size):
        return TailPage(None)
    rank = selection['depth'] + 1 if expansion else MAX_SELECTED + 1
    return TailPage(_cursor(kept, 0, rank, read_instant()), expansion_count=expansion,
                    _tail=kept, _size=size, _cache=cache)


def next_page(request, cursor: str, *, scope, cache: ContinuationCache) -> TailPage:
    """Skip items that no longer hold in the current scope and count each omission."""
    try:
        payload = decode_cursor(cursor, kind=CURSOR_KIND, frozen_time=True)
    except PageError as exc:
        raise CursorRestart(exc.code, str(exc), field=exc.field) from exc
    if payload['request'] != request_digest(request):
        raise CursorRestart('invalid_cursor', 'the cursor belongs to a different question; ask again without it')
    tail = cache.take(payload['state'])
    if tail is None:
        raise CursorRestart('cursor_expired', 'the ranked results are no longer held; ask the question again '
                            'without the cursor')
    position, rank = (int(value) for value in payload['after'])
    selected, left_out, examined = _still_held(scope, tail.candidates[position:], tail.dates)
    following = position + examined
    return TailPage(
        _cursor(tail, following, rank + len(selected), payload['now']) if following < len(tail.candidates) else None,
        selected=selected, first_rank=rank, left_out=left_out,
        selection=_page_selection(tail.selection, selected), ranking=tail.ranking, notices=tail.notices,
    )


def _page_selection(selection: dict[str, Any], selected: list[dict[str, Any]]) -> dict[str, Any]:
    """The selector's account of one page: its own depth and the mean probability of what it shows."""
    if not selected:
        return {**selection, 'status': 'no_candidates', 'depth': 0, 'calibration_id': None,
                'estimated_precision': None}
    return {**selection, 'depth': len(selected),
            'estimated_precision': math.fsum(item['usefulness_probability'] for item in selected) / len(selected)}


def _still_held(scope, candidates: list[dict[str, Any]], dates):
    """Check only the remaining capacity so no visible candidate is skipped."""
    selected: list[dict[str, Any]] = []
    left_out = examined = 0
    # Each check reads a batch no longer than the page still needs, so a
    # result is examined only when the page has room for it.
    while examined < len(candidates) and len(selected) < MAX_SELECTED:
        batch = candidates[examined:examined + MAX_SELECTED - len(selected)]
        examined += len(batch)
        for fresh in _refresh_batch(scope, batch, dates):
            if fresh is None:
                left_out += 1
            else:
                selected.append(fresh)
    return selected, left_out, examined


def _refresh_batch(scope, batch, dates):
    memories = current_memories([item for item in batch if item['channel'] != 'corpus'])
    chunks = [item['chunk_id'] for item in batch if item['channel'] == 'corpus']
    texts = {row['search_text_id'] for row in memories.values() if row.get('search_text_id')}
    locations = page_locations(scope, chunks, texts, dates)
    for item in batch:
        if item['channel'] == 'corpus':
            chunk = item['chunk_id']
            yield {**item, 'also_in': locations[chunk]} if chunk in locations else None
        else:
            yield _visible_memory(memories.get(item['memory_id']), locations)


def _visible_memory(fresh, locations):
    if fresh is not None and (other := locations.get(fresh.get('search_text_id'))):
        fresh['also_in'] = other
    return fresh


def page_locations(scope, chunk_ids: list[str], memory_texts: set[str], dates):
    """Other files are optional for memories. A passage requires a readable index."""
    if scope is None or not (chunk_ids or memory_texts):
        return {}
    searcher = _page_searcher(scope, chunk_ids)
    if searcher is None:
        return {}
    from daecore.retrieval.selection import ChunkSelection

    readable = ChunkSelection.corpus() & scope.predicate()
    if dates is not None:
        readable &= ChunkSelection.recorded_between(dates)
    with searcher.read_snapshot(workspace_ids=scope.workspace_ids, include_memory=False):
        rows = _location_rows(searcher.conn, readable, chunk_ids, memory_texts)
        reader = searcher.result_rows
        return {key: reader.other_locations(atom, readable, ws, path) for key, atom, ws, path in rows}


def _page_searcher(scope, chunk_ids):
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.server.scoping import WorkspaceRegistryUnavailable

    if scope.reason == 'registry_unreadable':
        if chunk_ids:
            raise WorkspaceRegistryUnavailable()
        return None
    if not scope.workspace_ids:
        return None
    searcher = get_context().query_searcher()
    if searcher is None and chunk_ids:
        raise RetrievalStateChanged('the search index is not available')
    return searcher


def _location_rows(conn, readable, chunk_ids, memory_texts):
    if chunk_ids:
        yield from conn.execute(
            "SELECT c.id, c.atom_id, c.workspace_id, p.source_path FROM search_occurrences c "
            f"JOIN chunks p ON p.id=c.id WHERE {readable.sql} "
            f"AND c.id IN ({','.join('?' * len(chunk_ids))})", (*readable.parameters, *chunk_ids))
    if memory_texts:
        yield from conn.execute(
            'SELECT text_sha256, atom_id, NULL, NULL FROM search_atoms '
            f"WHERE text_sha256_bytes IN ({','.join('?' * len(memory_texts))})",
            tuple(bytes.fromhex(digest) for digest in memory_texts))


def current_memories(candidates: list[dict[str, Any]]):
    """Read current revisions, excluding retired, inaccessible or changed text."""
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import record_is_consented
    from daecore.memory.read_facts import MemoryRead
    from daecore.memory.search import MemorySearchHit
    from daecore.retrieval.context_composer import prepare_memory_context

    if not candidates:
        return {}
    consent = consent_state()
    hits = []
    with get_context().memory_store().database.query_snapshot() as reader:
        read = MemoryRead(reader, admit=lambda record: record_is_consented(record, consent))
        for item in candidates:
            observation = reader.observe_record(item['memory_id'])
            if observation is None or observation.record.content != item['text']:
                continue
            hits.append(MemorySearchHit(
                record=observation.record, memory_revision=observation.memory_revision, score=item['score'],
                reasons=list(item['evidence']['reasons']), read_facts=read.facts(observation, location=True)))

    context = prepare_memory_context(hits=hits)
    ranked = {item['memory_id']: item for item in candidates}
    return {item['memory_id']: {**item, 'channel': 'generated_memory',
                                **{key: ranked[item['memory_id']][key] for key in _RANKED_FACTS
                                   if key in ranked[item['memory_id']]}}
            for item in context['items']}


__all__ = ['CURSOR_KIND', 'RankedTail', 'TailPage', 'current_memories', 'first_page', 'next_page',
           'page_locations', 'request_digest']
