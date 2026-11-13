"""The links report of a count: a population's citations by status and its written links by what each
resolves to, read in batches before a deadline."""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing
from itertools import batched
from typing import Any

from daecore.link_contract import CITATION_STATUSES, LINK_RESOLUTIONS, public_owner
from daecore.storage.index.memory_links import current_link_owner_sql

from .link_rows import LinkRow, citation_condition, written_resolution

_CHUNK = 500
_DEADLINE_EVERY = 256


class LinkCountDeadline(Exception):
    """The link counts passed the aggregate's deadline."""


def _chunks(values: Sequence[Any]):
    for start in range(0, len(values), _CHUNK):
        yield values[start:start + _CHUNK]


def citation_rows(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], retired: Collection[str] = frozenset(), clock=time.monotonic,
) -> Iterator[LinkRow]:
    """The citations ``memory_ids`` make, each with its condition as this
    reader sees it, read in batches; ``retired`` names those of them that are
    retired. Raises :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.memory.citation_lookup import read_assertions
    from daecore.memory.citation_upkeep import citation_record_reader
    from daecore.memory.policy import canonical_selection_sql
    from daecore.storage.index.citation_reading import IndexCitationView

    for chunk in _chunks(list(memory_ids)):
        if clock() >= deadline:
            raise LinkCountDeadline
        with closing(read_assertions(store_conn, chunk, selection=canonical_selection_sql(consent))) as assertions:
            for rows in batched(assertions, _CHUNK):
                batch = list(rows)
                view = IndexCitationView(index_conn, scopes, roots=roots)
                view.prefetch([entry for _reference, _owner, entry in batch])
                record_for = citation_record_reader(store_conn, consent, references=[
                    str(entry['target_id']) for _reference, _owner, entry in batch
                    if str(entry['target_id']).startswith(('mem_', 'imp_'))
                ])
                for reference, owner, entry in batch:
                    if clock() >= deadline:
                        raise LinkCountDeadline
                    yield LinkRow('cites', 'out', str(reference), None, owner=owner, status=citation_condition(
                        entry, view, record_for, holder_current=reference not in retired))


def citation_counts(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], retired: Collection[str] = frozenset(), clock=time.monotonic,
) -> dict[str, Any]:
    """The citations ``memory_ids`` make, by status as this reader sees it.
    ``pending`` counts a current memory's document citations the index has
    not judged yet. Raises :class:`LinkCountDeadline` past ``deadline``."""
    statuses = dict.fromkeys(CITATION_STATUSES, 0)
    for row in citation_rows(store_conn, index_conn, memory_ids, scopes=scopes, consent=consent,
                             deadline=deadline, roots=roots, retired=retired, clock=clock):
        statuses[row.status] += 1
    return statuses


def _written_links(index_conn, memory_ids: Sequence[str], sources: Mapping[str, Any]) -> Iterator[tuple]:
    """``(writer, owner, source, link)`` for each link the memories' text and the files of ``sources`` write."""
    from daecore.storage.index.document_reads import document_links_of

    for chunk in _chunks(list(memory_ids)):
        yield from _indexed_memory_links(index_conn, chunk)
        yield from _saved_memory_links(index_conn, chunk)
    for chunk in _chunks(sorted(sources)):
        with closing(document_links_of(index_conn, chunk)) as links:
            for doc_id, link in links:
                yield doc_id, 'document', sources[doc_id], link


def _indexed_memory_links(index_conn, memory_ids: Sequence[str]) -> Iterator[tuple]:
    """The links of the memories' text that the index holds at its present revision."""
    from daecore.documents.resolution import LinkSource
    from daecore.storage.index.document_reads import link_from_row

    with closing(index_conn.execute(
        'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
        'l.target_kind, l.target, l.fragment, l.section, l.memory_id, l.owner FROM memory_links l '
        'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
        'JOIN canonical_memory.records rec ON rec.id = l.memory_id '
        f'WHERE l.memory_id IN (SELECT value FROM json_each(?)) AND {current_link_owner_sql()} '
        'ORDER BY l.memory_id, l.owner, l.ordinal', (json.dumps(memory_ids),),
    )) as rows:
        for row in rows:
            yield str(row[11]), str(row[12]), LinkSource(), link_from_row(row[:11])


def _saved_memory_links(index_conn, memory_ids: Sequence[str]) -> Iterator[tuple]:
    """The links of the memories' text that the index does not hold yet, parsed from the saved text."""
    from daecore.documents.resolution import LinkSource
    from daecore.memory.index_projection import saved_links
    from daecore.memory.records.schema import MemoryRecord
    from daecore.storage.index.memory_links import read_unindexed_link_owners

    with closing(read_unindexed_link_owners(index_conn, memory_ids)) as unindexed:
        for memory_id, payload, owners in unindexed:
            for owner, link in saved_links(MemoryRecord.from_dict(json.loads(payload)), owners):
                yield memory_id, owner, LinkSource(), link


def written_rows(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    consent: Mapping | None = None, degradations: list[str] | None = None,
) -> Iterator[LinkRow]:
    """The written links of visible ``memory_ids``, current or retired, and of
    ``files`` (workspace, path), each with what it resolves to for this
    reader. A memory's links come from the index where it holds the memory's
    text at its present revision and from the saved text otherwise. Forms
    that are not links, such as unqualified prose paths, are left out. Raises
    :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource
    from daecore.memory.policy import indexed_memory_selection
    from daecore.storage.index.link_view import IndexLinkView

    view = IndexLinkView(index_conn, selected, roots=roots, imports=imports,
                         memory_selection=indexed_memory_selection(dict(consent or {}), current=True),
                         memory_targets=indexed_memory_selection(dict(consent or {}), current=False))
    sources = {document_id(workspace, path): LinkSource(workspace, path) for workspace, path in files}
    if clock() >= deadline:
        raise LinkCountDeadline
    with closing(_written_links(index_conn, memory_ids, sources)) as links:
        for seen, (writer, owner, source, link) in enumerate(links, 1):
            if seen % _DEADLINE_EVERY == 0 and clock() >= deadline:
                raise LinkCountDeadline
            resolution = view.resolve(link, source)
            reached = written_resolution(resolution)
            if reached is not None:
                word, note = public_owner(owner)
                yield LinkRow(link.relationship, 'out', writer, resolution.target,
                              owner=word, note_id=note, resolution=reached, written=link.written,
                              target_file=resolution.document.id if resolution.document is not None else None)
    if clock() >= deadline:
        raise LinkCountDeadline
    if view.names_pending and degradations is not None:
        degradations.append('files_unchecked')


def written_link_counts(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    consent: Mapping | None = None, degradations: list[str] | None = None,
) -> dict[str, int]:
    """The written links of visible ``memory_ids`` and of ``files`` (workspace,
    path) by what each resolves to for this reader, in the words of
    ``LINK_RESOLUTIONS``. Forms that are not links, such as unqualified prose
    paths, are not counted. Raises :class:`LinkCountDeadline` past
    ``deadline``."""
    counts = dict.fromkeys(LINK_RESOLUTIONS, 0)
    for row in written_rows(index_conn, memory_ids=memory_ids, files=files, selected=selected, imports=imports,
                            roots=roots, deadline=deadline, clock=clock, consent=consent, degradations=degradations):
        counts[row.resolution] += 1
    return counts
