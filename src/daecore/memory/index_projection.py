"""Project memory records into the hybrid retrieval index.

Written and imported memories retrieve through the same dense+lexical stack
as corpus docs: each live record gets one row in the chunks table, keyed by
the record's own typed reference, embedded at write time through the drainer's post-flush
hook — never on the agent's call path. The store stays the source of truth;
the index is a projection, re-derived in full after every corpus rebuild and
incrementally upserted by the outbox hook in steady state.

This retires the lexical zero-overlap gate as the memory recall mechanism: a
semantic match phrased with disjoint vocabulary can now surface through the
dense lane. The lexical scorer remains only as the fallback when the index
carries no memory rows (fresh install, no daemon, isolated test stores).
"""
from __future__ import annotations

import dataclasses
import time
from bisect import bisect_right
from collections.abc import Collection, Iterator
from itertools import batched, islice
from typing import Any

from daecore.documents.links import WrittenLink, written_links
from daecore.documents.text import normalize_document_text
from daecore.memory.records.contracts import ANNOTATIONS_KEY
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import (
    SOURCE_ID_KEY,
    mirrored_header_length,
    recorded_time,
)
from daecore.memory.records.schema import MemoryRecord
from daecore.storage.index import (
    chunk_projection,
    vector_encoding,
)
from daecore.storage.index.schema import (
    memory_projection_identity,
)
from daecore.time_utils import format_time, sortable_time

# Increment when canonical memory records project to materially different
# retrieval rows under otherwise identical record and model artifacts.
# Recall returns stay out of the projection: they live in the store's
# delivery records, and the index carries no relevance-adjacent state.
PROJECTION_CONTRACT_VERSION = 6


def record_to_chunk(record: MemoryRecord) -> dict[str, Any]:
    """Build one current-schema retrieval row for a memory revision.

    The row is a pure function of the record, so a readback can compare a
    stored projection with the canonical record field by field.
    """

    identity = memory_projection_identity(
        memory_id=record.id,
        correction_revision_identity=str(record.correction_revision_identity),
        content=record.content,
    )
    return {
        'qrel_target_id': identity.qrel_target_id,
        'source_uid': identity.source_uid,
        'revision_occurrence_id': identity.revision_occurrence_id,
        'content_revision_id': identity.content_revision_id,
        'content_blob_id': identity.content_blob_id,
        'atom_identity': identity.atom_identity,
        'passage_content_hash': identity.passage_content_hash,
        'memory_id': record.id,
        'correction_revision_identity': record.correction_revision_identity,
        'content': record.content,
        'header_length': mirrored_header_length(record),
        'source': 'memory',
        'source_path': f'memory://{record.id}',
        'section_path': None,
        'title': None,
        'type': 'memory',
        'metadata': None,
        'workspace_id': record.workspace_id,
        'origin': record.origin.value,
        'origin_subtype': record.origin_subtype,
        'corpus_state': None,
        'invalid_at': format_time(record.invalid_at) if record.invalid_at else None,
        'corpus_date': None,
        'updated_at': sortable_time(recorded_time(record.origin, record.created_at, record.metadata)[0]),
    }


def _stored_links(text: str) -> tuple[WrittenLink, ...]:
    """The written links of memory or note text, their spans in its stored bytes.

    Links are found in the text with its line endings normalized, as a
    document's are; the carriage returns and byte-order mark normalization
    drops are added back to every offset.
    """
    found = written_links(normalize_document_text(text), markdown_text=True, id_mentions=True)
    if not found:
        return found
    dropped = _dropped_offsets(text)
    if not dropped:
        return found

    def stored(offset: int) -> int:
        return offset + bisect_right(dropped, offset)

    return tuple(
        dataclasses.replace(link, start=stored(link.start), end=stored(link.end - 1) + 1)
        for link in found
    )


def _dropped_offsets(text: str) -> list[int]:
    """Where normalization drops bytes of ``text``, as offsets in the normalized bytes."""
    if '\r\n' not in text and not text.startswith('\ufeff'):
        return []
    raw = text.encode('utf-8')
    dropped = [offset for offset, byte in enumerate(raw) if byte == 0x0D and raw[offset + 1:offset + 2] == b'\n']
    if raw.startswith(b'\xef\xbb\xbf'):
        dropped = [0, 1, 2, *dropped]
    # Locate removals in normalized bytes, not the raw byte coordinates.
    # Every earlier removal shifts the position of the next one; a BOM
    # contributes three removals at normalized offset zero.
    return [position - before for before, position in enumerate(dropped)]


def _link_texts(record: MemoryRecord) -> tuple[tuple[str, str, str], ...]:
    """Owned body and every active local note: owner, revision and text.

    An imported body's links belong to its mirrored document.
    """
    notes = (record.metadata or {}).get(ANNOTATIONS_KEY) or ()
    return (
        *((('body', str(record.correction_revision_identity), record.content),)
          if record.origin is not Origin.IMPORTED else ()),
        *((str(note['note_id']), str(note['revision']), str(note['content'])) for note in notes),
    )


def memory_link_owners(record: MemoryRecord) -> tuple[tuple[str, str, tuple[WrittenLink, ...]], ...]:
    """Each link owner of the record with its revision and the links written in it."""
    return tuple((owner, revision, _stored_links(text)) for owner, revision, text in _link_texts(record))


def saved_links(record: MemoryRecord, owners: Collection[str]) -> Iterator[tuple[str, WrittenLink]]:
    """``(owner, link)`` for each link the saved text of ``owners`` writes,
    parsed as projecting the record would: for text the index does not hold.
    Only the named owners' text is parsed."""
    for owner, _revision, text in _link_texts(record):
        if owner in owners:
            yield from ((owner, link) for link in _stored_links(text))


def link_revisions(record: MemoryRecord) -> dict[str, str]:
    """The revision each link owner of the record has now."""
    return {owner: revision for owner, revision, _text in _link_texts(record)}


def document_citations(record: MemoryRecord) -> tuple[tuple[str, dict[str, Any]], ...]:
    """The citations of documents the record's body makes, each with its
    owner, ``body``. A citation of owned memory binds that memory's revision
    and has no document to judge."""
    from daecore.memory.records.citations import cites_document, record_citations

    return tuple((owner, entry) for owner, entry in record_citations(record) if cites_document(entry))


def current_memory_link_owners(conn, record: MemoryRecord) -> dict[str, bool]:
    """Current body and note order, with whether each revision is projected."""
    from daecore.storage.index.memory_links import matching_memory_link_owners

    revisions = link_revisions(record)
    ready = matching_memory_link_owners(conn, record.id, revisions)
    return {owner: owner in ready for owner in revisions}


def current_memory_link_page(conn, record: MemoryRecord, *, after: tuple[int, int] | None, limit: int):
    """Bounded links in body/note order; a None link marks a pending owner.

    Resume after (owner position, link ordinal). Current empty owners do not
    consume a link allowance. At most limit + 1 link rows are hydrated across
    all owners, and a missing revision contributes one pending entry.
    """
    return _link_page(_projected_links(conn, record, after=after, allowance=limit + 1), limit)


def _link_page(entries, limit: int):
    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    found = tuple(islice(entries, limit + 1))
    return found[:limit], found[limit - 1][0] if len(found) > limit else None


def _projected_links(conn, record: MemoryRecord, *, after: tuple[int, int] | None, allowance: int):
    from daecore.storage.index.memory_links import read_memory_links

    first, delivered = after or (0, -1)
    owners = enumerate(current_memory_link_owners(conn, record).items())
    for position, (owner, ready) in islice(owners, first, None):
        entries = [((position, -1), owner, None)]
        if ready:
            links = read_memory_links(
                conn, record.id, owner, after=delivered if position == first else -1, limit=allowance)
            entries = [((position, link.ordinal), owner, link) for link in links]
        found = _undelivered(entries, after)
        yield from found
        allowance -= len(found)
        if allowance <= 0:
            return


def _retained_links(record: MemoryRecord, *, after: tuple[int, int] | None):
    for position, (owner, _revision, links) in enumerate(memory_link_owners(record)):
        yield from _undelivered([((position, link.ordinal), owner, link) for link in links], after)


def _undelivered(entries: list, after: tuple[int, int] | None) -> list:
    return entries if after is None else [entry for entry in entries if entry[0] > after]


def memory_link_page(conn, record: MemoryRecord, *, after=None, limit=64):
    """Read current projected links or a retired record's retained text.

    Retired records intentionally have no projection. Their body and notes
    use the same parser, owner order and positions as projected current text.
    """
    if record.is_current:
        return current_memory_link_page(conn, record, after=after, limit=limit)
    return _link_page(_retained_links(record, after=after), limit)


def citing_scope(record: MemoryRecord) -> str | None:
    """The import source an imported memory belongs to, None for owned memory:
    only readers who may see that source walk its links and citations."""
    if record.origin is not Origin.IMPORTED:
        return None
    return (record.metadata or {}).get(SOURCE_ID_KEY)


def project_record(
    conn,
    record: MemoryRecord,
    embedding: bytes | list[float] | None,
    *,
    consent: dict | None = None,
    citation_roots=None,
) -> int:
    """Upsert one record's index row, its written links and the statuses of
    the documents it cites. Caller owns the transaction/commit.

    Returns 0 when the record is skipped.
    """
    if not record.is_current:
        remove_record(conn, record.id)
        return 0
    from daecore.memory.consent import imported_record_is_eligible

    if not imported_record_is_eligible(record, consent):
        remove_record(conn, record.id)
        return 0
    now = int(time.time())
    written = chunk_projection.upsert_memory_chunk(
        conn,
        chunk=record_to_chunk(record),
        embedding=embedding,
        now_epoch=now,
    )
    _project_links(conn, record, roots=citation_roots)
    return written


def project_links(conn, record: MemoryRecord, *, consent: dict | None = None, citation_roots=None) -> None:
    """Refresh a projected record's written links and cited statuses after its
    citations or notes changed while its text, and so its index row and
    vector, did not. Advances the links revision its readers walk, since its
    citations of memory have no row to compare. A record not projected yet
    waits for its own publication, which writes both; one no longer eligible
    waits for its removal. Caller owns the transaction.
    """
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.storage.index.link_revisions import links_changed, links_key

    if not record.is_current or not imported_record_is_eligible(record, consent):
        return
    projected = conn.execute(
        'SELECT 1 FROM chunks WHERE id = ?', (chunk_projection.memory_chunk_id(record.id),),
    ).fetchone()
    if projected is None:
        return
    _project_links(conn, record, roots=citation_roots)
    links_changed(conn, links_key(citing_scope(record)))


def _project_links(conn, record: MemoryRecord, *, roots=None) -> None:
    """Local written links and cited document statuses beside the index row."""
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.storage.index.citation_reading import write_citation_statuses
    from daecore.storage.index.memory_links import write_memory_links

    write_memory_links(conn, record.id, memory_link_owners(record), citing_scope=citing_scope(record))
    citations = document_citations(record)
    if citations and roots is None:
        roots = workspace_roots()
    write_citation_statuses(
        conn, record.id, citations, citing_scope=citing_scope(record), roots=roots,
    )


def remove_record(conn, memory_id: str) -> bool:
    """Remove a record's index row (forgotten/expired records), its written
    links, its cited documents' statuses, and a mirrored record's place in its
    file's document."""
    from daecore.storage.index.citation_reading import delete_citation_statuses
    from daecore.storage.index.memory_links import delete_memory_links

    removed = chunk_projection.delete_memory_chunk(conn, memory_id)
    delete_memory_links(conn, memory_id)
    delete_citation_statuses(conn, memory_id)
    if memory_id.startswith('imp_'):
        from daecore.storage.index.document_writers import remove_document_member

        # A member must be in search, so it leaves its file's document now; a
        # document left with no member goes with it.
        remove_document_member(conn, memory_id)
    return removed


# The release check imports this name inside older installed releases, so its name, place and arguments stay.
def _projection_matches(
    record: MemoryRecord, row: dict | None, links: dict[str, str], statuses: dict, *, dimensions: int, citation_roots: dict, require_direction=False,
) -> bool:
    from daecore.storage.index.citation_reading import citation_status_keys

    if row is None or row['id'] != chunk_projection.memory_chunk_id(record.id):
        return False
    if links != link_revisions(record) or statuses != citation_status_keys(document_citations(record), roots=citation_roots):
        return False
    if not is_usable_vector(row.get('_embedding'), dimensions, require_direction=require_direction):
        return False
    return all(row.get(field) == value for field, value in record_to_chunk(record).items())


def is_usable_vector(vector: bytes | None, dimensions: int, *, require_direction=False) -> bool:
    """Whether stored vector bytes have the right size and hold only finite numbers."""
    import numpy as np

    from daecore.storage.index.vector_encoding import encoded_vector_size

    if vector is None or len(vector) != encoded_vector_size(dimensions):
        return False
    decoded = vector_encoding.unpack_embedding(vector)
    return bool(np.isfinite(decoded).all() and (not require_direction or np.any(decoded)))


def projection_windows(records):
    """Bound both catalog row count and the transient UTF-8 payloads for long memories."""
    from daecore.storage.index.payloads import BATCH_ROWS, STAGING_BYTES

    window = []
    text_bytes = 0
    for record in records:
        # Four bytes per character bounds UTF-8 without encoding the text a second time.
        size = 4 * len(record.content)
        if window and (len(window) == BATCH_ROWS or text_bytes + size > STAGING_BYTES):
            yield window
            window = []
            text_bytes = 0
        window.append(record)
        text_bytes += size
    if window:
        yield window


def project_selected(conn, records, *, embedder, citation_roots, on_embed=None, on_projected=None):
    """Project the selected stream in catalog windows without draining other obligations."""
    projected = 0
    if on_projected:
        on_projected(projected)
    for window in projection_windows(records):
        _project_window(conn, window, embedder, citation_roots, on_embed)
        projected += len(window)
        if on_projected:
            on_projected(projected)
    return projected


def _project_window(conn, records, embedder, citation_roots, on_embed):
    from daecore.storage.index.search_atoms import memory_payload_window

    consent, current = _searchable(records)
    texts = dict.fromkeys(record.content for record in current)
    vectors = _missing_vectors(conn, texts, embedder, on_embed)
    with memory_payload_window(conn, texts, vectors):
        for record in current:
            project_record(conn, record, vectors.get(record.content), consent=consent, citation_roots=citation_roots)
    kept = {record.id for record in current}
    for record in records:
        if record.id not in kept:
            remove_record(conn, record.id)


def _searchable(records) -> tuple[dict | None, list[MemoryRecord]]:
    """The records search may hold, with the consent that decided it; none is read for owned memory alone."""
    from daecore.memory.consent import consent_state, imported_record_is_eligible

    consent = consent_state() if any(record.origin is Origin.IMPORTED for record in records) else None
    return consent, [record for record in records if record.is_current and imported_record_is_eligible(record, consent)]


def _missing_vectors(conn, texts, embedder, on_embed) -> dict[str, bytes]:
    """Embed the texts search holds no vector for."""
    from daecore.storage.index.search_atoms import embedded_texts

    reused = embedded_texts(conn, texts)
    missing = [text for text in texts if text not in reused]
    vectors: dict[str, bytes] = {}
    if missing and on_embed:
        on_embed(0, len(missing))
    for batch in batched(missing, 64):
        embedded = embedder.session().embed(list(batch), batch_size=len(batch), parallel=None)
        for text, vector in zip(batch, embedded, strict=True):
            vectors[text] = vector_encoding.pack_embedding(vector)
            if on_embed:
                on_embed(len(vectors), len(missing))
    return vectors


__all__ = [
    'citing_scope',
    'document_citations',
    'project_links',
    'project_record',
    'project_selected',
    'record_to_chunk',
    'remove_record',
    'saved_links',
]
