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
import hashlib
import json
import time
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterator
from typing import Any

from daecore.classifier.inputs import input_digest, memory_input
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
    connections,
    metadata,
    model_policy,
    profiles,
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
        'classifier_input_digest': input_digest(memory_input(record.content)),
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
    if not found or ('\r\n' not in text and not text.startswith('\ufeff')):
        return found
    raw = text.encode('utf-8')
    dropped = [
        offset for offset, byte in enumerate(raw)
        if (byte == 0x0D and raw[offset + 1:offset + 2] == b'\n')
    ]
    if raw.startswith(b'\xef\xbb\xbf'):
        dropped = [0, 1, 2, *dropped]
    # Locate removals in normalized bytes, not the raw byte coordinates.
    # Every earlier removal shifts the position of the next one; a BOM
    # contributes three removals at normalized offset zero.
    dropped = [position - before for before, position in enumerate(dropped)]

    def stored(offset: int) -> int:
        return offset + bisect_right(dropped, offset)

    return tuple(
        dataclasses.replace(link, start=stored(link.start), end=stored(link.end - 1) + 1)
        for link in found
    )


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
    from daecore.storage.index.memory_links import read_memory_links

    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    found = []
    for position, (owner, ready) in enumerate(current_memory_link_owners(conn, record).items()):
        if after is not None and position < after[0]:
            continue
        ordinal = after[1] if after is not None and position == after[0] else -1
        if not ready:
            if after is None or position > after[0]:
                found.append(((position, -1), owner, None))
        else:
            found.extend(((position, link.ordinal), owner, link) for link in read_memory_links(
                conn, record.id, owner, after=ordinal, limit=limit + 1 - len(found),
            ))
        if len(found) > limit:
            break
    return tuple(found[:limit]), found[limit - 1][0] if len(found) > limit else None


def memory_link_page(conn, record: MemoryRecord, *, after=None, limit=64):
    """Read current projected links or a retired record's retained text.

    Retired records intentionally have no projection. Their body and notes
    use the same parser, owner order and positions as projected current text.
    """
    if record.is_current:
        return current_memory_link_page(conn, record, after=after, limit=limit)
    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    found = []
    for position, (owner, _revision, links) in enumerate(memory_link_owners(record)):
        for link in links:
            key = (position, link.ordinal)
            if after is None or key > after:
                found.append((key, owner, link))
                if len(found) > limit:
                    return tuple(found[:limit]), found[limit - 1][0]
    return tuple(found), None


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


def project_links(conn, record: MemoryRecord, *, consent: dict | None = None, citation_roots=None) -> bool:
    """Refresh a projected record's written links and cited statuses after its
    citations or notes changed while its text, and so its index row and
    vector, did not. Advances the links revision its readers walk, since its
    citations of memory have no row to compare. A record not projected yet
    waits for its own publication, which writes both; one no longer eligible
    waits for its removal. Caller owns the transaction.

    Returns False when the record is skipped.
    """
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.storage.index.link_revisions import links_changed, links_key

    if not record.is_current or not imported_record_is_eligible(record, consent):
        return False
    projected = conn.execute(
        'SELECT 1 FROM chunks WHERE id = ?', (chunk_projection.memory_chunk_id(record.id),),
    ).fetchone()
    if projected is None:
        return False
    _project_links(conn, record, roots=citation_roots)
    links_changed(conn, links_key(citing_scope(record)))
    return True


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


def _projection_matches(
    record: MemoryRecord, row: dict | None, links: dict[str, str], statuses: dict, *, dimensions: int, citation_roots: dict, require_direction=False,
) -> bool:
    from daecore.storage.index.citation_reading import citation_status_keys
    from daecore.storage.index.vector_encoding import encoded_vector_size

    if row is None or row['id'] != chunk_projection.memory_chunk_id(record.id):
        return False
    if links != link_revisions(record) or statuses != citation_status_keys(document_citations(record), roots=citation_roots):
        return False
    vector = row.get('_embedding')
    if vector is None or len(vector) != encoded_vector_size(dimensions):
        return False
    import numpy as np

    decoded = vector_encoding.unpack_embedding(vector)
    if not np.isfinite(decoded).all() or (require_direction and not np.any(decoded)):
        return False
    expected = record_to_chunk(record)
    for field, value in expected.items():
        actual = row.get(field)
        if field == 'metadata' and actual is not None:
            try:
                actual = json.loads(actual)
            except (ValueError, TypeError):
                return False
        if actual != value:
            return False
    return True


def _read_projection_rows(conn, identities=None):
    from daecore.storage.index.citation_reading import read_citation_status_keys
    from daecore.storage.index.memory_links import read_memory_link_revisions
    from daecore.storage.index.payloads import hydrate_text_rows, payloads

    condition = 'IS NOT NULL' if identities is None else 'IN (SELECT value FROM json_each(?))'
    args = () if identities is None else (json.dumps(identities),)
    rows = hydrate_text_rows(conn, conn.execute(
        'SELECT chunks.*, v.embedding_ref AS _embedding_ref FROM chunks '
        'LEFT JOIN chunk_search_atoms a ON a.chunk_id=chunks.id '
        'LEFT JOIN vec_chunks v ON v.rowid=a.atom_id WHERE chunks.memory_id ' + condition, args,
    ).fetchall())
    present = [row for row in rows if row['_embedding_ref'] is not None]
    vectors = payloads(conn).read(row['_embedding_ref'] for row in present)
    for row in rows:
        row['_embedding'] = None
    for row, vector in zip(present, vectors, strict=True):
        row['_embedding'] = vector
    indexed = {row['memory_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise RuntimeError('memory projection contains duplicate canonical identities')
    return indexed, read_memory_link_revisions(conn, identities), read_citation_status_keys(conn, identities)


def require_projection_profile(conn, config, dimensions):
    from daecore.inference.model.registry import embed_model_fingerprint
    from daecore.inference.profile import embed_compat_mismatch

    profiles.verify_schema(conn, embed_dim=dimensions, embedder_model=config.embedder_model)
    if (metadata.get_meta(conn, 'embedder_fingerprint') != embed_model_fingerprint(config.embedder_model)
            or embed_compat_mismatch(conn) is not None):
        raise RuntimeError('memory projection requires a compatible rebuilt index')


def project_linked_citations(conn, records, scopes, roots, digest, *, verify=False):
    from daecore.sqlite_identity import row_digest
    from daecore.storage.index.citation_reading import linked_citation_statuses

    holders = [(r.id, citing_scope(r), document_citations(r)) for r in records if r.is_current]
    rows = linked_citation_statuses(conn, holders, scopes=scopes, roots=roots, verify=verify)
    for row in sorted(rows, key=lambda r: (r[2], r[0])):
        digest.update(row_digest(row))


def verify_projection_absent(conn, identities):
    """Prove an erased, held or no longer eligible memory has no searchable projection."""
    indexed, links, statuses = _read_projection_rows(conn, list(identities))
    if indexed or links or statuses:
        raise RuntimeError('a withdrawn memory remains in the candidate')


def verify_selected_projection(conn, records, *, dimensions, citation_roots):
    """Verify served payloads and links for precisely this batch, including retired absences."""
    from daecore.documents.resolution import LinkSource, link_keys
    from daecore.storage.index.citation_reading import judged_statuses, read_judged_statuses
    from daecore.storage.index.memory_links import read_selected_links

    ids = [record.id for record in records]
    indexed, links, statuses = _read_projection_rows(conn, ids)
    searchable = {row[0] for row in conn.execute(
        'SELECT c.memory_id FROM chunks c JOIN chunk_search_atoms a ON a.chunk_id=c.id '
        'JOIN lexical_documents l ON l.atom_id=a.atom_id JOIN vec_codes v ON v.rowid=a.atom_id '
        'WHERE c.memory_id IN (SELECT value FROM json_each(?))', (json.dumps(ids),))}
    if searchable != {record.id for record in records if record.is_current}:
        raise RuntimeError('the served projection is missing a search entry or serves a retired memory')
    written, indexed_keys = read_selected_links(conn, ids)
    expected_keys = set()
    projected_citations = read_judged_statuses(conn, ids)
    expected_citations = set()
    for record in records:
        identity = record.id
        if not record.is_current:
            if identity in indexed or identity in links or identity in statuses:
                raise RuntimeError(f'a retired memory is still projected: {identity}')
            continue
        if not _projection_matches(record, indexed.get(identity), links.get(identity, {}), statuses.get(identity, {}),
                                   dimensions=dimensions, citation_roots=citation_roots, require_direction=True):
            raise RuntimeError(f'the served projection differs for {identity}')
        for owner, _, expected in memory_link_owners(record):
            expected_keys.update((key, identity, owner, link.ordinal) for link in expected
                                 for key in link_keys(link, LinkSource()))
            if tuple(written.pop((identity, owner), ())) != expected:
                raise RuntimeError(f'the served written links differ for {identity}')
        expected_citations.update(judged_statuses(conn, identity, document_citations(record),
                                                   citing_scope=citing_scope(record), roots=citation_roots))
    if written or indexed_keys != expected_keys or projected_citations != expected_citations:
        raise RuntimeError('the served links or citation judgements differ from the added memories')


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
    from itertools import batched

    from daecore.memory.consent import consent_state, imported_record_is_eligible
    from daecore.storage.index.search_atoms import embedded_texts, memory_payload_window

    consent = consent_state() if any(record.origin is Origin.IMPORTED for record in records) else None
    current = []
    withdrawn = []
    for record in records:
        if record.is_current and imported_record_is_eligible(record, consent):
            current.append(record)
        else:
            withdrawn.append(record.id)
    texts = dict.fromkeys(record.content for record in current)
    reused = embedded_texts(conn, texts)
    missing = [text for text in texts if text not in reused]
    vectors = {}
    if missing:
        if on_embed:
            on_embed(0, len(missing))
        for batch in batched(missing, 64):
            embedded = embedder.session().embed(list(batch), batch_size=len(batch), parallel=None)
            for text, vector in zip(batch, embedded, strict=True):
                vectors[text] = vector_encoding.pack_embedding(vector)
                if on_embed:
                    on_embed(len(vectors), len(missing))
    with memory_payload_window(conn, texts, vectors):
        for record in current:
            project_record(conn, record, vectors.get(record.content), consent=consent, citation_roots=citation_roots)
    for memory_id in withdrawn:
        remove_record(conn, memory_id)


def converge_projection(
    config, store, *, fence, embed_fn: Callable[[list[str]], Any],
    on_progress: Callable[[int], None] | None = None,
) -> dict:
    """Finish and verify canonical memory projection under a containing fence.

    The existing outbox owns replay and acknowledgement. This explicit update
    pass can retry previously capped work once the environment has changed;
    a stalled or failing obligation stops convergence rather than pretending
    an empty completed-work count means success. Reuse vectors only under
    unchanged embedding identity and content.
    """
    from daecore.memory.consent import consent_state, imported_record_is_eligible
    from daecore.memory.mirrored_documents import publish_queued_file
    from daecore.memory.projection_outbox import IndexQueryWithdrawalJournal, OutboxDrainer
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect
    from daecore.storage.index.generations import generation_lease, index_exists

    if current_operation_context() is not fence.operation_context:
        raise RuntimeError('projection convergence requires its active containing fence')
    fence.operation_context.require(Authority.CANONICAL_STORE, Effect.MUTATE)
    fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
    records = [] if store is None else store.list_records(include_inactive=True)
    consent = consent_state()
    expected = {record.id: record for record in records if record.is_current and imported_record_is_eligible(record, consent)}
    dimensions = model_policy.infer_embed_dim(config.embedder_model)
    if not index_exists(config.index_path):
        if expected or (store is not None and store.database.pending_projection(limit=1)):
            raise RuntimeError('memory projection requires a serving index')
        return {'memory_records': 0, 'completed_obligations': 0, 'vector_sha256': hashlib.sha256(b'').hexdigest()}

    def read_rows():
        with generation_lease(config.index_path):
            conn = connections.open_db_readonly(config.index_path, allow_wal=True)
            try:
                from daecore.storage.index.lexical import require_coverage

                require_projection_profile(conn, config, dimensions)
                require_coverage(conn)
                return _read_projection_rows(conn)
            finally:
                conn.close()
    indexed, links, statuses = read_rows()
    projected_ids = indexed.keys() | links.keys() | statuses.keys()
    if store is None:
        if projected_ids:
            raise RuntimeError('projected memories exist but their canonical store is absent')
        from daecore.paths import store_presence

        def prove_no_links(_result_ids):
            if store_presence()[0] != 'absent':
                raise RuntimeError('canonical store absence was not proven during query withdrawal')

        withdrawals = IndexQueryWithdrawalJournal(config.index_path)
        completed = 0
        while pending := withdrawals.pending():
            for item in pending:
                if not withdrawals.apply(item, prove_no_links):
                    raise RuntimeError('corpus query withdrawal did not converge')
                completed += 1
        return {'memory_records': 0, 'completed_obligations': completed, 'vector_sha256': hashlib.sha256(b'').hexdigest()}
    from daecore.memory.citation_upkeep import workspace_roots

    citation_roots = workspace_roots(store=store)
    for record_id, record in expected.items():
        if not _projection_matches(
            record, indexed.get(record_id), links.get(record_id, {}), statuses.get(record_id, {}),
            dimensions=dimensions, citation_roots=citation_roots,
        ):
            store.database.enqueue_projection(record_id)
    for record_id in projected_ids - expected.keys():
        store.database.enqueue_projection(record_id, 'delete')

    def project(record):
        if not record.is_current or not imported_record_is_eligible(record, consent):
            remove(record.id)
            return
        from daecore.storage.index.vector_encoding import encoded_vector_size

        prior = indexed.get(record.id)
        vector = None
        if prior is not None and prior['content'] == record.content:
            candidate = prior.get('_embedding')
            if candidate is not None and len(candidate) == encoded_vector_size(dimensions):
                import numpy as np

                if np.isfinite(vector_encoding.unpack_embedding(candidate)).all():
                    vector = candidate
        if vector is None:
            vectors = iter(embed_fn([record.content]))
            vector = next(vectors)
            if next(vectors, None) is not None:
                raise RuntimeError('embedder returned more vectors than requested')
        with generation_lease(config.index_path):
            conn = connections.open_db(config.index_path)
            try:
                project_record(conn, record, vector, consent=consent, citation_roots=citation_roots)
                conn.commit()
            finally:
                conn.close()

    def remove(record_id):
        with generation_lease(config.index_path):
            conn = connections.open_db(config.index_path)
            try:
                remove_record(conn, record_id)
                conn.commit()
            finally:
                conn.close()

    def refresh_links(record):
        with generation_lease(config.index_path):
            conn = connections.open_db(config.index_path)
            try:
                project_links(conn, record, consent=consent, citation_roots=citation_roots)
                conn.commit()
            finally:
                conn.close()

    withdrawals = IndexQueryWithdrawalJournal(config.index_path)
    drainer = OutboxDrainer(
        store.database, project=project, remove=remove,
        withdrawal_journal=withdrawals, withdraw_results=store.database.commit_query_result_link_removal,
        project_links=refresh_links,
        publish_file=lambda publication, database: publish_queued_file(config.index_path, database, publication),
    )

    # One cutoff for the whole update: a file it cannot read is tried once, then waits for the daemon's next try,
    # so it never fails the update or keeps it running.
    started = time.time()

    def files_due():
        return store.database.pending_file_publications(due_at=started)

    # Every file publishes again, so a document the index lost without a queued publication is repaired too.
    store.database.queue_every_file_publication()
    completed = 0
    while store.database.pending_projection(limit=1) or files_due() or withdrawals.pending(limit=1):
        due = {item.seq for item in files_due()}
        step = drainer.drain_once(max_attempts=None, files_due_at=started)
        completed += step
        if on_progress is not None and step:
            try:
                on_progress(completed)
            except Exception:  # noqa: BLE001 - a display error cannot abort recovery
                pass
        # A pass that only paused files it could not read left them no longer due, which is progress too.
        if step == 0 and {item.seq for item in files_due()} == due:
            pending = store.database.pending_projection(limit=1) or files_due()
            detail = pending[0].last_error if pending else 'query withdrawal remains pending'
            raise RuntimeError(f'memory projection did not converge: {detail or "no progress"}')
    # Read the canonical rows back independently rather than treating a
    # projector callback's input as proof of the final store. This full scan
    # belongs to offline update verification.
    expected = {
        record.id: record for record in store.list_records(include_inactive=True)
        if record.is_current and imported_record_is_eligible(record, consent)
    }
    observed, observed_links, observed_statuses = read_rows()
    if (
        observed.keys() != expected.keys()
        or (observed_links.keys() | observed_statuses.keys()) - expected.keys()
        or any(
            not _projection_matches(
                record, observed.get(record_id), observed_links.get(record_id, {}),
                observed_statuses.get(record_id, {}), dimensions=dimensions, citation_roots=citation_roots,
            )
            for record_id, record in expected.items()
        )
    ):
        raise RuntimeError('memory projection readback differs from the canonical population')
    digest = hashlib.sha256()
    for record_id, row in sorted(observed.items()):
        digest.update(record_id.encode('utf-8') + b'\0' + row['_embedding'])
    return {'memory_records': len(expected), 'completed_obligations': completed, 'vector_sha256': digest.hexdigest()}


__all__ = [
    'citing_scope',
    'converge_projection',
    'document_citations',
    'project_links',
    'project_record',
    'project_selected',
    'verify_selected_projection',
    'record_to_chunk',
    'require_projection_profile',
    'remove_record',
    'saved_links',
]
