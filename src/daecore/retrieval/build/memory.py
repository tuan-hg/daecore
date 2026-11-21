"""Bounded projection of canonical memory records into a candidate index."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import chain

from daecore.memory.index_projection import (
    citing_scope,
    document_citations,
    memory_link_owners,
    projection_windows,
    record_to_chunk,
)
from daecore.storage.index import chunk_projection, connections, errors, vector_encoding
from daecore.storage.index.citation_reading import clear_citation_statuses, write_citation_statuses
from daecore.storage.index.document_writers import clear_mirrored_documents
from daecore.storage.index.memory_links import clear_memory_links, write_memory_links
from daecore.storage.index.search_atoms import (
    chunk_vector_relation,
    exact_text_digest,
    memory_payload_window,
)


@dataclass(frozen=True)
class MemoryProjectionMetrics:
    projected: int
    reused: int
    embedded: int
    degraded: bool = False
    error_type: str | None = None


class MemoryProjectionCleanupError(RuntimeError):
    """Raised when stale candidate memory rows cannot be removed safely."""


def _serving_embeddings(serving, records) -> dict[str, tuple[str, bytes]]:
    if serving is None or not records:
        return {}
    ids = [record.id for record in records]
    placeholders = ",".join("?" for _ in ids)
    try:
        relation = chunk_vector_relation(serving, for_reuse=True)
        rows = serving.execute(
            "SELECT chunks.memory_id, chunks.content_ref, v.embedding_ref "
            f"FROM chunks JOIN {relation} v ON v.rowid = chunks.rowid "
            "WHERE chunks.memory_id IN (" + placeholders + ")",
            ids,
        ).fetchall()
        from daecore.storage.index.payloads import payloads, read_texts

        rows = [row for row in rows if row[0] is not None and row[2] is not None]
        texts = read_texts(serving, (row[1] for row in rows))
        vectors = payloads(serving).read(row[2] for row in rows)
        return {str(row[0]): (text, vector) for row, text, vector in zip(rows, texts, vectors, strict=True)}
    except (errors.SchemaMismatchError, ValueError):
        return {}
    except Exception as exc:
        if connections.is_database_error(exc):
            return {}
        raise


def _projectable(records, *, consent):
    from daecore.memory.policy import record_is_consented

    return [record for record in records
            if record.is_current and record_is_consented(record, consent)]


def _candidate_embeddings(conn, texts) -> dict[str, bytes]:
    """Reuse this build's exact-text vectors without retaining earlier windows."""
    from daecore.storage.index.payloads import payloads

    by_digest = {exact_text_digest(text): text for text in texts}
    if not by_digest:
        return {}
    placeholders = ','.join('?' for _ in by_digest)
    rows = conn.execute(
        'SELECT a.text_sha256_bytes, v.embedding_ref FROM search_atoms a '
        'JOIN vec_chunks v ON v.rowid=a.atom_id '
        f'WHERE a.text_sha256_bytes IN ({placeholders})', list(by_digest),
    ).fetchall()
    vectors = payloads(conn).read(row[1] for row in rows)
    return {by_digest[row[0]]: vector for row, vector in zip(rows, vectors, strict=True)}


def _next_projected_memory_window(conn, *, batch_size: int):
    return conn.execute(
        "SELECT rowid FROM chunks "
        "WHERE memory_id IS NOT NULL ORDER BY rowid LIMIT ?",
        (batch_size,),
    ).fetchall()


def _delete_projected_memory_rows(conn, *, batch_size: int) -> None:
    if batch_size < 1:
        raise ValueError("memory deletion batch size must be positive")
    while True:
        rows = _next_projected_memory_window(conn, batch_size=batch_size)
        if not rows:
            return
        for row in rows:
            conn.execute("DELETE FROM chunks WHERE rowid = ?", (row[0],))


def clear_projected_memory_rows(conn, *, batch_size: int = 256) -> None:
    """Durably remove every projected memory row, with the mirrored documents
    that hold them, the links memories write and the statuses of the documents
    they cite, or raise a typed blocker."""
    try:
        conn.execute("BEGIN")
        _delete_projected_memory_rows(conn, batch_size=batch_size)
        clear_citation_statuses(conn)
        clear_mirrored_documents(conn)
        clear_memory_links(conn)
        conn.commit()
    except BaseException as cleanup_error:
        conn.rollback()
        raise MemoryProjectionCleanupError(
            "failed memory projection could not clear stale candidate rows"
        ) from cleanup_error


def project_memory_records(
    conn,
    *,
    serving,
    record_batches,
    embedder,
    embedder_factory=None,
    embed_batch_size: int,
    citation_roots=None,
    delete_batch_size: int = 256,
    now_epoch: int,
    files=None,
    on_progress: Callable[[MemoryProjectionMetrics], None] | None = None,
) -> MemoryProjectionMetrics:
    """Replace memory rows using bounded record windows and packed vectors.

    The whole projection is one transaction. A failed or interrupted pass
    therefore leaves no partial memory surface in a publishable candidate.
    ``files``, the canonical store's database, publishes each imported file
    whole once every memory is in, as the daemon does one file at a time.
    """
    projected = 0
    from daecore.memory.citation_upkeep import workspace_roots

    if citation_roots is None:
        citation_roots = workspace_roots()
    reused = 0
    embedded = 0

    def report() -> None:
        if on_progress is not None:
            try:
                on_progress(MemoryProjectionMetrics(projected, reused, embedded))
            except Exception:  # noqa: BLE001 - display failure must not abort data work
                pass

    conn.execute("BEGIN")
    try:
        from daecore.memory.consent import consent_state

        consent = consent_state()
        _delete_projected_memory_rows(conn, batch_size=delete_batch_size)
        # The statuses go first, so removing the documents judges none again.
        clear_citation_statuses(conn)
        clear_mirrored_documents(conn)
        clear_memory_links(conn)

        for batch in chain.from_iterable(map(projection_windows, record_batches)):
            live = _projectable(batch, consent=consent)
            if not live:
                continue
            cached = _serving_embeddings(serving, live)
            vectors: dict[str, bytes] = {}
            for record in live:
                item = cached.get(record.id)
                if item is not None and item[0] == record.content:
                    vectors[record.content] = item[1]
            texts = dict.fromkeys(record.content for record in live)
            vectors.update(_candidate_embeddings(conn, texts))
            misses = [text for text in texts if text not in vectors]
            if misses:
                if embedder is None:
                    if embedder_factory is None:
                        raise RuntimeError(
                            "memory projection requires an embedder for uncached records"
                        )
                    embedder = embedder_factory()
                iterator = embedder.embed(
                    misses,
                    batch_size=embed_batch_size,
                    parallel=None,
                )
                for text, vector in zip(misses, iterator, strict=True):
                    vectors[text] = vector_encoding.pack_embedding(vector)
                    embedded += 1
                    if embedded % 32 == 0:
                        report()
            reused += len(live) - len(misses)
            with memory_payload_window(conn, texts, vectors):
                for record in live:
                    chunk_projection.upsert_memory_chunk(
                        conn,
                        chunk=record_to_chunk(record),
                        embedding=vectors[record.content],
                        now_epoch=now_epoch,
                    )
                    write_memory_links(conn, record.id, memory_link_owners(record), citing_scope=citing_scope(record), fresh=True)
                    # A citation of a note file this pass writes later is judged
                    # again when that file's document is written.
                    write_citation_statuses(
                        conn, record.id, document_citations(record), citing_scope=citing_scope(record), fresh=True,
                        roots=citation_roots,
                    )
                    projected += 1
            report()
        if files is not None:
            from daecore.memory.mirrored_documents import publish_imported_files

            publish_imported_files(conn, files)
        conn.commit()
    except BaseException:
        conn.rollback()
        # A resumed candidate may contain an older, complete projection. Do
        # not let fail-soft projection restore and publish that stale view.
        # Corpus retrieval remains valid with zero projected memory rows.
        clear_projected_memory_rows(conn, batch_size=delete_batch_size)
        raise
    return MemoryProjectionMetrics(
        projected=projected,
        reused=reused,
        embedded=embedded,
    )


__all__ = [
    "MemoryProjectionCleanupError",
    "MemoryProjectionMetrics",
    "clear_projected_memory_rows",
    "project_memory_records",
]
