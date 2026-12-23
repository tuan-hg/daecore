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
from daecore.storage.index.search_atoms import memory_payload_window, vectors_for_texts


@dataclass(frozen=True)
class MemoryProjectionMetrics:
    projected: int
    reused: int
    embedded: int
    degraded: bool = False
    error_type: str | None = None


class MemoryProjectionCleanupError(RuntimeError):
    """Raised when stale candidate memory rows cannot be removed safely."""


def _lent_vectors(serving, texts) -> dict[str, bytes]:
    """What the index before this build holds. Where it cannot be read, the model embeds the texts again."""
    try:
        return vectors_for_texts(serving, texts, lending=True)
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


def _clear(conn, *, batch_size: int) -> None:
    _delete_projected_memory_rows(conn, batch_size=batch_size)
    # The statuses go first, so removing the documents judges none again.
    clear_citation_statuses(conn)
    clear_mirrored_documents(conn)
    clear_memory_links(conn)


def clear_projected_memory_rows(conn, *, batch_size: int = 256) -> None:
    """Durably remove every projected memory row, with the mirrored documents
    that hold them, the links memories write and the statuses of the documents
    they cite, or raise a typed blocker."""
    try:
        conn.execute("BEGIN")
        _clear(conn, batch_size=batch_size)
        conn.commit()
    except BaseException as cleanup_error:
        conn.rollback()
        raise MemoryProjectionCleanupError(
            "failed memory projection could not clear stale candidate rows"
        ) from cleanup_error


@dataclass
class _Projection:
    """One pass over the memories, inside the caller's transaction."""

    conn: object
    serving: object | None
    embedder: object
    embed_batch_size: int
    citation_roots: dict[str, str]
    now_epoch: int
    on_progress: Callable[[MemoryProjectionMetrics], None] | None
    projected: int = 0
    reused: int = 0
    embedded: int = 0

    def metrics(self) -> MemoryProjectionMetrics:
        return MemoryProjectionMetrics(self.projected, self.reused, self.embedded)

    def report(self) -> None:
        if self.on_progress is None:
            return
        try:
            self.on_progress(self.metrics())
        except Exception:  # noqa: BLE001 - display failure must not abort data work
            pass

    def add(self, records) -> None:
        """Write one window of records with its links and citations. Records with the same text share one vector."""
        texts = dict.fromkeys(record.content for record in records)
        vectors = vectors_for_texts(self.conn, texts, lending=True)
        if self.serving is not None:
            vectors.update(_lent_vectors(self.serving, [text for text in texts if text not in vectors]))
        missing = [text for text in texts if text not in vectors]
        if missing:
            self._embed(missing, vectors)
        self.reused += len(records) - len(missing)
        with memory_payload_window(self.conn, texts, vectors):
            for record in records:
                self._write(record, vectors[record.content])
        self.report()

    def _embed(self, texts: list[str], vectors: dict[str, bytes]) -> None:
        outputs = self.embedder.embed(texts, batch_size=self.embed_batch_size, parallel=None)
        for text, vector in zip(texts, outputs, strict=True):
            vectors[text] = vector_encoding.pack_embedding(vector)
            self.embedded += 1
            if self.embedded % 32 == 0:
                self.report()

    def _write(self, record, vector: bytes) -> None:
        chunk_projection.upsert_memory_chunk(
            self.conn, chunk=record_to_chunk(record), embedding=vector, now_epoch=self.now_epoch)
        scope = citing_scope(record)
        write_memory_links(self.conn, record.id, memory_link_owners(record), citing_scope=scope, fresh=True)
        # A citation of a note file this pass writes later is judged again when that file's document is written.
        write_citation_statuses(
            self.conn, record.id, document_citations(record), citing_scope=scope, fresh=True, roots=self.citation_roots)
        self.projected += 1


def project_memory_records(
    conn,
    *,
    serving,
    record_batches,
    embedder,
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
    from daecore.memory.citation_upkeep import workspace_roots
    from daecore.memory.consent import consent_state

    roots = workspace_roots() if citation_roots is None else citation_roots
    projection = _Projection(conn, serving, embedder, embed_batch_size, roots, now_epoch, on_progress)
    conn.execute("BEGIN")
    try:
        consent = consent_state()
        _clear(conn, batch_size=delete_batch_size)
        for batch in chain.from_iterable(map(projection_windows, record_batches)):
            if live := _projectable(batch, consent=consent):
                projection.add(live)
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
    return projection.metrics()


__all__ = [
    "MemoryProjectionCleanupError",
    "MemoryProjectionMetrics",
    "clear_projected_memory_rows",
    "project_memory_records",
]
