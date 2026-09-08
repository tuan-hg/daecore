"""Bounded, transactional vector stages for an unserved index candidate."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime

from daecore import storage
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    complete_stage,
    read_stage,
    vector_membership,
    verify_stage_membership,
)
from daecore.storage.search_atoms import chunk_vector_relation


@dataclass(frozen=True)
class VectorStageMetrics:
    embedded: int = 0
    reused: int = 0
    bytes_copied: int = 0
    reused_by_id: int = 0
    reused_by_content: int = 0


class BuildCancelled(KeyboardInterrupt):
    """A cooperative build cancellation observed at a durable boundary."""


# Schema-20 predecessor reuse only, until that rollback target is retired.
# Current indexes already contain the exact-text lookup and never run this scan.
# Below this many unresolved chunks, embedding them directly beats building
# the content-digest reuse index, which reads and hashes every serving chunk.
# The digest pass exists for bulk geometry migrations and renames, where the
# unresolved count is large and the scan amortizes.
_CONTENT_REUSE_MIN_REMAINING = 32
# The scan's cost is O(serving), so the absolute floor alone is not enough:
# 33 unresolved chunks against a million-row serving index must not trigger a
# full corpus read+hash. Require the unresolved count to also be a meaningful
# fraction of the serving corpus — the bulk-migration signature — before
# paying the scan.
_CONTENT_REUSE_SERVING_DIVISOR = 100


def _content_digest(content: str) -> bytes:
    """Compact lookup key only; callers must still compare the full text."""
    return hashlib.sha256(content.encode("utf-8")).digest()


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def reuse_serving_vectors(
    candidate,
    serving,
    *,
    batch_size: int = 512,
    checkpoint_cadence=None,
) -> VectorStageMetrics:
    """Reuse the registered embedder's vectors for byte-identical corpus text.

    The caller proves the embedding fingerprint first. Current indexes use
    their existing text lookup, including a rename of just one passage. The
    supported schema-20 predecessor needs its chunk-ID/content scan during
    conversion. Both paths compare full text and preserve packed vector bytes.
    """
    if batch_size < 1:
        raise ValueError("vector-copy batch size must be positive")
    serving_vectors = chunk_vector_relation(serving)
    copied = 0
    bytes_copied = 0
    reused_by_id = 0
    reused_by_content = 0

    def _commit(inserts) -> int:
        nonlocal copied, bytes_copied
        if not inserts:
            return 0
        candidate.execute("BEGIN")
        try:
            written = storage.insert_vector_batch(candidate, inserts)
            candidate.commit()
        except BaseException:
            candidate.rollback()
            raise
        if checkpoint_cadence is not None:
            checkpoint_cadence.after_batch(candidate)
        copied += written
        # vec0 enforces one dimension/type for the entire table. Duplicate
        # occurrences share an entry and must not inflate copied-byte metrics.
        bytes_copied += written * len(inserts[0][1])
        return written

    if serving_vectors == 'chunk_vectors':
        last_atom = 0
        while True:
            pending = candidate.execute(
                'SELECT a.atom_id, a.text_sha256, a.content, c.rowid FROM search_atoms a '
                'JOIN chunks c ON c.id=('
                'SELECT r.chunk_id FROM chunk_search_atoms r JOIN chunks occurrence ON occurrence.id=r.chunk_id '
                'WHERE r.atom_id=a.atom_id AND occurrence.memory_id IS NULL ORDER BY r.chunk_id LIMIT 1) '
                'LEFT JOIN vec_chunks v ON v.rowid=a.atom_id '
                'WHERE a.atom_id>? AND v.rowid IS NULL ORDER BY a.atom_id LIMIT ?',
                (last_atom, batch_size),
            ).fetchall()
            if not pending:
                break
            last_atom = int(pending[-1][0])
            placeholders = ','.join('?' for _ in pending)
            found = serving.execute(
                'SELECT a.text_sha256, a.content, v.embedding FROM search_atoms a '
                'JOIN vec_chunks v ON v.rowid=a.atom_id '
                f'WHERE a.text_sha256 IN ({placeholders}) AND EXISTS ('
                'SELECT 1 FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id '
                'WHERE r.atom_id=a.atom_id AND c.memory_id IS NULL)',
                [row[1] for row in pending],
            ).fetchall()
            by_text = {row[0]: (row[1], bytes(row[2])) for row in found}
            _commit([
                (int(chunk_rowid), by_text[digest][1])
                for _atom_id, digest, content, chunk_rowid in pending
                if digest in by_text and by_text[digest][0] == content
            ])
        return VectorStageMetrics(reused=copied, bytes_copied=bytes_copied, reused_by_content=copied)

    # Fast path for ordinary warm rebuilds.  Content is compared even when the
    # stable identifier matches: an identifier is an index, not proof of bytes.
    last_rowid = 0
    while True:
        pending = candidate.execute(
            "SELECT chunks.rowid, chunks.id, chunks.content FROM chunks "
            "JOIN chunk_search_atoms r ON r.chunk_id=chunks.id "
            "LEFT JOIN vec_chunks v ON v.rowid=r.atom_id "
            "WHERE chunks.rowid > ? AND v.rowid IS NULL "
            "AND chunks.memory_id IS NULL "
            "ORDER BY chunks.rowid LIMIT ?",
            (last_rowid, batch_size),
        ).fetchall()
        if not pending:
            break
        last_rowid = int(pending[-1][0])
        ids = [str(row[1]) for row in pending]
        placeholders = ",".join("?" for _ in ids)
        serving_rows = serving.execute(
            "SELECT chunks.id, chunks.content, chunk_vectors.embedding FROM chunks "
            f"JOIN {serving_vectors} AS chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
            f"WHERE chunks.memory_id IS NULL AND chunks.id IN ({placeholders})",
            ids,
        ).fetchall()
        packed_by_id = {
            str(row[0]): (str(row[1]), bytes(row[2])) for row in serving_rows
        }
        inserts = [
            (int(row[0]), packed_by_id[str(row[1])][1])
            for row in pending
            if str(row[1]) in packed_by_id
            and str(row[2]) == packed_by_id[str(row[1])][0]
        ]
        reused_by_id += _commit(inserts)

    remaining = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks "
            "JOIN chunk_search_atoms r ON r.chunk_id=chunks.id "
            "LEFT JOIN vec_chunks v ON v.rowid=r.atom_id "
            "WHERE chunks.memory_id IS NULL AND v.rowid IS NULL"
        ).fetchone()[0]
    )
    # The content-digest pass below reads and SHA-256-hashes the ENTIRE
    # serving corpus to find reuse for chunks the by-id pass missed. That
    # pays off for bulk renames/moves (many unchanged contents under new
    # identities) but not for an ordinary incremental edit, where the
    # handful of genuinely new chunks are cheaper to embed than a full
    # O(serving) rescan — so gate on BOTH an absolute floor and a fraction
    # of the serving corpus the scan would have to pay for.
    serving_count = int(
        serving.execute(
            "SELECT COUNT(*) FROM chunks "
            f"JOIN {serving_vectors} AS chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
            "WHERE chunks.memory_id IS NULL"
        ).fetchone()[0]
    )
    reuse_threshold = max(
        _CONTENT_REUSE_MIN_REMAINING,
        serving_count // _CONTENT_REUSE_SERVING_DIVISOR,
    )
    if remaining < reuse_threshold:
        return VectorStageMetrics(
            reused=copied,
            bytes_copied=bytes_copied,
            reused_by_id=reused_by_id,
        )

    lookup = "build_serving_vector_content"
    candidate.execute(f"DROP TABLE IF EXISTS temp.{lookup}")
    candidate.execute(
        f"CREATE TEMP TABLE {lookup} ("
        "content_sha256 BLOB NOT NULL, "
        "chunk_rowid INTEGER PRIMARY KEY)"
    )
    candidate.execute(
        f"CREATE INDEX temp.{lookup}_digest ON {lookup}(content_sha256)"
    )
    try:
        # Keep only digest + rowid in the temporary index.  Full text and the
        # packed vector are hydrated one candidate window at a time.
        last_serving_rowid = 0
        while True:
            rows = serving.execute(
                "SELECT chunks.rowid, chunks.content FROM chunks "
                f"JOIN {serving_vectors} AS chunk_vectors ON chunk_vectors.rowid = chunks.rowid "
                "WHERE chunks.rowid > ? AND chunks.memory_id IS NULL "
                "ORDER BY chunks.rowid LIMIT ?",
                (last_serving_rowid, batch_size),
            ).fetchall()
            if not rows:
                break
            last_serving_rowid = int(rows[-1][0])
            candidate.executemany(
                f"INSERT INTO temp.{lookup} (content_sha256, chunk_rowid) "
                "VALUES (?, ?)",
                [(_content_digest(str(row[1])), int(row[0])) for row in rows],
            )
        # The digest lookup is build-private state.  Commit it before vector
        # windows begin so their explicit transactions never inherit an
        # implicit TEMP-table transaction.
        candidate.commit()

        last_candidate_rowid = 0
        while True:
            pending = candidate.execute(
                "SELECT chunks.rowid, chunks.content FROM chunks "
                "JOIN chunk_search_atoms r ON r.chunk_id=chunks.id "
                "LEFT JOIN vec_chunks v ON v.rowid=r.atom_id "
                "WHERE chunks.rowid > ? AND chunks.memory_id IS NULL "
                "AND v.rowid IS NULL "
                "ORDER BY chunks.rowid LIMIT ?",
                (last_candidate_rowid, batch_size),
            ).fetchall()
            if not pending:
                break
            last_candidate_rowid = int(pending[-1][0])
            digests = list({_content_digest(str(row[1])) for row in pending})
            placeholders = ",".join("?" for _ in digests)
            # One representative serving row per digest: the row count (and
            # the placeholder splice below) would otherwise scale with the
            # serving corpus's content-duplication factor, not the window —
            # enough duplicates of one digest and the rowid IN(...) exceeds
            # SQLite's bound-variable limit and aborts the build. Safe
            # because SHA-256 makes digest collisions unreachable and every
            # insert is still guarded by the full-text comparison.
            lookup_rows = candidate.execute(
                f"SELECT content_sha256, MIN(chunk_rowid) FROM temp.{lookup} "
                f"WHERE content_sha256 IN ({placeholders}) "
                f"GROUP BY content_sha256",
                digests,
            ).fetchall()
            serving_rowids = [int(row[1]) for row in lookup_rows]
            if not serving_rowids:
                continue
            rowid_placeholders = ",".join("?" for _ in serving_rowids)
            serving_rows = serving.execute(
                "SELECT chunks.rowid, chunks.content, chunk_vectors.embedding "
                f"FROM chunks JOIN {serving_vectors} AS chunk_vectors "
                "ON chunk_vectors.rowid = chunks.rowid "
                f"WHERE chunks.rowid IN ({rowid_placeholders})",
                serving_rowids,
            ).fetchall()
            digest_by_rowid = {
                int(row[1]): bytes(row[0]) for row in lookup_rows
            }
            by_digest: dict[bytes, list[tuple[str, bytes]]] = {}
            for row in serving_rows:
                digest = digest_by_rowid.get(int(row[0]))
                if digest is None:
                    continue
                by_digest.setdefault(digest, []).append(
                    (str(row[1]), bytes(row[2]))
                )
            inserts = []
            for rowid, content in pending:
                text = str(content)
                exact = next(
                    (
                        packed
                        for serving_text, packed in by_digest.get(
                            _content_digest(text), []
                        )
                        if serving_text == text
                    ),
                    None,
                )
                if exact is not None:
                    inserts.append((int(rowid), exact))
            reused_by_content += _commit(inserts)
    finally:
        candidate.execute(f"DROP TABLE IF EXISTS temp.{lookup}")
        candidate.commit()

    return VectorStageMetrics(
        reused=copied,
        bytes_copied=bytes_copied,
        reused_by_id=reused_by_id,
        reused_by_content=reused_by_content,
    )


_MISSING_VECTOR_ORDER_TABLE = "build_missing_vector_order"


def _prepare_missing_vector_order(candidate) -> int:
    """Materialize a compact, connection-local order for pending vectors.

    Keeping the original ordered SELECT cursor open across model inference would
    pin a read statement while each batch commits. SQLite then refuses the WAL
    checkpoint used to bound repeated work. A TEMP table preserves longest-first
    ordering without retaining chunk text or publishing build-only state.
    """
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")
    candidate.execute(
        f"CREATE TEMP TABLE {_MISSING_VECTOR_ORDER_TABLE} ("
        "sequence INTEGER PRIMARY KEY, "
        "chunk_rowid INTEGER NOT NULL UNIQUE, "
        "chunk_id TEXT NOT NULL, "
        "content_length INTEGER NOT NULL)"
    )
    candidate.execute(
        f"INSERT INTO {_MISSING_VECTOR_ORDER_TABLE} "
        "(chunk_rowid, chunk_id, content_length) "
        "SELECT chunks.rowid, chunks.id, length(a.content) "
        "FROM search_atoms a LEFT JOIN vec_chunks v ON v.rowid=a.atom_id "
        "JOIN chunks ON chunks.id=(SELECT r.chunk_id FROM chunk_search_atoms r "
        "JOIN chunks c ON c.id=r.chunk_id WHERE r.atom_id=a.atom_id "
        "AND c.memory_id IS NULL ORDER BY r.chunk_id LIMIT 1) "
        "WHERE v.rowid IS NULL ORDER BY length(a.content) DESC, a.text_sha256"
    )
    candidate.commit()
    return int(
        candidate.execute(
            f"SELECT COUNT(*) FROM temp.{_MISSING_VECTOR_ORDER_TABLE}"
        ).fetchone()[0]
    )


def _ordered_missing_vectors(
    candidate,
    *,
    after_sequence: int,
    limit: int,
):
    """Return one closed, bounded page from the pending-vector order."""
    if limit < 1:
        raise ValueError("missing-vector page size must be positive")
    rows = candidate.execute(
        f"SELECT sequence, chunk_rowid, chunk_id, content_length "
        f"FROM temp.{_MISSING_VECTOR_ORDER_TABLE} "
        "WHERE sequence > ? ORDER BY sequence LIMIT ?",
        (after_sequence, limit),
    ).fetchall()
    return rows


def _drop_missing_vector_order(candidate) -> None:
    candidate.execute(f"DROP TABLE IF EXISTS temp.{_MISSING_VECTOR_ORDER_TABLE}")


def _hydrate_vector_window(candidate, ordered_rows):
    rowids = [int(row[0]) for row in ordered_rows]
    placeholders = ",".join("?" for _ in rowids)
    content_by_rowid = {
        int(row[0]): str(row[1])
        for row in candidate.execute(
            f"SELECT rowid, content FROM chunks WHERE rowid IN ({placeholders})",
            rowids,
        ).fetchall()
    }
    return [
        (int(row[0]), str(row[1]), content_by_rowid[int(row[0])])
        for row in ordered_rows
    ]


def embed_missing_vectors(
    candidate,
    embedder,
    *,
    batch_size: int,
    checkpoint_cadence=None,
    governor=None,
    on_progress=None,
    cancel_requested=None,
) -> VectorStageMetrics:
    """Embed candidate misses in bounded, independently durable windows."""
    if batch_size < 1:
        raise ValueError("embedding batch size must be positive")
    if read_stage(candidate, "embed") is not None:
        verify_stage_membership(
            candidate,
            stage="embed",
            actual_item_ids=vector_membership(candidate),
            ordered_unique=True,
        )
        return VectorStageMetrics()

    embedded = 0
    pending_count = _prepare_missing_vector_order(candidate)
    if on_progress is not None:
        on_progress(0, pending_count)
    try:
        sequence = 0
        while sequence < pending_count:
            if cancel_requested is not None and cancel_requested():
                raise BuildCancelled("build cancelled; candidate remains resumable")
            effective_batch = batch_size
            if governor is not None:
                effective_batch = max(
                    1,
                    min(batch_size, int(governor.before_batch())),
                )
            ordered_page = _ordered_missing_vectors(
                candidate,
                after_sequence=sequence,
                limit=effective_batch,
            )
            if not ordered_page:
                raise BuildStateIntegrityError(
                    "pending-vector order ended before its recorded item count"
                )
            sequence = int(ordered_page[-1][0])
            ordered_rows = [row[1:] for row in ordered_page]
            window = _hydrate_vector_window(candidate, ordered_rows)
            rowids = [int(row[0]) for row in window]
            texts = [str(row[2]) for row in window]
            outputs = list(
                embedder.embed(texts, batch_size=len(texts), parallel=None)
            )
            if len(outputs) != len(window):
                raise BuildStateIntegrityError(
                    "embedder returned a different number of vectors than inputs"
                )
            packed = [storage.pack_float32(output) for output in outputs]
            candidate.execute("BEGIN")
            try:
                storage.insert_vector_batch(
                    candidate,
                    zip(rowids, packed, strict=True),
                )
                candidate.commit()
            except BaseException:
                candidate.rollback()
                raise
            from daecore.testing.crashpoints import crashpoint

            crashpoint("build-embed-batch-committed")
            if checkpoint_cadence is not None:
                checkpoint_cadence.after_batch(candidate)
            embedded += len(window)
            if on_progress is not None:
                on_progress(embedded, pending_count)
            if cancel_requested is not None and cancel_requested():
                raise BuildCancelled("build cancelled; candidate remains resumable")
    finally:
        _drop_missing_vector_order(candidate)

    chunk_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
        ).fetchone()[0]
    )
    vector_count = int(
        candidate.execute(
            "SELECT COUNT(*) FROM chunks c "
            "JOIN chunk_search_atoms r ON r.chunk_id=c.id "
            "JOIN vec_chunks v ON v.rowid=r.atom_id "
            "WHERE c.memory_id IS NULL"
        ).fetchone()[0]
    )
    if vector_count != chunk_count:
        raise BuildStateIntegrityError(
            "embedding stage ended without one vector per candidate chunk"
        )
    candidate.execute("BEGIN")
    try:
        complete_stage(
            candidate,
            stage="embed",
            item_ids=vector_membership(candidate),
            completed_at=_now(),
            ordered_unique=True,
        )
        candidate.commit()
    except BaseException:
        candidate.rollback()
        raise
    return VectorStageMetrics(embedded=embedded)


__all__ = [
    "BuildCancelled",
    "VectorStageMetrics",
    "_hydrate_vector_window",
    "_ordered_missing_vectors",
    "_prepare_missing_vector_order",
    "embed_missing_vectors",
    "reuse_serving_vectors",
]
