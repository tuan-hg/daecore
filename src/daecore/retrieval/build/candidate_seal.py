"""The seal of a finished candidate: its receipt, and the proof that the candidate still holds what it names."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from itertools import chain

from daecore.chunk_identity import canonical_json, sha256_text
from daecore.digests import is_sha256
from daecore.retrieval.build.state import (
    FINALIZED_BUILD_RECEIPT_META,
    HANDOFF_BUILDING,
    HANDOFF_COMPLETE,
    HANDOFF_HANDED_OVER,
    HANDOFF_SEALED,
    BuildStateIntegrityError,
    corpus_membership,
    membership,
    read_build_manifest,
    read_ledger_handoff,
    read_stage,
    vector_membership,
    verify_stage_membership,
)
from daecore.storage.index import file_ledger
from daecore.storage.index.document_reads import document_payload_membership
from daecore.storage.index.document_schema import document_integrity_faults
from daecore.storage.index.schema import CHUNK_COLUMNS


@dataclass(frozen=True)
class FinalizedBuildReceipt:
    """Compact proof retained only across a pre-publication failure."""

    build_id: str
    semantic_contract_sha256: str
    source_revision_sha256: str
    started_at: str
    rows_count: int
    rows_sha256: str
    vectors_count: int
    vectors_sha256: str
    ledger_count: int
    ledger_sha256: str
    handoff_sha256: str

    @property
    def canonical_json(self) -> str:
        return canonical_json(asdict(self))


def read_finalized_build_receipt(
    conn: sqlite3.Connection,
) -> FinalizedBuildReceipt | None:
    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key = ?",
        (FINALIZED_BUILD_RECEIPT_META,),
    ).fetchone()
    return None if row is None else _parse_finalized_build_receipt(str(row[0]))


def _parse_finalized_build_receipt(raw: str) -> FinalizedBuildReceipt:
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError(
            "finalized build receipt is not valid JSON"
        ) from exc
    names = [field.name for field in fields(FinalizedBuildReceipt)]
    if not isinstance(payload, dict) or payload.keys() != set(names):
        raise BuildStateIntegrityError("finalized build receipt has an invalid schema")
    try:
        receipt = FinalizedBuildReceipt(**{
            name: (int if name.endswith("_count") else str)(payload[name]) for name in names})
    except (TypeError, ValueError) as exc:
        raise BuildStateIntegrityError("finalized build receipt is malformed") from exc
    _require_sound_receipt(receipt)
    return receipt


def _require_sound_receipt(receipt: FinalizedBuildReceipt) -> None:
    if not receipt.build_id or not receipt.started_at:
        raise BuildStateIntegrityError("finalized build receipt has empty identity fields")
    values = asdict(receipt)
    if any(value < 0 for name, value in values.items() if name.endswith("_count")):
        raise BuildStateIntegrityError("finalized build receipt has negative counts")
    if not all(is_sha256(value) for name, value in values.items() if name.endswith("_sha256")):
        raise BuildStateIntegrityError("finalized build receipt has a malformed hash")


def clear_finalized_build_receipt(conn: sqlite3.Connection) -> None:
    conn.execute(
        "DELETE FROM daecore_meta WHERE key = ?",
        (FINALIZED_BUILD_RECEIPT_META,),
    )


def _chunk_payload_membership(
    conn: sqlite3.Connection, table: str, prefix: str, predicate: str,
) -> Iterable[str]:
    columns = ", ".join(CHUNK_COLUMNS)
    rows = conn.execute(f"SELECT {columns} FROM {table} {predicate} ORDER BY id")
    for row in rows:
        # Digest bytes are bound as their hex form, the identity a row
        # exposes and the one the JSON payload can carry.
        payload = json.dumps(
            [value.hex() if isinstance(value, bytes) else value
             for value in (row[column] for column in CHUNK_COLUMNS)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        yield f"{prefix}:{row['id']}\x00{payload}"


def _corpus_payload_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return ordered row identities bound to every persisted column value."""

    return chain(
        _chunk_payload_membership(conn, "chunks", "chunk", "WHERE memory_id IS NULL"),
        document_payload_membership(conn),
    )


def corpus_payload_sha256(conn: sqlite3.Connection) -> str:
    """A digest of the corpus passages and documents with every value they store: what a proof that reads the
    candidate's documents relied on."""
    return membership(_corpus_payload_membership(conn))[1]


def _vector_payload_membership(conn: sqlite3.Connection) -> Iterable[str]:
    """Return ordered vector identities bound to the exact shared payload bytes."""

    for row in conn.execute(
        "SELECT c.id, v.embedding_ref FROM chunks c "
        "JOIN chunk_search_atoms r ON r.chunk_id=c.id "
        "JOIN vec_chunks v ON v.rowid=r.atom_id "
        "WHERE c.memory_id IS NULL ORDER BY c.id"
    ):
        digest = bytes(row[1]).hex()
        yield f"{row[0]}\x00{digest}"


def verify_search_integrity(conn: sqlite3.Connection) -> None:
    """Refuse a candidate whose passages, documents and keywords do not belong together."""
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.lexical import verify_integrity
    from daecore.storage.index.search_atoms import search_integrity_faults

    if faults := search_integrity_faults(conn):
        raise BuildStateIntegrityError(f'candidate search ownership is inconsistent: {", ".join(faults)}')
    if faults := document_integrity_faults(conn):
        raise BuildStateIntegrityError(f'candidate source documents are inconsistent: {", ".join(faults)}')
    try:
        verify_integrity(conn)
    except SchemaMismatchError as exc:
        raise BuildStateIntegrityError("candidate keyword payload does not match candidate rows") from exc


def _verify_stored_data(conn: sqlite3.Connection) -> None:
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import verify_payloads

    try:
        verify_payloads(conn)
    except SchemaMismatchError as exc:
        raise BuildStateIntegrityError('candidate shared retrieval data does not match its references') from exc


def verify_finalized_build_receipt(
    conn: sqlite3.Connection,
    receipt: FinalizedBuildReceipt,
) -> None:
    """Prove that a candidate this run did not just seal still holds what its receipt names, and that it is whole."""
    rows_count, rows_sha256 = membership(
        _corpus_payload_membership(conn)
    )
    vectors_count, vectors_sha256 = membership(
        _vector_payload_membership(conn)
    )
    if (rows_count, rows_sha256) != (receipt.rows_count, receipt.rows_sha256):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate corpus rows"
        )
    if (vectors_count, vectors_sha256) != (
        receipt.vectors_count,
        receipt.vectors_sha256,
    ):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate vectors"
        )
    if membership(file_ledger.membership(conn)) != (receipt.ledger_count, receipt.ledger_sha256):
        raise BuildStateIntegrityError(
            "finalized build receipt does not match candidate file ledger"
        )
    _verify_handoff(conn, receipt)
    verify_search_integrity(conn)
    _verify_stored_data(conn)


def finalize_build_state(conn: sqlite3.Connection) -> None:
    """Replace private checkpoint tables with one compact completion receipt."""
    missing = [
        stage
        for stage in ("rows", "embed")
        if read_stage(conn, stage) is None
    ]
    if missing:
        raise BuildStateIntegrityError(
            f"candidate cannot finalize before stages complete: {missing}"
        )
    manifest = read_build_manifest(conn)
    rows = read_stage(conn, "rows")
    vectors = read_stage(conn, "embed")
    assert rows is not None and vectors is not None
    verify_stage_membership(
        conn,
        stage="rows",
        actual_item_ids=corpus_membership(conn),
    )
    verify_stage_membership(
        conn,
        stage="embed",
        actual_item_ids=vector_membership(conn),
    )
    verify_stage_membership(conn, stage="ledger", actual_item_ids=file_ledger.membership(conn))
    rows_count, rows_sha256 = membership(
        _corpus_payload_membership(conn)
    )
    vectors_count, vectors_sha256 = membership(
        _vector_payload_membership(conn)
    )
    ledger_count, ledger_sha256 = membership(file_ledger.membership(conn))
    from daecore.storage.index.lexical import prepare_commit

    prepare_commit(conn)
    # The stored texts, vectors and keyword pages are read in full only once, at the switch.
    verify_search_integrity(conn)
    receipt = FinalizedBuildReceipt(
        build_id=manifest.build_id,
        semantic_contract_sha256=manifest.semantic_contract_sha256,
        source_revision_sha256=manifest.source_revision_sha256,
        started_at=manifest.started_at,
        rows_count=rows_count,
        rows_sha256=rows_sha256,
        vectors_count=vectors_count,
        vectors_sha256=vectors_sha256,
        ledger_count=ledger_count,
        ledger_sha256=ledger_sha256,
        handoff_sha256=_seal_handoff(conn),
    )
    conn.execute(
        "INSERT INTO daecore_meta(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (FINALIZED_BUILD_RECEIPT_META, receipt.canonical_json),
    )
    for table in (
        "build_stages",
        "build_ledger",
        "build_ledger_copied",
        "build_manifest",
    ):
        conn.execute(f"DROP TABLE {table}")


def _seal_handoff(conn: sqlite3.Connection) -> str:
    """Seal a ledger build's handoff with its basis and the ledger as it stands, and return the digest its receipt
    binds. The basis is copied from the build record, which finalization drops."""
    handoff = read_ledger_handoff(conn)
    if handoff is None or handoff.phase != HANDOFF_BUILDING:
        raise BuildStateIntegrityError('a ledger build cannot finalize without the handoff it began')
    conn.execute('UPDATE build_handoff SET basis_json = (SELECT basis_json FROM build_ledger WHERE singleton = 1), '
                 'phase = ?, operations_sha256 = ? WHERE singleton = 1',
                 (HANDOFF_SEALED, file_ledger.contents_sha256(conn)))
    return handoff.sealed_sha256


def _verify_handoff(conn: sqlite3.Connection, receipt: FinalizedBuildReceipt) -> None:
    handoff = read_ledger_handoff(conn)
    if handoff is None or handoff.basis_json is None:
        raise BuildStateIntegrityError('finalized build receipt does not match candidate handoff')
    if (handoff.sealed_sha256, sha256_text(handoff.basis_json)) != (receipt.handoff_sha256, receipt.source_revision_sha256):
        raise BuildStateIntegrityError('finalized build receipt does not match candidate handoff')
    if handoff.operations_sha256 != file_ledger.contents_sha256(conn):
        raise BuildStateIntegrityError("candidate file ledger's operational state does not match its handoff")


def complete_ledger_handoff(conn: sqlite3.Connection) -> None:
    """Mark the publication of a served generation's handoff complete and drop its receipt: from the switch on,
    writers change its ledger and nothing checks the seal again. Caller owns the transaction."""
    conn.execute('UPDATE build_handoff SET phase = ? WHERE singleton = 1 AND phase = ?',
                 (HANDOFF_COMPLETE, HANDOFF_HANDED_OVER))
    if conn.execute('SELECT changes()').fetchone()[0] != 1:
        raise BuildStateIntegrityError('only a handed-over generation completes its publication')
    clear_finalized_build_receipt(conn)


__all__ = ['FinalizedBuildReceipt',
           'clear_finalized_build_receipt',
           'complete_ledger_handoff',
           'corpus_payload_sha256',
           'finalize_build_state',
           'read_finalized_build_receipt',
           'verify_finalized_build_receipt',
           'verify_search_integrity']
