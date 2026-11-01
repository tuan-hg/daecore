from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from daecore.chunking.geometry import HybridChunkGeometry
from daecore.retrieval.build.candidate import CandidateCompatibility, assess_candidate
from daecore.retrieval.build.contract import SourceRevision, SourceSnapshotItem
from daecore.retrieval.build.state import (
    complete_stage,
    corpus_membership,
    finalize_build_state,
    initialize_build_state,
    read_finalized_build_receipt,
    vector_membership,
)
from daecore.storage.index import chunk_projection, connections, vector_encoding
from tests._helpers.build_contract import make_build_semantic_contract
from tests._helpers.chunks import make_chunk, project_chunks, write_source_document


@dataclass(frozen=True)
class _CharacterCounter:
    identity: str = "character-counter-v1"

    @staticmethod
    def count_total(text: str) -> int:
        return len(text)


def _contract():
    return make_build_semantic_contract()


def _revision() -> SourceRevision:
    return SourceRevision.from_items([
        SourceSnapshotItem(
            workspace_id="ws",
            source_name="docs",
            normalized_path="docs/long.md",
            content_sha256="5" * 64,
        )
    ])


def _finalized_candidate(path: Path) -> tuple[str, int]:
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        initialize_build_state(
            conn,
            contract=_contract(),
            source_revision=_revision(),
            build_id="build-1",
            started_at="2026-08-05T00:00:00Z",
        )
        parent = make_chunk(
            '# Long\n\n<a id="kept"></a>\n\n[Other](other.md)\n\n' + "parent content " * 80,
            source="docs",
            source_path="docs/long.md",
            workspace_id="ws",
        )
        project_chunks([parent], source_name="docs")
        projection = HybridChunkGeometry(
            counter=_CharacterCounter(),
            max_total_tokens=100,
        ).project([parent])
        retained = projection.overflow_parents[0]
        chunk_projection.stage_chunk_parent(conn, chunk=retained, now_epoch=1)
        for child in projection.passages:
            chunk_projection.insert_chunk(
                conn,
                chunk=child,
                embedding=[0.0, 0.0, 0.0],
                now_epoch=1,
            )
        write_source_document(
            conn, workspace_id="ws", source_path="docs/long.md", text=parent['content'],
        )
        complete_stage(
            conn,
            stage="rows",
            item_ids=corpus_membership(conn),
            completed_at="2026-08-05T00:01:00Z",
            ordered_unique=True,
        )
        complete_stage(
            conn,
            stage="embed",
            item_ids=vector_membership(conn),
            completed_at="2026-08-05T00:02:00Z",
            ordered_unique=True,
        )
        finalize_build_state(conn)
        conn.commit()
        receipt = read_finalized_build_receipt(conn)
        assert receipt is not None
        assert receipt.build_id == "build-1"
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'build_%'"
        ).fetchone()[0] == 0
        rowid = int(conn.execute("SELECT rowid FROM chunks ORDER BY id LIMIT 1").fetchone()[0])
        return str(retained["id"]), rowid
    finally:
        conn.close()


def _assessment(path: Path):
    return assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )


@pytest.mark.parametrize('target', ['parent', 'document', 'document_date', 'document_date_basis', 'document_observation',
                                    'outline', 'anchor', 'link', 'parent_input', 'passage_input'])
def test_finalized_receipt_rejects_changed_source_payload(tmp_path: Path, target) -> None:
    path = tmp_path / "candidate.db"
    parent_id, rowid = _finalized_candidate(path)
    if target in {'document_date', 'document_date_basis', 'document_observation'}:
        assert _assessment(path).compatibility is not CandidateCompatibility.REJECT
    conn = connections.open_db(path)
    try:
        if target == 'parent':
            changed = conn.execute(
                "UPDATE chunk_parents SET content_ref_bytes = ?,content_length=15 WHERE id = ?",
                (conn.payloads.stage(b'tampered parent'), parent_id),
            )
        elif target in {'parent_input', 'passage_input'}:
            table = 'chunk_parents' if target == 'parent_input' else 'chunks'
            column, key = ('id', parent_id) if target == 'parent_input' else ('rowid', rowid)
            changed = conn.execute(
                f'UPDATE {table} SET classifier_input_digest=? WHERE {column}=?', (b'x' * 32, key),
            )
        else:
            statement = {
                'document': "UPDATE documents SET declared_name = 'tampered', declared_name_key = 'tampered'",
                'document_date': "UPDATE documents SET recorded_at = '2001-01-01'",
                'document_date_basis': "UPDATE documents SET time_basis = 'last_committed'",
                'document_observation': "UPDATE documents SET first_indexed_at = '2001-01-01T00:00:00Z'",
                'outline': "UPDATE document_outline SET title = 'tampered' WHERE ordinal = 1",
                'anchor': "UPDATE document_anchors SET name = 'tampered'",
                'link': "UPDATE document_links SET written = 'tampered'",
            }[target]
            changed = conn.execute(statement)
        assert changed.rowcount == 1
        conn.commit()
    finally:
        conn.close()

    assessment = _assessment(path)

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "corpus rows" in assessment.reason


def test_finalized_receipt_rejects_changed_vector_bytes(tmp_path: Path) -> None:
    path = tmp_path / "candidate.db"
    _parent_id, rowid = _finalized_candidate(path)
    conn = connections.open_db(path)
    try:
        conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (rowid,))
        chunk_projection.insert_vector_batch(conn, [(rowid, vector_encoding.pack_embedding([1.0, 0.0, 0.0]))])
        conn.commit()
    finally:
        conn.close()

    assessment = _assessment(path)

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "vectors" in assessment.reason


def test_finalized_receipt_rejects_changed_keyword_payload(tmp_path: Path) -> None:
    path = tmp_path / "candidate.db"
    _finalized_candidate(path)
    conn = connections.open_db(path)
    try:
        pages = conn.execute("SELECT name,page,length FROM lexical_pages WHERE name LIKE '%.term'").fetchall()
        assert pages
        for name, page, length in pages:
            conn.execute('UPDATE lexical_pages SET reference=? WHERE name=? AND page=?',
                         (conn.payloads.stage(bytes(length)), name, page))
        conn.commit()
    finally:
        conn.close()

    assessment = _assessment(path)

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "keyword" in assessment.reason
