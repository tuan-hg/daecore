from __future__ import annotations

from pathlib import Path

import pytest

from daecore.retrieval.build.candidate import CandidateCompatibility, assess_ledger_candidate
from daecore.retrieval.build.state import (
    complete_stage,
    corpus_membership,
    finalize_build_state,
    ledger_basis_sha256,
    read_finalized_build_receipt,
    vector_membership,
)
from daecore.storage.index import chunk_projection, connections, vector_encoding
from tests._helpers.build_contract import begin_candidate_checkpoint, make_build_semantic_contract
from tests._helpers.chunks import make_chunk, project_chunks, write_source_document


def _contract():
    return make_build_semantic_contract()


def _finalized_candidate(path: Path) -> tuple[str, int]:
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        begin_candidate_checkpoint(
            conn,
            contract=_contract(),
            build_id="build-1",
            started_at="2026-08-05T00:00:00Z",
        )
        text = '# Long\n\n<a id="kept"></a>\n\n[Other](other.md)\n\n' + "long content " * 80
        passages = [
            make_chunk(text[:60], source="docs", source_path="docs/long.md", workspace_id="ws",
                       source_map=[[0, 60, 0, 60]]),
            make_chunk(text[60:], source="docs", source_path="docs/long.md", workspace_id="ws",
                       source_map=[[0, len(text) - 60, 60, len(text)]]),
        ]
        project_chunks(passages, source_name="docs")
        for passage in passages:
            chunk_projection.insert_chunk(
                conn,
                chunk=passage,
                embedding=[0.0, 0.0, 0.0],
                now_epoch=1,
            )
        write_source_document(
            conn, workspace_id="ws", source_path="docs/long.md", text=text,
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
        from daecore.storage.index import file_ledger

        complete_stage(conn, stage="ledger", item_ids=file_ledger.membership(conn),
                       completed_at="2026-08-05T00:02:00Z", ordered_unique=True)
        finalize_build_state(conn)
        conn.commit()
        receipt = read_finalized_build_receipt(conn)
        assert receipt is not None
        assert receipt.build_id == "build-1"
        assert conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'build_%' AND name != 'build_handoff'"
        ).fetchone()[0] == 0
        return int(conn.execute("SELECT rowid FROM chunks ORDER BY id LIMIT 1").fetchone()[0])
    finally:
        conn.close()


def _assessment(path: Path):
    return assess_ledger_candidate(
        path,
        expected_contract=_contract(),
        expected_basis_sha256=ledger_basis_sha256({}),
    )


@pytest.mark.parametrize('target', ['passage', 'position', 'source_map', 'document', 'document_date',
                                    'document_date_basis', 'document_observation', 'outline', 'anchor', 'link',
                                    'whole_length', 'memory_name', 'loose_word'])
def test_finalized_receipt_rejects_changed_source_payload(tmp_path: Path, target) -> None:
    path = tmp_path / "candidate.db"
    rowid = _finalized_candidate(path)
    if target in {'document_date', 'document_date_basis', 'document_observation'}:
        assert _assessment(path).compatibility is not CandidateCompatibility.REJECT
    conn = connections.open_db(path)
    try:
        if target in {'passage', 'position', 'source_map'}:
            assignment, value = {
                'passage': ('content_ref_bytes = ?, content_length = 15', conn.payloads.stage(b'tampered passage')),
                'position': ('position = ?', 7),
                'source_map': ('source_map = ?', '[[0,1,1,2]]'),
            }[target]
            changed = conn.execute(f'UPDATE chunks SET {assignment} WHERE rowid = ?', (value, rowid))
        else:
            statement = {
                'document': "UPDATE documents SET declared_name = 'tampered', declared_name_key = 'tampered'",
                'document_date': "UPDATE documents SET recorded_at = '2001-01-01'",
                'document_date_basis': "UPDATE documents SET time_basis = 'last_committed'",
                'document_observation': "UPDATE documents SET first_indexed_at = '2001-01-01T00:00:00Z'",
                'outline': "UPDATE document_outline SET title = 'tampered' WHERE ordinal = 1",
                'anchor': "UPDATE document_anchors SET name = 'tampered'",
                'link': "UPDATE document_links SET written = 'tampered'",
                'whole_length': 'UPDATE documents SET whole_length = whole_length + 1',
                'memory_name': "INSERT INTO document_memory_names SELECT 'mem_0123456789abcdef', id FROM documents",
                'loose_word': "INSERT INTO document_loose_words SELECT 'tampered', id FROM documents",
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
    rowid = _finalized_candidate(path)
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
