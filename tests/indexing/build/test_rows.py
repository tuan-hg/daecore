from __future__ import annotations

from pathlib import Path

from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
from daecore.retrieval.build.rows import (
    begin_row_staging,
    finalize_row_staging,
    stage_chunk_batch,
)
from daecore.retrieval.build.state import initialize_build_state, read_stage
from daecore.storage.index import chunk_projection, connections, vector_encoding
from daecore.storage.index.payloads import read_texts
from tests._helpers.build_contract import make_build_semantic_contract


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract()


def _candidate(path: Path):
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=SourceRevision.from_items([]),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    return conn


def _chunk(content: str) -> dict:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses).
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = make_chunk(
        content,
        source="docs",
        source_path=f"{content}.md",
        section_path=None,
        workspace_id="ws",
    )
    return project_chunks([chunk], source_name="docs")[0]


def test_restage_refreshes_group_digest_and_date_without_replacing_the_row(tmp_path: Path) -> None:
    from daecore.classifier_inputs import input_digest

    conn = _candidate(tmp_path / 'candidate.db')
    try:
        first = _chunk('keep') | {'classifier_input_digest': input_digest('old logical group'),
                                  'corpus_date': '2026-01-01', 'corpus_date_basis': 'last_committed'}
        begin_row_staging(conn)
        stage_chunk_batch(conn, [first], now_epoch=1)
        finalize_row_staging(conn)
        before = conn.execute('SELECT rowid, id FROM chunks').fetchone()
        conn.execute("DELETE FROM build_stages WHERE stage = 'rows'")
        conn.commit()

        second = _chunk('keep') | {'classifier_input_digest': input_digest('new logical group'),
                                   'corpus_date': '2026-02-01', 'corpus_date_basis': 'dated_in_document'}
        begin_row_staging(conn)
        result = stage_chunk_batch(conn, [second], now_epoch=2)
        finalize_row_staging(conn)
        after = conn.execute(
            "SELECT rowid, id, classifier_input_digest, corpus_date, "
            "json_extract(metadata, '$.corpus_date_basis') AS basis FROM chunks",
        ).fetchone()
        assert result.reused == 1 and result.staged == 0
        assert (after['rowid'], after['id']) == tuple(before)
        assert after['classifier_input_digest'] == input_digest('new logical group')
        assert (after['corpus_date'], after['basis']) == ('2026-02-01', 'dated_in_document')
    finally:
        conn.close()


def test_row_stage_reconciles_source_rebase_without_rewriting_unchanged_rows(
    tmp_path: Path,
) -> None:
    conn = _candidate(tmp_path / "candidate.db")
    try:
        begin_row_staging(conn)
        stage_chunk_batch(conn, [_chunk("keep"), _chunk("remove")], now_epoch=1)
        finalize_row_staging(conn)
        keep_id = chunk_projection.chunk_id("keep", "keep.md", None, workspace_id="ws")
        keep_rowid = int(
            conn.execute("SELECT rowid FROM chunks WHERE id = ?", (keep_id,)).fetchone()[0]
        )
        chunk_projection.insert_vector_batch(
            conn,
            [(keep_rowid, vector_encoding.pack_embedding([1.0, 2.0, 3.0]))],
        )
        conn.execute("DELETE FROM build_stages WHERE stage = 'rows'")
        conn.commit()

        begin_row_staging(conn)
        result = stage_chunk_batch(conn, [_chunk("keep"), _chunk("add")], now_epoch=2)
        finalize_row_staging(conn)

        assert result.staged == 1
        assert result.reused == 1
        assert {
            text for text in read_texts(conn, (row[0] for row in conn.execute("SELECT content_ref FROM chunks")))
        } == {"keep", "add"}
        assert conn.execute(
            "SELECT 1 FROM vec_chunks WHERE rowid = ?", (keep_rowid,)
        ).fetchone() is not None
        assert read_stage(conn, "rows") is not None
    finally:
        conn.close()


def test_incomplete_row_stage_can_rewalk_without_duplicate_keyword_rows(tmp_path: Path) -> None:
    conn = _candidate(tmp_path / "candidate.db")
    try:
        begin_row_staging(conn)
        stage_chunk_batch(conn, [_chunk("a"), _chunk("b")], now_epoch=1)
        assert read_stage(conn, "rows") is None

        begin_row_staging(conn)
        result = stage_chunk_batch(
            conn,
            [_chunk("a"), _chunk("b"), _chunk("c")],
            now_epoch=1,
        )
        finalize_row_staging(conn)

        assert result.staged == 1
        assert result.reused == 2
        assert conn.execute("SELECT COUNT(*) FROM lexical_documents").fetchone()[0] == 3
    finally:
        conn.close()


def test_source_rebase_refreshes_metadata_without_reembedding(tmp_path: Path) -> None:
    conn = _candidate(tmp_path / "candidate.db")
    try:
        original = _chunk("keep") | {
            "metadata": {"version": 1},
            "corpus_date": "2026-01-01",
            "classifier_input_digest": b"i" * 32,
        }
        begin_row_staging(conn)
        stage_chunk_batch(conn, [original], now_epoch=1)
        finalize_row_staging(conn)
        chunk_id = chunk_projection.chunk_id("keep", "keep.md", None, workspace_id="ws")
        rowid = int(
            conn.execute("SELECT rowid FROM chunks WHERE id = ?", (chunk_id,)).fetchone()[0]
        )
        packed = vector_encoding.pack_embedding([1.0, 2.0, 3.0])
        chunk_projection.insert_vector_batch(conn, [(rowid, packed)])
        conn.execute("DELETE FROM build_stages WHERE stage = 'rows'")
        conn.commit()

        refreshed = _chunk("keep") | {
            "metadata": {"version": 2},
            "corpus_date": "2026-02-02",
            "classifier_input_digest": b"d" * 32,
        }
        begin_row_staging(conn)
        result = stage_chunk_batch(conn, [refreshed], now_epoch=2)
        finalize_row_staging(conn)

        row = conn.execute(
            "SELECT metadata, corpus_date, classifier_input_digest FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        assert result.reused == 1
        # Metadata is stored in the writer's canonical compact JSON form.
        assert tuple(row) == ('{"version":2}', "2026-02-02", b"d" * 32)
        vector = conn.execute(
            "SELECT embedding_ref FROM vec_chunks WHERE rowid = ?", (rowid,)
        ).fetchone()
        assert conn.payloads.read([vector[0]]) == [packed]
        assert conn.execute(
            "SELECT COUNT(*) FROM lexical_documents WHERE atom_id = ?", (rowid,)
        ).fetchone()[0] == 1
    finally:
        conn.close()


def test_duplicate_across_windows_preserves_first_source_metadata(tmp_path: Path) -> None:
    conn = _candidate(tmp_path / "candidate.db")
    try:
        first = _chunk("shared") | {
            "source": "first-source",
            "metadata": {"owner": "first"},
        }
        later = _chunk("shared") | {
            "source": "later-source",
            "metadata": {"owner": "later"},
        }

        begin_row_staging(conn)
        stage_chunk_batch(conn, [first], now_epoch=1)
        stage_chunk_batch(conn, [later], now_epoch=1)
        finalize_row_staging(conn)

        row = conn.execute(
            "SELECT source, metadata FROM chunks WHERE content_ref = ?",
            (conn.payloads.stage(b'shared').hex(),),
        ).fetchone()
        # Metadata is stored in the writer's canonical compact JSON form.
        assert tuple(row) == ("first-source", '{"owner":"first"}')
    finally:
        conn.close()
