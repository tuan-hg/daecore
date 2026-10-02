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


def test_deferred_restage_preserves_an_existing_facet_stamp(tmp_path: Path) -> None:
    """A resumed re-walk upserts every row with NULL facet columns; the upsert
    must keep the identical-identity row's durable stamp instead of erasing
    the classification work (a stamped incoming row still replaces it — see
    `test_source_rebase_refreshes_metadata_without_reembedding`)."""
    conn = _candidate(tmp_path / "candidate.db")
    try:
        stamped = _chunk("keep") | {
            "content_type": "mechanism",
            "content_types": ["mechanism"],
            "facet_posteriors": {"mechanism": 0.9},
            "classifier_version": "clf-v1",
            "tau_version": "tau-v1",
        }
        begin_row_staging(conn)
        stage_chunk_batch(conn, [stamped], now_epoch=1)
        finalize_row_staging(conn)
        conn.execute("DELETE FROM build_stages WHERE stage = 'rows'")
        conn.commit()

        begin_row_staging(conn)
        bare = _chunk("keep")
        for field in (
            "content_type", "content_types", "facet_posteriors",
            "classifier_version", "tau_version",
        ):
            bare.pop(field, None)
        stage_chunk_batch(conn, [bare], now_epoch=2)
        finalize_row_staging(conn)

        chunk_id = chunk_projection.chunk_id("keep", "keep.md", None, workspace_id="ws")
        row = conn.execute(
            "SELECT content_type, content_types, classifier_version "
            "FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        assert tuple(row) == ("mechanism", '["mechanism"]', "clf-v1")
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
            "content_type": "mechanism",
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
            "content_type": "decision",
        }
        begin_row_staging(conn)
        result = stage_chunk_batch(conn, [refreshed], now_epoch=2)
        finalize_row_staging(conn)

        row = conn.execute(
            "SELECT metadata, corpus_date, content_type FROM chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        assert result.reused == 1
        # Metadata is stored in the writer's canonical compact JSON form.
        assert tuple(row) == ('{"version":2}', "2026-02-02", "decision")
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
