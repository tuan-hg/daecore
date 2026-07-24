from __future__ import annotations

from pathlib import Path

import pytest

from daecore import storage
from daecore.retrieval.build.candidate import (
    CandidateCompatibility,
    assess_candidate,
)
from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
)
from daecore.retrieval.build.state import complete_stage, initialize_build_state


def _contract(*, parser_hash: str = "1" * 64) -> BuildSemanticContract:
    return BuildSemanticContract(
        build_state_version=2,
        index_schema_version=str(storage.SCHEMA_VERSION),
        resolved_config_sha256="0" * 64,
        parser_contract_version=1,
        facet_contract_version=1,
        embedding_contract_version=1,
        projection_contract_version=1,
        parser_artifacts=(ArtifactDigest("parser", parser_hash),),
        embedder_model="model",
        embedder_dim=3,
        embedder_max_seq=16,
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
        classifier_version=None,
        classifier_artifacts=(),
        tau_version=None,
        precision="float32-le",
        encrypted_index=False,
    )


def _revision(content_hash: str = "5" * 64) -> SourceRevision:
    return SourceRevision.from_items(
        [
            SourceSnapshotItem(
                workspace_id="ws",
                source_name="docs",
                normalized_path="c:/repo/readme.md",
                content_sha256=content_hash,
            )
        ]
    )


def _candidate(path: Path) -> None:
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn, embed_dim=3)
        initialize_build_state(
            conn,
            contract=_contract(),
            source_revision=_revision(),
            build_id="build-1",
            started_at="2026-07-18T12:00:00Z",
        )
    finally:
        conn.close()


def _staged_chunk() -> dict:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses).
    from tests._helpers.chunks import make_chunk, project_chunks

    chunk = make_chunk(
        "checkpointed",
        source="docs",
        source_path="readme.md",
        section_path=None,
        workspace_id="ws",
    )
    return project_chunks([chunk], source_name="docs")[0]


def test_candidate_assessment_accepts_exact_contract_and_revision(tmp_path: Path) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)

    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )

    assert assessment.compatibility is CandidateCompatibility.EXACT


def test_candidate_assessment_allows_source_rebase_under_same_semantics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)

    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision("6" * 64),
    )

    assert assessment.compatibility is CandidateCompatibility.SOURCE_REBASE


def test_candidate_assessment_rejects_semantic_contract_drift(tmp_path: Path) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)

    assessment = assess_candidate(
        path,
        expected_contract=_contract(parser_hash="7" * 64),
        expected_source_revision=_revision(),
    )

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "semantic contract" in assessment.reason


def test_candidate_assessment_rejects_corrupt_checkpoint_state(tmp_path: Path) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)
    conn = storage.open_db(path)
    try:
        conn.execute(
            "UPDATE build_manifest SET semantic_contract_json = '{}' WHERE singleton = 1"
        )
        conn.commit()
    finally:
        conn.close()

    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "integrity" in assessment.reason


def test_candidate_assessment_rejects_completed_row_stage_with_missing_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)
    conn = storage.open_db(path)
    try:
        chunk = _staged_chunk()
        chunk_id = storage.chunk_id(
            chunk["content"],
            chunk["source_path"],
            None,
            workspace_id="ws",
        )
        storage.stage_chunk(conn, chunk=chunk, now_epoch=1)
        complete_stage(
            conn,
            stage="rows",
            item_ids=[chunk_id],
            completed_at="2026-07-18T12:01:00Z",
        )
        conn.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT rowid FROM chunks)")
        conn.execute("DELETE FROM chunks")
        conn.commit()
    finally:
        conn.close()

    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "stage 'rows' membership" in assessment.reason


def test_candidate_assessment_rejects_completed_rows_with_missing_fts_entry(
    tmp_path: Path,
) -> None:
    path = tmp_path / "index.db.gen-0001"
    _candidate(path)
    conn = storage.open_db(path)
    try:
        chunk = _staged_chunk()
        chunk_id = storage.chunk_id(
            chunk["content"], chunk["source_path"], None, workspace_id="ws"
        )
        rowid = storage.stage_chunk(conn, chunk=chunk, now_epoch=1)
        complete_stage(
            conn,
            stage="rows",
            item_ids=[chunk_id],
            completed_at="2026-07-18T12:01:00Z",
        )
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (rowid,))
        conn.commit()
    finally:
        conn.close()

    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "FTS membership" in assessment.reason


def test_candidate_assessment_rejects_sqlcipher_driver_corruption(
    monkeypatch,
    tmp_path: Path,
) -> None:
    sqlcipher = pytest.importorskip("sqlcipher3.dbapi2")

    class _CorruptConnection:
        def execute(self, statement):
            assert statement == "PRAGMA quick_check"
            raise sqlcipher.DatabaseError("database disk image is malformed")

        def close(self) -> None:
            pass

    monkeypatch.setattr(storage, "open_db", lambda *args, **kwargs: _CorruptConnection())

    assessment = assess_candidate(
        tmp_path / "index.db.gen-0001",
        expected_contract=_contract(),
        expected_source_revision=_revision(),
        encryption_key=b"k" * 32,
    )

    assert assessment.compatibility is CandidateCompatibility.REJECT
    assert "database integrity failed" in assessment.reason
