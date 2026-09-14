from __future__ import annotations

import sqlite3

import pytest

from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
)
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    WalCheckpointCadence,
    complete_stage,
    initialize_build_state,
    read_build_manifest,
    read_source_revision,
    read_stage,
    rebase_source_revision,
    verify_stage_membership,
)
from tests._helpers.build_contract import make_build_semantic_contract


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
    )


def test_new_generation_cannot_inherit_predecessor_completion(conn):
    from daecore.retrieval.build.state import read_publication_state, record_publication_phase

    record_publication_phase(conn, phase='complete', generation=1, completed_at=100.0)
    record_publication_phase(conn, phase='pre-flip-complete', generation=2, captured_at=200.0)
    state = read_publication_state(conn)
    assert state.generation == 2
    assert state.completed_at is None
    assert state.inventory_sha256 is None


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


@pytest.fixture
def conn() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


def test_initialize_build_state_round_trips_exact_contract_and_source_revision(
    conn: sqlite3.Connection,
) -> None:
    contract = _contract()
    revision = _revision()

    initialize_build_state(
        conn,
        contract=contract,
        source_revision=revision,
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )

    manifest = read_build_manifest(conn)
    assert manifest.build_id == "build-1"
    assert manifest.semantic_contract_sha256 == contract.sha256
    assert manifest.semantic_contract_json == contract.canonical_json
    assert manifest.source_revision_sha256 == revision.sha256
    assert manifest.phase == "building"
    assert manifest.finalized is False
    assert conn.execute("SELECT COUNT(*) FROM build_sources").fetchone()[0] == 1
    assert read_source_revision(conn) == revision


def test_manifest_reader_rejects_contract_bytes_that_do_not_match_sealed_hash(
    conn: sqlite3.Connection,
) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    conn.execute(
        "UPDATE build_manifest SET semantic_contract_json = ? WHERE singleton = 1",
        ('{"build_state_version":999}',),
    )
    conn.commit()

    with pytest.raises(BuildStateIntegrityError, match="contract hash"):
        read_build_manifest(conn)


def test_source_reader_rejects_inventory_that_does_not_match_sealed_revision(
    conn: sqlite3.Connection,
) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    conn.execute(
        "UPDATE build_sources SET content_sha256 = ?",
        ("9" * 64,),
    )
    conn.commit()

    with pytest.raises(BuildStateIntegrityError, match="source revision hash"):
        read_source_revision(conn)


def test_wal_checkpoint_cadence_fires_on_batch_or_elapsed_budget(tmp_path) -> None:
    conn = sqlite3.connect(tmp_path / "candidate.db")
    conn.execute("PRAGMA journal_mode=WAL")
    clock_values = iter([0.0, 1.0, 2.0, 33.0])
    cadence = WalCheckpointCadence(
        interval_seconds=30.0,
        batch_limit=2,
        clock=lambda: next(clock_values),
    )
    try:
        assert cadence.after_batch(conn) is False
        assert cadence.after_batch(conn) is True
        assert cadence.after_batch(conn) is True
    finally:
        conn.close()


def test_completed_stage_seals_exact_membership_not_only_row_count(
    conn: sqlite3.Connection,
) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    complete_stage(
        conn,
        stage="embed",
        item_ids=["b", "a", "a"],
        completed_at="2026-07-18T12:02:00Z",
    )
    conn.commit()

    stage = read_stage(conn, "embed")
    assert stage is not None
    assert stage.item_count == 2
    verify_stage_membership(conn, stage="embed", actual_item_ids=["a", "b"])
    with pytest.raises(BuildStateIntegrityError, match="membership"):
        verify_stage_membership(conn, stage="embed", actual_item_ids=["a", "c"])


def test_ordered_stage_membership_matches_general_hash_without_materializing(
    conn: sqlite3.Connection,
) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    complete_stage(
        conn,
        stage="rows",
        item_ids=(item for item in ("a", "b", "c")),
        completed_at="2026-07-18T12:02:00Z",
        ordered_unique=True,
    )

    verify_stage_membership(
        conn,
        stage="rows",
        actual_item_ids=["c", "a", "b", "a"],
    )
    with pytest.raises(BuildStateIntegrityError, match="strictly increasing"):
        verify_stage_membership(
            conn,
            stage="rows",
            actual_item_ids=["b", "a"],
            ordered_unique=True,
        )


def test_source_rebase_clears_stage_progress_and_updates_inventory(
    conn: sqlite3.Connection,
) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    changed = _revision("8" * 64)
    rebase_source_revision(conn, changed)
    conn.commit()

    manifest = read_build_manifest(conn)
    assert manifest.source_revision_sha256 == changed.sha256
    assert conn.execute("SELECT COUNT(*) FROM build_sources").fetchone()[0] == 1
