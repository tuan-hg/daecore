from __future__ import annotations

import json
import sqlite3

import pytest

from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
)
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    complete_stage,
    ledger_basis_sha256,
    read_build_manifest,
    read_ledger_build_record,
    read_stage,
    verify_stage_membership,
)
from tests._helpers.build_contract import begin_candidate_checkpoint, make_build_semantic_contract


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
    )


def test_initialize_build_state_round_trips_exact_contract_and_source_revision(
    conn: sqlite3.Connection,
) -> None:
    contract = _contract()
    basis = {"scope": "ws-a"}

    begin_candidate_checkpoint(
        conn,
        contract=contract,
        basis=basis,
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )

    manifest = read_build_manifest(conn)
    assert manifest.build_id == "build-1"
    assert manifest.semantic_contract_sha256 == contract.sha256
    assert manifest.semantic_contract_json == contract.canonical_json
    assert manifest.source_revision_sha256 == ledger_basis_sha256(basis)
    assert manifest.phase == "ledger" and not manifest.finalized
    assert json.loads(read_ledger_build_record(conn).basis_json) == basis


def test_manifest_reader_rejects_contract_bytes_that_do_not_match_sealed_hash(
    conn: sqlite3.Connection,
) -> None:
    begin_candidate_checkpoint(
        conn,
        contract=_contract(),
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


def test_an_altered_basis_cannot_resume(conn):
    begin_candidate_checkpoint(conn, contract=_contract(), build_id="build", started_at="2026-07-18", basis={})
    conn.execute("UPDATE build_ledger SET basis_json = ?", ('{"scope":"other"}',))
    with pytest.raises(BuildStateIntegrityError, match="basis"):
        read_ledger_build_record(conn)


def test_completed_stage_seals_exact_membership_not_only_row_count(
    conn: sqlite3.Connection,
) -> None:
    begin_candidate_checkpoint(
        conn,
        contract=_contract(),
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
    begin_candidate_checkpoint(
        conn,
        contract=_contract(),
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
