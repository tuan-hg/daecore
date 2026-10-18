"""Publication lifecycle state survives finalization and valid receipt adoption."""
from __future__ import annotations

import sqlite3

import pytest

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
from daecore.retrieval.build.state import (
    complete_stage,
    corpus_membership,
    finalize_build_state,
    initialize_build_state,
    read_build_manifest,
    read_earned_publication_state,
    read_finalized_build_receipt,
    read_publication_inventory_json,
    read_publication_state,
    record_publication_phase,
    restore_finalized_build_state,
    verify_finalized_build_receipt,
)
from daecore.storage.index import chunk_projection, connections
from tests._helpers.build_contract import make_build_semantic_contract


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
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


def _init(conn: sqlite3.Connection) -> None:
    initialize_build_state(
        conn,
        contract=_contract(),
        source_revision=_revision(),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone()
        is not None
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# build_publication
# ---------------------------------------------------------------------------

def test_publication_phase_round_trip_and_field_merge(conn: sqlite3.Connection) -> None:
    _init(conn)
    # Not created until a phase is recorded (lazy so it can survive finalize).
    assert read_publication_state(conn) is None

    record_publication_phase(
        conn,
        phase="pre-flip-complete",
        inventory_sha256="a" * 64,
        captured_at=100.0,
    )
    conn.commit()
    state = read_publication_state(conn)
    assert state is not None
    assert state.phase == "pre-flip-complete"
    assert state.inventory_sha256 == "a" * 64
    assert state.captured_at == 100.0
    assert state.completed_at is None

    # Advancing the phase with only completed_at preserves the earlier
    # inventory digest and capture time (COALESCE merge, not full overwrite).
    record_publication_phase(conn, phase="complete", completed_at=200.0)
    conn.commit()
    advanced = read_publication_state(conn)
    assert advanced.phase == "complete"
    assert advanced.inventory_sha256 == "a" * 64
    assert advanced.captured_at == 100.0
    assert advanced.completed_at == 200.0


def test_read_publication_state_tolerates_absent_table(conn: sqlite3.Connection) -> None:
    bare = sqlite3.connect(":memory:")
    try:
        assert read_publication_state(bare) is None  # no table at all
    finally:
        bare.close()
    # _SCHEMA does not create it either -- a candidate that never published has
    # no publication state.
    _init(conn)
    assert read_publication_state(conn) is None


def test_record_publication_phase_rejects_malformed_inventory_hash(
    conn: sqlite3.Connection,
) -> None:
    _init(conn)
    with pytest.raises(ValueError, match="inventory"):
        record_publication_phase(conn, phase="pre-flip-complete", inventory_sha256="nope")


def test_the_attestation_is_readable_only_by_the_generation_that_earned_it(
    conn: sqlite3.Connection,
) -> None:
    # A generation file is copied byte-for-byte (VACUUM INTO, backups), so the
    # row travels. Without the binding, the copy reports an attestation it never
    # earned -- or, from an interrupted source, a crash it never had.
    _init(conn)
    record_publication_phase(conn, phase="complete", generation=7)
    conn.commit()

    assert read_publication_state(conn).generation == 7
    assert read_earned_publication_state(conn, generation=7).phase == "complete"
    assert read_earned_publication_state(conn, generation=8) is None


def test_an_unbound_attestation_is_never_read_as_earned(
    conn: sqlite3.Connection,
) -> None:
    # A row from a writer that recorded no binding cannot be adopted by whatever
    # generation happens to be asking; "unknown" is not "mine".
    _init(conn)
    record_publication_phase(conn, phase="pre-flip-complete")
    conn.commit()

    assert read_publication_state(conn) is not None
    assert read_earned_publication_state(conn, generation=1) is None


def test_the_settled_inventory_is_trusted_only_against_its_own_digest(
    conn: sqlite3.Connection,
) -> None:
    # The payload is the post-flip diff BASELINE. Trusting bytes that do not
    # hash to the attested digest would reconcile the served generation against
    # some other inventory -- deleting live content or resurrecting dead
    # content. Every way the pair can disagree must read as "no baseline".
    import hashlib

    payload = '[{"content_sha256":"a","normalized_path":"a.md"}]'
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    _init(conn)

    # A payload that does not hash to the digest beside it is refused outright:
    # the one place a drift in the canonical form is named rather than silently
    # retiring every attestation.
    with pytest.raises(ValueError, match="does not hash"):
        record_publication_phase(
            conn,
            phase="pre-flip-complete",
            inventory_sha256="b" * 64,
            inventory_json=payload,
        )

    record_publication_phase(
        conn,
        phase="pre-flip-complete",
        generation=1,
        inventory_sha256=digest,
        inventory_json=payload,
    )
    conn.commit()
    assert read_publication_inventory_json(conn) == payload

    # A digest recorded with no payload attests a settled inventory nothing can
    # be diffed against -- fail-closed, not false trust.
    conn.execute("UPDATE build_publication SET inventory_json = NULL")
    conn.commit()
    assert read_publication_state(conn).inventory_sha256 == digest
    assert read_publication_inventory_json(conn) is None

    # Tampered-with payload bytes: the pair no longer describes one inventory.
    conn.execute(
        "UPDATE build_publication SET inventory_json = ?",
        ('[{"content_sha256":"z","normalized_path":"a.md"}]',),
    )
    conn.commit()
    assert read_publication_inventory_json(conn) is None


def test_record_publication_phase_does_not_commit_pending_work(
    conn: sqlite3.Connection,
) -> None:
    # Lazily creating build_publication must not implicitly commit -- otherwise
    # a phase recorded mid-build could publish a half-built candidate. Prove it:
    # pending work recorded before the call must roll back WITH the call.
    _init(conn)  # commits the initial state
    conn.execute("INSERT INTO build_desired_chunks(id) VALUES ('pending')")
    record_publication_phase(
        conn, phase="pre-flip-complete", inventory_sha256="a" * 64, captured_at=1.0
    )
    conn.rollback()

    assert conn.execute("SELECT COUNT(*) FROM build_desired_chunks WHERE id='pending'").fetchone()[0] == 0
    assert read_publication_state(conn) is None  # publication row rolled back too


# ---------------------------------------------------------------------------
# Finalize asymmetry + adoption tolerance (real candidate databases)
# ---------------------------------------------------------------------------

def _stage_one_row(conn: sqlite3.Connection) -> str:
    # The writer accepts only fully projected rows; stamp through the shared
    # projection helper (the same CorpusProjector the indexer uses). A real
    # build records the file's document beside its passage.
    from tests._helpers.chunks import make_chunk, project_chunks, write_source_document

    chunk = make_chunk(
        "reconcilable content",
        source="docs",
        source_path="readme.md",
        section_path=None,
        workspace_id="ws",
    )
    project_chunks([chunk], source_name="docs")
    chunk_id = chunk_projection.chunk_id(
        chunk["content"], chunk["source_path"], None, workspace_id="ws"
    )
    chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
    write_source_document(
        conn, workspace_id="ws", source_path="readme.md", text="reconcilable content",
    )
    complete_stage(
        conn,
        stage="rows",
        item_ids=corpus_membership(conn),
        completed_at="2026-07-18T12:01:00Z",
        ordered_unique=True,
    )
    complete_stage(
        conn,
        stage="facets",
        item_ids=corpus_membership(conn),
        completed_at="2026-07-18T12:01:30Z",
        ordered_unique=True,
    )
    complete_stage(
        conn,
        stage="embed",
        item_ids=[],
        completed_at="2026-07-18T12:02:00Z",
        ordered_unique=True,
    )
    return chunk_id


def test_finalize_preserves_publication_and_assessment(
    tmp_path,
) -> None:
    path = tmp_path / "index.db.gen-0001"
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        _init(conn)
        _stage_one_row(conn)
        # An admitted candidate from build-state version 5 may still hold
        # this retired journal. Resuming it must not publish those paths.
        conn.execute('CREATE TABLE build_event_hints (seq INTEGER PRIMARY KEY AUTOINCREMENT, '
                     'observed_at REAL NOT NULL, kind TEXT NOT NULL, workspace_id TEXT, normalized_path TEXT)')
        conn.execute("INSERT INTO build_event_hints(observed_at,kind,normalized_path) VALUES (1,'modified','private.md')")
        record_publication_phase(
            conn, phase="pre-flip-complete", inventory_sha256="a" * 64, captured_at=9.0
        )
        conn.commit()

        finalize_build_state(conn)
        conn.commit()

        # No per-file watcher journal is created.
        assert not _table_exists(conn, "build_event_hints")
        # Publication state survives finalization intact.
        assert _table_exists(conn, "build_publication")
        pub = read_publication_state(conn)
        assert pub is not None
        assert pub.phase == "pre-flip-complete"
        assert pub.inventory_sha256 == "a" * 64
        assert pub.captured_at == 9.0
        # The compact receipt still verifies with the publication table present.
        receipt = read_finalized_build_receipt(conn)
        assert receipt is not None
        verify_finalized_build_receipt(conn, receipt)
    finally:
        conn.close()

    # A surviving build_publication must not confuse candidate assessment.
    assessment = assess_candidate(
        path,
        expected_contract=_contract(),
        expected_source_revision=_revision(),
    )
    assert assessment.compatibility is CandidateCompatibility.EXACT
    assert assessment.finalized is True


def test_restore_adopts_candidate_without_a_publication_phase(tmp_path) -> None:
    # A finalized candidate may never have recorded a publication phase.
    path = tmp_path / "index.db.gen-0001"
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        _init(conn)
        _stage_one_row(conn)
        conn.commit()
        finalize_build_state(conn)
        conn.commit()

        assert not _table_exists(conn, "build_event_hints")
        assert not _table_exists(conn, "build_publication")

        # Adoption/resume rehydrates the checkpoint tables from the receipt.
        restore_finalized_build_state(
            conn,
            contract=_contract(),
            source_revision=_revision(),
            source_rebase=False,
        )
        conn.commit()

        assert read_build_manifest(conn).build_id == "build-1"
        # Rehydration does not invent publication state.
        assert read_publication_state(conn) is None
    finally:
        conn.close()
