"""Reconciliation substrate: event hints and publication lifecycle state.

These cover the two tables added for the source-reconciliation substrate:

  - ``build_event_hints`` -- append-only replay hints (NOT the correctness
    authority). Working state: created by ``_SCHEMA`` and DROPPED at finalize.
    Its ``seq`` is monotonic across a clear so a reconcile cursor never
    re-reads a cleared hint.
  - ``build_publication`` -- publication lifecycle bookkeeping. Lazily created
    and SURVIVES finalize so a crash-after-flip can be detected from the
    pointed generation's incomplete publication state.

The finalize asymmetry (hints dropped, publication preserved) and adoption
tolerance (a candidate lacking the new tables still adopts) are proven against
real candidate databases so ``verify_finalized_build_receipt`` /
``restore_finalized_build_state`` / ``assess_candidate`` run for real.
"""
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
    append_event_hint,
    clear_event_hints,
    complete_stage,
    corpus_membership,
    count_event_hints,
    finalize_build_state,
    initialize_build_state,
    read_build_manifest,
    read_earned_publication_state,
    read_event_hints,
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


@pytest.fixture
def conn() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        yield db
    finally:
        db.close()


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
# build_event_hints
# ---------------------------------------------------------------------------

def test_event_hints_round_trip_with_cursor_and_nullable_fields(
    conn: sqlite3.Connection,
) -> None:
    _init(conn)
    append_event_hint(
        conn, kind="created", workspace_id="ws", normalized_path="a.md", observed_at=1.0
    )
    append_event_hint(
        conn, kind="modified", workspace_id="ws", normalized_path="b.md", observed_at=2.0
    )
    append_event_hint(conn, kind="overflow", observed_at=3.0)
    conn.commit()

    hints = read_event_hints(conn)
    assert [h.seq for h in hints] == [1, 2, 3]
    assert [h.kind for h in hints] == ["created", "modified", "overflow"]
    assert (hints[0].workspace_id, hints[0].normalized_path) == ("ws", "a.md")
    assert hints[0].observed_at == 1.0
    # An overflow/watch_error hint carries no path or workspace.
    assert (hints[2].workspace_id, hints[2].normalized_path) == (None, None)
    assert count_event_hints(conn) == 3
    # after_seq cursor returns only hints strictly after the given seq.
    assert [h.seq for h in read_event_hints(conn, after_seq=2)] == [3]

    clear_event_hints(conn)
    conn.commit()
    assert count_event_hints(conn) == 0
    assert read_event_hints(conn) == ()


def test_event_hint_seq_is_monotonic_across_clear(conn: sqlite3.Connection) -> None:
    # A reconcile consumer holding an after_seq cursor must never re-read a
    # cleared hint, so seq must keep climbing after a clear -- not reset to 1.
    _init(conn)
    for i in range(3):
        append_event_hint(conn, kind="modified", normalized_path=f"{i}.md", observed_at=float(i))
    conn.commit()
    max_before = max(h.seq for h in read_event_hints(conn))

    clear_event_hints(conn)
    conn.commit()
    append_event_hint(conn, kind="deleted", normalized_path="late.md", observed_at=9.0)
    conn.commit()

    resumed = read_event_hints(conn)
    assert [h.seq for h in resumed] == [max_before + 1]
    # And a cursor parked at the pre-clear max sees exactly the new hint.
    assert [h.kind for h in read_event_hints(conn, after_seq=max_before)] == ["deleted"]


def test_append_event_hint_rejects_unknown_kind(conn: sqlite3.Connection) -> None:
    _init(conn)
    with pytest.raises(ValueError, match="kind"):
        append_event_hint(conn, kind="teleported", normalized_path="x.md")


def test_event_hint_reads_tolerate_absent_table() -> None:
    # An old candidate (or one whose hints were dropped at finalize) has no
    # hints table; tolerant reads report emptiness rather than crashing.
    bare = sqlite3.connect(":memory:")
    try:
        assert read_event_hints(bare) == ()
        assert count_event_hints(bare) == 0
        clear_event_hints(bare)  # no-op, must not raise
    finally:
        bare.close()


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
    append_event_hint(conn, kind="created", normalized_path="pending.md", observed_at=1.0)
    record_publication_phase(
        conn, phase="pre-flip-complete", inventory_sha256="a" * 64, captured_at=1.0
    )
    conn.rollback()

    assert count_event_hints(conn) == 0  # pending hint rolled back, not committed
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


def test_finalize_drops_hints_but_preserves_publication_and_assess_ok(
    tmp_path,
) -> None:
    path = tmp_path / "index.db.gen-0001"
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        _init(conn)
        _stage_one_row(conn)
        append_event_hint(
            conn, kind="modified", workspace_id="ws", normalized_path="readme.md", observed_at=5.0
        )
        record_publication_phase(
            conn, phase="pre-flip-complete", inventory_sha256="a" * 64, captured_at=9.0
        )
        conn.commit()

        finalize_build_state(conn)
        conn.commit()

        # Working-state hints are gone; tolerant read of the dropped table is empty.
        assert not _table_exists(conn, "build_event_hints")
        assert read_event_hints(conn) == ()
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


def test_restore_adopts_candidate_that_lacks_the_new_tables(tmp_path) -> None:
    # A finalized candidate that never recorded a publication phase is shaped
    # exactly like one built before these tables existed: no build_event_hints
    # (dropped at finalize), no build_publication (never created). New code must
    # adopt it without crashing -- tolerant additive reads, no version bump.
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
        # The rehydrated candidate has empty hints and still no publication state.
        assert read_event_hints(conn) == ()
        assert read_publication_state(conn) is None
    finally:
        conn.close()
