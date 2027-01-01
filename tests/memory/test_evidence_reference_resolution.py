"""Inspection resolves each typed evidence reference in its owning lane."""

from __future__ import annotations

import pytest

from daecore.evidence_identity import (
    EvidenceKind,
    UnknownEvidenceReference,
    abbreviate,
    derive,
)
from daecore.memory.correction import CorrectionRequest
from daecore.memory.reference import resolve_evidence_reference
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions


@pytest.fixture
def store(tmp_path):
    from types import SimpleNamespace

    from daecore.memory.store import MemoryStore

    instance = MemoryStore(
        SimpleNamespace(
            repo_root=tmp_path / "project",
            memory_root=tmp_path / "home" / "memory",
        )
    )
    try:
        yield instance
    finally:
        instance.close()


def test_inspection_resolves_each_kind_in_the_lane_that_owns_it(store) -> None:
    record = store.remember("an inspectable owned memory").record
    assert (
        resolve_evidence_reference(abbreviate(record.id), store=store) == record.id
    )

    # A corpus reference is never answered by the memory lane, even when the
    # store is the only connection available.
    with pytest.raises(UnknownEvidenceReference):
        resolve_evidence_reference(abbreviate(corp_ref("passage")), store=store)

    # And a kind that names no inspectable lane says so rather than guessing.
    with pytest.raises(UnknownEvidenceReference):
        resolve_evidence_reference(
            abbreviate(derive(EvidenceKind.CORRECTION, "op")), store=store
        )


def test_a_canonical_reference_needs_no_lane_to_be_recognized() -> None:
    reference = mem_ref("canonical")
    assert resolve_evidence_reference(reference) == reference


def test_a_supplied_selection_applies_to_full_and_short_references(store):
    visible = store.remember('A selected memory.').record
    hidden = store.remember('A memory outside this selection.').record
    selections = {EvidenceKind.MEMORY: ('SELECT id FROM records WHERE id=?', (visible.id,))}
    for reference in (visible.id, abbreviate(visible.id)):
        assert resolve_evidence_reference(reference, store=store, selections=selections) == visible.id
    for reference in (hidden.id, abbreviate(hidden.id)):
        with pytest.raises(UnknownEvidenceReference):
            resolve_evidence_reference(reference, store=store, selections=selections)


def test_memory_abbreviations_ignore_holds_and_reconsider_released_records(store):
    from daecore.evidence_identity import AmbiguousEvidenceReference
    from daecore.memory.canonical.record_holds import (
        PayloadFailure,
        create_hold,
        payload_sha256,
        release_hold,
    )
    from daecore.memory.evidence_inspection import inspect_evidence
    from daecore.memory.reference import resolve_record_reference

    # Distinct real records whose content hashes share the printed prefix.
    visible, hidden = [store.remember(f'Memory prefix collision case {n}.').record for n in (28475, 32810)]
    prefix = visible.id[:12]
    assert prefix == hidden.id[:12] and visible.id != hidden.id
    with pytest.raises(AmbiguousEvidenceReference) as ambiguous:
        inspect_evidence(prefix, store=store)
    assert set(ambiguous.value.matches) == {visible.id, hidden.id}

    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (hidden.id,)).fetchone()[0]
    create_hold(conn, record_id=hidden.id, raw_payload=raw,
                failure=PayloadFailure('payload_schema_invalid', hidden.schema_version),
                current_runtime_identity='reference-test')
    conn.commit()
    inspected = inspect_evidence(prefix, store=store)
    assert inspected['id'] == visible.id and hidden.id not in repr(inspected)
    assert resolve_record_reference(store, prefix, expected=EvidenceKind.MEMORY, operation='annotation') == visible.id

    release_hold(conn, record_id=hidden.id, raw_hash=payload_sha256(raw), current_runtime_identity='reference-test')
    conn.commit()
    with pytest.raises(AmbiguousEvidenceReference) as ambiguous:
        resolve_evidence_reference(prefix, store=store)
    assert set(ambiguous.value.matches) == {visible.id, hidden.id}


@pytest.mark.usefixtures('canonical_store_authority')
def test_correction_prefixes_filter_holds_before_ambiguity_and_the_match_limit(store, monkeypatch):
    from daecore.evidence_identity import AmbiguousEvidenceReference
    from daecore.memory.canonical.record_holds import (
        PayloadFailure,
        create_hold,
        payload_sha256,
        release_hold,
    )
    from daecore.memory.correction import supersede_record
    from daecore.memory.reference import resolve_correction_reference

    # Seven hidden matches precede the visible one. Cutting the page first
    # would miss it; reading hidden events first would report false ambiguity.
    ids = ['corr_' + 'a' * 16 + f'{number:048x}' for number in range(8)]
    held = []
    for number, correction_id in enumerate(ids):
        target = store.remember(f'Correction prefix example {number}.').record
        monkeypatch.setattr('daecore.memory.correction.transaction.new_correction_id', lambda value=correction_id: value)
        supersede_record(store, target.id, CorrectionRequest(
            reason='The source changed.', expected_revisions=reviewed_revisions(store, target.id),
        ))
        if number < 7:
            conn = store.database._connection()
            raw = conn.execute('SELECT payload FROM records WHERE id=?', (target.id,)).fetchone()[0]
            create_hold(conn, record_id=target.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', target.schema_version),
                        current_runtime_identity='correction-reference-test')
            conn.commit()
            held.append((target.id, raw))
    prefix = ids[0][:21]
    assert resolve_correction_reference(store, prefix, operation='revert') == ids[-1]

    record_id, raw = held[0]
    release_hold(conn, record_id=record_id, raw_hash=payload_sha256(raw),
                 current_runtime_identity='correction-reference-test')
    conn.commit()
    with pytest.raises(AmbiguousEvidenceReference) as ambiguous:
        resolve_correction_reference(store, prefix, operation='revert')
    assert set(ambiguous.value.matches) == {ids[0], ids[-1]}
