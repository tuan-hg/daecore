"""Inspection resolves each typed evidence reference in its owning lane."""

from __future__ import annotations

import pytest

from daecore.evidence_identity import (
    EvidenceKind,
    UnknownEvidenceReference,
    abbreviate,
    derive,
)
from daecore.memory.reference import resolve_evidence_reference
from tests._helpers.evidence_ids import corp_ref, mem_ref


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
