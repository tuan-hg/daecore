"""What Daecore prints must be what Daecore accepts.

Human output renders 128 bits. Every verb that takes a reference has to admit
that rendering, or the abbreviation is a trap rather than a convenience. These
tests pin the round trip at the resolving seam, and pin that an ambiguous
short form is refused with the exact longer references instead of resolved to
whichever row sorted first.
"""

from __future__ import annotations

import pytest

from daecore.evidence_identity import (
    ABBREVIATED_BODY_LENGTH,
    AmbiguousEvidenceReference,
    EvidenceKind,
    EvidenceKindMismatch,
    UnknownEvidenceReference,
    abbreviate,
    derive,
)
from daecore.memory.reference import (
    resolve_evidence_reference,
    resolve_owned_reference,
)
from tests._helpers.evidence_ids import corp_ref, imp_ref, mem_ref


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


def test_a_printed_reference_resolves_back_to_its_record(store) -> None:
    record = store.remember("the deploy pipeline drains the outbox first")
    printed = abbreviate(record.id)

    assert len(printed) == len("mem_") + ABBREVIATED_BODY_LENGTH
    assert record.id.startswith(printed)
    assert resolve_owned_reference(store, printed, operation="a tier change") == record.id


def test_the_canonical_reference_also_resolves(store) -> None:
    record = store.remember("a canonical reference still works")
    assert (
        resolve_owned_reference(store, record.id, operation="a tier change")
        == record.id
    )


def test_an_abbreviation_naming_nothing_is_unknown_not_silently_dropped(store) -> None:
    """Only an abbreviation consults the store here.

    A canonical reference passes through untouched -- existence is the
    mutation owner's verdict, and probing it here would put a read in front
    of every mutation without deciding anything the operation does not
    decide better itself.
    """
    store.remember("something else entirely")
    with pytest.raises(UnknownEvidenceReference):
        resolve_owned_reference(
            store, abbreviate(mem_ref("absent")), operation="a tier change"
        )
    assert (
        resolve_owned_reference(store, mem_ref("absent"), operation="a tier change")
        == mem_ref("absent")
    )


def test_a_source_owned_reference_is_refused_before_any_lookup(store) -> None:
    for reference in (imp_ref("mirrored"), corp_ref("passage")):
        with pytest.raises(EvidenceKindMismatch):
            resolve_owned_reference(store, reference, operation="a tier change")


def test_an_ambiguous_short_form_is_refused_with_the_exact_alternatives(store) -> None:
    """Two records sharing a rendered prefix must never resolve to one of them.

    A real 128-bit collision is not constructible, so the ambiguity is created
    where it is decided -- over the candidate set -- rather than by weakening
    any production path to admit a short reference.
    """
    from daecore.evidence_identity import resolve

    shared = "a" * ABBREVIATED_BODY_LENGTH
    first = f"mem_{shared}{'1'.ljust(32, '0')}"
    second = f"mem_{shared}{'2'.ljust(32, '0')}"

    with pytest.raises(AmbiguousEvidenceReference) as caught:
        resolve(f"mem_{shared}", [first, second], operation="a tier change")

    assert set(caught.value.matches) == {first, second}
    assert first in str(caught.value) and second in str(caught.value)


def test_inspection_resolves_each_kind_in_the_lane_that_owns_it(store) -> None:
    record = store.remember("an inspectable owned memory")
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
