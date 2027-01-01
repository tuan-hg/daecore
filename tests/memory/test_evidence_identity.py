"""The evidence-identity authority's own contract.

Literal references belong here: this file's subject IS the grammar, so it
spells references out rather than going through the fixture factory.
"""

from __future__ import annotations

import pytest

from daecore.chunk_identity import chunk_id
from daecore.evidence_identity import (
    ABBREVIATED_BODY_LENGTH,
    CANONICAL_BODY_LENGTH,
    MINIMUM_LOOKUP_LENGTH,
    OWNED_MEMORY_KINDS,
    AmbiguousEvidenceReference,
    EvidenceKind,
    EvidenceKindMismatch,
    MalformedEvidenceReference,
    UnknownEvidenceReference,
    abbreviate,
    abbreviate_many,
    classify,
    derive,
    mint,
    parse_canonical,
    parse_lookup,
    require_canonical_kind,
    require_kind,
    resolve,
    sql_reference_check,
)
from daecore.memory.correction.transaction import new_correction_id
from daecore.memory.records.contracts import memory_event_id, memory_id
from tests._helpers.evidence_ids import colliding_refs
from tests._helpers.native_import import _import_native_file

CANONICAL = {kind: f"{kind.prefix}{'a' * CANONICAL_BODY_LENGTH}" for kind in EvidenceKind}


# --------------------------------------------------------------------------
# Namespace grammar
# --------------------------------------------------------------------------


def test_no_namespace_is_a_prefix_of_another() -> None:
    values = sorted(kind.value for kind in EvidenceKind)
    for outer in values:
        for inner in values:
            if outer != inner:
                assert not inner.startswith(outer), f"{inner} shadows {outer}"


def test_every_kind_round_trips_through_the_grammar() -> None:
    for kind, reference in CANONICAL.items():
        parsed = parse_lookup(reference)
        assert parsed.kind is kind
        assert parsed.is_canonical
        assert parsed.text == reference
        assert classify(reference) is kind


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "mem",
        "mem_",
        "memory_" + "a" * CANONICAL_BODY_LENGTH,
        "link_" + "a" * CANONICAL_BODY_LENGTH,
        "mem_" + "A" * CANONICAL_BODY_LENGTH,
        "mem_" + "z" * CANONICAL_BODY_LENGTH,
        "a" * CANONICAL_BODY_LENGTH,
        "corpus:" + "a" * 32,
        "mem:mem_" + "a" * 20,
    ],
)
def test_malformed_references_are_refused(bad: str) -> None:
    with pytest.raises(MalformedEvidenceReference):
        parse_lookup(bad)
    assert classify(bad) is None


@pytest.mark.parametrize("sent", [
    "SECRET-7f3a is a whole sentence", "mem_SECRET-7f3a", "zzz_SECRET7f3a", "mem_" + "ab" * 40 + "SECRET",
])
def test_a_refusal_says_what_is_wrong_without_repeating_the_reference(sent: str) -> None:
    with pytest.raises(MalformedEvidenceReference) as caught:
        parse_lookup(sent)
    assert "SECRET" not in str(caught.value) and str(caught.value).startswith("the reference ")


def test_a_non_string_is_refused_by_type_not_by_coercion() -> None:
    for value in (None, 17, b"mem_" + b"a" * CANONICAL_BODY_LENGTH, object()):
        with pytest.raises(MalformedEvidenceReference):
            parse_lookup(value)


def test_an_abbreviation_parses_but_does_not_claim_to_be_canonical() -> None:
    short = parse_lookup(f"mem_{'a' * ABBREVIATED_BODY_LENGTH}")
    assert short.body == "a" * ABBREVIATED_BODY_LENGTH
    assert not short.is_canonical
    assert parse_lookup(CANONICAL[EvidenceKind.MEMORY]).is_canonical


def test_durable_references_require_the_exact_canonical_spelling() -> None:
    reference = CANONICAL[EvidenceKind.MEMORY]
    assert parse_canonical(reference).text == reference
    assert require_canonical_kind(
        reference,
        EvidenceKind.MEMORY,
        operation="durable storage",
    ).text == reference
    for noncanonical in (f" {reference}", f"{reference} "):
        with pytest.raises(MalformedEvidenceReference, match="exact canonical spelling"):
            parse_canonical(noncanonical)
        with pytest.raises(MalformedEvidenceReference, match="exact canonical spelling"):
            require_canonical_kind(
                noncanonical,
                EvidenceKind.MEMORY,
                operation="durable storage",
            )


def test_lookup_refuses_an_under_specified_or_oversized_body() -> None:
    with pytest.raises(MalformedEvidenceReference):
        parse_lookup("mem_" + "a" * (MINIMUM_LOOKUP_LENGTH - 1))
    with pytest.raises(MalformedEvidenceReference):
        parse_lookup("mem_" + "a" * (CANONICAL_BODY_LENGTH + 1))


# --------------------------------------------------------------------------
# What the producers actually mint
# --------------------------------------------------------------------------


def test_content_addressed_kinds_are_deterministic_and_full_width() -> None:
    body = "the same insight, written twice"
    assert memory_id(body) == memory_id(body)
    assert parse_lookup(memory_id(body)).kind is EvidenceKind.MEMORY
    assert len(parse_lookup(memory_id(body)).body) == CANONICAL_BODY_LENGTH

    corpus = chunk_id("passage text", "docs/a.md", "## H")
    assert corpus == chunk_id("passage text", "docs/a.md", "## H")
    assert parse_lookup(corpus).kind is EvidenceKind.CORPUS

    imported = derive(EvidenceKind.IMPORTED, "native:abc")
    assert imported == derive(EvidenceKind.IMPORTED, "native:abc")
    assert parse_lookup(imported).kind is EvidenceKind.IMPORTED


@pytest.mark.parametrize('first,second', [
    ('Use token ABC', 'Use token abc'),
    ('if allowed:\n    audit()\n    proceed()', 'if allowed:\n    audit()\nproceed()'),
    ('a  b', 'a b'),
    ('  indented', 'indented'),
    ('trailing ', 'trailing'),
])
def test_memory_identity_preserves_case_and_spacing(first, second) -> None:
    from daecore.memory.records.contracts import correction_revision_identity

    assert memory_id(first) != memory_id(second)
    reference = memory_id(first)
    assert correction_revision_identity(reference, first) != correction_revision_identity(reference, second)


def test_memory_identity_ignores_only_line_ending_encoding_and_initial_bom() -> None:
    from daecore.memory.records.contracts import correction_revision_identity

    canonical = 'if allowed:\n    proceed()\n'
    windows = '\ufeffif allowed:\r\n    proceed()\r\n'
    assert memory_id(canonical) == memory_id(windows)
    reference = memory_id(canonical)
    assert correction_revision_identity(reference, canonical) == correction_revision_identity(reference, windows)


def test_occurrence_kinds_never_repeat() -> None:
    events = {memory_event_id() for _ in range(2000)}
    corrections = {new_correction_id() for _ in range(2000)}
    assert len(events) == 2000
    assert len(corrections) == 2000
    for reference in (*events, *corrections):
        assert len(parse_lookup(reference).body) == CANONICAL_BODY_LENGTH


def test_occurrence_kinds_do_not_collide_across_namespaces() -> None:
    bodies_by_kind = {
        kind: {parse_lookup(mint(kind)).body for _ in range(200)}
        for kind in (EvidenceKind.EVENT, EvidenceKind.CORRECTION)
    }
    assert not (
        bodies_by_kind[EvidenceKind.EVENT] & bodies_by_kind[EvidenceKind.CORRECTION]
    )


@pytest.mark.usefixtures("canonical_store_authority")
def test_imported_identity_stays_imported(tmp_path, monkeypatch) -> None:
    _, (record,) = _import_native_file(tmp_path, monkeypatch, "## S\n\nAn imported passage.\n")

    assert parse_lookup(record.id).kind is EvidenceKind.IMPORTED
    assert classify(record.id) is not EvidenceKind.MEMORY


# --------------------------------------------------------------------------
# Cross-kind authority
# --------------------------------------------------------------------------


def test_owned_operations_refuse_every_other_kind() -> None:
    for kind, reference in CANONICAL.items():
        if kind in OWNED_MEMORY_KINDS:
            assert require_kind(
                reference, EvidenceKind.MEMORY, operation="correction"
            ).kind is EvidenceKind.MEMORY
            continue
        with pytest.raises(EvidenceKindMismatch) as caught:
            require_kind(reference, EvidenceKind.MEMORY, operation="correction")
        message = str(caught.value)
        assert kind.label in message
        assert "correction" in message


def test_source_owned_refusals_name_the_real_authority() -> None:
    for kind in (EvidenceKind.IMPORTED, EvidenceKind.CORPUS):
        with pytest.raises(EvidenceKindMismatch) as caught:
            require_kind(CANONICAL[kind], EvidenceKind.MEMORY, operation="forget")
        message = str(caught.value)
        assert "source" in message or "file" in message


def test_require_kind_runs_before_any_lookup() -> None:
    # No candidate collection is consulted: a wrong-kind reference is refused
    # on the reference alone.
    with pytest.raises(EvidenceKindMismatch):
        resolve(
            CANONICAL[EvidenceKind.CORPUS],
            [CANONICAL[EvidenceKind.CORPUS]],
            expected=EvidenceKind.MEMORY,
            operation="inspect",
        )


# --------------------------------------------------------------------------
# Human rendering and collision
# --------------------------------------------------------------------------


def test_ordinary_rendering_is_128_bits() -> None:
    reference = memory_id("an ordinary memory")
    rendered = abbreviate(reference)
    assert rendered.startswith("mem_")
    assert len(rendered) == len("mem_") + ABBREVIATED_BODY_LENGTH
    assert reference.startswith(rendered)


def test_rendering_lengthens_only_against_a_real_collision() -> None:
    shared = "c" * ABBREVIATED_BODY_LENGTH
    first, second = colliding_refs(EvidenceKind.MEMORY, shared, "1", "2")
    lone = f"mem_{'d' * CANONICAL_BODY_LENGTH}"

    assert len(abbreviate(first, among=[lone])) == len("mem_") + ABBREVIATED_BODY_LENGTH
    lengthened = abbreviate(first, among=[second, lone])
    assert len(lengthened) > len("mem_") + ABBREVIATED_BODY_LENGTH
    assert first.startswith(lengthened)
    assert not second.startswith(lengthened)


def test_rendering_ignores_a_collision_in_another_namespace() -> None:
    shared = "e" * ABBREVIATED_BODY_LENGTH
    (memory,) = colliding_refs(EvidenceKind.MEMORY, shared, "1")
    (corpus,) = colliding_refs(EvidenceKind.CORPUS, shared, "2")
    assert len(abbreviate(memory, among=[corpus])) == len("mem_") + ABBREVIATED_BODY_LENGTH


def test_bulk_rendering_lengthens_collisions_without_rescanning_peers() -> None:
    shared = "9" * ABBREVIATED_BODY_LENGTH
    first, second = colliding_refs(EvidenceKind.MEMORY, shared, "1", "2")
    lone = memory_id("a separate reference")

    labels = abbreviate_many([first, second, lone, first])

    assert len(labels) == 4
    assert labels[0] == labels[3]
    assert labels[0] != labels[1]
    assert first.startswith(labels[0])
    assert second.startswith(labels[1])
    assert len(labels[2]) == len("mem_") + ABBREVIATED_BODY_LENGTH


def test_a_self_abbreviation_is_not_treated_as_a_distinct_peer() -> None:
    reference = memory_id("one referent")
    assert abbreviate(reference, among=[abbreviate(reference)]) == abbreviate(reference)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def test_resolution_returns_the_one_canonical_match() -> None:
    reference = memory_id("resolvable")
    others = [memory_id(f"other {index}") for index in range(20)]
    assert resolve(abbreviate(reference), [reference, *others]) == reference


def test_ambiguity_is_refused_and_names_the_exact_longer_references() -> None:
    shared = "f" * ABBREVIATED_BODY_LENGTH
    first, second = colliding_refs(EvidenceKind.MEMORY, shared, "1", "2")
    with pytest.raises(AmbiguousEvidenceReference) as caught:
        resolve(f"mem_{shared}", [first, second])
    assert set(caught.value.matches) == {first, second}
    assert first in str(caught.value)
    assert second in str(caught.value)


def test_no_resolver_selects_a_first_match() -> None:
    shared = "b" * ABBREVIATED_BODY_LENGTH
    first, second = colliding_refs(EvidenceKind.MEMORY, shared, "1", "2")
    # Order must not decide the answer: both orderings refuse identically.
    for candidates in ([first, second], [second, first]):
        with pytest.raises(AmbiguousEvidenceReference) as caught:
            resolve(f"mem_{shared}", candidates)
        assert set(caught.value.matches) == {first, second}


def test_one_referent_seen_twice_is_not_an_ambiguity() -> None:
    reference = CANONICAL[EvidenceKind.MEMORY]
    assert resolve(abbreviate(reference), [reference, reference]) == reference


def test_resolution_refuses_a_noncanonical_candidate() -> None:
    reference = CANONICAL[EvidenceKind.MEMORY]
    with pytest.raises(MalformedEvidenceReference, match="abbreviation"):
        resolve(abbreviate(reference), [abbreviate(reference)])


def test_an_unmatched_reference_is_unknown_not_silently_dropped() -> None:
    with pytest.raises(UnknownEvidenceReference):
        resolve(CANONICAL[EvidenceKind.MEMORY], [memory_id("something else")])


def test_resolution_never_crosses_namespaces() -> None:
    shared = "a" * ABBREVIATED_BODY_LENGTH
    (memory,) = colliding_refs(EvidenceKind.MEMORY, shared, "1")
    (corpus,) = colliding_refs(EvidenceKind.CORPUS, shared, "1")
    assert resolve(f"mem_{shared}", [memory, corpus]) == memory
    assert resolve(f"corp_{shared}", [memory, corpus]) == corpus


# --------------------------------------------------------------------------
# The persisted grammar matches the parsed one
# --------------------------------------------------------------------------


def test_the_sql_check_admits_exactly_what_the_parser_admits() -> None:
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE probe (reference TEXT CHECK ("
        + sql_reference_check("reference", EvidenceKind.MEMORY)
        + "))"
    )
    conn.execute("INSERT INTO probe VALUES (?)", (CANONICAL[EvidenceKind.MEMORY],))
    for rejected in (
        CANONICAL[EvidenceKind.CORPUS],
        f"mem_{'a' * ABBREVIATED_BODY_LENGTH}",
        f"mem_{'A' * CANONICAL_BODY_LENGTH}",
        "a" * CANONICAL_BODY_LENGTH,
    ):
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO probe VALUES (?)", (rejected,))


# --------------------------------------------------------------------------
# Imported memory is projected exactly as owned memory is
# --------------------------------------------------------------------------


def test_the_index_projects_imported_memory_as_well_as_owned() -> None:
    """Both memory namespaces reach the index; neither is refused there.

    Imported memory is searchable evidence and is projected by the same path
    as owned memory. A projection gate narrowed to owned memory alone fails
    every index build for a store that holds one imported record, so this
    pins both the minter and the persisted grammar it writes into.
    """
    from daecore.storage.index.chunk_projection import memory_chunk_id
    from daecore.storage.index.schema import chunks_ddl

    owned = memory_id("an owned observation")
    imported = derive(EvidenceKind.IMPORTED, "native:some-source-uid")

    # The minter admits both, unchanged.
    assert memory_chunk_id(owned) == owned
    assert memory_chunk_id(imported) == imported

    # And so does the persisted grammar the projection writes into: the
    # shipped DDL must carry an imported clause for the row identity and for
    # the memory reference it mirrors, or the build fails on the first
    # imported record.
    ddl = chunks_ddl()
    assert sql_reference_check(
        "id",
        (EvidenceKind.CORPUS, EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
    ) in ddl
    assert sql_reference_check(
        "memory_id",
        (EvidenceKind.MEMORY, EvidenceKind.IMPORTED),
    ) in ddl


def test_the_index_still_refuses_a_non_memory_projection_reference() -> None:
    from daecore.storage.index.chunk_projection import memory_chunk_id

    for rejected in (
        CANONICAL[EvidenceKind.EVENT],
        CANONICAL[EvidenceKind.CORRECTION],
    ):
        with pytest.raises(EvidenceKindMismatch):
            memory_chunk_id(rejected)


def test_the_index_refuses_an_abbreviated_memory_projection_reference() -> None:
    from daecore.storage.index.chunk_projection import memory_chunk_id

    with pytest.raises(MalformedEvidenceReference, match="abbreviation"):
        memory_chunk_id(abbreviate(CANONICAL[EvidenceKind.MEMORY]))
