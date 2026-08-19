from __future__ import annotations

import pytest

from daecore.memory.coordinates import (
    Attention,
    Governance,
    Origin,
    Standing,
    governance,
    normalize_origin_subtype,
    recallable,
    salience_floor,
    standing,
    validate_coordinate_vocabulary_uniqueness,
)


def test_closed_coordinate_vocabularies_are_globally_unique() -> None:
    validate_coordinate_vocabulary_uniqueness()


@pytest.mark.parametrize(
    ("origin", "subtype", "expected"),
    [
        (Origin.DECLARED, None, Standing.CANONICAL),
        (Origin.DISCOVERED, "convention", Standing.CANONICAL),
        (Origin.DISCOVERED, "cascade", Standing.PROVISIONAL),
        (Origin.AUTHORED, "codex", Standing.PROVISIONAL),
        (Origin.IMPORTED, "cursor", Standing.PROVISIONAL),
        (Origin.DERIVED, "coactivation", Standing.PROVISIONAL),
    ],
)
def test_standing_is_total_and_origin_only(origin, subtype, expected) -> None:
    assert standing(origin, subtype) is expected


def test_governance_is_owned_only_for_daecore_owned_origins() -> None:
    assert governance(Origin.AUTHORED) is Governance.OWNED
    assert governance(Origin.DERIVED) is Governance.OWNED
    assert governance(Origin.DECLARED) is Governance.MIRRORED
    assert governance(Origin.DISCOVERED) is Governance.MIRRORED
    assert governance(Origin.IMPORTED) is Governance.MIRRORED


def test_open_subtype_normalization_rejects_reserved_and_closed_tokens() -> None:
    assert normalize_origin_subtype(Origin.AUTHORED, "Claude Code") == "claude-code"
    with pytest.raises(ValueError, match="reserved"):
        normalize_origin_subtype(Origin.AUTHORED, "system")
    assert (
        normalize_origin_subtype(
            Origin.AUTHORED,
            "system",
            allow_reserved=True,
        )
        == "system"
    )
    # The closed set is derived from the coordinate enums, so it tracks them:
    # `candidate` stopped being an attention value and stopped colliding,
    # while the surviving two-state axis still does.
    with pytest.raises(ValueError, match="collides"):
        normalize_origin_subtype(Origin.IMPORTED, "dormant")
    assert normalize_origin_subtype(Origin.IMPORTED, "candidate") == "candidate"


def test_reactive_recallability_is_structural_only() -> None:
    # Attention is deliberately NOT a parameter: reactive search is lossless
    # across attention states, so a dormant current revision stays eligible
    # and only served-ness and integrity holds can remove a row.
    import inspect

    assert [
        name
        for name in inspect.signature(recallable).parameters
    ] == ["in_index", "held"]
    assert recallable(in_index=True)
    assert recallable(in_index=True, held=False)
    assert not recallable(in_index=True, held=True)
    assert not recallable(in_index=False)


def test_salience_floor_gates_the_corpus_and_memory_lanes_separately() -> None:
    corpus = {"in_index": True, "from_corpus": True, "attention": None}
    assert salience_floor(**corpus, corpus_state="live")
    assert not salience_floor(**corpus, corpus_state="sealed")
    # A sealed chunk is retired serving state; no override resurrects it.
    assert not salience_floor(**corpus, corpus_state="sealed", operator_override=True)

    memory = {"in_index": True, "from_corpus": False}
    # Active is a dormancy fact, not an authorization: it cannot open the
    # floor by itself.
    assert not salience_floor(**memory, attention=Attention.ACTIVE)
    assert salience_floor(**memory, attention=Attention.ACTIVE, operator_override=True)
    assert not salience_floor(
        **memory, attention=Attention.DORMANT, operator_override=True
    )
    # A MIRRORED record has no attention and no Daecore lifecycle, so it must
    # take the memory branch rather than falling through to the corpus one.
    assert not salience_floor(**memory, attention=None)
    assert not salience_floor(**memory, attention=None, corpus_state="live")
