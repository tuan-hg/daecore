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
    with pytest.raises(ValueError, match="collides"):
        normalize_origin_subtype(Origin.IMPORTED, "candidate")


def test_recallable_distinguishes_corpus_and_store_records() -> None:
    assert recallable(in_index=True, attention=None)
    assert recallable(in_index=True, attention=Attention.CANDIDATE)
    assert recallable(in_index=True, attention=Attention.ESTABLISHED)
    assert recallable(in_index=True, attention=Attention.DORMANT)
    assert not recallable(
        in_index=True,
        attention=Attention.DORMANT,
        include_dormant=False,
    )
    assert not recallable(in_index=True, attention=None, held=True)


def test_salience_floor_is_structural_and_establishment_gated() -> None:
    assert salience_floor(in_index=True, attention=None, corpus_state="live")
    assert not salience_floor(in_index=True, attention=None, corpus_state="sealed")
    assert salience_floor(in_index=True, attention=Attention.ESTABLISHED)
    assert not salience_floor(in_index=True, attention=Attention.CANDIDATE)
    assert salience_floor(
        in_index=True,
        attention=Attention.CANDIDATE,
        operator_override=True,
    )
