from __future__ import annotations

import pytest

from daecore import classifier_facets
from daecore.memory.records import coordinates
from daecore.memory.records.coordinates import (
    Governance,
    Origin,
    governance,
    normalize_origin_subtype,
    validate_coordinate_vocabulary_uniqueness,
)


def test_closed_coordinate_vocabularies_are_globally_unique() -> None:
    validate_coordinate_vocabulary_uniqueness()


def test_routing_facets_derive_from_the_classifier_facet_leaf() -> None:
    assert classifier_facets.CLASSIFIER_FACETS == (
        "trap",
        "decision",
        "constraint",
        "mechanism",
        "procedure",
    )
    assert coordinates.ROUTING_FACETS == {*classifier_facets.CLASSIFIER_FACETS, "observation"}
    # The leaf is the only import route for the facet names.
    assert not hasattr(coordinates, "CLASSIFIER_FACETS")


def test_governance_is_owned_only_for_daecore_owned_origins() -> None:
    assert governance(Origin.AUTHORED) is Governance.OWNED
    assert governance(Origin.DECLARED) is Governance.MIRRORED
    assert governance(Origin.DISCOVERED) is Governance.MIRRORED
    assert governance(Origin.IMPORTED) is Governance.MIRRORED


def test_retired_derived_origin_is_refused() -> None:
    with pytest.raises(ValueError):
        normalize_origin_subtype('derived', 'coactivation')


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
