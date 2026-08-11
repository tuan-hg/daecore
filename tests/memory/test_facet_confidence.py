"""Classifier-derived facet-confidence invariants for the current schema."""
from __future__ import annotations

import types

import pytest

from daecore.memory import MemoryEventType, MemoryTier
from daecore.memory.schema import MemoryRecord, derive_facet_confidence
from daecore.memory.store import MemoryStore


def test_primary_routing_facet_owns_confidence() -> None:
    record = MemoryRecord(
        id="mem_derived_confidence",
        content="Primary-facet posterior is the only score authority.",
        tier=MemoryTier.LONG,
        content_types=["constraint", "mechanism"],
        facet_confidence=0.99,
        facet_posteriors={"constraint": 0.42, "mechanism": 0.91},
        classifier_version="classifier-v1",
        tau_version="tau-v1",
    )

    assert record.facet_confidence == 0.42
    assert record.to_dict()["facet_confidence"] == 0.42


def test_incomplete_classifier_stamp_has_no_confidence() -> None:
    assert derive_facet_confidence(
        ["constraint"],
        {"mechanism": 0.91},
        "classifier-v1",
        "tau-v1",
    ) is None


def test_complete_observation_residual_has_no_synthetic_posterior() -> None:
    posteriors = {
        "trap": 0.02,
        "decision": 0.04,
        "constraint": 0.03,
        "mechanism": 0.05,
        "procedure": 0.01,
    }

    record = MemoryRecord(
        id="mem_observation_residual",
        content="No routed facet crossed its threshold.",
        tier=MemoryTier.SHORT,
        content_types=["observation"],
        facet_posteriors=posteriors,
        classifier_version="classifier-v1",
        tau_version="tau-v1",
    )

    assert record.facet_confidence is None


@pytest.mark.parametrize("invalid", [1.01, float("nan"), True])
def test_invalid_posterior_is_rejected_at_schema_boundary(invalid: object) -> None:
    with pytest.raises(ValueError, match="facet posterior"):
        MemoryRecord(
            id="mem_invalid_posterior",
            content="Malformed classifier output.",
            tier=MemoryTier.SHORT,
            facet_posteriors={"constraint": invalid},
            classifier_version="classifier-v1",
            tau_version="tau-v1",
        )


def test_remember_rejects_retired_general_confidence_parameter(tmp_path) -> None:
    store = MemoryStore(types.SimpleNamespace(repo_root=tmp_path))

    with pytest.raises(TypeError, match="confidence"):
        store.remember("No trust-score override.", confidence=0.9)


def test_operator_validation_establishes_without_changing_classifier_score(tmp_path) -> None:
    store = MemoryStore(types.SimpleNamespace(repo_root=tmp_path))
    record = store.remember(
        "Validated use changes attention evidence, not classifier output.",
        content_types=["constraint"],
        facet_posteriors={"constraint": 0.73},
        classifier_version="classifier-v1",
        tau_version="tau-v1",
    )

    activated = store.activate(
        record.id,
        MemoryEventType.VALIDATED,
        operator_attributed=True,
    )

    assert activated.facet_confidence == 0.73
    assert activated.validated_use_count == 1
    assert activated.attention.value == "established"
