"""Facet-confidence schema and migration invariants."""
from __future__ import annotations

import types

import pytest

from daecore.memory import MemoryEventType, MemoryStore, MemoryTier
from daecore.memory.migrations.content_migration import needs_migration
from daecore.memory.migrations.facet_confidence import (
    migrate_facet_confidence_payload,
    read_migrating_record,
)
from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryRecord


def _legacy_payload(**updates) -> dict:
    payload = {
        'schema_version': 3,
        'id': 'mem_legacy_confidence',
        'content': 'A constraint with an attributable classifier stamp.',
        'tier': 'long',
        'state': 'active',
        'types': ['constraint', 'mechanism'],
        'confidence': 0.99,
        'facet_posteriors': {'constraint': 0.42, 'mechanism': 0.91},
        'classifier_version': 'classifier-v1',
        'tau_version': 'tau-v1',
    }
    payload.update(updates)
    return payload


def test_migration_discards_legacy_value_and_derives_primary_posterior() -> None:
    original = _legacy_payload()

    migrated = migrate_facet_confidence_payload(original)

    assert original['confidence'] == 0.99
    assert 'confidence' not in migrated
    assert migrated['facet_confidence'] == 0.42
    assert migrated['schema_version'] == MEMORY_SCHEMA_VERSION


@pytest.mark.parametrize('legacy_key', ['type', 'kind'])
def test_migration_accepts_single_key_v1_type_shapes(legacy_key: str) -> None:
    payload = _legacy_payload(schema_version=1)
    payload.pop('types')
    payload[legacy_key] = 'constraint'

    migrated = migrate_facet_confidence_payload(payload)
    record = read_migrating_record(payload)

    assert migrated['facet_confidence'] == 0.42
    assert 'confidence' not in migrated
    assert record.types == ['constraint']
    assert record.facet_confidence == 0.42


@pytest.mark.parametrize(
    ('updates',),
    [
        ({'facet_posteriors': None},),
        ({'classifier_version': None},),
        ({'tau_version': None},),
        ({'facet_posteriors': {'mechanism': 0.91}},),
    ],
)
def test_migration_marks_incomplete_stamps_pending(updates: dict) -> None:
    migrated = migrate_facet_confidence_payload(_legacy_payload(**updates))

    assert migrated['facet_confidence'] is None


def test_record_derives_score_instead_of_accepting_caller_override() -> None:
    record = MemoryRecord(
        id='mem_derived_confidence',
        content='Primary-facet posterior is the only score authority.',
        tier=MemoryTier.LONG,
        types=['constraint', 'mechanism'],
        facet_confidence=0.99,
        facet_posteriors={'constraint': 0.42, 'mechanism': 0.91},
        classifier_version='classifier-v1',
        tau_version='tau-v1',
    )

    assert record.facet_confidence == 0.42
    payload = record.to_dict()
    assert payload['facet_confidence'] == 0.42
    assert 'confidence' not in payload


def test_ordinary_legacy_read_never_copies_overloaded_value() -> None:
    record = MemoryRecord.from_dict(
        _legacy_payload(
            facet_posteriors=None,
            classifier_version=None,
            tau_version=None,
        )
    )

    assert record.facet_confidence is None
    assert 'confidence' not in record.to_dict()


def test_complete_observation_residual_stamp_converges_without_a_score() -> None:
    posteriors = {
        'trap': 0.02,
        'decision': 0.04,
        'constraint': 0.03,
        'mechanism': 0.05,
        'procedure': 0.01,
    }
    record = MemoryRecord(
        id='mem_observation_residual',
        content='No routed facet crossed its threshold.',
        tier=MemoryTier.SHORT,
        types=['observation'],
        facet_posteriors=posteriors,
        classifier_version='classifier-v1',
        tau_version='tau-v1',
    )

    assert record.facet_confidence is None
    assert needs_migration(record) is False


def test_incomplete_observation_residual_stamp_remains_pending() -> None:
    record = MemoryRecord(
        id='mem_observation_partial',
        content='A partial map is not a complete residual stamp.',
        tier=MemoryTier.SHORT,
        types=['observation'],
        facet_posteriors={'trap': 0.02},
        classifier_version='classifier-v1',
        tau_version='tau-v1',
    )

    assert record.facet_confidence is None
    assert needs_migration(record) is True


@pytest.mark.parametrize('invalid', [1.01, float('nan')])
def test_read_coerces_invalid_persisted_posteriors_to_pending(invalid: float) -> None:
    record = MemoryRecord.from_dict(
        _legacy_payload(facet_posteriors={'constraint': invalid})
    )

    assert record.facet_posteriors is None
    assert record.facet_confidence is None
    assert needs_migration(record) is True


def test_remember_rejects_retired_confidence_parameter(tmp_path) -> None:
    store = MemoryStore(types.SimpleNamespace(repo_root=tmp_path))

    with pytest.raises(TypeError, match='confidence'):
        store.remember('No trust-score override.', confidence=0.9)


def test_validation_activation_does_not_mutate_facet_score(tmp_path) -> None:
    store = MemoryStore(types.SimpleNamespace(repo_root=tmp_path))
    record = store.remember(
        'Validated use changes lifecycle evidence, not classifier output.',
        types=['constraint'],
        facet_posteriors={'constraint': 0.73},
        classifier_version='classifier-v1',
        tau_version='tau-v1',
    )

    activated = store.activate(record.id, MemoryEventType.VALIDATED)

    assert activated.facet_confidence == 0.73
    assert activated.validated_use_count == 1
