"""Legacy record reads get current-schema defaults without trust inflation."""
from __future__ import annotations

from daecore.memory.coordinates import (
    ActionVector,
    EpistemicClass,
    LifecycleState,
    MemoryKind,
    ValidationStatus,
)
from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryRecord


def _v1_payload(extra: dict | None = None) -> dict:
    base = {
        'schema_version': 1,
        'id': 'mem_legacy',
        'content': 'legacy content',
        'tier': 'long',
        'state': 'active',
        'source': 'mcp',
        'source_origin': 'stamped',
        'types': ['trap'],
        'scope': None,
        'confidence': 0.7,
        'strength': 0.82,
        'base_half_life_hours': 3600.0,
        'created_at': '2026-04-01T00:00:00Z',
        'updated_at': '2026-04-01T00:00:00Z',
        'last_activated_at': None,
        'recall_count': 0,
        'successful_use_count': 0,
        'validated_use_count': 0,
        'conflict_count': 0,
        'activation_count': 0,
        'linked_memory_ids': [],
        'distinct_recall_queries': [],
        'tags': [],
        'evidence': {},
        'superseded_by': None,
        'metadata': {'_daecore_provenance': 'imported:claude-project'},
    }
    if extra:
        base.update(extra)
    return base


def test_v1_reads_with_backfilled_defaults() -> None:
    rec = MemoryRecord.from_dict(_v1_payload())
    # content_type derived from types[0]
    assert rec.content_type == 'trap'
    # action_vector derived from content_type default
    assert rec.action_vector == ActionVector.GUARD.value
    # memory_kind derived from content_type default
    assert rec.memory_kind == MemoryKind.SEMANTIC.value
    # lifecycle_state defaults active
    assert rec.lifecycle_state == LifecycleState.ACTIVE.value
    # zone defaults unanchored
    assert rec.zone == 'unanchored'
    # observed_at defaults to created_at for legacy records.
    assert rec.observed_at is not None
    assert rec.observed_at.isoformat().startswith('2026-04-01')


def test_v1_epistemic_class_derived_from_imported_provenance() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'imported:claude-project'}}
    ))
    assert rec.epistemic_class == EpistemicClass.IMPORTED.value


def test_v1_epistemic_class_derived_from_manual_source_provenance() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'manual-source'}}
    ))
    assert rec.epistemic_class == EpistemicClass.CONFIRMED.value


def test_v1_epistemic_class_derived_from_agent_provenance() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'daecore_remember:claude-code'}}
    ))
    assert rec.epistemic_class == EpistemicClass.AGENT_AUTHORED.value


def test_v1_epistemic_class_derived_from_auto_detected_provenance() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'auto-detected'}}
    ))
    assert rec.epistemic_class == EpistemicClass.OBSERVED_RUNTIME.value
    # auto-detected is one of the empirically-validated classes
    assert rec.validation_status == ValidationStatus.EMPIRICALLY_VALIDATED.value


def test_v1_epistemic_class_accepts_exact_observed_runtime_provenance() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'observed_runtime'}}
    ))
    assert rec.epistemic_class == EpistemicClass.OBSERVED_RUNTIME.value
    assert rec.validation_status == ValidationStatus.EMPIRICALLY_VALIDATED.value


def test_v1_validation_status_from_canonical_class() -> None:
    # canonical/confirmed/observed_runtime derive empirically_validated status.
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'manual-source'}}
    ))
    assert rec.validation_status == ValidationStatus.EMPIRICALLY_VALIDATED.value


def test_legacy_user_confirmed_epistemic_class_remaps_to_confirmed() -> None:
    # A record persisted with the pre-rename 'user_confirmed' literal must
    # deserialize to the renamed 'confirmed' value WITHOUT raising in
    # validate_record (which from_dict invokes), so stores written before the
    # rename stay readable and floor-eligible.
    rec = MemoryRecord.from_dict(_v1_payload({'epistemic_class': 'user_confirmed'}))
    assert rec.epistemic_class == EpistemicClass.CONFIRMED.value
    assert rec.validation_status == ValidationStatus.EMPIRICALLY_VALIDATED.value


def test_legacy_user_confirmed_provenance_derives_confirmed() -> None:
    # A record with NO explicit epistemic_class but provenance == 'user_confirmed'
    # (the pre-rename literal) must DERIVE the renamed 'confirmed' class — not fall
    # through to the fail-closed catch-all and silently drop out of the floor.
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'user_confirmed'}}
    ))
    assert rec.epistemic_class == EpistemicClass.CONFIRMED.value


def test_v1_validation_status_unverified_for_synth_class() -> None:
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'derived_synthesis'}}
    ))
    assert rec.epistemic_class == EpistemicClass.DERIVED_SYNTHESIS.value
    assert rec.validation_status == ValidationStatus.UNVERIFIED.value


def test_v1_refuted_epistemic_class_migrates_to_lifecycle_refuted() -> None:
    # refuted epistemic_class moves to lifecycle_state=refuted +
    # epistemic_class falls back to imported (lowest non-synth) when prior unrecoverable
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'refuted'}}
    ))
    assert rec.lifecycle_state == LifecycleState.REFUTED.value
    assert rec.epistemic_class == EpistemicClass.IMPORTED.value


def test_v1_explicit_refuted_epistemic_field_migrates_to_lifecycle_refuted() -> None:
    rec = MemoryRecord.from_dict(_v1_payload({'epistemic_class': 'refuted'}))
    assert rec.lifecycle_state == LifecycleState.REFUTED.value
    assert rec.epistemic_class == EpistemicClass.IMPORTED.value


def test_unknown_provenance_falls_back_to_lowest_trust_class() -> None:
    # Fail-closed: a record with no explicit epistemic_class and an
    # unrecognized provenance string gets the lowest-trust class, so an
    # unknown origin never inherits unearned trust.
    rec = MemoryRecord.from_dict(_v1_payload(
        {'metadata': {'_daecore_provenance': 'totally-unrecognized-origin'}}
    ))
    assert rec.epistemic_class == EpistemicClass.DERIVED_SYNTHESIS.value


def test_current_emit_after_v1_read_is_complete() -> None:
    # Reading v1 then re-emitting must produce the current payload shape.
    rec = MemoryRecord.from_dict(_v1_payload())
    payload = rec.to_dict()
    assert payload['schema_version'] == MEMORY_SCHEMA_VERSION
    for field in [
        'content_type', 'epistemic_class', 'lifecycle_state',
        'validation_status', 'action_vector', 'memory_kind',
        'zone', 'code_anchors', 'observed_at',
    ]:
        assert field in payload
