"""Round-trip tests for MemoryRecord schema v2 (to_dict ↔ from_dict)."""
from __future__ import annotations

from datetime import UTC, datetime

from daecore.memory.coordinates import (
    ActionVector,
    ContentType,
    EpistemicClass,
    LifecycleState,
    MemoryKind,
    ValidationStatus,
)
from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryRecord, MemoryTier


def _make_v2_record() -> MemoryRecord:
    return MemoryRecord(
        id='mem_test',
        content='test content',
        tier=MemoryTier.LONG,
        types=['trap'],
        content_type=ContentType.TRAP.value,
        epistemic_class=EpistemicClass.OBSERVED_RUNTIME.value,
        lifecycle_state=LifecycleState.ACTIVE.value,
        validation_status=ValidationStatus.EMPIRICALLY_VALIDATED.value,
        action_vector=ActionVector.GUARD.value,
        memory_kind=MemoryKind.SEMANTIC.value,
        zone='api.transactions',
        code_anchors=[{
            'file_path_pattern': 'api/src/transactions/x.ts',
            'symbol_name': 'svc',
            'ast_node_hash': 'h1',
        }],
        valid_at=datetime(2026, 5, 26, tzinfo=UTC),
        invalid_at=None,
        observed_at=datetime(2026, 5, 26, tzinfo=UTC),
        superseded_at=None,
    )


def test_memory_schema_version_is_current() -> None:
    assert MEMORY_SCHEMA_VERSION == 4


def test_v2_record_round_trips_through_dict() -> None:
    rec = _make_v2_record()
    payload = rec.to_dict()
    assert payload['schema_version'] == MEMORY_SCHEMA_VERSION
    assert payload['content_type'] == 'trap'
    assert payload['memory_kind'] == 'semantic'
    assert payload['zone'] == 'api.transactions'
    assert payload['valid_at'] == '2026-05-26T00:00:00Z'
    rec2 = MemoryRecord.from_dict(payload)
    assert rec2.content_type == 'trap'
    assert rec2.zone == 'api.transactions'
    assert rec2.valid_at == datetime(2026, 5, 26, tzinfo=UTC)
    assert rec2.observed_at == datetime(2026, 5, 26, tzinfo=UTC)


def test_v2_emit_serializes_code_anchors() -> None:
    rec = _make_v2_record()
    payload = rec.to_dict()
    assert isinstance(payload['code_anchors'], list)
    assert payload['code_anchors'][0]['symbol_name'] == 'svc'


def test_to_dict_includes_all_new_fields() -> None:
    rec = _make_v2_record()
    payload = rec.to_dict()
    for field in [
        'content_type', 'epistemic_class', 'lifecycle_state',
        'validation_status', 'action_vector', 'memory_kind',
        'zone', 'code_anchors',
        'valid_at', 'invalid_at', 'observed_at', 'superseded_at',
    ]:
        assert field in payload, f'missing field {field}'


def test_v2_nullable_fields_serialize_as_none() -> None:
    rec = MemoryRecord(
        id='mem_nullable', content='x', tier=MemoryTier.LONG, types=['observation'],
    )
    payload = rec.to_dict()
    # Defaults: optional datetime fields serialize as None when not set
    assert payload['invalid_at'] is None
    assert payload['superseded_at'] is None


def test_v2_read_coerces_unknown_content_type_to_observation() -> None:
    # A read boundary must not raise on a content_type retired by a later
    # schema (e.g. the pre-5-facet 'design'): read_records() runs from_dict on
    # every row, so one such record would make the entire store unreadable.
    # Coerce to OBSERVATION; `reclassify --all` re-stamps it. Write-side
    # enforcement stays strict — see tests/memory/test_validation.py.
    payload = _make_v2_record().to_dict()
    payload['content_type'] = 'unknown_type'
    rec = MemoryRecord.from_dict(payload)
    assert rec.content_type == 'observation'


def test_v2_read_coerces_removed_epistemic_class_to_lowest_trust() -> None:
    # A removed epistemic_class (the pre-migration 'refuted') on a current-schema
    # row must coerce to the LOWEST-trust class on read, not raise: one legacy
    # row would otherwise poison the whole store (read_records runs from_dict on
    # every row), and a coerced record must never inherit unearned trust.
    # `reclassify --all` re-stamps it.
    from daecore.memory.coordinates import EpistemicClass
    payload = _make_v2_record().to_dict()
    payload['epistemic_class'] = 'refuted'
    rec = MemoryRecord.from_dict(payload)
    assert rec.epistemic_class in {m.value for m in EpistemicClass}
    assert rec.epistemic_class == EpistemicClass.DERIVED_SYNTHESIS.value


def test_v2_read_repairs_malformed_temporal_interval() -> None:
    # `validate_record` enforces invalid_at >= valid_at too; a persisted row
    # with invalid_at < valid_at would raise in from_dict and poison every read
    # exactly like a retired enum (read_records rebuilds every row). The read
    # boundary repairs it by dropping the malformed interval END (an open
    # bi-temporal interval, the conservative default), keeping the store
    # readable; the write path still rejects it.
    from datetime import UTC, datetime
    payload = _make_v2_record().to_dict()
    payload['valid_at'] = datetime(2026, 2, 2, tzinfo=UTC).isoformat()
    payload['invalid_at'] = datetime(2026, 1, 1, tzinfo=UTC).isoformat()  # < valid_at
    rec = MemoryRecord.from_dict(payload)
    assert rec.invalid_at is None            # malformed end dropped, no raise
    assert rec.valid_at is not None          # interval start preserved


def test_workspace_id_round_trips() -> None:
    rec = MemoryRecord(
        id='mem_ws', content='x', tier=MemoryTier.LONG, types=['observation'],
        workspace_id='ws-abc123',
    )
    payload = rec.to_dict()
    assert payload['workspace_id'] == 'ws-abc123'
    assert MemoryRecord.from_dict(payload).workspace_id == 'ws-abc123'


def test_workspace_id_defaults_none_and_reads_legacy_record() -> None:
    rec = MemoryRecord(
        id='mem_none', content='x', tier=MemoryTier.LONG, types=['observation'],
    )
    assert rec.workspace_id is None
    assert rec.to_dict()['workspace_id'] is None
    # A legacy record dict written before the field existed reads as None.
    payload = rec.to_dict()
    del payload['workspace_id']
    assert MemoryRecord.from_dict(payload).workspace_id is None
