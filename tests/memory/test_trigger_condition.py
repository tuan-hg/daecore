"""Tests for trigger_condition field on MemoryRecord (Phase P1.1 + P1.2).

P1.1: round-trip preservation and absent-→-None default.
P1.2: typed validation for memory_kind='procedural' records.
"""
from __future__ import annotations

import pytest

from daecore.memory.schema import MemoryRecord, MemoryTier
from daecore.memory.validation import (
    RecordValidationError,
    validate_record,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _procedural() -> MemoryRecord:
    """A valid procedural record with a well-formed trigger_condition."""
    return MemoryRecord(
        id='mem_proc_test',
        content='fire when editing payments',
        tier=MemoryTier.LONG,
        types=['pattern'],
        content_type='pattern',
        epistemic_class='canonical',
        lifecycle_state='active',
        validation_status='empirically_validated',
        action_vector='guard',
        memory_kind='procedural',
        zone='payments',
        trigger_condition={
            'zone_match': ['payments', 'ledger'],
            'tool_match': ['Edit', 'Write'],
            'content_pattern': 'transfer',
            'require_all': False,
            'cooldown_seconds': 300,
            'max_fires_per_session': 3,
            'activation_threshold': 0.7,
        },
    )


def _non_procedural() -> MemoryRecord:
    """A non-procedural record with trigger_condition set (validates as dict only)."""
    return MemoryRecord(
        id='mem_sem_test',
        content='semantic fact',
        tier=MemoryTier.LONG,
        types=['pattern'],
        content_type='pattern',
        epistemic_class='canonical',
        lifecycle_state='active',
        validation_status='empirically_validated',
        action_vector='inform',
        memory_kind='semantic',
        zone='unanchored',
        trigger_condition=None,
    )


# ---------------------------------------------------------------------------
# P1.1 — Schema round-trip
# ---------------------------------------------------------------------------

class TriggerConditionRoundTripTests:
    """trigger_condition round-trips through to_dict/from_dict."""

    def test_round_trip_preserves_trigger_condition(self) -> None:
        rec = _procedural()
        d = rec.to_dict()
        assert d['trigger_condition'] == rec.trigger_condition

        restored = MemoryRecord.from_dict(d)
        assert restored.trigger_condition == rec.trigger_condition

    def test_absent_trigger_condition_defaults_to_none(self) -> None:
        rec = _non_procedural()
        assert rec.trigger_condition is None

    def test_absent_key_in_dict_restores_to_none(self) -> None:
        rec = _procedural()
        d = rec.to_dict()
        del d['trigger_condition']
        restored = MemoryRecord.from_dict(d)
        assert restored.trigger_condition is None

    def test_none_trigger_condition_serialises_as_none(self) -> None:
        rec = _non_procedural()
        d = rec.to_dict()
        assert d['trigger_condition'] is None

    def test_empty_dict_trigger_condition_round_trips(self) -> None:
        """An empty dict is a legitimate (though vacuous) trigger_condition."""
        rec = MemoryRecord(
            id='mem_empty_tc',
            content='c',
            tier=MemoryTier.LONG,
            types=['observation'],
            content_type='observation',
            epistemic_class='canonical',
            lifecycle_state='active',
            validation_status='empirically_validated',
            action_vector='inform',
            memory_kind='semantic',
            zone='unanchored',
            trigger_condition={},
        )
        d = rec.to_dict()
        restored = MemoryRecord.from_dict(d)
        assert restored.trigger_condition == {}


# ---------------------------------------------------------------------------
# P1.2 — Typed validation for memory_kind='procedural'
# ---------------------------------------------------------------------------

class TriggerConditionValidationTests:
    """validate_record enforces v1 trigger_condition shape for procedural records."""

    def test_valid_full_v1_trigger_condition_accepted(self) -> None:
        validate_record(_procedural())  # no raise

    def test_valid_partial_trigger_condition_accepted(self) -> None:
        """Not all v1 keys are required — a subset is still valid."""
        rec = _procedural()
        rec.trigger_condition = {'zone_match': ['api'], 'require_all': True}
        validate_record(rec)  # no raise

    def test_none_trigger_condition_on_procedural_accepted(self) -> None:
        rec = _procedural()
        rec.trigger_condition = None
        validate_record(rec)  # no raise

    def test_unknown_key_raises_unknown_trigger_field(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {
            'zone_match': ['payments'],
            'not_a_v1_key': 'surprise',
        }
        with pytest.raises(RecordValidationError, match='unknown_trigger_field'):
            validate_record(rec)

    def test_multiple_unknown_keys_reported(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {
            'zone_match': ['api'],
            'bad_key_1': True,
            'bad_key_2': 42,
        }
        with pytest.raises(RecordValidationError, match='unknown_trigger_field'):
            validate_record(rec)

    def test_zone_match_non_list_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'zone_match': 'not_a_list'}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_zone_match_list_of_non_strings_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'zone_match': [1, 2, 3]}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_tool_match_non_list_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'tool_match': 'Edit'}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_content_pattern_non_string_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'content_pattern': 123}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_require_all_non_bool_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'require_all': 1}  # int, not bool
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_cooldown_seconds_non_int_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'cooldown_seconds': 'five'}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_cooldown_seconds_bool_raises_malformed(self) -> None:
        """bool is a subclass of int; explicit bool check required."""
        rec = _procedural()
        rec.trigger_condition = {'cooldown_seconds': True}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_max_fires_per_session_non_int_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'max_fires_per_session': 3.5}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_activation_threshold_non_float_raises_malformed(self) -> None:
        rec = _procedural()
        rec.trigger_condition = {'activation_threshold': 'high'}
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_activation_threshold_int_accepted(self) -> None:
        """int is a valid activation_threshold (numeric)."""
        rec = _procedural()
        rec.trigger_condition = {'activation_threshold': 1}
        validate_record(rec)  # no raise

    def test_trigger_condition_non_dict_raises_malformed(self) -> None:
        """trigger_condition must be dict or None, never a primitive."""
        rec = _procedural()
        rec.trigger_condition = 'zone:payments'  # type: ignore[assignment]
        with pytest.raises(RecordValidationError, match='trigger_shape_malformed'):
            validate_record(rec)

    def test_non_procedural_record_with_dict_trigger_condition_not_validated(self) -> None:
        """Trigger-condition shape validation applies only to procedural records."""
        rec = MemoryRecord(
            id='mem_sem_tc',
            content='semantic fact',
            tier=MemoryTier.LONG,
            types=['pattern'],
            content_type='pattern',
            epistemic_class='canonical',
            lifecycle_state='active',
            validation_status='empirically_validated',
            action_vector='inform',
            memory_kind='semantic',
            zone='unanchored',
            trigger_condition={'bad_key': 'ignored_for_non_procedural'},
        )
        validate_record(rec)  # no raise — shape not enforced outside procedural
