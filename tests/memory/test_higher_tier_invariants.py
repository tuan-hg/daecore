"""Higher-tier contract and property tests for the memory module.

Defect classes covered:
  1. ENUM CONTRACT  — Attention and MemoryTier: every value survives
     to_dict/from_dict and is handled by all consumer dicts in schema.py.
  2. FORGET STATE-MACHINE  — determinism / monotonicity of pure helper
     functions (_delay_hours, _recovery_days, _selector_to_dict) and the
     cancel-after-executed guard (the state-machine "stays executed"
     invariant not covered by existing tests).
  3. SCHEMA VERSION  — MEMORY_SCHEMA_VERSION is the sole accepted token on
     Record, Edge, and Event readers and writers.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import hypothesis.strategies as st
import pytest
from hypothesis import given, settings

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, content_types, **kw):
    """Write a record with exactly ``content_types`` as its facet set."""
    posteriors = {
        facet: (0.95 if facet in content_types else 0.02)
        for facet in _TEST_FACETS
    }
    return store.remember(
        content, content_types=list(content_types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )

_PROFILE = settings(max_examples=40, deadline=2000)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config(root: Path) -> SimpleNamespace:
    """Minimal MemoryStore-compatible config using a short-rooted tmp dir."""
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _minimal_record_dict(
    *,
    tier_mode: str = 'auto',
    record_id: str = 'mem_aabbccddeeff00112233',
) -> dict:
    """Build the minimum valid current record dict for round-trip tests.

    Carries the lifecycle INPUTS only. Tier and attention are derived at read
    time from the mode and the deadlines, so neither appears here — a stored
    copy of a derived value is exactly the drift this schema removed.
    """
    from daecore.memory.schema import MEMORY_SCHEMA_VERSION
    return {
        'schema_version': MEMORY_SCHEMA_VERSION,
        'id': record_id,
        'content': 'test content for round-trip',
        'tier_mode': tier_mode,
        'origin': 'authored',
        'origin_subtype': 'agent',
        'content_types': ['observation'],
        'linked_memory_ids': [],
        'tags': [],
        'evidence': {},
        'superseded_by': None,
        'metadata': {},
        'content_type': 'observation',
        'zone': 'unanchored',
        'code_anchors': [],
        'valid_at': None,
        'invalid_at': None,
        'observed_at': None,
        'superseded_at': None,
    }


# ---------------------------------------------------------------------------
# Defect class 1: ENUM CONTRACT — Attention and MemoryTier
# ---------------------------------------------------------------------------

@pytest.mark.contract
class MemoryTierContractTests(unittest.TestCase):
    """Every MemoryTier value is handled by all consumer dicts in schema.py."""

    def test_every_tier_has_a_dormancy_deadline(self) -> None:
        from daecore.memory.lifecycle import dormancy_deadline
        from daecore.memory.schema import MemoryTier
        for tier in MemoryTier:
            self.assertGreater(
                dormancy_deadline(tier).total_seconds(), 0.0,
                f'MemoryTier.{tier.name} has no positive dormancy deadline',
            )

    def test_a_long_tier_outlives_a_short_one(self) -> None:
        # The two tiers exist to express different retention horizons; if the
        # deadlines ever coincided the axis would be decorative.
        from daecore.memory.lifecycle import dormancy_deadline
        from daecore.memory.schema import MemoryTier
        self.assertGreater(
            dormancy_deadline(MemoryTier.LONG),
            dormancy_deadline(MemoryTier.SHORT),
        )

    def test_no_strength_or_half_life_survives_the_schema(self) -> None:
        # Strength and half-life were the decayed-score model. Their absence is
        # the contract: a reintroduced default would give metadata a way to
        # re-enter ranking and retention through the back door.
        from daecore.memory import schema
        for retired in (
            'TIER_DEFAULT_STRENGTH',
            'TIER_DEFAULT_HALF_LIFE_HOURS',
            'TIER_DERIVATION_CONSERVATIVE_SHORT',
        ):
            self.assertFalse(hasattr(schema, retired), retired)

    def test_content_byte_limit_is_global_not_tier_dependent(self) -> None:
        from daecore.memory import schema

        self.assertEqual(schema.MAX_MEMORY_CONTENT_BYTES, 200 * 1024)
        self.assertFalse(hasattr(schema, 'TIER_CONTENT_BYTE_LIMITS'))

    def test_native_intake_ceiling_cannot_exceed_the_record_ceiling(self) -> None:
        # The two ceilings are separate policies that happen to coincide: a
        # source file may be admitted only if one of its chunks could still be
        # stored. Fusing them into one symbol hides that dependency.
        from daecore.memory import native_import
        from daecore.memory.schema import MAX_MEMORY_CONTENT_BYTES

        self.assertLessEqual(
            native_import.MAX_NATIVE_MEMORY_BYTES, MAX_MEMORY_CONTENT_BYTES,
        )

    def test_non_string_content_is_refused_not_stringified(self) -> None:
        from daecore.memory.schema import validate_memory_content

        with self.assertRaises(TypeError):
            validate_memory_content({'content': 'not a string'})

    def test_tier_mode_round_trips_through_record_to_dict_from_dict(self) -> None:
        """The stored lifecycle input is the MODE; tier is derived from it."""
        from daecore.memory.schema import MemoryRecord, TierMode
        for mode in TierMode:
            d = _minimal_record_dict(tier_mode=mode.value)
            rec = MemoryRecord.from_dict(d)
            self.assertEqual(rec.tier_mode, mode)
            restored = MemoryRecord.from_dict(rec.to_dict())
            self.assertEqual(restored.tier_mode, mode)
            self.assertIsNotNone(restored.effective_tier())


@pytest.mark.contract
class AttentionContractTests(unittest.TestCase):
    """Attention is derived from the dormancy deadline, never stored."""

    def test_attention_is_derived_from_the_deadline_not_a_stored_field(self) -> None:
        from datetime import timedelta

        from daecore.memory.coordinates import Attention
        from daecore.memory.schema import MemoryRecord
        from daecore.time_utils import utc_now

        now = utc_now()
        d = _minimal_record_dict()
        rec = MemoryRecord.from_dict(d)
        self.assertFalse(hasattr(rec, 'attention'))

        rec.dormant_at = now + timedelta(days=1)
        self.assertIs(rec.attention_state(now), Attention.ACTIVE)
        rec.dormant_at = now - timedelta(seconds=1)
        self.assertIs(rec.attention_state(now), Attention.DORMANT)
        # The boundary itself is dormant: `active` is strictly before it.
        rec.dormant_at = now
        self.assertIs(rec.attention_state(now), Attention.DORMANT)

    def test_the_attention_axis_is_exactly_two_states(self) -> None:
        # `candidate` and `established` were an authorization axis retrieval no
        # longer consults; re-adding one would give metadata a way back into
        # eligibility.
        from daecore.memory.coordinates import Attention
        self.assertEqual(
            {member.value for member in Attention}, {'active', 'dormant'},
        )

    def test_attention_values_are_strings(self) -> None:
        """Attention is a str-Enum so .value must be a plain string."""
        from daecore.memory.coordinates import Attention
        for attention in Attention:
            self.assertIsInstance(attention.value, str)
            # The enum value is serialized in the store; verify it is non-empty.
            self.assertTrue(attention.value, f'Attention.{attention.name} has empty .value')


# ---------------------------------------------------------------------------
# Defect class 2: FORGET STATE-MACHINE / pure-helper determinism
# ---------------------------------------------------------------------------

@pytest.mark.contract
class LifecycleDerivationRobustnessTests(unittest.TestCase):
    """Derivation reads stored event metadata, which this build did not
    necessarily write. It must neither be fooled by a forged value nor made
    fatal by an unknown one."""

    def _events(self, **delivery_metadata):
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        created = MemoryEvent(
            record_id='m', event_type=MemoryEventType.CREATED,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        if not delivery_metadata:
            return [created]
        return [created, MemoryEvent(
            record_id='m', event_type=MemoryEventType.DELIVERED,
            created_at=datetime(2026, 1, 2, tzinfo=UTC),
            metadata=delivery_metadata,
        )]

    def test_a_boolean_rank_cannot_mint_delivery_credit(self) -> None:
        """`bool` subclasses `int`, so an `isinstance` rank check accepts
        `rank: true` and `True <= 5` passes — the forged event would earn a
        dormancy reset through the very re-check meant to prevent it. JSON
        `true` decodes to `True`, so this survives a ledger round trip."""
        from daecore.memory.lifecycle import (
            DELIVERY_RANK_METADATA_KEY,
            derive_lifecycle,
        )
        created_at = datetime(2026, 1, 1, tzinfo=UTC)
        now = datetime(2026, 1, 3, tzinfo=UTC)

        baseline = derive_lifecycle(
            created_at=created_at, events=self._events(), now=now,
        )
        forged = derive_lifecycle(
            created_at=created_at,
            events=self._events(**{
                DELIVERY_RANK_METADATA_KEY: True, 'receipt_id': 'r',
            }),
            now=now,
        )
        genuine = derive_lifecycle(
            created_at=created_at,
            events=self._events(**{
                DELIVERY_RANK_METADATA_KEY: 1, 'receipt_id': 'r',
            }),
            now=now,
        )
        self.assertEqual(forged.dormant_at, baseline.dormant_at)
        self.assertNotEqual(genuine.dormant_at, baseline.dormant_at)

    def test_a_boolean_receipt_identity_cannot_mint_delivery_credit(self) -> None:
        from daecore.memory.lifecycle import (
            DELIVERY_RANK_METADATA_KEY,
            derive_lifecycle,
        )
        created_at = datetime(2026, 1, 1, tzinfo=UTC)
        now = datetime(2026, 1, 3, tzinfo=UTC)

        baseline = derive_lifecycle(
            created_at=created_at, events=self._events(), now=now,
        )
        forged = derive_lifecycle(
            created_at=created_at,
            events=self._events(**{
                DELIVERY_RANK_METADATA_KEY: 1, 'receipt_id': True,
            }),
            now=now,
        )

        self.assertEqual(forged.dormant_at, baseline.dormant_at)

    def test_an_unrecognized_tier_mode_does_not_break_derivation(self) -> None:
        """A store written by a build that knows a pin mode this one does not
        must stay usable. Raising here would make EVERY later lifecycle write
        on that record fail — settlement, pinning, annotation, revival."""
        from daecore.memory.lifecycle import TierMode, derive_lifecycle
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        created_at = datetime(2026, 1, 1, tzinfo=UTC)
        now = datetime(2026, 1, 3, tzinfo=UTC)

        born_unknown = [MemoryEvent(
            record_id='m', event_type=MemoryEventType.CREATED,
            created_at=created_at, metadata={'tier_mode': 'pinned_forever'},
        )]
        changed_unknown = [*self._events(), MemoryEvent(
            record_id='m', event_type=MemoryEventType.TIER_MODE_CHANGED,
            created_at=datetime(2026, 1, 2, tzinfo=UTC),
            metadata={'tier_mode': 'garbage'},
        )]
        for label, events in (
            ('created', born_unknown), ('changed', changed_unknown),
        ):
            state = derive_lifecycle(
                created_at=created_at, events=events, now=now,
            )
            self.assertIsInstance(state.tier_mode, TierMode, label)
            self.assertIsNotNone(state.dormant_at, label)

        # A mode this build DOES know is still honored.
        known = [MemoryEvent(
            record_id='m', event_type=MemoryEventType.CREATED,
            created_at=created_at, metadata={'tier_mode': 'pinned_long'},
        )]
        self.assertIs(
            derive_lifecycle(created_at=created_at, events=known, now=now).tier_mode,
            TierMode.PINNED_LONG,
        )


class ForgetSelectorContractTests(unittest.TestCase):
    """_selector_to_dict enforces exactly-one invariant and rejects bad 'by'."""

    def test_workspace_selector_produces_correct_type(self) -> None:
        # The workspace selector resolves its token against the registry
        # (unknown tokens fail loud), so register the workspace first — the
        # conftest autouse fixture isolates DAECORE_HOME per test.
        from daecore.memory.forget import ForgetSelector, _selector_to_dict
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        register_workspace(WorkspaceEntry(
            workspace_id='ws-my-project', display_name='my-project',
            root_path='C:/tmp/my-project',
        ))
        d = _selector_to_dict(ForgetSelector(workspace='ws-my-project'))
        self.assertEqual(d['type'], 'workspace')
        self.assertEqual(d['workspace_id'], 'ws-my-project')

    def test_before_selector_produces_correct_type(self) -> None:
        from daecore.memory.forget import ForgetSelector, _selector_to_dict
        d = _selector_to_dict(ForgetSelector(before='2026-01-01T00:00:00Z'))
        self.assertEqual(d['type'], 'before')
        self.assertNotIn('by', d)

    def test_all_selector_produces_all_type(self) -> None:
        from daecore.memory.forget import ForgetSelector, _selector_to_dict
        d = _selector_to_dict(ForgetSelector(all_records=True))
        self.assertEqual(d['type'], 'all')

    def test_zero_active_selectors_raises(self) -> None:
        from daecore.memory.forget import ForgetError, ForgetSelector, _selector_to_dict
        with self.assertRaises(ForgetError):
            _selector_to_dict(ForgetSelector())  # all fields at default (None/False)

    def test_two_active_selectors_raises(self) -> None:
        from daecore.memory.forget import ForgetError, ForgetSelector, _selector_to_dict
        with self.assertRaises(ForgetError):
            _selector_to_dict(ForgetSelector(workspace='x', all_records=True))


@pytest.mark.property
class ForgetDelayClampTests(unittest.TestCase):
    """_delay_hours and _recovery_days enforce minimum floors deterministically."""

    @_PROFILE
    @given(hours=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False))
    def test_delay_hours_never_below_minimum(self, hours: float) -> None:
        from daecore.memory.forget import FORGET_DELAY_MIN_HOURS, _delay_hours
        self.assertGreaterEqual(_delay_hours(hours), FORGET_DELAY_MIN_HOURS)

    @_PROFILE
    @given(hours=st.floats(min_value=0.0, max_value=1000.0, allow_nan=False))
    def test_delay_hours_is_deterministic(self, hours: float) -> None:
        from daecore.memory.forget import _delay_hours
        self.assertEqual(_delay_hours(hours), _delay_hours(hours))

    @_PROFILE
    @given(days=st.integers(min_value=0, max_value=365))
    def test_recovery_days_never_below_minimum(self, days: int) -> None:
        from daecore.memory.forget import FORGET_RECOVERY_MIN_DAYS, _recovery_days
        self.assertGreaterEqual(_recovery_days(days), FORGET_RECOVERY_MIN_DAYS)

    @_PROFILE
    @given(days=st.integers(min_value=0, max_value=365))
    def test_recovery_days_is_deterministic(self, days: int) -> None:
        from daecore.memory.forget import _recovery_days
        self.assertEqual(_recovery_days(days), _recovery_days(days))


@pytest.mark.contract
class ForgetDelayClampExactValueTests(unittest.TestCase):
    """Exact-value pins for _delay_hours / _recovery_days.

    The Hypothesis properties above only assert `>= FLOOR`, which is
    true-by-construction of `max()` -- a defect that ignores `value` and
    always returns the floor would still satisfy `>= FLOOR` for every
    generated input. These pin the actual clamp/pass-through values so an
    "ignores input" or "returns a constant" defect is caught.
    """

    def test_delay_hours_below_floor_clamps_to_floor(self) -> None:
        from daecore.memory.forget import FORGET_DELAY_MIN_HOURS, _delay_hours
        self.assertEqual(_delay_hours(0.5), FORGET_DELAY_MIN_HOURS)

    def test_delay_hours_above_floor_passes_through_unchanged(self) -> None:
        from daecore.memory.forget import _delay_hours
        self.assertEqual(_delay_hours(5.0), 5.0)

    def test_delay_hours_exactly_at_floor_returns_floor(self) -> None:
        from daecore.memory.forget import FORGET_DELAY_MIN_HOURS, _delay_hours
        self.assertEqual(_delay_hours(FORGET_DELAY_MIN_HOURS), FORGET_DELAY_MIN_HOURS)

    def test_recovery_days_below_floor_clamps_to_floor(self) -> None:
        from daecore.memory.forget import FORGET_RECOVERY_MIN_DAYS, _recovery_days
        self.assertEqual(_recovery_days(3), FORGET_RECOVERY_MIN_DAYS)

    def test_recovery_days_above_floor_passes_through_unchanged(self) -> None:
        from daecore.memory.forget import _recovery_days
        self.assertEqual(_recovery_days(10), 10)

    def test_recovery_days_exactly_at_floor_returns_floor(self) -> None:
        from daecore.memory.forget import FORGET_RECOVERY_MIN_DAYS, _recovery_days
        self.assertEqual(_recovery_days(FORGET_RECOVERY_MIN_DAYS), FORGET_RECOVERY_MIN_DAYS)


@pytest.mark.contract
class ForgetCancelAfterExecutedTests(unittest.TestCase):
    """cancel_forget raises when operation is already executed (state-machine monotonicity).

    Existing tests cover cancel-of-pending and resume-of-interrupted. This
    test covers the 'executed -> cancel raises' branch (ForgetError path),
    which is the forget state-machine's "executed stays executed" invariant.
    """

    def test_cancel_after_executed_raises_forget_error(self) -> None:
        from datetime import timedelta

        from daecore.memory.forget import (
            ForgetError,
            ForgetSelector,
            cancel_forget,
            execute_due_forgets,
            required_confirmation_phrase,
            schedule_forget,
        )
        from daecore.memory.store import MemoryStore

        root = Path(tempfile.mkdtemp(prefix='dc-fg-cancel-'))
        try:
            config = _config(root)
            store = MemoryStore(config)
            now = datetime(2026, 5, 1, tzinfo=UTC)
            _remember_typed(store, 'some content', ['observation'], now=now)

            plan_confirmation = required_confirmation_phrase(1)
            result = schedule_forget(
                config,
                ForgetSelector(before='2026-06-01'),
                confirmation=plan_confirmation,
                now=now,
                delay_hours=1.0,
            )
            forget_id = result.forget_id

            # Advance past execute_after so execute_due_forgets picks it up.
            execute_time = now + timedelta(hours=2)
            executed = execute_due_forgets(config, now=execute_time)
            self.assertEqual(len(executed), 1)

            # Now attempt cancel — must raise because status is 'executed'.
            with self.assertRaises(ForgetError):
                cancel_forget(config, forget_id, now=execute_time)
        finally:
            shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Defect class 3: SCHEMA VERSION — stamped on all three serializable types
# ---------------------------------------------------------------------------

@pytest.mark.contract
class SchemaVersionStampingTests(unittest.TestCase):
    """MEMORY_SCHEMA_VERSION is stamped onto Record, Edge, and Event dicts."""

    def test_record_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
            TierMode,
        )
        rec = MemoryRecord(
            id='mem_aabbccddeeff00112233',
            content='test',
            tier_mode=TierMode.PINNED_SHORT,
        )
        d = rec.to_dict()
        self.assertEqual(d['schema_version'], MEMORY_SCHEMA_VERSION)

    def test_edge_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge, MemoryEdgeType
        edge = MemoryEdge(
            id='edge_aabbccddeeff001122',
            source_id='mem_src0000000000000001',
            target_id='mem_tgt0000000000000002',
            edge_type=MemoryEdgeType.COACTIVATED,
        )
        d = edge.to_dict()
        self.assertEqual(d['schema_version'], MEMORY_SCHEMA_VERSION)

    def test_event_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEvent, MemoryEventType
        event = MemoryEvent(
            record_id='mem_aabbccddeeff00112233',
            event_type=MemoryEventType.CREATED,
        )
        d = event.to_dict()
        self.assertEqual(d['schema_version'], MEMORY_SCHEMA_VERSION)

    def test_record_from_dict_round_trips_schema_version(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
        )
        d = _minimal_record_dict()
        rec = MemoryRecord.from_dict(d)
        self.assertEqual(rec.schema_version, MEMORY_SCHEMA_VERSION)

    def test_edge_from_dict_round_trips_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION,
            'id': 'edge_aabbccddeeff001122',
            'source_id': 'mem_src0000000000000001',
            'target_id': 'mem_tgt0000000000000002',
            'edge_type': 'coactivated',
            'weight': 1.0,
            'activation_count': 1,
        }
        edge = MemoryEdge.from_dict(d)
        self.assertEqual(edge.schema_version, MEMORY_SCHEMA_VERSION)

    def test_event_from_dict_round_trips_schema_version(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEvent,
            MemoryEventType,
            memory_event_id,
        )
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION,
            'event_id': memory_event_id(),
            'record_id': 'mem_aabbccddeeff00112233',
            'event_type': MemoryEventType.CREATED.value,
        }
        event = MemoryEvent.from_dict(d)
        self.assertEqual(event.schema_version, MEMORY_SCHEMA_VERSION)

    def test_record_from_dict_rejects_future_schema_version(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryRecord,
        )
        d = _minimal_record_dict()
        d['schema_version'] = MEMORY_SCHEMA_VERSION + 1
        with self.assertRaises(ValueError):
            MemoryRecord.from_dict(d)

    def test_edge_from_dict_rejects_future_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION + 1,
            'id': 'edge_aabbccddeeff001122',
            'source_id': 'mem_src0000000000000001',
            'target_id': 'mem_tgt0000000000000002',
            'edge_type': 'coactivated',
        }
        with self.assertRaises(ValueError):
            MemoryEdge.from_dict(d)

    def test_edge_from_dict_rejects_retired_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION - 1,
            'id': 'edge_aabbccddeeff001122',
            'source_id': 'mem_src0000000000000001',
            'target_id': 'mem_tgt0000000000000002',
            'edge_type': 'coactivated',
        }
        with self.assertRaises(ValueError):
            MemoryEdge.from_dict(d)

    def test_all_readers_require_exact_integer_schema_token(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEdge,
            MemoryEvent,
            MemoryRecord,
        )

        payloads = (
            (MemoryRecord.from_dict, _minimal_record_dict()),
            (
                MemoryEdge.from_dict,
                {
                    'schema_version': MEMORY_SCHEMA_VERSION,
                    'id': 'edge_aabbccddeeff001122',
                    'source_id': 'mem_src0000000000000001',
                    'target_id': 'mem_tgt0000000000000002',
                    'edge_type': 'coactivated',
                },
            ),
            (
                MemoryEvent.from_dict,
                {
                    'schema_version': MEMORY_SCHEMA_VERSION,
                    'record_id': 'mem_aabbccddeeff00112233',
                    'event_type': 'created',
                },
            ),
        )
        invalid_tokens = (
            None,
            True,
            str(MEMORY_SCHEMA_VERSION),
            MEMORY_SCHEMA_VERSION - 1,
            MEMORY_SCHEMA_VERSION + 1,
        )
        for reader, baseline in payloads:
            missing = dict(baseline)
            missing.pop('schema_version')
            with self.subTest(reader=reader.__qualname__, token='missing'):
                with self.assertRaises(ValueError):
                    reader(missing)
            for token in invalid_tokens:
                payload = dict(baseline)
                payload['schema_version'] = token
                with self.subTest(reader=reader.__qualname__, token=token):
                    with self.assertRaises(ValueError):
                        reader(payload)

    def test_all_writers_refuse_noncurrent_schema_tokens(self) -> None:
        from daecore.memory.schema import (
            MEMORY_SCHEMA_VERSION,
            MemoryEdge,
            MemoryEvent,
            MemoryEventType,
            MemoryRecord,
            TierMode,
        )

        constructors = (
            lambda token: MemoryRecord(
                id='mem_aabbccddeeff00112233',
                content='test',
                tier_mode=TierMode.PINNED_SHORT,
                schema_version=token,
            ),
            lambda token: MemoryEdge(
                id='edge_aabbccddeeff001122',
                source_id='mem_src0000000000000001',
                target_id='mem_tgt0000000000000002',
                schema_version=token,
            ),
            lambda token: MemoryEvent(
                record_id='mem_aabbccddeeff00112233',
                event_type=MemoryEventType.CREATED,
                schema_version=token,
            ),
        )
        for constructor in constructors:
            for token in (True, str(MEMORY_SCHEMA_VERSION), MEMORY_SCHEMA_VERSION - 1):
                with self.subTest(constructor=constructor, token=token):
                    with self.assertRaises(ValueError):
                        constructor(token)

    def test_record_reader_requires_current_content_types_key(self) -> None:
        from daecore.memory.schema import MemoryRecord

        current = _minimal_record_dict()
        current['content_types'] = ['procedure', 'trap']
        current['content_type'] = 'observation'
        loaded = MemoryRecord.from_dict(current)
        self.assertEqual(loaded.content_types, ['procedure', 'trap'])
        self.assertEqual(loaded.content_type, 'trap')

        invalid_values = (None, [], 'observation', [True], ['rule'], ['trap', 'trap'])
        for value in invalid_values:
            payload = _minimal_record_dict()
            payload['content_types'] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MemoryRecord.from_dict(payload)

        old_key_only = _minimal_record_dict()
        old_key_only['types'] = old_key_only.pop('content_types')
        with self.assertRaises(ValueError):
            MemoryRecord.from_dict(old_key_only)

    def test_record_writer_requires_current_content_types_list(self) -> None:
        from daecore.memory.schema import MemoryRecord, TierMode

        invalid_values = (None, [], 'observation', [True], ['design'], ['trap', 'trap'])
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    MemoryRecord(
                        id='mem_aabbccddeeff00112233',
                        content='test',
                        tier_mode=TierMode.PINNED_SHORT,
                        content_types=value,
                    )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(forget_executor_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
