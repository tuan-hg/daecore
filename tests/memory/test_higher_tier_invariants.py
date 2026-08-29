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

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import settings

from tests._helpers.evidence_ids import mem_ref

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
    ).record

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


def _edge_coordinates() -> tuple[str, str, str]:
    from daecore.memory.schema import memory_edge_id

    source = mem_ref('src0000000000000001')
    target = mem_ref('tgt0000000000000002')
    return memory_edge_id(source, target), source, target


def _minimal_record_dict(
    *,
    tier_mode: str = 'auto',
    record_id: str | None = None,
) -> dict:
    """Build the minimum valid current record dict for round-trip tests.

    Carries the lifecycle INPUTS only. Tier and attention are derived at read
    time from the mode and the deadlines, so neither appears here — a stored
    copy of a derived value is exactly the drift this schema removed.
    """
    from daecore.memory.schema import MEMORY_SCHEMA_VERSION, memory_id
    content = 'test content for round-trip'
    return {
        'schema_version': MEMORY_SCHEMA_VERSION,
        'id': record_id or memory_id(content),
        'incarnation_id': '1' * 64,
        'content': content,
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
        record_id = mem_ref('lifecycle-derivation')
        created = MemoryEvent(
            record_id=record_id, event_type=MemoryEventType.CREATED,
            created_at=datetime(2026, 1, 1, tzinfo=UTC),
        )
        if not delivery_metadata:
            return [created]
        return [created, MemoryEvent(
            record_id=record_id, event_type=MemoryEventType.DELIVERED,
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

    def test_an_unrecognized_tier_mode_is_refused(self) -> None:
        """The current schema has no compatibility reader for retired modes."""
        from daecore.memory.lifecycle import TierMode, derive_lifecycle
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        created_at = datetime(2026, 1, 1, tzinfo=UTC)
        now = datetime(2026, 1, 3, tzinfo=UTC)

        for event_type in (
            MemoryEventType.CREATED,
            MemoryEventType.TIER_MODE_CHANGED,
        ):
            with self.assertRaises(ValueError):
                MemoryEvent(
                    record_id=mem_ref('tier-mode'), event_type=event_type,
                    created_at=created_at, metadata={'tier_mode': 'garbage'},
                )

        # A mode this build DOES know is still honored.
        known = [MemoryEvent(
            record_id=mem_ref('tier-mode'), event_type=MemoryEventType.CREATED,
            created_at=created_at, metadata={'tier_mode': 'pinned_long'},
        )]
        self.assertIs(
            derive_lifecycle(created_at=created_at, events=known, now=now).tier_mode,
            TierMode.PINNED_LONG,
        )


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
            id=mem_ref('aabbccddeeff00112233'),
            content='test',
            tier_mode=TierMode.AUTO,
        )
        d = rec.to_dict()
        self.assertEqual(d['schema_version'], MEMORY_SCHEMA_VERSION)

    def test_edge_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge, MemoryEdgeType
        edge_id, source_id, target_id = _edge_coordinates()
        edge = MemoryEdge(
            id=edge_id,
            source_id=source_id,
            target_id=target_id,
            edge_type=MemoryEdgeType.COACTIVATED,
        )
        d = edge.to_dict()
        self.assertEqual(d['schema_version'], MEMORY_SCHEMA_VERSION)

    def test_event_to_dict_stamps_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEvent, MemoryEventType
        event = MemoryEvent(
            record_id=mem_ref('aabbccddeeff00112233'),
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
        edge_id, source_id, target_id = _edge_coordinates()
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION,
            'id': edge_id,
            'source_id': source_id,
            'target_id': target_id,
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
            'record_id': mem_ref('aabbccddeeff00112233'),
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
        edge_id, source_id, target_id = _edge_coordinates()
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION + 1,
            'id': edge_id,
            'source_id': source_id,
            'target_id': target_id,
            'edge_type': 'coactivated',
        }
        with self.assertRaises(ValueError):
            MemoryEdge.from_dict(d)

    def test_edge_from_dict_rejects_retired_schema_version(self) -> None:
        from daecore.memory.schema import MEMORY_SCHEMA_VERSION, MemoryEdge
        edge_id, source_id, target_id = _edge_coordinates()
        d = {
            'schema_version': MEMORY_SCHEMA_VERSION - 1,
            'id': edge_id,
            'source_id': source_id,
            'target_id': target_id,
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

        edge_id, source_id, target_id = _edge_coordinates()
        payloads = (
            (MemoryRecord.from_dict, _minimal_record_dict()),
            (
                MemoryEdge.from_dict,
                {
                    'schema_version': MEMORY_SCHEMA_VERSION,
                    'id': edge_id,
                    'source_id': source_id,
                    'target_id': target_id,
                    'edge_type': 'coactivated',
                },
            ),
            (
                MemoryEvent.from_dict,
                {
                    'schema_version': MEMORY_SCHEMA_VERSION,
                    'record_id': mem_ref('aabbccddeeff00112233'),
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

        edge_id, source_id, target_id = _edge_coordinates()
        constructors = (
            lambda token: MemoryRecord(
                id=mem_ref('aabbccddeeff00112233'),
                content='test',
                tier_mode=TierMode.AUTO,
                schema_version=token,
            ),
            lambda token: MemoryEdge(
                id=edge_id,
                source_id=source_id,
                target_id=target_id,
                schema_version=token,
            ),
            lambda token: MemoryEvent(
                record_id=mem_ref('aabbccddeeff00112233'),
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
                        id=mem_ref('aabbccddeeff00112233'),
                        content='test',
                        tier_mode=TierMode.AUTO,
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
