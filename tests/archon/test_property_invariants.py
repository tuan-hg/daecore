"""Hypothesis property tests for Tier-1 archon invariants.

Properties pinned here:

  * Chain validation — any mutation to any recorded payload breaks the
    chain; the unmutated chain always validates.
  * Sentinel round-trip — arbitrary :class:`BreachState` payloads write
    and read through :class:`BreachWatcher` without loss or kind drift.
  * Partition routing — kebab- and snake-cased forms of the same signal
    name route to the same partition bucket.
  * Acknowledge idempotency — N retries with the same reason yield
    exactly one durable decision + anchor row.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import typing
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# Hypothesis tests are slower than unit; keep deadline generous so a
# loaded machine doesn't false-fail.
_PROFILE = settings(max_examples=50, deadline=2000)


def _short_payload_strategy() -> st.SearchStrategy[dict]:
    """JSON-serializable, small, deterministic payloads.

    Constrained to keys + values that pass ``canonical_json`` without
    surprises (no nested dicts, no float NaNs, no binary).
    """
    return st.dictionaries(
        keys=st.text(min_size=1, max_size=8, alphabet=st.characters(
            whitelist_categories=('Lu', 'Ll', 'Nd'))),
        values=st.one_of(
            st.text(max_size=16),
            st.integers(-1_000_000, 1_000_000),
            st.booleans(),
            st.none(),
        ),
        min_size=0,
        max_size=4,
    )


@pytest.mark.property
class ChainValidationPropertyTests(unittest.TestCase):
    """Mutation always breaks the chain; identity always validates."""

    @_PROFILE
    @given(payloads=st.lists(_short_payload_strategy(), min_size=1, max_size=8))
    def test_unmutated_chain_validates(self, payloads: list[dict]) -> None:
        from daecore.archon.chain import (
            GENESIS_PREV_HASH,
            ChainRow,
            compute_row_hash,
            validate_chain,
        )

        rows: list[ChainRow] = []
        prev_hash: str = GENESIS_PREV_HASH
        for i, payload in enumerate(payloads):
            row_hash = compute_row_hash(prev_hash, payload)
            rows.append(ChainRow(
                row_index=i,
                decision_id=f'AD-test-{i}',
                timestamp='2026-05-28T00:00:00Z',
                prev_hash=prev_hash,
                row_hash=row_hash,
                payload=payload,
            ))
            prev_hash = row_hash
        # No mutation → validation must succeed.
        validate_chain(rows, stream='hypothesis_test')

    @_PROFILE
    @given(
        payloads=st.lists(_short_payload_strategy(), min_size=2, max_size=8),
        mutation_index=st.integers(min_value=0, max_value=7),
    )
    def test_payload_mutation_breaks_chain(
        self,
        payloads: list[dict],
        mutation_index: int,
    ) -> None:
        from daecore.archon.chain import (
            GENESIS_PREV_HASH,
            ChainBreakError,
            ChainRow,
            compute_row_hash,
            validate_chain,
        )

        if mutation_index >= len(payloads):
            mutation_index = mutation_index % len(payloads)

        rows: list[ChainRow] = []
        prev_hash: str = GENESIS_PREV_HASH
        for i, payload in enumerate(payloads):
            row_hash = compute_row_hash(prev_hash, payload)
            rows.append(ChainRow(
                row_index=i,
                decision_id=f'AD-test-{i}',
                timestamp='2026-05-28T00:00:00Z',
                prev_hash=prev_hash,
                row_hash=row_hash,
                payload=payload,
            ))
            prev_hash = row_hash

        # Mutate the chosen row's payload AFTER the chain was built.
        # The stored row_hash now diverges from what the payload would
        # produce — validation must detect it.
        target = rows[mutation_index]
        mutated_payload = dict(target.payload)
        mutated_payload['__hypothesis_tampered__'] = True
        rows[mutation_index] = ChainRow(
            row_index=target.row_index,
            decision_id=target.decision_id,
            timestamp=target.timestamp,
            prev_hash=target.prev_hash,
            row_hash=target.row_hash,
            payload=mutated_payload,
        )
        with self.assertRaises(ChainBreakError):
            validate_chain(rows, stream='hypothesis_test')


@pytest.mark.property
class SentinelRoundTripPropertyTests(unittest.TestCase):
    """Arbitrary BreachState payloads survive write+read intact."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-property-sentinel-'))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    @_PROFILE
    @given(
        kind=st.sampled_from([
            'chain_break',
            'mtime_drift',
            'page_checksum_mismatch',
            'schema_validation',
        ]),
        stream=st.text(max_size=16),
        row_index=st.integers(0, 10_000),
        detected_at=st.sampled_from([
            '2026-05-28T00:00:00Z',
            '2026-01-01T12:34:56Z',
            '2024-12-31T23:59:59Z',
        ]),
        expected=st.text(max_size=64),
        actual=st.text(max_size=64),
        affected_paths=st.lists(st.text(max_size=32), max_size=3),
        detail=st.text(max_size=64),
        acknowledged_at=st.one_of(st.none(), st.just('2026-05-28T01:00:00Z')),
        acknowledged_reason=st.one_of(st.none(), st.text(max_size=64)),
    )
    def test_breach_state_round_trips_through_persist(
        self,
        kind: str,
        stream: str,
        row_index: int,
        detected_at: str,
        expected: str,
        actual: str,
        affected_paths: list[str],
        detail: str,
        acknowledged_at: str | None,
        acknowledged_reason: str | None,
    ) -> None:
        from daecore.archon.breach import BreachState, BreachWatcher

        watcher = BreachWatcher(self._tmp)
        original = BreachState(
            active=True,
            kind=kind,
            stream=stream,
            row_index=row_index,
            detected_at=detected_at,
            expected=expected,
            actual=actual,
            affected_paths=tuple(affected_paths),
            detail=detail,
            acknowledged_at=acknowledged_at,
            acknowledged_reason=acknowledged_reason,
        )
        watcher._persist_state(original)
        read_back = watcher.current_state()
        # Every field on BreachState must survive write+read intact.
        self.assertTrue(read_back.active)
        self.assertEqual(read_back.kind, kind)
        self.assertEqual(read_back.stream, stream)
        self.assertEqual(read_back.row_index, row_index)
        self.assertEqual(read_back.detected_at, detected_at)
        self.assertEqual(read_back.expected, expected)
        self.assertEqual(read_back.actual, actual)
        self.assertEqual(read_back.affected_paths, tuple(affected_paths))
        self.assertEqual(read_back.detail, detail)
        self.assertEqual(read_back.acknowledged_at, acknowledged_at)
        self.assertEqual(read_back.acknowledged_reason, acknowledged_reason)
        # Cleanup for the next hypothesis example.
        watcher._persist_state(BreachState.healthy())


@pytest.mark.property
class PartitionRoutingPropertyTests(unittest.TestCase):
    """Kebab and snake forms of the same signal route to the same bucket."""

    @_PROFILE
    @given(name=st.sampled_from(list(typing.get_args(
        __import__('daecore.doctor.signals', fromlist=['SignalName']).SignalName
    ))))
    def test_canonical_form_is_invariant_under_delimiter_swap(
        self,
        name: str,
    ) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings

        kebab_finding = DoctorFinding(name=name, status='FAIL', message='test')
        snake_finding = DoctorFinding(
            name=name.replace('-', '_'), status='FAIL', message='test',
        )
        kebab_view = partition_findings([kebab_finding])
        snake_view = partition_findings([snake_finding])
        # The four buckets, in stable order. Any name routes to the
        # SAME bucket under both delimiter conventions.
        for attr in (
            'breach_signals',
            'operator_hardware_action',
            'internal_handling',
            'upstream_patch_required',
        ):
            self.assertEqual(
                len(getattr(kebab_view, attr)),
                len(getattr(snake_view, attr)),
                f'{name!r}: bucket {attr} routing diverged under delimiter swap',
            )


@pytest.mark.property
class AcknowledgeIdempotencyPropertyTests(unittest.TestCase):
    """N retries with the same reason yield exactly one durable row."""

    @_PROFILE
    @given(
        reason=st.text(min_size=1, max_size=64).filter(lambda s: s.strip()),
        retries=st.integers(min_value=2, max_value=5),
    )
    def test_retry_with_identical_state_collapses_to_one_row(
        self,
        reason: str,
        retries: int,
    ) -> None:
        """N retries with IDENTICAL prior state collapse to one audit row.

        The acknowledge flow derives ``decision_id`` and ``anchor_id``
        deterministically from ``(reason, detected_at, kind, stream,
        row_index)``. Retrying with the same prior breach state must
        therefore land in the audit log exactly once via
        ``allow_idempotent=True`` on the decision write and the
        ``IntegrityError`` swallow on the anchor write. Re-seeding the
        sentinel between retries would defeat this test by minting a
        fresh ``detected_at`` each cycle — so this test writes the
        sentinel directly with a fixed timestamp every iteration.
        """
        from daecore.archon.breach import BreachKind, BreachState, BreachWatcher
        from daecore.archon.decisions import DecisionLog
        from daecore.storage.meta_store import open_meta_store

        fixed_state = BreachState(
            active=True,
            kind=BreachKind.PAGE_CHECKSUM_MISMATCH,
            stream='archon_global',
            row_index=42,
            detected_at='2026-05-28T00:00:00Z',
            detail='property-test fixed seed',
        )

        tmp = Path(tempfile.mkdtemp(prefix='daecore-property-ack-'))
        try:
            meta = open_meta_store(tmp, os.urandom(32))
            try:
                decision_log = DecisionLog(meta)
                watcher = BreachWatcher(tmp)
                for _ in range(retries):
                    # Re-seed with the EXACT same state so detected_at
                    # (and thus the deterministic ids) does not vary.
                    watcher._persist_state(fixed_state)
                    watcher.acknowledge(
                        reason=reason,
                        meta_store=meta,
                        decision_log=decision_log,
                    )
                # Idempotency invariant: exactly one anchor + one ack
                # row regardless of how many times we retried.
                self.assertFalse(watcher.current_state().active)
                anchors = meta.read_chain_anchors()
                self.assertEqual(
                    len(anchors), 1,
                    f'idempotency broken: {len(anchors)} anchors after {retries} retries',
                )
                rows = meta.read_archon_global()
                ack_rows = [r for r in rows if r['kind'] == 'breach_acknowledge']
                self.assertEqual(
                    len(ack_rows), 1,
                    f'idempotency broken: {len(ack_rows)} ack decisions after {retries} retries',
                )
            finally:
                meta.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
