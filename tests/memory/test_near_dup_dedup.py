"""Write-time near-duplicate memory gate (shape A: suppress-and-reinforce).

Fixture stores only; never the live store. The near-dup probe is injected as a
deterministic STUB callable on ``store._engine`` so no embedder / searcher /
ONNX ever loads -- the engine seam is ``Callable[[str], tuple[id, cosine]|None]``
and these tests exercise it directly.

Coverage:
  * DEFAULT-OFF: a would-be near-dup inserts as a NEW record (zero behavior
    change vs the dedup-disabled baseline).
  * ENABLED + probe-hit >= threshold: SUPPRESSED (no new record), the matched
    record is reinforced (strength up), corroboration_count bumped for a new
    origin, the incoming wording preserved in alternate_phrasings, and the
    first classifier stamp remains unchanged.
  * ENABLED + below threshold: inserts as new.
  * ENABLED + no probe wired: fail-soft insert as new.
  * EXACT-dup still reinforces via the content-id path (the near-dup probe is
    not consulted).
  * Probe error / no hit -> insert as new (never suppress on uncertainty).
  * Dormant current records retain identity: a near-duplicate is suppressed
    without waking the matched record.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from tests._helpers.evidence_ids import mem_ref

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory.store import MemoryStore  # noqa: E402

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

_DEFAULT_ORIGIN = 'ws-aaaa'


def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically.

    ``workspace_id`` is the workspace the writing request resolved to and the
    only source of write provenance, so the fixture supplies one by default.
    """
    kw.setdefault('workspace_id', _DEFAULT_ORIGIN)
    test_facet_confidence = kw.pop('confidence', None)
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    if test_facet_confidence is not None:
        posteriors[types[0]] = test_facet_confidence
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record

# Two genuinely-different wordings of the SAME insight. Distinct content ->
# distinct content-only memory_id -> exact-dup path does NOT collapse them;
# only the semantic near-dup probe can catch the second.
INSIGHT_A = 'retry budgets must be bounded so a downstream stall cannot amplify load'
INSIGHT_B = 'cap the retry budget; an unbounded retry storm magnifies a downstream outage'


class _NearDupTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def _active_records(self):
        return self.store.list_records(include_inactive=False)

    def _arm(self, *, threshold=0.93, probe=None):
        """Enable the gate on the fixture engine with a stub probe."""
        eng = self.store._engine
        eng._near_dup_enabled = True
        eng._near_dup_threshold = threshold
        eng._near_dup_probe = probe

    def _stub_probe(self, matched_id, cosine):
        def _probe(_content):
            return (matched_id, cosine)
        return _probe


def test_probe_and_record_census_stay_outside_the_writer_lock(
    tmp_path, monkeypatch,
) -> None:
    store = MemoryStore(tmp_path)
    first = _remember_typed(store, INSIGHT_A, ['constraint'])
    held = False
    original_locked = store._locked

    @contextmanager
    def tracked_lock():
        nonlocal held
        assert not held
        held = True
        try:
            with original_locked():
                yield
        finally:
            held = False

    def probe(_content):
        assert not held, 'near-duplicate inference ran under the writer lock'
        return first.id, 0.99

    monkeypatch.setattr(store, '_locked', tracked_lock)
    monkeypatch.setattr(
        store.backend,
        'read_records',
        lambda: (_ for _ in ()).throw(
            AssertionError('remember performed a full record-table read')
        ),
    )
    store._engine._near_dup_enabled = True
    store._engine._near_dup_threshold = 0.93
    store._engine._near_dup_probe = probe

    result = store.remember(INSIGHT_B, workspace_id='ws-bbbb')

    assert result.record.id == first.id
    assert result.disposition.value == 'near_duplicate'


def test_concurrent_exact_reaffirmation_preserves_probe_warning(
    tmp_path, monkeypatch,
) -> None:
    store = MemoryStore(tmp_path)
    content = 'a concurrent exact insert wins while the probe is unavailable'
    existing = store.remember(content).record
    original_get = store.backend.get_record
    calls = 0

    def absent_then_current(record_id):
        nonlocal calls
        calls += 1
        return None if calls == 1 else original_get(record_id)

    monkeypatch.setattr(store.backend, 'get_record', absent_then_current)
    store._engine._near_dup_enabled = True
    store._engine._near_dup_probe = lambda _content: (_ for _ in ()).throw(
        RuntimeError('probe unavailable')
    )

    result = store.remember(content)

    assert result.record.id == existing.id
    assert result.disposition.value == 'reaffirmed'
    assert result.warnings == ('near_duplicate_probe_unavailable',)


def test_existing_dispositions_report_the_stored_record_provenance(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    original = store.remember(
        INSIGHT_A,
        producer_id='codex',
        workspace_id='ws-aaaa',
    ).record

    reaffirmed = store.remember(
        INSIGHT_A,
        producer_id='cli',
        workspace_id='ws-bbbb',
    )
    store._engine._near_dup_enabled = True
    store._engine._near_dup_threshold = 0.93
    store._engine._near_dup_probe = lambda _content: (original.id, 0.99)
    near = store.remember(
        INSIGHT_B,
        producer_id='host-agent',
        workspace_id='ws-cccc',
    )

    assert reaffirmed.as_payload()['workspace_id'] == 'ws-aaaa'
    assert reaffirmed.as_payload()['origin_subtype'] == 'codex'
    assert near.as_payload()['workspace_id'] == 'ws-aaaa'
    assert near.as_payload()['origin_subtype'] == 'codex'


def test_near_duplicate_probe_cannot_mutate_imported_source_owned_memory(
    tmp_path,
) -> None:
    from daecore.memory.coordinates import Origin
    from tests._helpers.memory_state import seed_exact_state
    from tests._helpers.records import make_record

    store = MemoryStore(tmp_path)
    imported = make_record(
        INSIGHT_A,
        origin=Origin.IMPORTED,
        origin_subtype='claude',
    )
    seed_exact_state(store, [imported])
    before = imported.to_dict()
    store._engine._near_dup_enabled = True
    store._engine._near_dup_threshold = 0.93
    store._engine._near_dup_probe = lambda _content: (imported.id, 0.99)

    result = store.remember(INSIGHT_B, producer_id='codex')

    assert result.disposition.value == 'created'
    assert result.record.id != imported.id
    assert store.get(imported.id).to_dict() == before
    assert {record.id for record in store.list_records()} == {
        imported.id,
        result.record.id,
    }


class DefaultOffTests(_NearDupTestBase):
    def test_default_off_inserts_near_dup_as_new(self):
        # Gate untouched (default-off). The probe must NEVER be consulted, so the
        # second insight lands as a separate record. This test DISCRIMINATES: it
        # arms a probe that (a) points at the REAL first record above threshold,
        # so a regressed guard (`and`->`or`, or a dropped enabled-check) would
        # SUPPRESS -> 1 record -> the count assertion fails; and (b) flips a
        # sentinel when called, so non-consultation is pinned directly.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        # ..._near_dup_enabled stays False (the default).
        self.assertFalse(self.store._engine._near_dup_enabled)
        sentinel = {'called': False}

        def _probe(content):
            sentinel['called'] = True
            return (first.id, 0.99)

        self.store._engine._near_dup_probe = _probe
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        # Probe never ran -> the disabled gate is genuinely inert.
        self.assertFalse(
            sentinel['called'],
            'the near-dup probe must not be consulted when near_dup_dedup is disabled',
        )
        records = self._active_records()
        self.assertEqual(len(records), 2)
        ids = {r.id for r in records}
        self.assertIn(first.id, ids)


class EnabledSuppressTests(_NearDupTestBase):
    def test_near_dup_suppressed_and_reinforced(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'], confidence=0.80)
        self.assertEqual(first.corroboration_count, 1)
        base_conf = first.facet_confidence
        base_dormant_at = first.dormant_at
        before = len(self._active_records())

        # Arm with a probe that points the near-dup at the first record, above
        # threshold, and write the reworded insight from a NEW origin.
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.95))
        returned = _remember_typed(
            self.store, INSIGHT_B, ['trap'], confidence=0.99,
            workspace_id='ws-bbbb',
        )

        # Suppressed: no new record; the matched record is returned.
        self.assertEqual(len(self._active_records()), before)
        self.assertEqual(returned.id, first.id)
        # Reinforced as AUDIT, not as lifecycle credit: similarity is not
        # reaffirmed identity, so a near-duplicate must not extend the matched
        # record's life. Otherwise repeatedly rephrasing one insight would
        # keep it alive forever without anyone ever using it.
        self.assertEqual(returned.dormant_at, base_dormant_at)
        self.assertEqual(returned.dormancy_basis_event_type, 'created')
        self.assertIn(
            'reinforced',
            [event.event_type.value for event in self.store.list_events()],
        )
        # New origin -> corroboration_count bumped.
        self.assertEqual(returned.corroboration_count, 2)
        # Incoming wording preserved verbatim as an alternate phrasing.
        self.assertIn(
            INSIGHT_B, returned.metadata.get('alternate_phrasings', []),
        )
        # The duplicate attempt does not replace the first classifier stamp.
        self.assertAlmostEqual(returned.facet_confidence, base_conf, places=6)
        # The suppressed write is preserved, not destroyed: the matched record's
        # own content is unchanged (the incoming text lives in alternate_phrasings).
        self.assertEqual(returned.content, first.content)

    def test_repeated_near_dup_does_not_duplicate_phrasing_or_bump_same_origin(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.97))
        # Same origin both times -> corroboration must NOT climb past the seed.
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        again = _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(again.id, first.id)
        self.assertEqual(again.corroboration_count, 1)
        # The identical phrasing is recorded once, not twice.
        phrasings = again.metadata.get('alternate_phrasings', [])
        self.assertEqual(phrasings.count(INSIGHT_B), 1)
        self.assertEqual(len(self._active_records()), 1)

    def test_near_dup_at_exact_cosine_threshold_boundary_is_suppressed(self):
        # engine.py _near_dup_match: `if not matched_id or float(cosine) <
        # float(self._near_dup_threshold): return None` -- `<` means cosine
        # >= threshold suppresses. Kills a `<` -> `<=` flip: cosine EXACTLY
        # equal to the threshold must still be treated as a match
        # (suppressed), not skipped/inserted as new.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'], confidence=0.80)
        before = len(self._active_records())
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.93))
        returned = _remember_typed(
            self.store, INSIGHT_B, ['trap'], confidence=0.99,
            workspace_id='ws-bbbb',
        )
        # Suppressed: no new record; the matched record is returned.
        self.assertEqual(len(self._active_records()), before)
        self.assertEqual(returned.id, first.id)


class EnabledBelowThresholdTests(_NearDupTestBase):
    def test_below_threshold_inserts_as_new(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        # Probe returns a cosine BELOW the bar -> not a near-dup -> insert.
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.80))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)


class EnabledNoProbeTests(_NearDupTestBase):
    def test_enabled_but_no_probe_fails_soft_to_insert(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        # Enabled, but no probe wired (cold CLI path / no daemon searcher).
        self.store._engine._near_dup_enabled = True
        self.store._engine._near_dup_probe = None
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)


class ExactDupStillReinforcesTests(_NearDupTestBase):
    def test_exact_dup_uses_id_path_not_r9(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        # A probe that, if consulted, would point ELSEWHERE. The exact-id path
        # must win first so this probe is never reached.
        sentinel = {'called': False}

        def _probe(_content):
            sentinel['called'] = True
            return ('some-other-id', 0.99)

        self._arm(threshold=0.93, probe=_probe)
        # EXACT same content, written from a different workspace.
        again = _remember_typed(
            self.store, INSIGHT_A, ['trap'], workspace_id='ws-bbbb',
        )
        self.assertEqual(again.id, first.id)
        self.assertEqual(len(self._active_records()), 1)
        self.assertFalse(sentinel['called'], 'near-dup probe must not run on an exact-id hit')
        # New origin still corroborated via the id path.
        self.assertEqual(again.corroboration_count, 2)


class UncertaintyInsertsTests(_NearDupTestBase):
    def test_probe_error_inserts_as_new(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])

        def _boom(_content):
            raise RuntimeError('probe blew up')

        self._arm(threshold=0.93, probe=_boom)
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

    def test_probe_no_hit_inserts_as_new(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.93, probe=lambda _c: None)
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

    def test_malformed_probe_return_inserts_as_new(self):
        # A buggy probe returning a non-2-tuple must fail soft to INSERT, never
        # raise out of the write path.
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.93, probe=lambda _c: ('only-one-element',))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

    def test_non_numeric_cosine_inserts_as_new(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 'not-a-number'))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

    def test_probe_points_at_missing_record_inserts(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        # Probe returns a high cosine but an id that is not in the store.
        self._arm(threshold=0.93, probe=self._stub_probe(mem_ref('does_not_exist'), 0.99))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

class RequestWorkspaceProvenanceTests(_NearDupTestBase):
    """Corroboration is credited to the workspace the WRITE came from.

    A singleton daemon serves two checkouts at once, so the origin has to be
    the one the writing request resolved to. There is no other source: a write
    with no workspace evidence is stored unattributed rather than borrowing
    one from elsewhere."""

    def test_a_second_origin_bumps_the_corroboration_count(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self.assertEqual(first.corroboration_count, 1)

        returned = _remember_typed(
            self.store, INSIGHT_A, ['trap'], workspace_id='ws-bbbb',
        )

        self.assertEqual(returned.id, first.id)
        self.assertEqual(len(self._active_records()), 1)
        self.assertEqual(returned.corroboration_count, 2)
        self.assertIn(
            'ws-bbbb', returned.metadata.get('corroboration_origins', []),
        )

    def test_the_same_origin_does_not_double_count(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        returned = _remember_typed(
            self.store, INSIGHT_A, ['trap'], workspace_id=_DEFAULT_ORIGIN,
        )
        self.assertEqual(returned.id, first.id)
        self.assertEqual(returned.corroboration_count, 1)

    def test_a_write_without_workspace_evidence_is_unattributed(self):
        record = _remember_typed(
            self.store, INSIGHT_B, ['trap'], workspace_id=None,
        )
        self.assertIsNone(record.workspace_id)


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
