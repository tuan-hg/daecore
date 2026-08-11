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
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory.coordinates import Attention  # noqa: E402
from daecore.memory.store import MemoryStore  # noqa: E402

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    test_facet_confidence = kw.pop('confidence', None)
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    if test_facet_confidence is not None:
        posteriors[types[0]] = test_facet_confidence
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )

# Two genuinely-different wordings of the SAME insight. Distinct content ->
# distinct content-only memory_id -> exact-dup path does NOT collapse them;
# only the semantic near-dup probe can catch the second.
INSIGHT_A = 'retry budgets must be bounded so a downstream stall cannot amplify load'
INSIGHT_B = 'cap the retry budget; an unbounded retry storm magnifies a downstream outage'


class _NearDupTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))
        # Pin the active-workspace origin resolver so corroboration counting is
        # deterministic (the reinforce path resolves it via a late import).
        import daecore.workspace.registry as reg
        self._reg = reg
        self._orig_resolver = reg.resolve_active_workspace
        self.addCleanup(
            lambda: setattr(reg, 'resolve_active_workspace', self._orig_resolver)
        )
        self._set_origin('ws-aaaa')

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def _set_origin(self, value):
        self._reg.resolve_active_workspace = lambda: value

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
        base_activation_count = first.activation_count
        before = len(self._active_records())

        # Arm with a probe that points the near-dup at the first record, above
        # threshold, and write the reworded insight from a NEW origin.
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.95))
        self._set_origin('ws-bbbb')
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'], confidence=0.99)

        # Suppressed: no new record; the matched record is returned.
        self.assertEqual(len(self._active_records()), before)
        self.assertEqual(returned.id, first.id)
        # Reinforced through the RECALLED activation path. Strength is
        # time-decayed, so the durable activation count is the stable proof.
        self.assertGreater(returned.activation_count, base_activation_count)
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
        self._set_origin('ws-bbbb')
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'], confidence=0.99)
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
        self._set_origin('ws-bbbb')
        again = _remember_typed(self.store, INSIGHT_A, ['trap'])  # EXACT same content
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
        self._arm(threshold=0.93, probe=self._stub_probe('mem_does_not_exist', 0.99))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._active_records()), 2)

    def test_probe_points_at_terminal_record_inserts(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        # Drive the matched record into a terminal (non-activatable) state, then
        # point the probe at it. Suppressing against a tombstone would silently
        # drop the write -> the gate must INSERT instead.
        with self.store._locked():
            records = self.store._engine._b._read_records()
            records[first.id].attention = Attention.DORMANT
            self.store._engine._b._write_records(records)
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.99))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        # The dormant record is excluded from the active list; the new write
        # is the only active record.
        active = self._active_records()
        self.assertEqual(len(active), 1)
        self.assertNotEqual(active[0].id, first.id)


class ThreadedWorkspaceProvenanceTests(_NearDupTestBase):
    """The reinforce path attributes corroboration to the per-request
    ``workspace_id`` THREADED from the WAL (the relay-cwd resolution), NOT the
    daemon-global active-workspace pointer. These pin the explicit-value branch
    of the reinforce origin resolution: a singleton daemon serving two repos must
    credit corroboration to the repo the write came FROM, not whichever repo the
    pointer last rested on."""

    def test_exact_dup_corroboration_uses_threaded_workspace_not_pointer(self):
        # Seed origin 'ws-aaaa' (the pointer set in setUp).
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self.assertEqual(first.corroboration_count, 1)

        # DISCRIMINATOR: leave the GLOBAL pointer on the SAME origin as the seed.
        # A reinforce that read the pointer (the pre-sweep bug) would see the seed
        # origin -> NO bump. It must instead use the THREADED workspace_id of a
        # different repo, so the count climbs and the new origin is recorded.
        self._set_origin('ws-aaaa')
        returned = _remember_typed(
            self.store, INSIGHT_A, ['trap'], workspace_id='ws-bbbb',
        )

        self.assertEqual(returned.id, first.id)
        self.assertEqual(len(self._active_records()), 1)
        self.assertEqual(returned.corroboration_count, 2)
        self.assertIn(
            'ws-bbbb', returned.metadata.get('corroboration_origins', []),
        )

    def test_same_threaded_workspace_does_not_double_count(self):
        # Re-remember threading the SAME origin as the seed must not bump, even
        # while the global pointer has drifted to a decoy repo. (If the path read
        # the pointer it would see 'ws-zzzz' -> a spurious new origin.)
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._set_origin('ws-zzzz')
        returned = _remember_typed(
            self.store, INSIGHT_A, ['trap'], workspace_id='ws-aaaa',
        )
        self.assertEqual(returned.id, first.id)
        self.assertEqual(returned.corroboration_count, 1)


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
