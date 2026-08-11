"""Shadow evidence capture for write-time near-duplicate gate decisions.

The gate suppresses an INSERT and reinforces a stored sibling at cosine >=
threshold. Nothing durable recorded those suppressed writes, so the bar could
not be audited. These tests pin the capture contract:

  * a suppressed insert writes ONE evidence row carrying both content hashes,
    the matched record id, the cosine, the threshold in force, producer
    identity, workspace attribution, and the disposition — CONTENT-FREE in the
    default ``metadata`` mode, with the verbatim candidate body and a bounded
    matched excerpt added only under the explicit ``full`` opt-in;
  * an insert the SAME armed gate evaluated and released writes ONE
    content-free accepted row — the denominator a rejection rate needs;
  * writes the gate never judged (disabled, no probe wired, probe raised) write
    NOTHING, so neither population is inflated by ineligible traffic;
  * a capture failure never blocks or alters the write it observes;
  * the off switch suppresses every write to the file;
  * appends saturate at the byte cap instead of rotating evidence away;
  * lifecycle redaction strips captured bodies for forgotten/superseded
    records while hashes and ids survive.

Fixture stores only; the probe is a deterministic stub on ``store._engine`` so
no embedder / searcher / ONNX ever loads. ``DAECORE_HOME`` is redirected by the
package conftest, so the default capture path already lands in a temp dir.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import paths  # noqa: E402
from daecore.memory.coordinates import Attention  # noqa: E402
from daecore.memory.store import MemoryStore  # noqa: E402
from daecore.observability import near_dup_shadow  # noqa: E402

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

# Two genuinely-different wordings of the SAME insight: distinct content ->
# distinct content-only ids -> only the semantic probe can collapse them.
INSIGHT_A = 'retry budgets must be bounded so a downstream stall cannot amplify load'
INSIGHT_B = 'cap the retry budget; an unbounded retry storm magnifies a downstream outage'
INSIGHT_C = 'index generations are published by an atomic pointer flip'


def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


class _ShadowTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))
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

    def _set_env(self, name, value):
        original = os.environ.get(name)

        def _restore():
            if original is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = original

        self.addCleanup(_restore)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _arm(self, *, threshold=0.94, probe=None):
        eng = self.store._engine
        eng._near_dup_enabled = True
        eng._near_dup_threshold = threshold
        eng._near_dup_probe = probe

    def _stub_probe(self, matched_id, cosine):
        def _probe(_content):
            return (matched_id, cosine)
        return _probe

    def _capture_path(self) -> Path:
        return paths.home() / near_dup_shadow.DEFAULT_LOG_FILENAME

    def _rows(self) -> list[dict]:
        path = self._capture_path()
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]


class SuppressedCaptureTests(_ShadowTestBase):
    def test_suppressed_insert_captures_full_evidence_row(self):
        # Verbatim capture is the labeling-campaign posture — explicit opt-in.
        self._set_env('DAECORE_NEAR_DUP_SHADOW', 'full')
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.9612))
        self._set_origin('ws-bbbb')
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])

        # The gate still suppressed: no new record, matched record returned.
        self.assertEqual(returned.id, first.id)
        self.assertEqual(len(self.store.list_records()), 1)

        rows = self._rows()
        self.assertEqual(len(rows), 1, f'expected exactly one evidence row, got {rows}')
        row = rows[0]
        self.assertEqual(row['event'], 'suppressed')
        self.assertEqual(row['disposition'], 'reinforced_near')
        self.assertEqual(row['schema_version'], near_dup_shadow.SHADOW_SCHEMA_VERSION)
        self.assertTrue(row['id'].startswith('nds-'))
        self.assertTrue(row['ts'].endswith('Z'))
        # Threshold in force and the cosine that cleared it.
        self.assertAlmostEqual(row['threshold'], 0.94, places=6)
        self.assertAlmostEqual(row['cosine'], 0.9612, places=6)
        # Candidate content verbatim + its hash / size / would-be record id.
        self.assertTrue(row['content_captured'])
        self.assertEqual(row['candidate_content'], INSIGHT_B)
        self.assertEqual(
            row['candidate_content_sha256'],
            near_dup_shadow.content_sha256(INSIGHT_B),
        )
        self.assertEqual(
            row['candidate_content_bytes'], len(INSIGHT_B.encode('utf-8')),
        )
        # The id the suppressed INSERT would have used — not the matched id.
        self.assertNotEqual(row['candidate_record_id'], first.id)
        # Matched record identity + content hash + excerpt.
        self.assertEqual(row['matched_record_id'], first.id)
        self.assertEqual(
            row['matched_content_sha256'],
            near_dup_shadow.content_sha256(first.content),
        )
        self.assertEqual(
            row['matched_content_bytes'], len(first.content.encode('utf-8')),
        )
        self.assertEqual(row['matched_content_excerpt'], INSIGHT_A)
        # Producer + workspace attribution.
        self.assertEqual(row['producer_kind'], 'agent_write')
        self.assertEqual(row['producer_id'], 'agent')
        self.assertEqual(row['workspace_id'], 'ws-bbbb')

    def test_suppressed_row_attributes_the_threaded_workspace(self):
        # DISCRIMINATOR: the global pointer rests on a decoy repo while the
        # write threads its own origin. A row that read the pointer would
        # mis-attribute the evidence to the decoy.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.99))
        self._set_origin('ws-decoy')
        _remember_typed(self.store, INSIGHT_B, ['trap'], workspace_id='ws-real')

        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['workspace_id'], 'ws-real')

    def test_matched_excerpt_is_bounded_and_truncation_detectable(self):
        self._set_env('DAECORE_NEAR_DUP_SHADOW', 'full')
        long_body = 'bounded evidence row. ' * 200
        self.assertGreater(len(long_body), near_dup_shadow.MATCHED_EXCERPT_CHARS)
        first = _remember_typed(self.store, long_body, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.97))
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        row = self._rows()[0]
        self.assertEqual(
            len(row['matched_content_excerpt']),
            near_dup_shadow.MATCHED_EXCERPT_CHARS,
        )
        # The byte count exposes what the excerpt dropped.
        self.assertGreater(
            row['matched_content_bytes'], len(row['matched_content_excerpt']),
        )
        # The candidate side is never truncated — a labeler must read it whole.
        self.assertEqual(row['candidate_content'], INSIGHT_B)


class ContentPostureTests(_ShadowTestBase):
    def test_suppressed_row_is_content_free_by_default(self):
        # No env set: the default posture must never copy stored wording into
        # a plaintext file outside the encrypted store.
        self._set_env('DAECORE_NEAR_DUP_SHADOW', None)
        self.assertEqual(near_dup_shadow.capture_mode(), 'metadata')
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.9612))
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        rows = self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['event'], 'suppressed')
        self.assertFalse(row['content_captured'])
        self.assertNotIn('candidate_content', row)
        self.assertNotIn('matched_content_excerpt', row)
        # Everything a rate or a join needs still rides on the row.
        self.assertEqual(
            row['candidate_content_sha256'],
            near_dup_shadow.content_sha256(INSIGHT_B),
        )
        self.assertEqual(row['matched_record_id'], first.id)
        self.assertAlmostEqual(row['cosine'], 0.9612, places=6)
        # Neither body appears anywhere in the file.
        raw = self._capture_path().read_text(encoding='utf-8')
        self.assertNotIn(INSIGHT_A, raw)
        self.assertNotIn(INSIGHT_B, raw)

    def test_unrecognized_mode_never_captures_verbatim(self):
        # A typo of the opt-in must not grant the opt-in.
        self._set_env('DAECORE_NEAR_DUP_SHADOW', 'fulll')
        self.assertEqual(near_dup_shadow.capture_mode(), 'metadata')
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.97))
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        row = self._rows()[0]
        self.assertNotIn('candidate_content', row)
        self.assertFalse(row['content_captured'])

    def test_off_spellings_disable_capture(self):
        for value in ('0', 'off', 'false', 'no'):
            self._set_env('DAECORE_NEAR_DUP_SHADOW', value)
            self.assertEqual(near_dup_shadow.capture_mode(), 'off', value)
            self.assertFalse(near_dup_shadow.is_enabled(), value)


class SaturationTests(_ShadowTestBase):
    def test_capture_saturates_at_the_byte_cap(self):
        # Evidence saturates (newest rows drop, visibly) rather than rotating
        # the oldest rows away under a labeling pass.
        path = self._capture_path()
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(len(self._rows()), 1)

        self._set_env(
            'DAECORE_NEAR_DUP_SHADOW_MAX_BYTES', str(path.stat().st_size),
        )
        self.assertTrue(near_dup_shadow.is_saturated())
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.97))
        returned = _remember_typed(self.store, INSIGHT_C, ['mechanism'])

        # The write itself is untouched; only the evidence row was dropped.
        self.assertEqual(returned.id, first.id)
        self.assertEqual(len(self._rows()), 1)

    def test_non_positive_cap_is_unbounded(self):
        self._set_env('DAECORE_NEAR_DUP_SHADOW_MAX_BYTES', '0')
        self.assertIsNone(near_dup_shadow.max_capture_bytes())
        self.assertFalse(near_dup_shadow.is_saturated())
        self.assertTrue(near_dup_shadow.record_event({'event': 'probe'}))

    def test_non_numeric_cap_falls_back_to_the_registered_default(self):
        # '64MB' raises inside envconf's int coercion; escaping through
        # `is_saturated` crashed the report verb, and through `record_event`'s
        # broad guard it silently dropped every row. The typo must read as
        # the default cap instead.
        from daecore import envconf

        self._set_env('DAECORE_NEAR_DUP_SHADOW_MAX_BYTES', '64MB')
        self.assertEqual(
            near_dup_shadow.max_capture_bytes(),
            int(envconf.REGISTRY['DAECORE_NEAR_DUP_SHADOW_MAX_BYTES'].default),
        )
        self.assertFalse(near_dup_shadow.is_saturated())
        self.assertTrue(near_dup_shadow.record_event({'event': 'probe'}))
        self.assertIn('pending_redactions', near_dup_shadow.summarize())


class RedactionTests(_ShadowTestBase):
    def _capture_full_suppression(self, matched_cosine=0.96):
        self._set_env('DAECORE_NEAR_DUP_SHADOW', 'full')
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, matched_cosine))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['candidate_content'], INSIGHT_B)
        return first, rows[0]

    def test_redact_by_matched_record_id_strips_bodies_keeps_joins(self):
        first, before = self._capture_full_suppression()

        count = near_dup_shadow.redact_records([first.id])

        self.assertEqual(count, 1)
        row = self._rows()[0]
        self.assertNotIn('candidate_content', row)
        self.assertNotIn('matched_content_excerpt', row)
        self.assertTrue(row['content_redacted'])
        self.assertFalse(row['content_captured'])
        # Hashes, byte counts, ids, and the decision survive for joins/rates.
        self.assertEqual(
            row['candidate_content_sha256'], before['candidate_content_sha256'],
        )
        self.assertEqual(
            row['matched_content_bytes'], before['matched_content_bytes'],
        )
        self.assertEqual(row['matched_record_id'], first.id)
        self.assertEqual(row['event'], 'suppressed')
        raw = self._capture_path().read_text(encoding='utf-8')
        self.assertNotIn(INSIGHT_A, raw)
        self.assertNotIn(INSIGHT_B, raw)

    def test_redact_by_candidate_record_id_also_matches(self):
        _first, before = self._capture_full_suppression()
        count = near_dup_shadow.redact_records([before['candidate_record_id']])
        self.assertEqual(count, 1)
        self.assertNotIn('candidate_content', self._rows()[0])

    def test_redact_unrelated_ids_changes_nothing(self):
        _first, before = self._capture_full_suppression()
        raw_before = self._capture_path().read_bytes()

        count = near_dup_shadow.redact_records(['mem_nothing'])

        self.assertEqual(count, 0)
        self.assertEqual(self._capture_path().read_bytes(), raw_before)
        self.assertEqual(self._rows()[0], before)

    def test_redact_preserves_lines_it_cannot_parse(self):
        first, _before = self._capture_full_suppression()
        with self._capture_path().open('a', encoding='utf-8', newline='\n') as fh:
            fh.write('{torn json line\n')

        count = near_dup_shadow.redact_records([first.id])

        self.assertEqual(count, 1)
        raw = self._capture_path().read_text(encoding='utf-8')
        self.assertIn('{torn json line', raw)
        self.assertNotIn(INSIGHT_B, raw)

    def test_supersede_redacts_the_targets_captured_wording(self):
        # Lifecycle integration: correcting a record must strip its wording
        # from the plaintext sink, not just from recall.
        from daecore.memory.correction import supersede_record

        first, _before = self._capture_full_suppression()

        result = supersede_record(
            self.store, first.id, reason='superseded by corrected insight',
        )

        self.assertEqual(result['target_id'], first.id)
        row = self._rows()[0]
        self.assertTrue(row['content_redacted'])
        self.assertNotIn('candidate_content', row)
        self.assertNotIn(INSIGHT_A, self._capture_path().read_text(encoding='utf-8'))


class RedactionDurabilityTests(_ShadowTestBase):
    """Redaction owed is redaction on disk — not a lost stderr line.

    `redact_records` alone ran after the caller's commit and reported failure
    only through stderr, so a crash or a failed rewrite left captured
    plaintext outliving the governing record with nothing saying it was still
    owed. These tests pin the obligation sidecar: persisted before/with the
    lifecycle action, retired only after a successful rewrite, retried by the
    next flush, and visible in `summarize()`.
    """

    def _capture_full_suppression(self, matched_cosine=0.96):
        self._set_env('DAECORE_NEAR_DUP_SHADOW', 'full')
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, matched_cosine))
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        return first, rows[0]

    def test_failed_rewrite_persists_the_obligation_and_a_flush_retires_it(self):
        from unittest.mock import patch

        first, _before = self._capture_full_suppression()

        with patch.object(near_dup_shadow, 'redact_records', return_value=None):
            result = near_dup_shadow.redact_records_durably([first.id])

        self.assertIsNone(result)
        # The debt is durable, not a stderr line.
        self.assertEqual(near_dup_shadow.pending_redaction_ids(), {first.id})
        self.assertIn(INSIGHT_B, self._capture_path().read_text(encoding='utf-8'))

        # Any later flush (sweep, correction) retires exactly this debt.
        self.assertEqual(near_dup_shadow.flush_pending_redactions(), 1)
        self.assertEqual(near_dup_shadow.pending_redaction_ids(), set())
        self.assertFalse(near_dup_shadow.pending_redactions_path().exists())
        row = self._rows()[0]
        self.assertTrue(row['content_redacted'])
        self.assertNotIn(INSIGHT_B, self._capture_path().read_text(encoding='utf-8'))

    def test_flush_with_no_pending_is_a_noop(self):
        self.assertEqual(near_dup_shadow.flush_pending_redactions(), 0)
        self.assertFalse(near_dup_shadow.pending_redactions_path().exists())

    def test_obligation_for_an_id_with_no_rows_still_retires(self):
        # An id that owns no captured rows owes nothing: the debt clears on
        # the first successful pass instead of lingering forever.
        self.assertTrue(near_dup_shadow.record_pending_redactions(['mem_nothing']))
        self.assertEqual(near_dup_shadow.flush_pending_redactions(), 0)
        self.assertEqual(near_dup_shadow.pending_redaction_ids(), set())

    def test_torn_tail_obligation_line_reads_as_never_recorded(self):
        self.assertTrue(near_dup_shadow.record_pending_redactions(['mem_whole']))
        with near_dup_shadow.pending_redactions_path().open(
            'a', encoding='utf-8', newline='\n',
        ) as handle:
            handle.write('{"record_ids": ["mem_torn"')  # no fsync'd newline
        self.assertEqual(near_dup_shadow.pending_redaction_ids(), {'mem_whole'})

    def test_summarize_counts_outstanding_redaction_debt(self):
        self.assertEqual(near_dup_shadow.summarize()['pending_redactions'], 0)
        near_dup_shadow.record_pending_redactions(['mem_a', 'mem_b'])
        self.assertEqual(near_dup_shadow.summarize()['pending_redactions'], 2)

    def test_supersede_with_a_failing_rewrite_leaves_the_debt_on_disk(self):
        # Lifecycle integration: the correction stands, but the sink's failure
        # is now a durable obligation instead of a swallowed return value.
        from unittest.mock import patch

        from daecore.memory.correction import supersede_record

        first, _before = self._capture_full_suppression()

        with patch.object(near_dup_shadow, 'redact_records', return_value=None):
            result = supersede_record(
                self.store, first.id, reason='superseded by corrected insight',
            )

        self.assertEqual(result['target_id'], first.id)
        self.assertEqual(near_dup_shadow.pending_redaction_ids(), {first.id})
        # The next successful pass — here a direct flush — settles it.
        self.assertEqual(near_dup_shadow.flush_pending_redactions(), 1)
        self.assertTrue(self._rows()[0]['content_redacted'])


class AcceptedPopulationTests(_ShadowTestBase):
    def test_accepted_insert_records_a_content_free_row(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        # The seed write itself ran with the gate disarmed; arm before the
        # write under test so only it is evaluated.
        self.assertEqual(self._rows(), [])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.71))
        created = _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(len(self.store.list_records()), 2)
        rows = self._rows()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['event'], 'accepted')
        self.assertEqual(row['disposition'], 'created')
        self.assertEqual(row['candidate_record_id'], created.id)
        self.assertEqual(
            row['candidate_content_sha256'],
            near_dup_shadow.content_sha256(INSIGHT_B),
        )
        self.assertAlmostEqual(row['threshold'], 0.94, places=6)
        # The near-miss cosine is what makes an alternative threshold testable.
        self.assertAlmostEqual(row['nearest_cosine'], 0.71, places=6)
        self.assertEqual(row['producer_kind'], 'agent_write')
        self.assertEqual(row['workspace_id'], 'ws-aaaa')
        # Content-free: the accepted population is a denominator, not a sample.
        self.assertNotIn('candidate_content', row)
        self.assertNotIn('matched_content_excerpt', row)
        self.assertNotIn(INSIGHT_B, self._capture_path().read_text(encoding='utf-8'))

    def test_probe_with_no_hit_still_counts_as_evaluated(self):
        # An armed gate that found no neighbour still judged this write, so it
        # belongs in the denominator with a null cosine.
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=lambda _c: None)
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['event'], 'accepted')
        self.assertIsNone(rows[0]['nearest_cosine'])

    def test_supra_threshold_release_is_visible_as_an_accepted_row(self):
        # The probe clears the bar but the matched record is terminal, so the
        # in-lock guard releases the write. Without the recorded cosine this
        # release would be indistinguishable from a plain no-match.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        with self.store._locked():
            records = self.store._engine._b._read_records()
            records[first.id].attention = Attention.DORMANT
            self.store._engine._b._write_records(records)
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.99))
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        rows = self._rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['event'], 'accepted')
        self.assertAlmostEqual(rows[0]['nearest_cosine'], 0.99, places=6)

    def test_exact_duplicate_write_is_not_captured(self):
        # The exact-id path returns before the gate is consulted, so the write
        # is neither a gate rejection nor an evaluated accept.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.99))
        self._set_origin('ws-bbbb')
        again = _remember_typed(self.store, INSIGHT_A, ['trap'])

        self.assertEqual(again.id, first.id)
        self.assertEqual(self._rows(), [])

    def test_summarize_reports_the_rejection_rate(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
        _remember_typed(self.store, INSIGHT_B, ['trap'])          # suppressed
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.10))
        _remember_typed(self.store, INSIGHT_C, ['mechanism'])     # accepted

        summary = near_dup_shadow.summarize()
        self.assertEqual(summary['evaluated_writes'], 2)
        self.assertEqual(summary['suppressed_writes'], 1)
        self.assertEqual(summary['accepted_writes'], 1)
        self.assertAlmostEqual(summary['rejection_rate'], 0.5, places=6)

    def test_summarize_reports_no_rate_before_any_evidence(self):
        # A measured zero and "nothing observed yet" are different claims.
        summary = near_dup_shadow.summarize()
        self.assertEqual(summary['evaluated_writes'], 0)
        self.assertIsNone(summary['rejection_rate'])


class IneligibleWritesTests(_ShadowTestBase):
    def test_probe_unavailable_writes_no_row(self):
        # Enabled but no probe wired (cold CLI path / no daemon searcher): the
        # bar never judged this write.
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        self.store._engine._near_dup_enabled = True
        self.store._engine._near_dup_probe = None
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(len(self.store.list_records()), 2)
        self.assertFalse(
            self._capture_path().exists(),
            'a write the gate could not evaluate must not create evidence',
        )

    def test_probe_error_writes_no_row(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])

        def _boom(_content):
            raise RuntimeError('probe blew up')

        self._arm(threshold=0.94, probe=_boom)
        _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(len(self.store.list_records()), 2)
        self.assertEqual(self._rows(), [])

    def test_disabled_gate_writes_no_row(self):
        _remember_typed(self.store, INSIGHT_A, ['trap'])
        self.assertFalse(self.store._engine._near_dup_enabled)
        _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(self._rows(), [])


class FailSoftAndToggleTests(_ShadowTestBase):
    def test_capture_write_failure_does_not_break_the_write(self):
        # Point the capture path THROUGH a regular file: creating the parent
        # directory raises a real OSError on every platform.
        blocker = Path(self._tmp.name) / 'not-a-directory'
        blocker.write_text('x', encoding='utf-8')
        doomed = blocker / 'near_dup_shadow.jsonl'
        self._set_env('DAECORE_NEAR_DUP_SHADOW_PATH', str(doomed))
        self.assertFalse(near_dup_shadow.record_event({'event': 'probe'}))

        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
        self._set_origin('ws-bbbb')
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])

        # The write path is unchanged by the failed capture: still suppressed,
        # still reinforced, still returning the matched record.
        self.assertEqual(returned.id, first.id)
        self.assertEqual(len(self.store.list_records()), 1)
        self.assertEqual(returned.corroboration_count, 2)
        self.assertIn(INSIGHT_B, returned.metadata.get('alternate_phrasings', []))
        self.assertFalse(doomed.exists())

    def test_unserializable_payload_does_not_break_the_write(self):
        # A serialization bug must fail soft the same way an IO error does.
        self.assertFalse(near_dup_shadow.record_event({'bad': object()}))
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])
        self.assertEqual(returned.id, first.id)

    def test_toggle_off_writes_nothing(self):
        self._set_env('DAECORE_NEAR_DUP_SHADOW', '0')
        self.assertFalse(near_dup_shadow.is_enabled())

        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
        suppressed = _remember_typed(self.store, INSIGHT_B, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.10))
        _remember_typed(self.store, INSIGHT_C, ['mechanism'])

        # The gate still behaves identically with capture off.
        self.assertEqual(suppressed.id, first.id)
        self.assertEqual(len(self.store.list_records()), 2)
        self.assertFalse(self._capture_path().exists())

    def test_capture_defaults_on_and_content_free(self):
        # No env set by this test: the default must already be collecting —
        # in metadata mode, so no stored wording leaves the encrypted store.
        self._set_env('DAECORE_NEAR_DUP_SHADOW', None)
        self.assertTrue(near_dup_shadow.is_enabled())
        self.assertEqual(near_dup_shadow.capture_mode(), 'metadata')


class LockOrderingTests(_ShadowTestBase):
    def test_capture_emits_only_after_the_store_lock_is_released(self):
        # The capture context is entered BEFORE the store lock so it exits
        # AFTER it, keeping the fsync'd append out of the write's critical
        # section. Nothing else fails if a future edit swaps the two context
        # managers or inlines the emit, so the ordering is pinned here: an
        # in-lock emit reverses this trace.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))

        trace: list[str] = []
        inner_locked = self.store._locked

        @contextmanager
        def _traced_lock():
            with inner_locked():
                yield
            trace.append('lock_released')

        self.store._locked = _traced_lock
        self.addCleanup(self.store.__dict__.pop, '_locked', None)

        original_record_event = near_dup_shadow.record_event

        def _spy(payload):
            trace.append('capture_emitted')
            return original_record_event(payload)

        near_dup_shadow.record_event = _spy
        self.addCleanup(
            setattr, near_dup_shadow, 'record_event', original_record_event,
        )

        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(returned.id, first.id)
        self.assertEqual(trace, ['lock_released', 'capture_emitted'])


class DurabilityTests(_ShadowTestBase):
    def test_rows_accumulate_and_are_never_rotated_away(self):
        # Evidence is re-read weeks later by a labeling pass, so appends must
        # accumulate in one file rather than roll out from under it.
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        for wording in (INSIGHT_B, INSIGHT_C):
            self._arm(threshold=0.94, probe=self._stub_probe(first.id, 0.96))
            _remember_typed(self.store, wording, ['trap'])

        rows = self._rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual([r['event'] for r in rows], ['suppressed', 'suppressed'])
        # Append order is preserved; ids are sortable and distinct.
        self.assertEqual(sorted(r['id'] for r in rows), [r['id'] for r in rows])
        siblings = sorted(
            p.name for p in self._capture_path().parent.iterdir()
            if p.name.startswith('near_dup_shadow.jsonl.')
        )
        self.assertEqual(siblings, [], f'unexpected rotated generations: {siblings}')

    def test_shadow_capture_file_is_excluded_from_artifact_pruning(self):
        from daecore.storage import janitor
        self.assertIn(
            near_dup_shadow.DEFAULT_LOG_FILENAME, janitor._NEVER_TOUCH_NAMES,
        )
        self.assertTrue(janitor._is_hard_excluded(self._capture_path()))


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
