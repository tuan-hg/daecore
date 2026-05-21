"""Tests for the span postprocess pipeline (span_postprocess.py).

Covers `postprocess_candidate` and its helper functions directly.
The BIO-loop integration is tested by test_span_classifier.py; these
tests pin the postprocess pipeline contract independently so regressions
can be attributed to a specific stage.
"""
from __future__ import annotations

import unittest

from daecore.parsers.span_postprocess import (
    _CODE_REF_OPAQUE_MIN_LEN,
    _dedupe_code_ref_substrings,
    _snap_to_word_boundary,
    postprocess_candidate,
)


class SnapToWordBoundaryTests(unittest.TestCase):
    """_snap_to_word_boundary expands mid-word tokenizer cuts."""

    def test_mid_word_cut_expands_to_full_word(self):
        text = 'handle deadlock condition'
        # (4, 9) = 'e dea' — both ends inside words.
        start, end = _snap_to_word_boundary(text, 4, 9)
        self.assertEqual(text[start:end], 'handle deadlock')

    def test_already_at_boundary_is_noop(self):
        text = 'one two three'
        start, end = _snap_to_word_boundary(text, 4, 7)
        self.assertEqual(text[start:end], 'two')

    def test_code_ref_extends_through_path_separators(self):
        text = 'see api/src/foo.ts here'
        # (8, 11) = 'src' — inside a path.
        start, end = _snap_to_word_boundary(text, 8, 11, label='code_ref')
        self.assertIn('/', text[start:end])
        self.assertIn('api', text[start:end])

    def test_non_code_ref_stops_at_whitespace_not_slash(self):
        # _snap_to_word_boundary for a non-code_ref label uses _WORD_RE
        # which matches [A-Za-z0-9_]. Slashes are NOT word chars, so the
        # right-side walk stops at the slash boundary. From position (8, 11)
        # = 'api', left walks to space at 7 (stops), right walks to slash
        # at 11 (stops) — result is the word 'api'.
        text = 'race in api/src'
        #              ^  ^ indices 8..11
        start, end = _snap_to_word_boundary(text, 8, 11, label='cause')
        self.assertEqual(text[start:end], 'api')

    def test_invalid_range_returned_unchanged(self):
        text = 'hello'
        self.assertEqual(_snap_to_word_boundary(text, -1, 3), (-1, 3))
        self.assertEqual(_snap_to_word_boundary(text, 3, 3), (3, 3))


class DedupeCodeRefTests(unittest.TestCase):
    """_dedupe_code_ref_substrings removes same-text and substring duplicates."""

    def _make_span(self, text, start=0, label='code_ref'):
        return {'label': label, 'start': start, 'end': start + len(text),
                'text': text, 'score': 0.9}

    def test_same_text_dedupe_keeps_earliest(self):
        spans = [
            self._make_span('foo.ts', start=10),
            self._make_span('foo.ts', start=30),
        ]
        result = _dedupe_code_ref_substrings(spans)
        code_refs = [s for s in result if s['label'] == 'code_ref']
        self.assertEqual(len(code_refs), 1)
        self.assertEqual(code_refs[0]['start'], 10)

    def test_substring_span_dropped(self):
        spans = [
            self._make_span('journal-entry.entity.ts', start=28),
            self._make_span('api/src/ledger/entities/journal-entry.entity.ts', start=4),
        ]
        result = _dedupe_code_ref_substrings(spans)
        code_refs = [s for s in result if s['label'] == 'code_ref']
        self.assertEqual(len(code_refs), 1)
        self.assertIn('api/src', code_refs[0]['text'])

    def test_non_code_ref_spans_pass_through(self):
        spans = [
            self._make_span('foo.ts', label='code_ref'),
            {'label': 'cause', 'start': 0, 'end': 10, 'text': 'deadlock x',
             'score': 0.8},
        ]
        result = _dedupe_code_ref_substrings(spans)
        self.assertEqual(len([s for s in result if s['label'] == 'cause']), 1)

    def test_single_code_ref_passes_through_unchanged(self):
        spans = [self._make_span('foo.ts', start=5)]
        result = _dedupe_code_ref_substrings(spans)
        self.assertEqual(result, spans)

    def test_distinct_code_refs_both_kept(self):
        spans = [
            self._make_span('foo.ts', start=0),
            self._make_span('bar.ts', start=10),
        ]
        result = _dedupe_code_ref_substrings(spans)
        texts = {s['text'] for s in result if s['label'] == 'code_ref'}
        self.assertEqual(texts, {'foo.ts', 'bar.ts'})


class PostprocessCandidateTests(unittest.TestCase):
    """postprocess_candidate applies the full pipeline and returns dict or None."""

    def _run(self, text, label, start, end, scores=None, threshold=0.0,
             min_span_chars=0):
        if scores is None:
            scores = [1.0]
        return postprocess_candidate(
            text, label, start, end, scores, threshold, min_span_chars,
        )

    # --- Snap and basic output ---

    def test_returns_dict_with_expected_keys(self):
        text = 'deadlock occurred'
        result = self._run(text, 'cause', 0, 8)
        self.assertIsNotNone(result)
        self.assertIn('label', result)
        self.assertIn('start', result)
        self.assertIn('end', result)
        self.assertIn('text', result)
        self.assertIn('score', result)

    def test_score_too_low_returns_none(self):
        text = 'deadlock occurred'
        result = self._run(text, 'cause', 0, 8, scores=[0.2], threshold=0.5)
        self.assertIsNone(result)

    def test_empty_scores_returns_none(self):
        text = 'deadlock occurred'
        result = self._run(text, 'cause', 0, 8, scores=[])
        self.assertIsNone(result)

    def test_snap_expands_mid_word_boundary(self):
        text = 'handle deadlock condition'
        # (4, 9) cuts both words — should expand to 'handle deadlock'
        result = self._run(text, 'cause', 4, 9)
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], 'handle deadlock')

    # --- Trailing field-key stripping ---

    def test_trailing_field_key_stripped(self):
        text = 'root cause was deadlock\nresolution:'
        result = self._run(text, 'cause', 0, len(text))
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], 'root cause was deadlock')

    def test_mid_span_field_key_not_stripped(self):
        text = 'fix: rolled back the bad migration'
        result = self._run(text, 'fix', 0, len(text))
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], text)

    # --- code_ref punctuation trimming ---

    def test_code_ref_strips_backtick(self):
        text = '`api/src/foo.controller.ts`'
        result = self._run(text, 'code_ref', 0, len(text))
        self.assertIsNotNone(result)
        self.assertEqual(result['text'], 'api/src/foo.controller.ts')

    def test_code_ref_strips_leading_preposition(self):
        text = 'at api/src/foo.ts here'
        result = self._run(text, 'code_ref', 0, len(text))
        self.assertIsNotNone(result)
        self.assertFalse(result['text'].startswith('at '))
        self.assertIn('api/src/foo.ts', result['text'])

    def test_non_code_ref_preserves_trailing_period(self):
        text = 'because the queue overflowed.'
        result = self._run(text, 'cause', 0, len(text))
        self.assertIsNotNone(result)
        self.assertTrue(result['text'].endswith('.'))

    # --- code_ref path-prefix anchor ---

    def test_code_ref_path_anchor_extends_bare_filename(self):
        text = 'see api/src/ledger/entities/journal-entry.entity.ts please'
        # Span starts at the bare filename
        bare_start = text.index('journal-entry')
        result = self._run(text, 'code_ref', bare_start, bare_start + 23)
        self.assertIsNotNone(result)
        self.assertIn('api/src', result['text'])

    # --- code_ref opaque-string filter ---

    def test_code_ref_opaque_string_dropped_in_strict_mode(self):
        # Long alphanumeric with no separators — looks like a hash/UUID.
        opaque = 'a' * _CODE_REF_OPAQUE_MIN_LEN
        text = f'see {opaque} here'
        start = text.index(opaque)
        result = self._run(text, 'code_ref', start, start + len(opaque),
                           min_span_chars=8)
        self.assertIsNone(result)

    def test_code_ref_opaque_filter_skipped_in_unit_test_mode(self):
        # min_span_chars=0 disables strict mode — opaque string passes.
        opaque = 'a' * _CODE_REF_OPAQUE_MIN_LEN
        text = f'prefix {opaque} suffix'
        start = text.index(opaque)
        result = self._run(text, 'code_ref', start, start + len(opaque),
                           min_span_chars=0)
        self.assertIsNotNone(result)

    # --- Cause-label causal connective gate ---

    def test_cause_without_connective_dropped_in_strict_mode(self):
        text = 'partially processed with the next batch retry attempt'
        result = self._run(text, 'cause', 0, len(text), min_span_chars=10)
        self.assertIsNone(result)

    def test_cause_with_connective_kept_in_strict_mode(self):
        text = 'queue overflowed because handler was synchronous'
        result = self._run(text, 'cause', 0, len(text), min_span_chars=10)
        self.assertIsNotNone(result)

    def test_cause_connective_gate_skipped_in_unit_test_mode(self):
        text = 'something happened here yes'
        result = self._run(text, 'cause', 0, len(text), min_span_chars=0)
        self.assertIsNotNone(result)

    # --- Outcome temporal-marker gate ---

    def test_outcome_without_temporal_marker_dropped(self):
        text = 'the system behaved differently after the patch was applied'
        # Remove temporal markers for this test.
        text_no_marker = 'the system behaved in an unexpected manner'
        result = self._run(text_no_marker, 'outcome', 0, len(text_no_marker),
                           min_span_chars=10)
        self.assertIsNone(result)

    def test_outcome_with_temporal_marker_kept(self):
        text = 'after deployment the latency was measured at 50ms'
        result = self._run(text, 'outcome', 0, len(text), min_span_chars=10)
        self.assertIsNotNone(result)

    # --- Fix leading-verb gate ---

    def test_fix_without_leading_verb_dropped(self):
        text = 'a read-back retry loop was used to handle idempotency'
        result = self._run(text, 'fix', 0, len(text), min_span_chars=10)
        self.assertIsNone(result)

    def test_fix_with_leading_verb_kept(self):
        text = 'added a read-back retry loop to handle idempotency'
        result = self._run(text, 'fix', 0, len(text), min_span_chars=10)
        self.assertIsNotNone(result)

    # --- Token-count floor ---

    def test_rationale_short_fragment_dropped(self):
        text = 'partially processed batch'
        result = self._run(text, 'rationale', 0, len(text), min_span_chars=20)
        self.assertIsNone(result)

    def test_rationale_long_clause_kept(self):
        text = 'because we want to keep the lock duration shorter than the timeout.'
        result = self._run(text, 'rationale', 0, len(text), min_span_chars=20)
        self.assertIsNotNone(result)

    # --- Sentence extension (right-boundary) ---

    def test_rationale_extended_to_sentence_terminator(self):
        text = 'we chose Wise because their API surface is cleaner. Also see notes.'
        # Span ends just before the period.
        result = self._run(text, 'rationale', 0, 50, min_span_chars=20)
        self.assertIsNotNone(result)
        self.assertTrue(result['text'].endswith('.'))

    def test_rationale_dropped_when_no_terminator_in_lookahead(self):
        text = 'we chose Wise because their API surface is cleaner ' + 'noisy_token ' * 30
        result = self._run(text, 'rationale', 0, 49, min_span_chars=20)
        # Either dropped (None) or extended (if a terminator was found).
        if result is not None:
            self.assertGreater(len(result['text']), 49)

    # --- Per-label threshold dict ---

    def test_per_label_threshold_dict_routes_correctly(self):
        text = 'aaaaaaaaaaaaaaaaa'  # 17 chars, no separator — but label is cause
        result = postprocess_candidate(
            text, 'cause', 0, len(text),
            [0.35], {'cause': 0.50, 'fix': 0.20}, 0,
        )
        # Score 0.35 < threshold 0.50 for cause -> dropped.
        self.assertIsNone(result)

    def test_per_label_threshold_unknown_label_uses_default(self):
        # Label 'data_metric' absent from dict; default 0.30 applies.
        # Score 0.20 < 0.30 -> dropped.
        text = 'conversion rate metric'
        result = postprocess_candidate(
            text, 'data_metric', 0, len(text),
            [0.20], {'fix': 0.10}, 0,
        )
        self.assertIsNone(result)

    # --- Minimum char floor ---

    def test_span_below_min_chars_dropped(self):
        text = 'hi'
        result = self._run(text, 'cause', 0, 2, min_span_chars=10)
        self.assertIsNone(result)

    def test_span_at_min_chars_kept(self):
        # 'data_metric' has no per-label gate to confound the char-floor check.
        text = 'rate 99.9'  # 9 chars
        result = self._run(text, 'data_metric', 0, len(text), min_span_chars=8)
        self.assertIsNotNone(result)


if __name__ == '__main__':
    unittest.main()
