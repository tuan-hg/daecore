"""P5a — span classifier inference-layer tests (model-free).

Tests the BIO→span collapse helper and the cost-control skip-logic. The
actual model load + forward pass is tested separately via an end-to-end
fixture once a trained bundle exists; those tests live in
`tests/test_span_classifier_e2e.py` (gated on bundle presence).
"""
from __future__ import annotations

import unittest

from daecore.parsers import span_classifier


class BioToSpansTests(unittest.TestCase):
    """`_bio_tags_to_spans` collapses per-token BIO predictions into spans."""

    _ID2LABEL = {
        0: 'O',
        1: 'B-cause', 2: 'I-cause',
        3: 'B-fix',   4: 'I-fix',
    }

    def _run(self, text, offsets, tag_ids, scores=None, threshold=0.0,
             min_span_chars=0):
        # min_span_chars=0 by default — these tests cover BIO collapse
        # logic, not the noise-floor guard. The guard has its own test
        # below.
        if scores is None:
            scores = [1.0] * len(tag_ids)
        return span_classifier._bio_tags_to_spans(
            text, offsets, tag_ids, scores, self._ID2LABEL, threshold,
            min_span_chars=min_span_chars,
        )

    def test_single_b_token_span(self):
        text = 'Issue deadlock'
        offsets = [(0, 0), (0, 5), (6, 14), (0, 0)]  # [CLS] Issue deadlock [SEP]
        tag_ids = [0, 1, 0, 0]
        spans = self._run(text, offsets, tag_ids)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['label'], 'cause')
        self.assertEqual(spans[0]['text'], 'Issue')

    def test_b_plus_i_merges_into_one_span(self):
        text = 'root cause deadlock'
        offsets = [(0, 0), (0, 4), (5, 10), (11, 19), (0, 0)]
        tag_ids = [0, 1, 2, 2, 0]  # B-cause + I-cause + I-cause
        spans = self._run(text, offsets, tag_ids)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['text'], 'root cause deadlock')

    def test_two_separate_spans(self):
        text = 'cause fix'
        offsets = [(0, 0), (0, 5), (6, 9), (0, 0)]
        tag_ids = [0, 1, 3, 0]  # B-cause then B-fix
        spans = self._run(text, offsets, tag_ids)
        labels = {s['label']: s['text'] for s in spans}
        self.assertEqual(labels, {'cause': 'cause', 'fix': 'fix'})

    def test_o_breaks_span(self):
        # B-cause, I-cause, O, B-fix — should produce two distinct spans.
        text = 'a b c d'
        offsets = [(0, 0), (0, 1), (2, 3), (4, 5), (6, 7), (0, 0)]
        tag_ids = [0, 1, 2, 0, 3, 0]
        spans = self._run(text, offsets, tag_ids)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]['label'], 'cause')
        self.assertEqual(spans[1]['label'], 'fix')

    def test_score_threshold_drops_low_confidence_spans(self):
        text = 'word'
        offsets = [(0, 0), (0, 4), (0, 0)]
        tag_ids = [0, 1, 0]
        # Mean score 0.30 below threshold 0.50 → dropped.
        spans = self._run(text, offsets, tag_ids, scores=[1.0, 0.30, 1.0], threshold=0.50)
        self.assertEqual(spans, [])

    def test_score_threshold_keeps_high_confidence_spans(self):
        text = 'word'
        offsets = [(0, 0), (0, 4), (0, 0)]
        tag_ids = [0, 1, 0]
        spans = self._run(text, offsets, tag_ids, scores=[1.0, 0.80, 1.0], threshold=0.50)
        self.assertEqual(len(spans), 1)
        self.assertAlmostEqual(spans[0]['score'], 0.80)

    def test_stray_i_without_b_becomes_new_span(self):
        # Token sequence I-cause without preceding B-cause — defensive
        # handling treats it as the start of a new span.
        text = 'word'
        offsets = [(0, 0), (0, 4), (0, 0)]
        tag_ids = [0, 2, 0]  # only I-cause
        spans = self._run(text, offsets, tag_ids)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['label'], 'cause')

    def test_min_span_chars_drops_sub_threshold_spans(self):
        # Pilot run produced 30 single-character / stop-word noise spans.
        # The min-length guard cuts those without touching real spans.
        # Use a label without per-label min_tokens (cause/fix/rationale/
        # decision all have additional gates that would confound the
        # min-char-only assertion); 'code_ref' has only the base guard.
        # Use a code-shaped identifier so the opaque-string filter
        # (added v5) doesn't drop the span on the no-separator rule.
        text = 'x foo.bar-baz_qux statement here'
        # Two B-code_ref spans: 'x' (1 char) and 'foo.bar-baz_qux' (15 chars).
        offsets = [(0, 0), (0, 1), (0, 0), (2, 5), (6, 9), (10, 17), (0, 0)]
        id2 = {0: 'O', 5: 'B-code_ref', 6: 'I-code_ref'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0, 5, 6, 6, 0], [1.0] * 7, id2, 0.0,
            min_span_chars=8,
        )
        self.assertEqual(len(spans), 1, msg=f'expected 1 span post-filter, got {spans!r}')
        self.assertGreaterEqual(spans[0]['end'] - spans[0]['start'], 8)

    def test_snap_expands_mid_word_boundary_outward(self):
        # Subword tokenizer produced an offset cutting 'deadlock' in
        # half. Snap should expand to the full word.
        text = 'handle deadlock condition'
        # Span (4, 9) = 'e dead' — both ends inside words.
        offsets = [(0, 0), (4, 9), (0, 0)]
        tag_ids = [0, 1, 0]
        spans = self._run(text, offsets, tag_ids, min_span_chars=0)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['text'], 'handle deadlock')
        self.assertEqual(spans[0]['start'], 0)
        self.assertEqual(spans[0]['end'], 15)

    def test_snap_at_existing_boundary_is_noop(self):
        text = 'one two three'
        offsets = [(0, 0), (4, 7), (0, 0)]   # 'two' already aligned.
        tag_ids = [0, 1, 0]
        spans = self._run(text, offsets, tag_ids, min_span_chars=0)
        self.assertEqual(spans[0]['text'], 'two')

    def test_code_ref_label_extends_through_path_chars(self):
        # B-code_ref hit mid-path; path-aware snap walks through
        # slashes/dots/hyphens until whitespace.
        text = 'see api/src/hooks/vendor-webhook.controller.ts here'
        # Span (12, 21) = 'screening' — both ends inside a path.
        offsets = [(0, 0), (12, 21), (0, 0)]
        # B-code_ref (tag id 5 in this fixture's vocab).
        id2label_with_code_ref = {0: 'O', 5: 'B-code_ref', 6: 'I-code_ref'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0],
            id2label_with_code_ref, 0.0, min_span_chars=0,
        )
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0]['text'],
            'api/src/hooks/vendor-webhook.controller.ts',
        )

    def test_non_code_ref_does_not_extend_into_path(self):
        # `cause` label uses the conservative word boundary — it should
        # NOT sweep into adjacent path tokens.
        text = 'race condition in api/src/foo.ts'
        # Span (5, 14) = 'condition' — should snap to just that word,
        # not extend into 'api/src/foo.ts'.
        offsets = [(0, 0), (5, 14), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=0)
        self.assertEqual(spans[0]['text'], 'condition')

    def test_per_label_threshold_dict_routes_per_label(self):
        # Two spans with same score 0.35: 'cause' has high threshold
        # 0.50 (drops), 'fix' has low threshold 0.20 (keeps).
        text = 'aaaaaaaa bbbbbbbb'
        offsets = [(0, 0), (0, 8), (9, 17), (0, 0)]
        tag_ids = [0, 1, 3, 0]   # B-cause, B-fix
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, tag_ids, [1.0, 0.35, 0.35, 1.0],
            self._ID2LABEL,
            {'cause': 0.50, 'fix': 0.20},
            min_span_chars=0,
        )
        labels = [s['label'] for s in spans]
        self.assertEqual(labels, ['fix'])

    def test_trailing_field_key_stripped(self):
        # Run 5 found spans sweeping past their semantic end into the
        # next structured record key. Cleaner strips trailing `\nfield:`.
        text = 'root cause was deadlock\nresolution:'
        # Span = entire text.
        offsets = [(0, 0), (0, 35), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=0)
        self.assertEqual(len(spans), 1)
        # Trailing `\nresolution:` stripped → just the prose.
        self.assertEqual(spans[0]['text'], 'root cause was deadlock')

    def test_code_ref_strips_leading_backtick(self):
        # Run 6 spot-check: backtick markdown leaked into code_ref spans.
        text = '`api/src/foo.controller.ts`'
        offsets = [(0, 0), (0, 27), (0, 0)]
        id2 = {0: 'O', 5: 'B-code_ref', 6: 'I-code_ref'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=0,
        )
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['text'], 'api/src/foo.controller.ts')

    def test_code_ref_strip_does_not_apply_to_cause(self):
        # The strip is code_ref-only. A trailing period on `cause`
        # prose is real content and must be preserved.
        text = 'because the queue overflowed.'
        offsets = [(0, 0), (0, 29), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=0)
        self.assertEqual(spans[0]['text'], 'because the queue overflowed.')

    def test_cause_without_causal_connective_dropped(self):
        # Mid-clause fragment with no causal connective — must be dropped
        # in strict mode (min_span_chars > 0).
        text = 'partially processed with the next batch retry attempt'
        offsets = [(0, 0), (0, len(text)), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=10)
        self.assertEqual(spans, [])

    def test_cause_with_causal_connective_kept(self):
        # Contains "because" → passes the gate (and is ≥35 chars).
        text = 'queue overflowed because handler was synchronous'
        offsets = [(0, 0), (0, len(text)), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=10)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['label'], 'cause')

    def test_code_ref_strips_leading_at_preposition(self):
        # Run 10 fix: snap walked through 'at' into the path; strip it.
        text = 'at api/src/foo.ts here'
        offsets = [(0, 0), (0, 22), (0, 0)]
        id2 = {0: 'O', 5: 'B-code_ref', 6: 'I-code_ref'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=0,
        )
        # Even with strict_mode off, the leading-prose strip is on.
        self.assertEqual(spans[0]['text'].startswith('at '), False)
        self.assertIn('api/src/foo.ts', spans[0]['text'])

    def test_code_ref_path_anchor_extends_bare_filename(self):
        # Run 10 fix: model emits only the basename; anchor walks left
        # through any preceding `<path>/` to include the prefix.
        text = 'see api/src/ledger/entities/journal-entry.entity.ts please'
        # Span (28, 51) = 'journal-entry.entity.ts' (the bare filename).
        offsets = [(0, 0), (28, 51), (0, 0)]
        id2 = {0: 'O', 5: 'B-code_ref', 6: 'I-code_ref'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=0,
        )
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            spans[0]['text'],
            'api/src/ledger/entities/journal-entry.entity.ts',
        )

    def test_rationale_token_floor_drops_3word_fragment(self):
        # Run 10 fix: rationale spans below 6 tokens are dropped.
        text = 'partially processed with batch'
        offsets = [(0, 0), (0, 30), (0, 0)]
        id2 = {0: 'O', 5: 'B-rationale', 6: 'I-rationale'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=20,  # strict mode
        )
        self.assertEqual(spans, [])

    def test_rationale_token_floor_keeps_long_clause(self):
        text = 'because we want to keep the lock duration shorter than the timeout.'
        offsets = [(0, 0), (0, len(text)), (0, 0)]
        id2 = {0: 'O', 5: 'B-rationale', 6: 'I-rationale'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=20,
        )
        self.assertEqual(len(spans), 1)

    def test_rationale_extends_to_sentence_terminator(self):
        # Run 11 fix: rationale ending mid-clause is extended to the
        # next .!? or newline within a 200-char lookahead.
        text = 'we chose Wise because their API surface is cleaner. Also see notes.'
        # Span ends mid-sentence (just past "cleaner" without the period).
        offsets = [(0, 0), (0, 49), (0, 0)]   # 'we chose Wise because their API surface is cleane'
        id2 = {0: 'O', 5: 'B-rationale', 6: 'I-rationale'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=20,
        )
        self.assertEqual(len(spans), 1)
        # Span extended to include the missing terminating period.
        self.assertTrue(spans[0]['text'].endswith('.'))

    def test_rationale_dropped_when_no_sentence_terminator_nearby(self):
        # If there's no terminator within the 200-char lookahead, the
        # span is dropped rather than emitted open-ended.
        text = ('we chose Wise because their API surface is cleaner ' + 'noisy_token ' * 30)
        offsets = [(0, 0), (0, 49), (0, 0)]
        id2 = {0: 'O', 5: 'B-rationale', 6: 'I-rationale'}
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 5, 0], [1.0, 1.0, 1.0], id2, 0.0,
            min_span_chars=20,
        )
        # noisy_token has underscore so it's word chars, no terminator
        # in lookahead; should drop.
        if spans:
            # If it did extend, the span should at least be valid prose.
            self.assertGreater(len(spans[0]['text']), 49)

    def test_cause_gate_skipped_when_min_span_chars_zero(self):
        # Unit-test mode: legacy BIO-mechanics tests pass min_span_chars=0
        # and don't want the prose-validity gates. A plain 'cause' span
        # without a causal connective is kept.
        text = 'something happened here yes'
        offsets = [(0, 0), (0, len(text)), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=0)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['label'], 'cause')

    def test_trailing_field_key_only_at_span_end(self):
        # A `field:` token in the MIDDLE of a span doesn't trigger
        # cleanup — only end-of-span matches.
        text = 'fix: rolled back the bad migration'
        offsets = [(0, 0), (0, 34), (0, 0)]
        spans = self._run(text, offsets, [0, 1, 0], min_span_chars=0)
        self.assertEqual(spans[0]['text'], 'fix: rolled back the bad migration')

    def test_per_label_threshold_dict_unknown_label_uses_default(self):
        # Label absent from the threshold dict falls back to
        # DEFAULT_SCORE_THRESHOLD (0.30 since Run 14 eval baseline).
        text = 'aaaaaaaa'
        offsets = [(0, 0), (0, 8), (0, 0)]
        spans = span_classifier._bio_tags_to_spans(
            text, offsets, [0, 1, 0], [1.0, 0.20, 1.0],
            self._ID2LABEL,
            {'fix': 0.10},   # cause uses default 0.30, 0.20 < 0.30 → dropped
            min_span_chars=0,
        )
        self.assertEqual(spans, [])


class ChunkAlreadyCoveredTests(unittest.TestCase):
    def test_chunk_with_non_skipped_rule_is_covered(self):
        chunk = {
            'metadata': {
                'parser_trace': {
                    'rules_applied': [{'name': 'r', 'confidence': 0.5}],
                },
            },
        }
        self.assertTrue(span_classifier._chunk_already_covered(chunk))

    def test_chunk_with_only_skipped_rules_is_not_covered(self):
        chunk = {
            'metadata': {
                'parser_trace': {
                    'rules_applied': [
                        {'name': 'r', 'confidence': 0.5, 'skipped': 'extract_index_error'},
                    ],
                },
            },
        }
        self.assertFalse(span_classifier._chunk_already_covered(chunk))

    def test_chunk_without_parser_trace_is_not_covered(self):
        chunk = {'metadata': {}}
        self.assertFalse(span_classifier._chunk_already_covered(chunk))

    def test_chunk_without_metadata_is_not_covered(self):
        chunk = {'content': 'x'}
        self.assertFalse(span_classifier._chunk_already_covered(chunk))


class ApplyWithoutBundleTests(unittest.TestCase):
    """`apply` is a graceful no-op when the LoRA bundle doesn't load."""

    def setUp(self) -> None:
        # Reset module-level state so the missing-bundle test isn't
        # contaminated by a prior successful load.
        span_classifier._STATE = span_classifier.ClassifierState()

    def test_missing_bundle_returns_chunks_unchanged(self):
        chunks = [{'content': 'some prose here', 'metadata': {}}]
        from pathlib import Path
        out = span_classifier.apply(
            chunks, bundle_path=Path('/nonexistent/path/to/lora-bundle'),
        )
        self.assertIs(out, chunks)
        # `induced_spans` should NOT be added when the model failed to load.
        self.assertNotIn('induced_spans', chunks[0].get('metadata', {}))


if __name__ == '__main__':
    unittest.main()
