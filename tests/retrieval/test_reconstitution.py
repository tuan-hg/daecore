"""Tests for daecore.retrieval.reconstitution.reconstitute_errors_entries.

Pins six behaviors:
  1. Passthrough: results without ' :: ' in section_path are returned unchanged.
  2. Single-entry (no siblings): a lone bullet entry produces one merged result.
  3. Two-sibling merge: two chunks for the same error are merged into one result
     with body sections sorted by BULLET_ORDER.
  4. best_score max-tracking: merged result's score equals max of sibling scores.
  5. Rank preservation: merged group appears at the position of its first-seen chunk.
  6. Missing-title edge case: section_path without ' :: ' passes through unchanged
     (also covers the None/empty section_path variant).
"""
import unittest

from daecore.retrieval.reconstitution import reconstitute_errors_entries


def _entry(
    text: str = 'body text',
    *,
    source: str = 'errors',
    source_path: str = 'docs/agents/logs/errors-resolved.md',
    section_path: str | None = None,
    date: str | None = '2026-01-01',
    title: str | None = None,
    score: float | None = 0.9,
    chunk_id: str | None = None,
) -> dict:
    """Produce a minimal result dict matching the shape returned by hybrid_search."""
    return {
        'text': text,
        'source': source,
        'source_path': source_path,
        'section_path': section_path,
        'date': date,
        'title': title,
        'score': score,
        'chunk_id': chunk_id,
    }


class ReconstituteErrorsEntriesTests(unittest.TestCase):
    """reconstitute_errors_entries — all six pinned behaviors."""

    # ------------------------------------------------------------------
    # Test 1: passthrough — no ' :: ' in section_path
    # ------------------------------------------------------------------
    def test_passthrough_no_separator(self):
        """Results without ' :: ' in section_path are returned unchanged."""
        e1 = _entry('first result', section_path='SomeBase', score=0.8)
        e2 = _entry('second result', section_path=None, score=0.7)
        e3 = _entry('third result', section_path='', score=0.6)

        out = reconstitute_errors_entries([e1, e2, e3])

        self.assertEqual(len(out), 3)
        self.assertIs(out[0], e1)
        self.assertIs(out[1], e2)
        self.assertIs(out[2], e3)

    # ------------------------------------------------------------------
    # Test 2: single entry (no siblings) — returns one merged result
    # ------------------------------------------------------------------
    def test_single_entry_no_siblings(self):
        """A lone bullet-errors chunk (section_path has ' :: ') becomes one merged result."""
        lone = _entry(
            'ImportError on foo',
            section_path='Error: ImportFoo :: Issue',
            title='Error: ImportFoo',
            score=0.85,
        )

        out = reconstitute_errors_entries([lone])

        self.assertEqual(len(out), 1)
        result = out[0]
        # merged result has score equal to the single input's score
        self.assertEqual(result['score'], 0.85)
        # section_path is set to the base (before ' :: ')
        self.assertEqual(result['section_path'], 'Error: ImportFoo')
        # text contains the body
        self.assertIn('ImportError on foo', result['text'])

    # ------------------------------------------------------------------
    # Test 3: two-sibling merge — body sorted by BULLET_ORDER
    # ------------------------------------------------------------------
    def test_two_siblings_merged_and_sorted(self):
        """Two sibling chunks merge into one; body sections sorted by BULLET_ORDER."""
        fix_chunk = _entry(
            'pip install foo',
            section_path='Error: ImportFoo :: Fix',
            title='Error: ImportFoo',
            source_path='docs/agents/logs/errors-resolved.md',
            score=0.7,
        )
        issue_chunk = _entry(
            'Module foo missing',
            section_path='Error: ImportFoo :: Issue',
            title='Error: ImportFoo',
            source_path='docs/agents/logs/errors-resolved.md',
            score=0.8,
        )

        out = reconstitute_errors_entries([fix_chunk, issue_chunk])

        self.assertEqual(len(out), 1)
        result = out[0]
        text = result['text']

        # Issue (order=0) must appear before Fix (order=2)
        issue_pos = text.index('Module foo missing')
        fix_pos = text.index('pip install foo')
        self.assertLess(issue_pos, fix_pos, 'Issue section must precede Fix section')

    # ------------------------------------------------------------------
    # Test 4: best_score max-tracking
    # ------------------------------------------------------------------
    def test_best_score_is_max_of_siblings(self):
        """Merged result's score equals the maximum score across sibling chunks."""
        low_chunk = _entry(
            'some fix text',
            section_path='Err42 :: Fix',
            title='Err42',
            source_path='docs/errors.md',
            score=0.55,
            chunk_id='chunk-low',
        )
        high_chunk = _entry(
            'root cause text',
            section_path='Err42 :: Root Cause',
            title='Err42',
            source_path='docs/errors.md',
            score=0.92,
            chunk_id='chunk-best',
        )
        low2_chunk = _entry(
            'issue text',
            section_path='Err42 :: Issue',
            title='Err42',
            source_path='docs/errors.md',
            score=0.71,
            chunk_id='chunk-mid',
        )

        out = reconstitute_errors_entries([low_chunk, high_chunk, low2_chunk])

        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]['score'], 0.92)
        self.assertEqual(out[0]['chunk_id'], 'chunk-best')
        self.assertEqual(
            out[0]['chunk_ids'],
            ['chunk-low', 'chunk-best', 'chunk-mid'],
        )

    # ------------------------------------------------------------------
    # Test 5: rank preservation — merged group appears at first-seen position
    # ------------------------------------------------------------------
    def test_rank_preservation_first_seen_position(self):
        """Merged group's output position equals the rank of its first chunk."""
        passthrough_first = _entry('before', section_path='NoSeparator', score=0.5)
        bullet_a = _entry(
            'chunk A text',
            section_path='ErrorX :: Issue',
            title='ErrorX',
            source_path='docs/errors.md',
            score=0.9,
        )
        passthrough_mid = _entry('middle', section_path='AlsoNoSep', score=0.4)
        bullet_b = _entry(
            'chunk B text',
            section_path='ErrorX :: Fix',
            title='ErrorX',
            source_path='docs/errors.md',
            score=0.8,
        )

        # Input order: passthrough, bullet_a (rank=1), passthrough_mid, bullet_b
        # Merged group first rank = 1, so merged should be at position 1 (0-indexed)
        out = reconstitute_errors_entries([
            passthrough_first, bullet_a, passthrough_mid, bullet_b,
        ])

        # Three output items: passthrough_first, merged_group, passthrough_mid
        self.assertEqual(len(out), 3)
        # First item is the passthrough (rank=0)
        self.assertEqual(out[0]['text'], 'before')
        # Second item is the merged group (rank=1, first bullet_a position)
        self.assertIn('chunk A text', out[1]['text'])
        self.assertIn('chunk B text', out[1]['text'])
        # Third item is the other passthrough (rank=2)
        self.assertEqual(out[2]['text'], 'middle')

    # ------------------------------------------------------------------
    # Test 6: missing-title edge case — section_path without ' :: '
    # ------------------------------------------------------------------
    def test_missing_section_separator_passes_through(self):
        """Entry with section_path that has no ' :: ' is treated as passthrough."""
        no_sep = _entry(
            'plain section text',
            section_path='SomePlainSection',
            title='SomePlainSection',
            score=0.75,
        )
        null_sep = _entry(
            'null section text',
            section_path=None,
            title=None,
            score=0.65,
        )

        out = reconstitute_errors_entries([no_sep, null_sep])

        self.assertEqual(len(out), 2)
        # Both pass through unchanged (same object identity)
        self.assertIs(out[0], no_sep)
        self.assertIs(out[1], null_sep)

    # ------------------------------------------------------------------
    # Test 7: coordinate carry-through (salience-floor regression — fail-open closed)
    # ------------------------------------------------------------------
    def test_merged_entry_carries_coordinates_and_stays_out_of_floor(self):
        """A merged entry must keep the stored coordinate labels from its
        siblings (same section → same root), so from_corpus_hit derives the
        imported entry's provisional standing instead of fail-opening to the
        declared/canonical default, and a sealed row stays out of the
        structural salience floor instead of fail-opening to live and firing."""
        coords = {
            'origin': 'imported', 'origin_subtype': 'claude',
            'standing': 'provisional', 'governance': 'mirrored',
            'content_type': 'trap', 'corpus_state': 'sealed',
            'facet_confidence': None,
            # corpus_date must also survive the merge — a reconstituted incident
            # is one document, so a dropped date silently empties it from the
            # timeline. This is the composition seam a resolver-only test misses.
            'corpus_date': '2026-05-31',
        }
        issue = {**_entry('issue body', section_path='ErrA :: Issue', title='ErrA',
                          source_path='docs/daecore/rfcs/errors.md', score=0.8), **coords}
        fix = {**_entry('fix body', section_path='ErrA :: Fix', title='ErrA',
                        source_path='docs/daecore/rfcs/errors.md', score=0.7), **coords}

        out = reconstitute_errors_entries([issue, fix])
        self.assertEqual(len(out), 1)
        merged = out[0]
        self.assertEqual(merged['origin'], 'imported')
        self.assertEqual(merged['origin_subtype'], 'claude')
        self.assertEqual(merged['standing'], 'provisional')
        self.assertEqual(merged['governance'], 'mirrored')
        self.assertEqual(merged['content_type'], 'trap')
        self.assertEqual(merged['corpus_state'], 'sealed')
        self.assertEqual(merged['corpus_date'], '2026-05-31')

        # End-to-end: the merged sealed/imported entry must NOT be floor-eligible.
        from daecore.memory.coordinates import salience_floor
        from daecore.salience.candidate import SalienceCandidate
        cand = SalienceCandidate.from_corpus_hit(merged)
        self.assertEqual(cand.standing, 'provisional')
        self.assertEqual(cand.corpus_state, 'sealed')
        self.assertFalse(salience_floor(
            in_index=True,
            from_corpus=cand.source != 'generated_memory',
            attention=cand.attention,
            corpus_state=cand.corpus_state,
        ))
