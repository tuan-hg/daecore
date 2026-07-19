"""Tests for frequency-based auto-induction (parsers/inducer.py).

Universal parser inducer coverage.

Coverage map:
    MineChunkTests           — line-prefix + bullet-label extraction
    InduceTests              — full induce() over chunks_by_shape
    InduceGuardrailTests     — confidence threshold, min-corpus floor,
                               base-parser-shadow rejection, noise filter
    CorpusSignatureTests     — path+mtime hashing
    ShouldReinduceTests      — drift / no-sidecar / unreadable cases
    SidecarRoundTripTests    — emit then load via induced_rules
    InductionPipelineTests   — run_induction_pass orchestration
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from daecore.parsers import induced_rules, inducer


def _chunk(content: str, **extra) -> dict:
    return {'source': 's', 'source_path': 'p.md', 'content': content, **extra}


class MineChunkTests(unittest.TestCase):
    def test_mines_line_prefix(self):
        c = _chunk('Status: Active\nBody.\n')
        out = inducer._mine_chunk(c)
        self.assertEqual(len(out), 1)
        cls, raw, norm, val = out[0]
        self.assertEqual(cls, 'prefix')
        self.assertEqual(raw, 'Status')
        self.assertEqual(norm, 'status')
        self.assertEqual(val, 'Active')

    def test_mines_bullet_label(self):
        c = _chunk('- **Issue:** The thing broke\n- **Fix:** Did the fix\n')
        out = inducer._mine_chunk(c)
        kv = {norm: val for _, _, norm, val in out}
        self.assertIn('issue', kv)
        self.assertIn('fix', kv)
        self.assertEqual(kv['issue'], 'The thing broke')

    def test_multi_word_field_normalized(self):
        c = _chunk('Root Cause: deadlock under load\n')
        out = inducer._mine_chunk(c)
        self.assertEqual(out[0][2], 'root_cause')

    def test_hyphenated_field_normalized(self):
        c = _chunk('Reviewed-By: alice\n')
        out = inducer._mine_chunk(c)
        self.assertEqual(out[0][2], 'reviewed_by')

    def test_noise_field_skipped(self):
        # "Note:" reads as a structured prefix but it's prose noise.
        c = _chunk('Note: this is a free-form sentence in the middle of text\n')
        out = inducer._mine_chunk(c)
        self.assertEqual(out, [])

    def test_url_not_mined(self):
        # URL-like content should not produce a field; the field-name
        # regex requires alphabetic chars only, no slashes.
        c = _chunk('https://example.com is the docs link\n')
        out = inducer._mine_chunk(c)
        self.assertEqual(out, [])

    def test_bullet_wins_over_prefix_on_same_line(self):
        # A bullet line `- Issue: X` shouldn't ALSO emit a prefix match.
        c = _chunk('- Issue: deadlock\n')
        out = inducer._mine_chunk(c)
        classes = [cls for cls, *_ in out]
        self.assertIn('bullet', classes)
        self.assertNotIn('prefix', classes)

    def test_duplicate_field_in_same_chunk_counted_once(self):
        # A chunk that says `Status: Open` twice should count as one
        # piece of evidence — guardrail against single-file domination.
        c = _chunk('Status: Open\n\nBody.\n\nStatus: Open\n')
        out = inducer._mine_chunk(c)
        prefix_fields = [norm for cls, _, norm, _ in out if cls == 'prefix']
        self.assertEqual(prefix_fields, ['status'])


class InduceTests(unittest.TestCase):
    @staticmethod
    def _adr_chunks(n: int, status_in: int = None, author: bool = True):
        """Build n ADR-shape chunks, `status_in` of them carrying Status:."""
        if status_in is None:
            status_in = n
        chunks = []
        for i in range(n):
            head = ''
            if i < status_in:
                head += 'Status: Active\n'
            if author:
                head += 'Author: alice\n'
            body = f'{head}Body content {i} long enough to clear floors.\n'
            chunks.append(_chunk(body))
        return chunks

    def test_high_frequency_field_promoted(self):
        chunks = self._adr_chunks(12)
        promoted, rejected = inducer.induce({'titled_sections': chunks})
        names = {r.field for r in promoted}
        self.assertIn('status', names)
        self.assertIn('author', names)

    def test_low_frequency_field_rejected(self):
        # 12 chunks, only 1 has Status — below the 0.20 default threshold
        # (0.083 confidence). Explicit ratio so the test is robust to future
        # default-threshold changes.
        chunks = self._adr_chunks(12, status_in=1)
        promoted, rejected = inducer.induce({'titled_sections': chunks})
        promoted_fields = {r.field for r in promoted}
        self.assertNotIn('status', promoted_fields)
        # Rejected with the right reason.
        reasons = [r['reason'] for r in rejected if r.get('field') == 'status']
        self.assertEqual(reasons, ['below_confidence_threshold'])

    def test_examples_are_distinct(self):
        chunks = []
        for i in range(12):
            chunks.append(_chunk(f'Status: State{i}\nBody {i} long enough.\n'))
        promoted, _ = inducer.induce({'titled_sections': chunks})
        status_rule = next(r for r in promoted if r.field == 'status')
        self.assertEqual(len(set(status_rule.examples)), len(status_rule.examples))

    def test_promoted_rules_sorted_deterministically(self):
        chunks = self._adr_chunks(12)
        a, _ = inducer.induce({'titled_sections': chunks})
        b, _ = inducer.induce({'titled_sections': chunks})
        self.assertEqual(
            [r.name for r in a], [r.name for r in b],
        )

    def test_incremental_accumulator_matches_whole_corpus_induction(self):
        titled = self._adr_chunks(12)
        dated = [
            _chunk(f'- PATTERN (2026-01-{i:02d}): body content {i}.\n')
            for i in range(1, 13)
        ]
        expected = inducer.induce(
            {"titled_sections": titled, "dated_entries": dated}
        )
        accumulator = inducer.InductionAccumulator()
        accumulator.add("titled_sections", titled[:5])
        accumulator.add("dated_entries", dated[:4])
        accumulator.add("titled_sections", titled[5:])
        accumulator.add("dated_entries", dated[4:])

        self.assertEqual(accumulator.finish(), expected)

    def test_shape_isolation(self):
        # Status in titled_sections only; should not leak to dated_entries.
        adr_chunks = self._adr_chunks(12)
        lesson_chunks = [
            _chunk(f'- PATTERN (2026-01-{i:02d}): body content {i}.\n')
            for i in range(1, 13)
        ]
        promoted, _ = inducer.induce({
            'titled_sections': adr_chunks,
            'dated_entries': lesson_chunks,
        })
        for r in promoted:
            if r.field == 'status':
                self.assertEqual(r.applies_to_shape, 'titled_sections')


class InduceGuardrailTests(unittest.TestCase):
    def test_below_min_corpus_size_no_rules_for_shape(self):
        # Only 5 chunks of `titled_sections` — below default min_corpus_size=10.
        chunks = [
            _chunk(f'Status: Active\nBody {i}.\n')
            for i in range(5)
        ]
        promoted, rejected = inducer.induce({'titled_sections': chunks})
        self.assertEqual(promoted, [])
        reasons = [r['reason'] for r in rejected]
        self.assertIn('below_min_corpus_size', reasons)

    def test_custom_min_corpus_size_lets_smaller_corpora_through(self):
        chunks = [
            _chunk(f'Status: Active\nBody {i}.\n')
            for i in range(5)
        ]
        cfg = inducer.InductionConfig(min_corpus_size=3)
        promoted, _ = inducer.induce({'titled_sections': chunks}, config=cfg)
        self.assertTrue(any(r.field == 'status' for r in promoted))

    def test_custom_confidence_threshold_strict(self):
        # 12 chunks, 10 with Status (conf=0.83). Threshold 0.95 → REJECT.
        chunks = []
        for i in range(12):
            head = 'Status: Active\n' if i < 10 else ''
            chunks.append(_chunk(f'{head}Body {i}.\n'))
        cfg = inducer.InductionConfig(confidence_threshold=0.95)
        promoted, rejected = inducer.induce(
            {'titled_sections': chunks}, config=cfg,
        )
        self.assertFalse(any(r.field == 'status' for r in promoted))
        threshold_rejects = [
            r for r in rejected if r.get('reason') == 'below_confidence_threshold'
        ]
        self.assertTrue(threshold_rejects)

    def test_base_parser_shadowed_field_skipped(self):
        # `Title: X` candidate would shadow the existing base parser
        # `title` column; reject so apply doesn't waste cycles.
        chunks = [
            _chunk(f'Title: T{i}\nBody {i}.\n')
            for i in range(12)
        ]
        promoted, rejected = inducer.induce({'titled_sections': chunks})
        self.assertFalse(any(r.field == 'title' for r in promoted))
        reasons = [r['reason'] for r in rejected if r.get('field') == 'title']
        self.assertEqual(reasons, ['shadowed_by_base_parser'])


class CorpusSignatureTests(unittest.TestCase):
    def test_signature_stable_for_same_corpus(self):
        with tempfile.TemporaryDirectory() as td:
            files = []
            for i in range(3):
                p = Path(td) / f'f{i}.md'
                p.write_text(f'content {i}', encoding='utf-8')
                files.append(p)
            a = inducer.compute_corpus_signature(files)
            b = inducer.compute_corpus_signature(files)
            self.assertEqual(a, b)

    def test_signature_changes_when_mtime_bumps(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'f.md'
            p.write_text('x', encoding='utf-8')
            before = inducer.compute_corpus_signature([p])
            mtime_ns = p.stat().st_mtime_ns + 10_000_000_000
            os.utime(p, ns=(mtime_ns, mtime_ns))
            after = inducer.compute_corpus_signature([p])
            self.assertNotEqual(before, after)

    def test_signature_order_independent(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / 'a.md'
            p1.write_text('a')
            p2 = Path(td) / 'b.md'
            p2.write_text('b')
            self.assertEqual(
                inducer.compute_corpus_signature([p1, p2]),
                inducer.compute_corpus_signature([p2, p1]),
            )


class ShouldReinduceTests(unittest.TestCase):
    def test_no_sidecar_returns_true(self):
        with tempfile.TemporaryDirectory() as td:
            needed, reason = inducer.should_reinduce(
                Path(td), current_signature='sha256:abc',
            )
            self.assertTrue(needed)
            self.assertEqual(reason, 'no_sidecar')

    def test_unreadable_sidecar_returns_true(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text('{not json')
            needed, reason = inducer.should_reinduce(
                Path(td), current_signature='sha256:abc',
            )
            self.assertTrue(needed)
            self.assertEqual(reason, 'unreadable_sidecar')

    def test_matching_signature_returns_false(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text(
                json.dumps({'version': 1, 'corpus_signature': 'sha256:xyz', 'rules': []}),
            )
            needed, reason = inducer.should_reinduce(
                Path(td), current_signature='sha256:xyz',
            )
            self.assertFalse(needed)
            self.assertEqual(reason, 'unchanged')

    def test_changed_signature_returns_true(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text(
                json.dumps({'version': 1, 'corpus_signature': 'sha256:old', 'rules': []}),
            )
            needed, reason = inducer.should_reinduce(
                Path(td), current_signature='sha256:new',
            )
            self.assertTrue(needed)
            self.assertEqual(reason, 'signature_changed')


class SidecarRoundTripTests(unittest.TestCase):
    def test_emit_then_load(self):
        # Induce → emit → load through induced_rules → apply on a fresh chunk.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            chunks = [
                _chunk(f'Status: Active\nBody {i} long enough text.\n')
                for i in range(12)
            ]
            promoted, rejected = inducer.induce({'titled_sections': chunks})
            inducer.emit_sidecar(
                tdp,
                promoted=promoted, rejected=rejected,
                corpus_signature='sha256:x', induced_at='2026-05-13T00:00:00Z',
            )
            # Clear inducer-side cache so the freshly-written sidecar is read.
            induced_rules._clear_cache()
            loaded = induced_rules.load_sidecar(tdp)
            self.assertFalse(loaded.is_empty)
            self.assertIn('titled_sections', loaded.rules_by_shape)
            # Apply the loaded rule to a new chunk.
            new_chunks = [_chunk('Status: Pending\nOther body.\n')]
            induced_rules.apply(
                new_chunks, loaded,
                base_shape='titled_sections', source_name='adr',
            )
            self.assertEqual(new_chunks[0]['metadata']['status'], 'Pending')

    def test_emit_writes_human_readable_json(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inducer.emit_sidecar(
                tdp, promoted=[], rejected=[],
                corpus_signature='sha256:y',
                induced_at='2026-05-13T00:00:00Z',
            )
            content = (tdp / '.daecore' / 'induced-rules.json').read_text(encoding='utf-8')
            # Indented (not compact).
            self.assertIn('  "version"', content)
            # Trailing newline.
            self.assertTrue(content.endswith('\n'))
            # Has config block (so devs can audit threshold/min_corpus values used).
            self.assertIn('confidence_threshold', content)

    def test_emit_is_atomic_no_tmp_residue(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inducer.emit_sidecar(
                tdp, promoted=[], rejected=[],
                corpus_signature='sha256:z',
                induced_at='2026-05-13T00:00:00Z',
            )
            leftovers = [
                p.name for p in (tdp / '.daecore').iterdir()
                if p.name.startswith('.induced-rules-') and p.name.endswith('.tmp')
            ]
            self.assertEqual(leftovers, [])


class InductionPipelineTests(unittest.TestCase):
    """`run_induction_pass` orchestrates drift-check → induce → emit."""

    def test_first_run_emits_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            files = []
            chunks = []
            for i in range(12):
                p = tdp / f'adr-{i}.md'
                p.write_text(f'Status: Active\nBody {i}\n', encoding='utf-8')
                files.append(p)
                chunks.append(_chunk(p.read_text(encoding='utf-8')))
            result = inducer.run_induction_pass(
                tdp,
                chunks_by_shape={'titled_sections': chunks},
                file_paths=files,
            )
            self.assertEqual(result['status'], 'emitted')
            self.assertGreaterEqual(result['promoted_count'], 1)
            self.assertTrue(
                (tdp / '.daecore' / 'induced-rules.json').is_file(),
            )

    def test_second_run_skips_when_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            files = []
            chunks = []
            for i in range(12):
                p = tdp / f'adr-{i}.md'
                p.write_text(f'Status: Active\nBody {i}\n', encoding='utf-8')
                files.append(p)
                chunks.append(_chunk(p.read_text(encoding='utf-8')))
            inducer.run_induction_pass(
                tdp, chunks_by_shape={'titled_sections': chunks}, file_paths=files,
            )
            second = inducer.run_induction_pass(
                tdp, chunks_by_shape={'titled_sections': chunks}, file_paths=files,
            )
            self.assertEqual(second['status'], 'skipped')
            self.assertEqual(second['reason'], 'unchanged')

    def test_force_reinduce_emits_even_when_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            files = []
            chunks = []
            for i in range(12):
                p = tdp / f'adr-{i}.md'
                p.write_text(f'Status: Active\nBody {i}\n', encoding='utf-8')
                files.append(p)
                chunks.append(_chunk(p.read_text(encoding='utf-8')))
            inducer.run_induction_pass(
                tdp, chunks_by_shape={'titled_sections': chunks}, file_paths=files,
            )
            forced = inducer.run_induction_pass(
                tdp, chunks_by_shape={'titled_sections': chunks},
                file_paths=files, force=True,
            )
            self.assertEqual(forced['status'], 'emitted')


if __name__ == '__main__':
    unittest.main()
