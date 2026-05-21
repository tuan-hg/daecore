"""Tests for P4a — manual sidecar loader + application pipeline.

See: tools/daecore/docs/plans/universal-parser-v1.md (P4 § Pattern inducer).

Coverage map:
    SidecarLoadTests             — load_sidecar happy + every malformed case
    RuleValidationTests          — _validate_rule schema gate
    ApplyTopLevelFieldTests      — rules targeting persisted columns
    ApplyMetadataFieldTests      — rules targeting arbitrary fields → metadata
    ApplyParserTraceTests        — guardrail #4: per-chunk provenance
    ApplySourceFilterTests       — applies_to_source filter
    ApplyShapeFilterTests        — applies_to_shape dispatch
    ApplyExtractTemplateTests    — $0..$9 group reference resolution
    ApplyParityTests             — no-sidecar / empty-rules = base parser output
    AutoIntegrationTests         — parse_auto wired through inducer end-to-end
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from daecore.parsers import auto, induced_rules, inducer


def _chunk(content: str, **extra) -> dict:
    return {'source': 's', 'source_path': 'p.md', 'content': content, **extra}


def _write_sidecar(repo_root: Path, rules: list[dict], **extras) -> None:
    sidecar_dir = repo_root / '.daecore'
    sidecar_dir.mkdir(exist_ok=True)
    payload = {'version': 1, 'rules': rules, **extras}
    (sidecar_dir / 'induced-rules.json').write_text(
        json.dumps(payload), encoding='utf-8',
    )


class _CacheClearingTestCase(unittest.TestCase):
    """Each test starts with an empty load_sidecar memo, so a prior test's
    cached LoadedRules doesn't leak into this one (TemporaryDirectory paths
    are unique in practice, but clearing keeps the contract obvious)."""

    def setUp(self) -> None:
        induced_rules._clear_cache()


class SidecarLoadTests(_CacheClearingTestCase):
    def test_missing_sidecar_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertTrue(loaded.is_empty)
            self.assertEqual(loaded.rules_by_shape, {})

    def test_malformed_json_returns_empty_no_raise(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text('{not json')
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertTrue(loaded.is_empty)

    def test_top_level_array_not_dict_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text('[]')
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertTrue(loaded.is_empty)

    def test_unsupported_schema_version_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [], version=99)
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertTrue(loaded.is_empty)
            self.assertEqual(loaded.version, 99)

    def test_rules_not_list_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / '.daecore').mkdir()
            (Path(td) / '.daecore' / 'induced-rules.json').write_text(
                '{"version": 1, "rules": {"oops": 1}}'
            )
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertTrue(loaded.is_empty)

    def test_valid_rule_loads(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r1',
                'applies_to_shape': 'titled_sections',
                'pattern': r'^Status:\s*(\w+)',
                'field': 'status',
                'extract': '$1',
                'confidence': 0.9,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertFalse(loaded.is_empty)
            self.assertEqual(len(loaded.rules_by_shape['titled_sections']), 1)
            self.assertEqual(
                loaded.rules_by_shape['titled_sections'][0].name, 'r1',
            )

    def test_rules_indexed_by_shape(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [
                {
                    'name': 'a', 'applies_to_shape': 'sections',
                    'pattern': 'x', 'field': 'type', 'extract': '$0',
                    'confidence': 0.5,
                },
                {
                    'name': 'b', 'applies_to_shape': 'sections',
                    'pattern': 'y', 'field': 'title', 'extract': '$0',
                    'confidence': 0.5,
                },
                {
                    'name': 'c', 'applies_to_shape': 'dated_entries',
                    'pattern': 'z', 'field': 'type', 'extract': '$0',
                    'confidence': 0.5,
                },
            ])
            loaded = induced_rules.load_sidecar(Path(td))
            self.assertEqual(len(loaded.rules_by_shape['sections']), 2)
            self.assertEqual(len(loaded.rules_by_shape['dated_entries']), 1)


class RuleValidationTests(_CacheClearingTestCase):
    def _make(self, **overrides) -> dict:
        base = {
            'name': 'r', 'applies_to_shape': 'sections',
            'pattern': '.', 'field': 'type', 'extract': '$0',
            'confidence': 0.5,
        }
        base.update(overrides)
        return base

    def test_missing_required_key_skipped(self):
        for k in ('name', 'applies_to_shape', 'pattern', 'field', 'extract', 'confidence'):
            raw = self._make()
            del raw[k]
            with self.subTest(missing=k):
                self.assertIsNone(induced_rules._validate_rule(raw, 0))

    def test_bad_pattern_type_skipped(self):
        self.assertIsNone(induced_rules._validate_rule(
            self._make(pattern_type='glob'), 0,
        ))

    def test_regex_pattern_type_default_accepted(self):
        # When pattern_type missing, default is 'regex' — valid.
        self.assertIsNotNone(induced_rules._validate_rule(self._make(), 0))

    def test_confidence_out_of_range_skipped(self):
        self.assertIsNone(induced_rules._validate_rule(self._make(confidence=1.5), 0))
        self.assertIsNone(induced_rules._validate_rule(self._make(confidence=-0.1), 0))

    def test_confidence_non_numeric_skipped(self):
        self.assertIsNone(induced_rules._validate_rule(self._make(confidence='high'), 0))

    def test_bad_regex_compile_skipped(self):
        self.assertIsNone(induced_rules._validate_rule(
            self._make(pattern='[unclosed'), 0,
        ))

    def test_non_dict_entry_skipped(self):
        self.assertIsNone(induced_rules._validate_rule('not a dict', 0))

    def test_applies_to_source_none_preserved(self):
        rule = induced_rules._validate_rule(self._make(applies_to_source=None), 0)
        self.assertIsNotNone(rule)
        self.assertIsNone(rule.applies_to_source)


class ApplyTopLevelFieldTests(_CacheClearingTestCase):
    def test_rule_writes_to_persisted_column(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': r'\b(ADR-\d+)\b', 'field': 'title', 'extract': '$1',
                'confidence': 0.8,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('refers to ADR-042 for details')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='docs',
            )
            self.assertEqual(chunks[0]['title'], 'ADR-042')

    def test_base_parser_value_wins_on_persisted_column(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'title', 'extract': '$0',
                'confidence': 0.8,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X', title='base-title')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='docs',
            )
            self.assertEqual(chunks[0]['title'], 'base-title')
            applied = chunks[0]['metadata']['parser_trace']['rules_applied']
            self.assertEqual(applied[0]['skipped'], 'field_already_set')


class ApplyMetadataFieldTests(_CacheClearingTestCase):
    def test_arbitrary_field_lands_in_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'titled_sections',
                'pattern': r'^Status:\s*(\w+)',
                'field': 'status', 'extract': '$1', 'confidence': 0.9,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('Status: Active\n\nBody here.')]
            induced_rules.apply(
                chunks, loaded,
                base_shape='titled_sections', source_name='adr',
            )
            self.assertEqual(chunks[0]['metadata']['status'], 'Active')
            self.assertNotIn('status', chunks[0])

    def test_existing_metadata_field_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'priority', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X', metadata={'priority': 'high'})]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(chunks[0]['metadata']['priority'], 'high')

    def test_existing_metadata_keys_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X', metadata={'other_key': 'preserved'})]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(chunks[0]['metadata']['other_key'], 'preserved')
            self.assertEqual(chunks[0]['metadata']['tag'], 'X')


class ApplyParserTraceTests(_CacheClearingTestCase):
    def test_every_chunk_gets_parser_trace(self):
        # No-sidecar / no-rules case: parser_trace still attached with empty
        # rules_applied → grep-able provenance even when nothing fired.
        loaded = induced_rules.LoadedRules()
        chunks = [_chunk('a'), _chunk('b')]
        induced_rules.apply(
            chunks, loaded, base_shape='sections', source_name='s',
        )
        for c in chunks:
            trace = c['metadata']['parser_trace']
            self.assertEqual(trace['parser'], 'auto')
            self.assertEqual(trace['base_shape'], 'sections')
            self.assertEqual(trace['rules_applied'], [])

    def test_fired_rules_recorded_with_confidence(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'status_rule', 'applies_to_shape': 'sections',
                'pattern': r'Status:\s*(\w+)', 'field': 'status',
                'extract': '$1', 'confidence': 0.77,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('Status: Open')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            applied = chunks[0]['metadata']['parser_trace']['rules_applied']
            self.assertEqual(len(applied), 1)
            self.assertEqual(applied[0]['name'], 'status_rule')
            self.assertAlmostEqual(applied[0]['confidence'], 0.77)

    def test_non_matching_rule_not_in_trace(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'never_fires', 'applies_to_shape': 'sections',
                'pattern': 'absent_token', 'field': 'foo', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('different content')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(
                chunks[0]['metadata']['parser_trace']['rules_applied'], [],
            )


class ApplySourceFilterTests(_CacheClearingTestCase):
    def test_per_source_rule_skipped_on_other_source(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'applies_to_source': 'lessons',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='adr',
            )
            self.assertEqual(
                chunks[0]['metadata']['parser_trace']['rules_applied'], [],
            )
            self.assertNotIn('tag', chunks[0].get('metadata', {}))

    def test_per_source_rule_applied_on_matching_source(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'applies_to_source': 'lessons',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='lessons',
            )
            self.assertEqual(chunks[0]['metadata']['tag'], 'X')


class ApplyShapeFilterTests(_CacheClearingTestCase):
    def test_rule_only_runs_on_matching_shape(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'dated_entries',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('X')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(
                chunks[0]['metadata']['parser_trace']['rules_applied'], [],
            )


class ApplyExtractTemplateTests(_CacheClearingTestCase):
    def test_dollar0_full_match(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': r'ADR-\d+', 'field': 'title', 'extract': '$0',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('See ADR-007')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(chunks[0]['title'], 'ADR-007')

    def test_dollar_group_reference(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': r'(\w+)-(\d+)', 'field': 'title', 'extract': '$2',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('PR-1234 fix')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertEqual(chunks[0]['title'], '1234')

    def test_extract_index_error_records_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            _write_sidecar(Path(td), [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': r'\w+', 'field': 'title', 'extract': '$5',
                'confidence': 0.5,
            }])
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('hello')]
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            self.assertNotIn('title', chunks[0])
            applied = chunks[0]['metadata']['parser_trace']['rules_applied']
            self.assertEqual(applied[0]['skipped'], 'extract_index_error')


class ApplyParityTests(_CacheClearingTestCase):
    """Parity gate: when no rules apply, base-parser content is untouched.

    The plan's parity-by-construction promise (worse-side > -1pp) hinges on
    `metadata['parser_trace']` being the ONLY change to chunks when no rule
    fires. Storage does not embed or FTS-index `metadata`, so the persisted
    DB column simply gains a trace blob — retrieval ranking is unaffected.
    """

    def test_no_sidecar_only_adds_parser_trace(self):
        with tempfile.TemporaryDirectory() as td:
            loaded = induced_rules.load_sidecar(Path(td))
            chunks = [_chunk('hello world', title='t', date='2026-01-01')]
            before = dict(chunks[0])
            induced_rules.apply(
                chunks, loaded, base_shape='sections', source_name='s',
            )
            # Top-level keys unchanged.
            for k in ('source', 'source_path', 'content', 'title', 'date'):
                self.assertEqual(chunks[0][k], before[k])
            # Only mutation: metadata.parser_trace.
            self.assertIn('parser_trace', chunks[0]['metadata'])

    def test_apply_returns_same_list_object(self):
        loaded = induced_rules.LoadedRules()
        chunks = [_chunk('a')]
        out = induced_rules.apply(
            chunks, loaded, base_shape='sections', source_name='s',
        )
        self.assertIs(out, chunks)


class SidecarCacheTests(_CacheClearingTestCase):
    """Per-(repo_root, mtime) memoization avoids N disk reads in an index pass.

    The bug fixed here: parse_auto calls load_sidecar per file. On OneDrive
    with cldflt.sys the per-file JSON read compounds, so a missing-sidecar
    invocation needs to cache the negative result and a present-sidecar
    invocation needs to skip the re-parse until mtime changes.
    """

    def test_repeated_load_no_re_read_when_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _write_sidecar(tdp, [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            first = induced_rules.load_sidecar(tdp)
            second = induced_rules.load_sidecar(tdp)
            self.assertIs(first, second)

    def test_mtime_change_invalidates_cache(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _write_sidecar(tdp, [{
                'name': 'r1', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            first = induced_rules.load_sidecar(tdp)
            # Bump the sidecar with a different rule + a future mtime so we
            # don't depend on filesystem clock resolution.
            sc = tdp / '.daecore' / 'induced-rules.json'
            _write_sidecar(tdp, [{
                'name': 'r2', 'applies_to_shape': 'sections',
                'pattern': 'Y', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            import os
            future_ns = sc.stat().st_mtime_ns + 10_000_000_000
            os.utime(sc, ns=(future_ns, future_ns))
            second = induced_rules.load_sidecar(tdp)
            self.assertIsNot(first, second)
            self.assertEqual(
                second.rules_by_shape['sections'][0].name, 'r2',
            )

    def test_absent_sidecar_cached_too(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            first = induced_rules.load_sidecar(tdp)
            second = induced_rules.load_sidecar(tdp)
            self.assertIs(first, second)
            self.assertTrue(first.is_empty)

    def test_use_cache_false_bypasses_memo(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _write_sidecar(tdp, [{
                'name': 'r', 'applies_to_shape': 'sections',
                'pattern': 'X', 'field': 'tag', 'extract': '$0',
                'confidence': 0.5,
            }])
            first = induced_rules.load_sidecar(tdp, use_cache=False)
            second = induced_rules.load_sidecar(tdp, use_cache=False)
            self.assertIsNot(first, second)


class AutoIntegrationTests(_CacheClearingTestCase):
    """parse_auto wired through inducer — exercises the full P4a dispatch."""

    # _build_section_chunks drops bodies <30 chars; the markdown fixtures
    # below stay above that floor so the parity dispatch yields real chunks.
    _LONG_BODY = (
        'Body content of sufficient length to clear the section parser '
        'minimum body length floor and produce a real chunk.'
    )

    def test_auto_passthrough_when_no_sidecar(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f = tdp / 'note.md'
            f.write_text(
                f'## Heading\n\n{self._LONG_BODY}\n', encoding='utf-8',
            )
            chunks = auto.parse_auto(f, 'docs', {}, tdp)
            self.assertGreater(len(chunks), 0)
            # parser_trace attached even without sidecar (empty rules_applied).
            for c in chunks:
                trace = c['metadata']['parser_trace']
                self.assertEqual(trace['parser'], 'auto')
                self.assertEqual(trace['rules_applied'], [])

    def test_auto_applies_sidecar_rule_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f = tdp / 'note.md'
            f.write_text(
                f'## Heading\n\n{self._LONG_BODY} Mentions ADR-042 inline.\n',
                encoding='utf-8',
            )
            _write_sidecar(tdp, [{
                'name': 'adr_link', 'applies_to_shape': 'sections',
                'pattern': r'\b(ADR-\d+)\b', 'field': 'adr_ref',
                'extract': '$1', 'confidence': 0.9,
            }])
            chunks = auto.parse_auto(f, 'docs', {}, tdp)
            heading_chunks = [
                c for c in chunks if c.get('section_path') == '## Heading'
            ]
            self.assertEqual(len(heading_chunks), 1)
            meta = heading_chunks[0]['metadata']
            self.assertEqual(meta['adr_ref'], 'ADR-042')
            applied = meta['parser_trace']['rules_applied']
            self.assertEqual(applied[0]['name'], 'adr_link')

    def test_auto_base_shape_recorded_in_trace(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            f = tdp / 'flat.txt'
            f.write_text('plain text body, no structure.\n', encoding='utf-8')
            chunks = auto.parse_auto(f, 'notes', {}, tdp)
            self.assertGreater(len(chunks), 0)
            self.assertEqual(
                chunks[0]['metadata']['parser_trace']['base_shape'],
                'plaintext_blocks',
            )


class BulletPatternRoundTripTests(_CacheClearingTestCase):
    """Bold-bullet emit + apply round trip on `- **Field:** body`.

    The miner accepts `- **Issue:** body` (colon INSIDE the bold marker),
    so the emitted pattern must place the optional closing `**` AFTER
    the colon. If closer-position drifts, induced rules silently no-op
    on the exact shape they were mined from — empty `rules_applied`
    with the field never written.
    """

    def test_built_bullet_pattern_matches_bold_label_colon_bold(self):
        # Closer-after-colon is load-bearing: `**Issue:**` puts the
        # closing `**` after the colon, not before.
        import re as _re
        pattern = inducer._build_candidate_pattern('Issue', 'bullet')
        compiled = _re.compile(pattern, _re.M)
        m = compiled.search('- **Issue:** the runner mis-routes payouts')
        self.assertIsNotNone(m, f'pattern {pattern!r} failed to match canonical bold-bullet')
        self.assertEqual(m.group(1), 'the runner mis-routes payouts')

    def test_built_bullet_pattern_matches_plain_label_no_bold(self):
        # Same regex must still match the unbold form so a corpus mixing
        # `- Status: Open` and `- **Status:** Open` is covered by one rule.
        import re as _re
        pattern = inducer._build_candidate_pattern('Status', 'bullet')
        compiled = _re.compile(pattern, _re.M)
        m = compiled.search('- Status: Open')
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), 'Open')

    def test_induce_emit_load_apply_round_trip_on_bold_bullets(self):
        # End-to-end: build a corpus of canonical incident bullets, run the
        # miner, write the sidecar, load it back, apply to a fresh chunk.
        # If the emitted pattern doesn't match the input shape, the
        # `rules_applied` list will be empty and the field never appears.
        bullet_chunks = [
            {
                'source': 'incidents', 'source_path': f'inc{i}.md',
                'content': (
                    f'## Entry {i}\n\n- **Issue:** body for incident {i}\n'
                    f'- **Root Cause:** cause for incident {i}\n'
                ),
            }
            for i in range(15)
        ]
        promoted, _rejected = inducer.induce(
            {'dated_incidents': bullet_chunks},
            config=inducer.InductionConfig(
                confidence_threshold=0.5, min_corpus_size=5,
            ),
        )
        # Both Issue and Root Cause should promote at 100% / 100%.
        promoted_fields = {r.field for r in promoted}
        self.assertIn('issue', promoted_fields)
        self.assertIn('root_cause', promoted_fields)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inducer.emit_sidecar(
                tdp,
                promoted=promoted, rejected=[],
                corpus_signature='sha256:test',
                induced_at='2026-05-13T00:00:00Z',
            )
            loaded = induced_rules.load_sidecar(tdp, use_cache=False)
            self.assertIn('dated_incidents', loaded.rules_by_shape)

            target = [{
                'source': 'incidents', 'source_path': 'new.md',
                'content': '- **Issue:** new body\n- **Root Cause:** new cause\n',
            }]
            induced_rules.apply(
                target, loaded,
                base_shape='dated_incidents', source_name='incidents',
            )
            meta = target[0]['metadata']
            applied = {r['name']: r for r in meta['parser_trace']['rules_applied']}
            # Both rules fired AND wrote their fields — not just `skipped`.
            self.assertEqual(len(applied), 2)
            for r in applied.values():
                self.assertNotIn('skipped', r)
            self.assertEqual(meta['issue'], 'new body')
            self.assertEqual(meta['root_cause'], 'new cause')


if __name__ == '__main__':
    unittest.main()
